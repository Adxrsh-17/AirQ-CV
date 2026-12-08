"""Diagnose a frozen optical comparison and quantify Chennai station geometry."""

import argparse
from collections import Counter
import csv
from datetime import UTC, datetime, timedelta
import io
import json
from math import atan2, cos, degrees, exp, isfinite, radians, sin
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import numpy as np
from scipy.stats import spearmanr

from .contract import ROOT, digest, utc
from .v6_observation_evidence import cache_index
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache
from .v67_sources import distance, isd_parse, isd_query
from .v70_sources import CACHE, FIT_END, monitors
from .v71_openaq import HOUR, OUT, V70


def records(path):
    with path.open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def optics():
    receipts=json.loads((V70/'V70_AERONET_DAILY_RECEIPTS.json').read_bytes()); index=cache_index(CACHE/'aod_daily'); result={}
    for r in receipts['receipts']:
        path,_=index[r['sha256']]
        if digest(path)!=r['sha256']:raise ValueError('AERONET source hash altered')
        lines=path.read_text(encoding='utf-8-sig').splitlines()
        header=next(i for i,x in enumerate(lines) if x.startswith('AERONET_Site,Date'))
        for row in csv.DictReader(io.StringIO('\n'.join(lines[header:]))):
            day=datetime.strptime(row['Date(dd:mm:yyyy)'],'%d:%m:%Y').replace(tzinfo=UTC)
            if day.year!=r['year']:continue
            if row['AERONET_Site']!='Chilbolton' or row['Data_Quality_Level']!='lev20' or day in result:
                raise ValueError('Unexpected optical source, level or duplicate day')
            raw=[float(row[k]) for k in ('AOD_500nm','Precipitable_Water(cm)','440-870_Angstrom_Exponent')]
            aod,water,angstrom=[v if v>-999 and isfinite(v) else None for v in raw]
            n=int(row['N[AOD_500nm]'])
            if aod is not None and aod>=0 and n>0:
                result[day]=dict(aod=aod,water=water,angstrom=angstrom,count=n,instrument=row['AERONET_Instrument_Number'])
    return result


def rh(temp, dew):
    return 100*exp(17.625*dew/(243.04+dew)-17.625*temp/(243.04+temp))


def isd_temperature_dewpoint(body,station,year):
    locations=set(); bins={}; accepted=0
    for r in csv.DictReader(io.StringIO(body.decode('utf-8-sig'))):
        t=utc(r['DATE']+'+00:00')
        if r['STATION']!=station or t.year!=year:raise ValueError('ISD station/year differs')
        locations.add((r['NAME'],float(r['LATITUDE']),float(r['LONGITUDE'])))
        tmp,dew=[r[k].split(',') for k in ('TMP','DEW')]
        if len(tmp)!=2 or len(dew)!=2 or any(q[1] not in ('1','5') for q in (tmp,dew)):continue
        temp,point=int(tmp[0]),int(dew[0])
        if abs(temp)>=999 or abs(point)>=999 or point>temp:continue
        end=t.replace(minute=0,second=0,microsecond=0)
        if end!=t:end+=HOUR
        if end not in bins or bins[end][0]<t:bins[end]=(t,(None,None,temp/10,(temp-point)/10))
        accepted+=1
    if len(locations)!=1 or not bins:raise ValueError('ISD bounds or quality failed')
    return {k:v for k,(_,v) in bins.items()},locations.pop(),accepted


def weather(scope, acquire):
    cache=BoundedCache(CACHE.parent/'V7-1-Delivery-20261202'/'isd',scope['total_body_budget'],timeout=22)
    source={item['url']:(path,item) for path,item in cache_index(cache.root).values()}; receipts=[]; hours={}
    station='03865099999'
    amend=OUT/'V71_AOD_ISD_RECOVERY.json'
    recovery=amend.exists()
    if recovery and digest(amend)!=amend.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('ISD recovery seal changed')
    for year in ([2019] if recovery else scope['years']):
        url=isd_query(station,str(year)+'-01-01',str(year)+'-12-31')
        if recovery:url=url.replace(urlencode({'dataTypes':'WND,TMP,DEW'}),urlencode({'dataTypes':'TMP,DEW'}))
        try:
            if url in source:
                p,r=source[url]; data=p.read_bytes()
                if digest(p)!=r['sha256']:raise ValueError('ISD cache hash changed')
            elif acquire:
                data,r=cache.get(url,1495000 if recovery else scope['body_limit_per_year'],request_class='v71_rh_privileged')
            else:
                raise ValueError('No local cache')
            parser=isd_temperature_dewpoint if recovery else isd_parse
            bin_,loc,count=parser(data,station,year); hours.update(bin_)
            receipts.append(dict(year=year,status='verified',location=loc,km_from_chilbolton=distance(*loc[1:],51.144460,-1.436980),
                                 hours=len(bin_),reports=count,url=url,sha256=r['sha256']))
        except (ValueError,KeyError,OSError) as exc:
            receipts.append(dict(year=year,status='unavailable',url=url,reason=str(exc)[:220]))
    return hours,receipts,cache.received


def contribution(y, baseline, optical):
    delta=optical-baseline; e=y-baseline
    benefit=2*e*delta; penalty=delta**2
    return benefit,penalty


def describe(rows):
    b=[r['baseline']-r['pm25'] for r in rows]; a=[r['optical']-r['pm25'] for r in rows]
    avg=lambda s: float(np.mean(s)) if s else None
    corr=lambda feature,target:correlate(rows,feature,target)
    return dict(n=len(rows),base_mse=avg([v*v for v in b]),aod_mse=avg([v*v for v in a]),base_bias=avg(b),aod_bias=avg(a),
                mean_added_prediction=avg([r['optical']-r['baseline'] for r in rows]),benefit=avg([r['residual_alignment'] for r in rows]),
                correction_penalty=avg([r['adjustment_square'] for r in rows]),
                mean_aod=avg([r['aod'] for r in rows]),median_optical_count=float(np.median([r['count'] for r in rows])) if rows else None,
                instruments=json.dumps(dict(Counter(r['instrument'] for r in rows)),sort_keys=True),
                mean_water=avg([r['water'] for r in rows if r['water'] is not None]),
                mean_angstrom=avg([r['angstrom'] for r in rows if r['angstrom'] is not None]),
                mean_proxy_rh=avg([r['rh'] for r in rows if r['rh'] is not None]),
                spearman_aod_base_residual=corr('aod','base_residual'),spearman_water_error_increase=corr('water','error_increase'),
                spearman_rh_error_increase=corr('rh','error_increase'),spearman_angstrom_error_increase=corr('angstrom','error_increase'),
                spearman_count_error_increase=corr('count','error_increase'))


def correlate(rows,x,y):
    valid=[(r[x],r[y]) for r in rows if r[x] is not None and r[y] is not None]
    if len(valid)<6:return None
    a,b=zip(*valid,strict=True)
    if len(set(a))<2 or len(set(b))<2:return None
    return float(spearmanr(a,b).statistic)


def directions():
    path=ROOT/'experiments/AIRQ_ASTRA_V6_5_INFORMATION_20261202/TN_STATION_IDENTITIES.csv'
    sites={r['station_id']:r for r in records(path)}; pairs=[]
    additional={'tnpcb_kodungaiyur':('Kodungaiyur',13.1375,80.2478),
                'tnpcb_royapuram':('Royapuram',13.1137,80.2954),
                'tnpcb_perungudi':('Perungudi',12.9654,80.2461)}
    for k,(name,lat,lon) in additional.items():
        sites[k]=dict(station_name=name,latitude=lat,longitude=lon,coord_source='TNPCB annual report historical coordinates')
    for up,down in [('site_5092','site_5361'),('site_5361','site_293'),('site_5092','site_293'),
                    ('site_5362','site_5092'),('site_5362','site_5361'),('tnpcb_kodungaiyur','site_5361'),
                    ('tnpcb_royapuram','site_5361'),('tnpcb_perungudi','site_5361')]:
        a,b=sites[up],sites[down]; lat_a,lon_a,lat_b,lon_b=[float(r[k]) for r in (a,b) for k in ('latitude','longitude')]
        d=distance(lat_a,lon_a,lat_b,lon_b); x=radians(lon_a-lon_b); a_rad,b_rad=radians(lat_a),radians(lat_b)
        wind=(degrees(atan2(sin(x)*cos(a_rad),cos(b_rad)*sin(a_rad)-sin(b_rad)*cos(a_rad)*cos(x)))+360)%360
        pairs.append(dict(candidate_upwind=up,receptor=down,upwind_name=a['station_name'],receptor_name=b['station_name'],
                          upwind_lat=lat_a,upwind_lon=lon_a,receptor_lat=lat_b,receptor_lon=lon_b,km=d,wind_from_deg=wind,
                          travel_hours_at_3ms=d/10.8,travel_hours_at_5ms=d/18,travel_hours_at_8ms=d/28.8,
                          upwind_coord_source=a['coord_source'],receptor_coord_source=b['coord_source'],live_pair_verified=False))
    write_csv(OUT/'V71_CHENNAI_TRANSPORT_PAIRS.csv',pairs)


def run(acquire=False):
    started=perf_counter(); scope_file=OUT/'V71_AOD_DIAGNOSTIC_SCOPE.json'
    if digest(scope_file)!=scope_file.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('Diagnostic seal changed')
    scope=json.loads(scope_file.read_bytes()); observed,_,_=monitors(); series=observed['CHBO']; optical=optics()
    hourly,receipts,nbytes=weather(scope['weather'],acquire)
    pm={}
    for y in (2018,2019):
        for n in range(365):
            day=datetime(y,1,1,tzinfo=UTC)+timedelta(days=n)
            target=[series[t] for i in range(1,25) if (t:=day+i*HOUR) in series]
            prior=[series[t] for i in range(24) if (t:=day-i*HOUR) in series]
            if min(len(prior),len(target))>=18:pm[day]=(float(np.mean(target)),float(np.mean(prior)))

    fit=[(day,o) for day,o in optical.items() if day in pm and day+timedelta(days=1)<=FIT_END]

    def features(day,aod):
        phase=2*np.pi*day.timetuple().tm_yday/365.25
        return dict(prior_pm25=pm[day][1],sin=float(np.sin(phase)),cos=float(np.cos(phase)),aod=aod,month=day.month)

    fit_features=[features(day,o['aod']) for day,o in fit]; keys=('prior_pm25','sin','cos','aod')
    bounds={k:[min(f[k] for f in fit_features),max(f[k] for f in fit_features)] for k in keys}
    calc=[]
    for r in records(V70/'V70_DAILY_OPTICAL_PREDICTIONS.csv'):
        day=utc(r['issue']); y,a,b,o=map(float,(r['pm25'],r['baseline'],r['optical'],r['aod']))
        fields=optical[day]
        if y!=pm[day][0] or o!=fields['aod'] or day.year!=2019:raise ValueError('Frozen daily panel differs from pinned inputs')
        f=features(day,o); benefit,penalty=contribution(y,a,b)
        wx=[rh(t,v) for i in range(1,25) if (h:=day+i*HOUR) in hourly for _,_,t,d in [hourly[h]] for v in [t-d] if v<=t]
        calc.append(dict(date=day.date().isoformat(),month=day.month,half='H1' if day.month<=6 else 'H2',pm25=y,
                         baseline=a,optical=b,base_residual=y-a,residual_alignment=benefit,adjustment_square=penalty,
                         error_increase=penalty-benefit,**fields,rh=float(np.median(wx)) if len(wx)>=6 else None,rh_bins=len(wx),
                         outside_aod_range=not bounds['aod'][0]<=o<=bounds['aod'][1],
                         outside_input_range=any(not bounds[k][0]<=f[k]<=bounds[k][1] for k in keys),
                         outside_fit_months=day.month not in {x['month'] for x in fit_features}))

    report=[]
    for id_,months in [('all',range(1,13)),('H1',range(1,7)),('H2',range(7,13)),*((f'{m:02d}',[m]) for m in range(1,13))]:
        p=[r for r in calc if r['month'] in months]; eligible=[v[0] for d,v in pm.items() if d.year==2019 and d.month in months]
        selected={r['date'] for r in p}; missed=[v[0] for d,v in pm.items() if d.year==2019 and d.month in months and d.date().isoformat() not in selected]
        count=lambda k:sum(r[k] for r in p)
        stats=describe(p)
        if p and not np.isclose(stats['base_mse']-stats['aod_mse'],stats['benefit']-stats['correction_penalty']):
            raise ValueError('Error decomposition failed')
        report.append(dict(period=id_,eligible_pm_days=len(eligible),unmatched_pm_days=len(missed),
                           mean_pm_optical=float(np.mean([r['pm25'] for r in p])) if p else None,
                           mean_pm_no_optical=float(np.mean(missed)) if missed else None,
                           outside_aod_range=count('outside_aod_range'),outside_input_range=count('outside_input_range'),
                           outside_fit_months=count('outside_fit_months'),with_rh=sum(r['rh'] is not None for r in p),**stats))
    directions(); write_csv(OUT/'V71_AOD_MATCHED_DIAGNOSTICS.csv',calc); write_csv(OUT/'V71_AOD_DIAGNOSTIC_RESULTS.csv',report)
    result=dict(seconds=perf_counter()-started,fit_days=len(fit),matched_development_days=len(calc),fit_envelope=bounds,
                fit_months=sorted({x['month'] for x in fit_features}),fit_instruments=Counter(o['instrument'] for _,o in fit),
                isd=receipts,isd_response_body_bytes=nbytes,diagnostic_deployable=False,independent_targets_accessed=False)
    write_json(OUT/'V71_AOD_EXECUTION.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--acquire-observed-weather',action='store_true')
    run(parser.parse_args().acquire_observed_weather)
