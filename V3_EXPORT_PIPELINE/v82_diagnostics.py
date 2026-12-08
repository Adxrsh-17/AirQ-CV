"""Quantify the predictability limits of frozen surface forecasts, offline."""

from collections import defaultdict
import csv
from datetime import UTC, date, datetime, timedelta
import gzip
from io import StringIO
import json
from math import isfinite, sqrt
from statistics import mean
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import ROOT, digest
from .v76_ads import atomically, sealed_scope
from .v78_acquisition import OUT as V78
from .v78_roster import write_csv
from .v79_acquire import OUT as V79
from .v79_preflight import paths_for
from .v81_acquire import OUT as V81, eea_path, state
from .v81_panel import make_dates, observation_hours, weather

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_2_PREDICTABILITY_20261205'
PROTOCOL=OUT/'V82_DIAGNOSTIC_PROTOCOL.json'
HOUR=timedelta(hours=1)


def allowed_sources():
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    hashes={}
    for key,row in registry.items():
        if key.startswith(('v7_8_','v7_9_','v8_0_','v8_1_')):
            hashes.update(row['artifacts_sha256'])
    return hashes


def pinned(path, hashes):
    if digest(path)!=hashes.get(path.relative_to(ROOT).as_posix()):
        raise ValueError(f'Forecast evidence changed: {path.name}')
    return path


def data(config,hashes):
    surface={}; raw_bytes=0
    earlier,_=sealed_scope(V78/'V78_BENCHMARK_PROTOCOL.json')
    V78_groups={s:z for z,ss in earlier['groups'].items() for s in ss}
    for tag,folder in [('V78',V78),('V79',V79),('V81',V81)]:
        path=pinned(folder/f'{tag}_MATCHED_PREDICTIONS.csv.gz',hashes)
        maximum=config['budgets']['max_decompressed_prediction_bytes']
        with gzip.open(path,'rb') as stream:
            buf=stream.read(maximum-raw_bytes+1)
        raw_bytes+=len(buf)
        if raw_bytes>maximum:
            raise ValueError('Decompressed prediction budget exceeded')
        rows=csv.DictReader(StringIO(buf.decode('utf-8')))
        for r in rows:
            if r.get('fit_zone',r.get('fit_group'))!='all' or r.get('panel','primary')!='primary':
                continue
            lead=int(r['lead']); species=r.get('species','PM25')
            if tag!='V81' and lead!=6:
                continue
            methods=('raw','mos','history_ridge','persistence','climatology','mos_residual','raw_fusion') if tag=='V78' else (
                ('raw','mos','history_ridge','regional_ridge','persistence','climatology','equal_mix') if tag=='V79' else (
                ('raw','mos','history_ridge','regional_ridge','persistence','climatology','fixed','history_correction') if species=='NO2' else (
                 'raw','history_ridge','regional_ridge','persistence','climatology','fixed','history_correction')))
            ref=config['comparators'].get(tag,config['comparators'].get(species))
            key=tag,species,r['fold'],lead
            zone=r.get('zone',V78_groups.get(r['site']))
            future=float(r.get('alternate',r.get('alternate_hour_y')) or 'nan')
            add=dict(day=r['issue'],site=r['site'],zone=zone,y=float(r['y']),ref=ref,alternate=future,
                     prediction={m:float(r[m]) for m in methods},high_cut=float(r.get('pm_threshold',r.get('alert_threshold'))),
                     lo=float(r[ref+'_lo']),hi=float(r[ref+'_hi']),prob=float(r[ref+'_prob']))
            if not zone or not isfinite(add['y']):
                raise ValueError('Missing validation row provenance')
            surface.setdefault(key,[]).append(add)
    for key,rows in surface.items():
        if len({(r['day'],r['site']) for r in rows})!=len(rows):
            raise ValueError(f'Duplicate paired station origins in {key}')
    return surface,raw_bytes


def energy(errors, sites, clocks):
    """Orthogonally decompose a possibly unbalanced station-by-time error panel."""
    e=np.asarray(errors,dtype=float)
    bias=e.mean(); ss=float(e@e)
    a=np.asarray(sites)
    _,which_day=np.unique(clocks,return_inverse=True)
    x=np.eye(which_day.max()+1)[which_day]
    r=e.copy()
    for s in np.unique(a):
        at=a==s
        r[at]-=r[at].mean()
        x[at]-=x[at].mean(axis=0)
    coefficient=np.linalg.lstsq(x,r,rcond=None)[0]
    selected=x@coefficient
    within=r-selected
    global_energy=float(len(e)*bias*bias)
    site_energy=float(np.sum((e-r-bias)**2))
    date_energy=float(selected@selected)
    left=float(within@within)
    if not np.isclose(ss,global_energy+site_energy+date_energy+left):
        raise ValueError('Error components do not close')
    return dict(mse=ss/len(e),bias=float(bias),global_bias_fraction=global_energy/ss if ss else 0.,
                additional_site_fraction=site_energy/ss if ss else 0.,
                additional_date_fraction=date_energy/ss if ss else 0.,
                interaction_and_noise_fraction=left/ss if ss else 0.)


def headroom(rows):
    ref=rows[0]['ref']; controls=('raw','mos','regional_ridge','history_ridge','climatology','persistence','fixed','equal_mix')
    byday=defaultdict(list); raw=[]; envelope=[]; yy=[]; yp=[]
    for r in rows:
        y=r['y']; f=r['prediction'][ref]; error=f-y
        raw.append(error*error); byday[r['day'],r['zone']].append((r['site'],error))
        envelope.append(min((v-y)**2 for m,v in r['prediction'].items() if m in controls))
        yy.append(y); yp.append(f)
    before=[]; after=[]
    for peers in byday.values():
        if len(peers)>1:
            total=sum(v for _,v in peers)
            for _,e in peers:
                before.append(e**2); after.append((e-(total-e)/(len(peers)-1))**2)
    deltas=[(r['alternate']-r['y'])**2 for r in rows if isfinite(r['alternate'])]
    return dict(cases=len(rows),origins=len({r['day'] for r in rows}),sites=len({r['site'] for r in rows}),reference=ref,
                case_oracle_mse_skill=1-mean(envelope)/mean(raw),diagnostic_only=True,
                coincident_peer_pairs=len(before),coincident_peer_unit_correction_skill=(1-mean(after)/mean(before)) if before else None,
                adjacent_hour_cases=len(deltas),adjacent_hour_target_RMS_difference=sqrt(mean(deltas)) if deltas else None,
                **energy(np.asarray(yp)-yy,[r['site'] for r in rows],[r['day'] for r in rows]))


def pm25_cache(plan, config):
    paths=paths_for(plan)
    periods={k:config['fresh_pm25'][k] for k in ('training','winter','spring')}
    periods.update({f'prior_{k}':plan['dates'][k] for k in ('spring','autumn')})
    return {s:observation_hours(p,s,'PM25',{'periods':periods},True) for s,p in paths.items()}


def qualify_fresh_pm(pm,plan,config):
    cfg=config['fresh_pm25']; excluded=set(cfg['excluded_days'])
    train={date.fromisoformat(d) for d in make_dates(*cfg['training'])}
    norms={s:float(np.quantile([v for t,v in hours.items() if t.hour==15 and t.date() in train],.9))
           for s,hours in pm.items() if sum(t.hour==15 and t.date() in train for t in hours)>=180}
    phases={}
    for fold in ('winter','spring'):
        days=make_dates(*cfg[fold]); cases=high_dates=episodes=0; last_high=False; sites=defaultdict(int)
        for date_label in days:
            if date_label in excluded:
                continue
            start=datetime.fromisoformat(date_label).replace(tzinfo=UTC)
            eligible={s for s in norms if all(start+h*HOUR in pm[s] for h in (3,5,6,15))}
            if not all(len(eligible.intersection(plan['groups'][z]))>=2 for z in ('north','south')):
                continue
            for site in eligible:
                sites[site]+=1
            cases+=1
            high=any(pm[s][start+15*HOUR]>=norms[s] for s in eligible)
            high_dates+=high; episodes+=high and not last_high; last_high=high
        phases[fold]=dict(eligible_dates=cases,high_dates=high_dates,minimum_episode_starts=episodes,
                          site_support=dict(sites),episode_floor_pass=episodes>=20)
    return dict(counts=phases,training_thresholds=norms,prior_outcomes_excluded=sorted(excluded),fresh_outcomes_used_for_support_only=True,
                forecast_pairing=False,tail_fit=False)


def paired_lags(key,rows,observations):
    selected=[]
    for r in rows:
        base=datetime.fromisoformat(r['day']).replace(tzinfo=UTC)
        station=observations[r['site']]
        if base+3*HOUR not in station or base+6*HOUR not in station:
            continue
        delayed,current=(station[base+h*HOUR] for h in (3,6))
        if not np.isclose(current,r['prediction']['persistence']):
            raise ValueError(f'Clock or observation revision disagrees in {key}')
        selected.append((r['day'],(current-r['y'])**2,(delayed-r['y'])**2))
    return selected


def latency_daily(lags):
    rows=[]
    for (version,pollutant,fold,lead),cases in lags.items():
        daily=defaultdict(list)
        for day,e06,e03 in cases:
            daily[day].append((e06,e03))
        for day,errors in sorted(daily.items()):
            rows.append(dict(version=version,pollutant=pollutant,fold=fold,lead=lead,origin=day,
                             pairs=len(errors),squared_error_06=sum(x for x,_ in errors),squared_error_03=sum(y for _,y in errors)))
    return rows


def lag_intervals(cases,config):
    specification=config['inference']; draws=specification['replications']; output=[]
    for block in specification['block_days']:
        rng=np.random.default_rng(specification['seed']+block); sims=[]; points=[]; names=[]
        for fold in sorted({key[2] for key in cases}):
            keys=[k for k in cases if k[2]==fold]
            first=min(d for k in keys for d,_,_ in cases[k]); last=max(d for k in keys for d,_,_ in cases[k])
            days=make_dates(first,last); pos={d:i for i,d in enumerate(days)}; n=len(days)
            data=np.zeros((n,len(keys),2))
            for k,key in enumerate(keys):
                for d,a,b in cases[key]:
                    data[pos[d],k]+=(a,b)
            sums=data.sum(axis=0); points.extend(1-sums[:,1]/sums[:,0]); names.extend(keys)
            sims1=np.empty((draws,len(keys)))
            for i in range(0,draws,1000):
                w=min(draws-i,1000); starts=rng.integers(0,n,(w,(n+block-1)//block,1))
                ix=((starts+np.arange(block))%n).reshape(w,-1)[:,:n]
                weights=np.zeros((w,n)); np.add.at(weights,(np.arange(w)[:,None],ix),1)
                total=(weights@data.reshape(n,-1)).reshape(w,len(keys),2)
                if np.any(total[:,:,0]==0):
                    raise ValueError('No eligible paired error represented in a temporal draw')
                sims1[i:i+w]=1-total[:,:,1]/total[:,:,0]
            sims.append(sims1)
        sample=np.column_stack(sims); mu=np.asarray(points); sd=sample.std(axis=0,ddof=1)
        z=np.divide(sample-mu,sd,where=sd>0,out=np.zeros_like(sample)); critical=np.quantile(np.max(abs(z),axis=1),.95)
        for (version,pollutant,fold,lead),p,s in zip(names,mu,sd,strict=True):
            pairs=cases[version,pollutant,fold,lead]
            output.append(dict(version=version,pollutant=pollutant,fold=fold,lead=lead,block_days=block,draws=draws,
                               point=float(p),lower=float(p-critical*s),upper=float(p+critical*s),pairs=len(pairs),
                               origins=len({a for a,_,_ in pairs}),rmse_06=sqrt(mean(a for _,a,_ in pairs)),rmse_03=sqrt(mean(b for _,_,b in pairs))))
    return output


def tail(rows):
    out=[]
    for label in ('emerging','already_high'):
        hits=[r for r in rows if r['y']>=r['high_cut'] and (r['prediction']['persistence']<r['high_cut'])==(label=='emerging')]
        if hits:
            out.append(dict(regime=label,events=len(hits),origins=len({r['day'] for r in hits}),
                            bias=mean(r['prediction'][r['ref']]-r['y'] for r in hits),
                            cover=mean(r['lo']<=r['y']<=r['hi'] for r in hits),
                            recall_p50=mean(r['prob']>=.5 for r in hits)))
    return out


def chemistry(plan,budget,original):
    lookup,_=weather(plan,budget.pin,[6]); archive=V81/'V81_MATCHED_PREDICTIONS.csv.gz'
    selected=defaultdict(list)
    case_evidence=[]
    with gzip.open(archive,'rt',encoding='utf-8',newline='') as stream:
        for r in csv.DictReader(stream):
            if r['species']=='NO2' and r['lead']=='6' and r['fit_zone']=='all' and r['panel']=='weather':
                wx=lookup[r['issue'],r['site'],6]
                y=float(r['y']); history=float(r['history_correction']); meteorological=float(r['weather_correction'])
                tags=('low_BLH' if wx[0]<=300 else 'BLH_above_300','wet' if wx[8]>=1 else 'under_1mm',
                      'bright' if wx[7]>=200 else 'under_200_Wm2',
                      'weekend' if date.fromisoformat(r['issue']).weekday()>=5 else 'weekday')
                for label in tags:
                    selected[r['fold'],label].append((r['issue'],(history-y)**2,(meteorological-y)**2,(float(r['mos'])-y)**2))
                case_evidence.append(dict(fold=r['fold'],date=r['issue'],site=r['site'],boundary_layer_m=wx[0],
                                          ventilation_m2_per_s=wx[1],eastward_wind_m_per_s=wx[3],forecast_rain_mm=wx[8],
                                          mean_shortwave_W_per_m2=wx[7],**{f'regime_{i}':name for i,name in enumerate(tags,1)}))
    regimes=[]
    for (fold,label),records in selected.items():
        skill=lambda i,j:1-sum(row[i] for row in records)/sum(row[j] for row in records)
        regimes.append(dict(fold=fold,regime=label,n=len(records),origins=len({r[0] for r in records}),
                            weather_skill_over_history=skill(2,1),weather_skill_over_mos=skill(2,3)))
    sites=[]
    for fold in ('spring','autumn'):
        panel=original['V81','SO2',fold,6]
        lou={r['day']:r for r in panel if r['site']=='FR05090'}
        gon={r['day']:r for r in panel if r['site']=='FR05083'}
        selections=defaultdict(list)
        for day in sorted(lou.keys()&gon.keys()):
            u=lookup[day,'FR05090',6][3]
            status='westward_at_Le_Havre' if u<=-1 else 'other_wind'
            selections[status].append((lou[day],gon[day]))
        for status,pair in selections.items():
            actual=[(a['y'],b['y']) for a,b in pair]; raw=[(a['prediction']['raw'],b['prediction']['raw']) for a,b in pair]
            sites.append(dict(fold=fold,wind_proxy=status,paired_days=len(pair),
                              observed_Gonfreville_minus_Le_Havre=mean(b-a for a,b in actual),
                              raw_Gonfreville_minus_Le_Havre=mean(b-a for a,b in raw),
                              observed_contrast_RMS=sqrt(mean((b-a)**2 for a,b in actual)),
                              raw_contrast_RMS=sqrt(mean((b-a)**2 for a,b in raw)),
                              same_day_both_high=sum(a['y']>=a['high_cut'] and b['y']>=b['high_cut'] for a,b in pair)))
    write_csv(OUT/'V82_NO2_WEATHER_CASES.csv',case_evidence)
    return regimes,sites


def run():
    start=perf_counter(); config,pin=sealed_scope(PROTOCOL); hashes=allowed_sources()
    surface,raw_bytes=data(config,hashes); then=perf_counter()
    plan,budget=state(); p79,_=sealed_scope(V79/'V79_COMPETITIVE_BENCHMARK_PROTOCOL.json')
    pm=pm25_cache(p79,config)
    observations={}
    for species in ('NO2','CO','SO2'):
        sites={r['site'] for (version,p,f,h),rows in surface.items() if version=='V81' and p==species and h==6 for r in rows}
        observations[species]={s:observation_hours(eea_path(s,species,budget),s,species,plan,True) for s in sites}
    loaded=perf_counter(); losses=[]; lags={}; tails=[]
    with threadpool_limits(limits=config['budgets']['max_numeric_threads']):
        for (version,pollutant,fold,lead),rows in surface.items():
            meta=dict(version=version,pollutant=pollutant,fold=fold,lead=lead)
            losses.append(dict(**meta,**headroom(rows)))
            if version=='V79' or version=='V81' and lead==6:
                lags[version,pollutant,fold,lead]=paired_lags((version,pollutant,fold,lead),rows,pm if pollutant=='PM25' else observations[pollutant])
            if version=='V79':
                tails.extend(dict(**meta,**r) for r in tail(rows))
        ci=lag_intervals(lags,config)
    regimes,transport=chemistry(plan,budget,surface)
    for name,rows in [('ERROR_DECOMPOSITION',losses),('LATENCY_SENSITIVITY',ci),('PM25_ONSET_DIAGNOSTICS',tails),
                      ('NO2_REGIME_DIAGNOSTICS',regimes),('SO2_REPRESENTATIVENESS',transport)]:
        write_csv(OUT/f'V82_{name}.csv',rows)
    outcome=qualify_fresh_pm(pm,p79,config)
    write_csv(OUT/'V82_LATENCY_DAILY_ERRORS.csv',latency_daily(lags))
    atomically(OUT/'V82_FRESH_PM25_SUPPORT.json',outcome)
    ended=perf_counter()
    if ended-start>config['budgets']['diagnostic_wall_seconds']:
        raise ValueError('Diagnostic elapsed budget exceeded')
    proof=dict(protocol_sha256=pin,development_rows=sum(map(len,surface.values())),predictions_decompressed_bytes=raw_bytes,
               diagnostic_rows=len(losses),paired_latency_intervals=len(ci),future_oracle_is_deployable=False,
               requests_made=0,model_fits=0,profile_seconds=dict(prediction_decode=then-start,cached_hour_preparation=loaded-then,
               decomposition_bootstrap_and_report=ended-loaded,total=ended-start),joint_pm25_fit=False)
    atomically(OUT/'V82_DIAGNOSTIC_EXECUTION.json',proof)
    print(json.dumps(proof))


if __name__=='__main__':
    import argparse

    parser=argparse.ArgumentParser()
    parser.add_argument('--supporting-evidence',action='store_true')
    options=parser.parse_args()
    if not options.supporting_evidence:
        run()
    else:
        config,_=sealed_scope(PROTOCOL)
        surface,_=data(config,allowed_sources())
        plan,budget=state(); p79,_=sealed_scope(V79/'V79_COMPETITIVE_BENCHMARK_PROTOCOL.json')
        pm=pm25_cache(p79,config)
        lags={}
        for pollutant in ('PM25','NO2','CO','SO2'):
            keys=[k for k in surface if k[1]==pollutant and k[-1]==6 and k[0]!='V78']
            sites={r['site'] for key in keys for r in surface[key]}
            obs=pm if pollutant=='PM25' else {s:observation_hours(eea_path(s,pollutant,budget),s,pollutant,plan,True) for s in sites}
            for key in keys:
                lags[key]=paired_lags(key,surface[key],obs)
        write_csv(OUT/'V82_LATENCY_DAILY_ERRORS.csv',latency_daily(lags))
        chemistry(plan,budget,surface)
