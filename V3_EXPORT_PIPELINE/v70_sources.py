"""Sealed early South Coast and audit-only optical sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
from datetime import UTC, datetime
import json
from math import isfinite
from time import perf_counter
from urllib.parse import urlencode

from .contract import digest, ROOT
from .v6_observation_evidence import PM, cache_index
from .v6_surface_pilot import write_json
from .v6_surface_sources import BoundedCache, HOUR
from .v69_sources import CACHE as PRIOR_CACHE, column_hours, rural_hours, sites

OUT=ROOT/'experiments/AIRQ_ASTRA_V7_0_INFORMATION_20261202'
CACHE=PRIOR_CACHE.parent/'V7-0-Information-20261202'
PROTOCOL=OUT/'V70_DEVELOPMENT_PROTOCOL.json'
TARGETS=('BORN','CHBO','EB')
YEARS=(2018,2019)
FIT_END=datetime(2018,10,1,tzinfo=UTC)
CAL_END=datetime(2019,1,1,tzinfo=UTC)
HALF=datetime(2019,7,1,tzinfo=UTC)
STOP=datetime(2020,1,1,tzinfo=UTC)


def protocol():
    if digest(PROTOCOL)!=PROTOCOL.with_suffix('.sha256').read_text('ascii').strip(): raise ValueError('V7.0 protocol seal changed')
    return json.loads(PROTOCOL.read_bytes())


def monitor_url(site,year):
    if year not in YEARS: raise ValueError('Unregistered monitor year')
    if site=='CHBO': return f'https://uk-air.defra.gov.uk/datastore/data_files/site_pol_data/CHBO_PM25_{year}.csv'
    return f'https://uk-air.defra.gov.uk/datastore/data_files/site_data/{site}_{year}.csv?v=1'


FIXED_NOTES={
    'CHBO': 'NB: Upto 24/07/2018 PM10 were measured with a TEOM FDMS, from 24/07/2018 PM10 were measured with a FIDAS',
    'EB': 'NB: Upto 14/01/2019 PM10 were measured with a TEOM FDMS, from 14/01/2019 PM10 were measured with a FIDAS',
    'PMTH': 'NB: Upto 24/06/2019 PM10 were measured with a TEOM FDMS, from 24/06/2019 PM10 were measured with a FIDAS',
}


def early_hours(body,site,year,ends,table):
    r=list(csv.reader(body.decode('utf-8-sig').splitlines())); assert len(r)>5
    root='All Data GMT hour ending'; sid=site['id']; field=' '.join(','.join(r[1]).split())
    if field==f'{root} {FIXED_NOTES.get(sid)}':r[1]=[root]
    if table and sid=='SOUT':
        if (r[3][0].strip()!=site['name']+' PM<sub>2.5</sub> particulate matter (Hourly measured) ug/m-3' or
            r[1][0].strip()!=root or r[2][0].strip()!='Rows begining ## are Provisional' or
            [x.strip() for x in r[4]]!=['Date',*[f'{i:02d}:00' for i in range(1,25)]]):
            raise ValueError('Official Southampton compact table identity, clock or layout differs')
        seen=set(); values={}
        for row in r[5:]:
            if not row or not row[0].strip() or row[0].lstrip().startswith('##'):continue
            stamp=datetime.strptime(row[0].strip(),'%d-%m-%Y').replace(tzinfo=UTC)
            if stamp.year!=year or len(row)!=25 or stamp in seen:raise ValueError('Invalid Southampton day')
            seen.add(stamp)
            for j,v in enumerate(row[1:],1):
                try: x=float(v)
                except ValueError: continue
                if isfinite(x): values[stamp+j*HOUR]=x
        return values,root
    if not table and r[4].count(PM)==1:
        u=r[4].index(PM)+2
        for row in r[5:]:
            if len(row)>u and row[u].strip()=='ugm-3 (TEOM FDMS)':row[u]='ugm-3'
    s=io.StringIO(newline='');csv.writer(s).writerows(r); b=s.getvalue().encode()
    return rural_hours(b,year) if table else column_hours(b,site,ends)


def monitors(network=False):
    limit=protocol()['limits']['monitor_body_bytes']; index={s['id']:s for s in sites()}; start=perf_counter()
    cache=BoundedCache(CACHE/'monitor',limit,timeout=19)
    amend=OUT/'V70_SOURCE_FORMAT_AMENDMENT.json'; amended=amend.is_file() and digest(amend)==amend.with_suffix('.sha256').read_text('ascii').strip()
    receipts={r['url']:(p,r) for p,r in cache_index(CACHE/'monitor').values()}
    def receive(task):
        sid,y=task; table=sid=='CHBO' or amended and (sid,y)==('SOUT',2019)
        url=f'https://uk-air.defra.gov.uk/datastore/data_files/site_pol_data/{sid}_PM25_{y}.csv' if table else monitor_url(sid,y)
        info=dict(site=sid,year=y,url=url)
        try:
            if network:
                body,r=cache.get(url,2_000_000,request_class='v70_development_monitor')
            else:
                p,r=receipts[url]
                if digest(p)!=r['sha256']: raise ValueError('Cached source hash changed')
                body=p.read_bytes()
            a,b=[datetime(q,1,1,tzinfo=UTC) for q in (y,y+1)]; allowed={a+h*HOUR for h in range(1,int((b-a)/HOUR)+1)}
            data,clock=early_hours(body,index[sid],y,allowed,table) if amended else rural_hours(body,y) if table else column_hours(body,index[sid],allowed)
            return sid,data,dict(**info,accepted_hours=len(data),sha256=r['sha256'],clock=clock,unit='ug/m3',status='VERIFIED')
        except (ValueError,KeyError,OSError,StopIteration,IndexError) as exc:
            return sid,{},dict(**info,accepted_hours=0,status='UNAVAILABLE',detail=str(exc)[:180])
    obs={s:{} for s in index}; results=[]
    with ThreadPoolExecutor(4) as runner:
        for sid,data,r in runner.map(receive,[(s,y) for s in sorted(index) for y in YEARS]): obs[sid].update(data); results.append(r)
    if network:
        write_json(OUT/'V70_MONITOR_MANIFEST.json',dict(receipts=results,new_bytes=cache.received,seconds=perf_counter()-start))
    else:
        frozen=json.loads((OUT/'V70_MONITOR_MANIFEST.json').read_bytes())['receipts']
        if any(a.get('sha256')!=b.get('sha256') for a,b in zip(results,frozen,strict=True)):
            raise ValueError('Parsed development sources differ from the preserved receipt')
    return obs,index,results


def aod_url(year,daily=False):
    if year not in YEARS: raise ValueError('Unregistered optical year')
    return 'https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3?'+urlencode(dict(site='Chilbolton',year=year,month=1,day=1,
            year2=year,month2=12,day2=31,AOD20=1,AVG=20 if daily else 10,if_no_html=1))


def aod_parse(body,year):
    text=body.decode('utf-8-sig'); lines=text.splitlines(); accepted={}
    if 'no data' in text.lower() or 'invalid site' in text.lower():return {},'NO_PROVIDER_DATA'
    header=next((i for i,r in enumerate(lines) if 'AERONET_Site' in r and 'AOD_500nm' in r),None)
    if header is None:return {},'UNVERIFIED_PROVIDER_RESPONSE'
    for r in csv.DictReader(lines[header:]):
        if r['AERONET_Site'].lower()!='chilbolton':raise ValueError('Unexpected AERONET site')
        t=datetime.strptime(r['Date(dd:mm:yyyy)']+' '+r['Time(hh:mm:ss)'],'%d:%m:%Y %H:%M:%S').replace(tzinfo=UTC)
        v=float(r['AOD_500nm'])
        # NASA day queries include the next UTC midnight date in some daily exports.
        if t.date()==datetime(year+1,1,1).date():continue
        if t.year!=year: raise ValueError('Optical record outside registered year')
        if isfinite(v) and v>=0:
            h=t.replace(minute=0,second=0,microsecond=0)+HOUR
            accepted.setdefault(h,[]).append(v)
    return {h:sum(v)/len(v) for h,v in accepted.items()},'VERIFIED' if accepted else 'NO_ACCEPTED_HOURS'


def optics():
    budget=protocol()['limits']['aod_body_bytes']; start=perf_counter(); r=[]
    cache=BoundedCache(CACHE/'aod',budget,timeout=15)
    for y in YEARS:
        url=aod_url(y)
        try:
            b,proof=cache.get(url,950_000,request_class='v70_privileged_aeronet')
            series,status=aod_parse(b,y)
            r.append(dict(year=y,status=status,url=url,sha256=proof['sha256'],valid_hours=len(series),valid_days=len({h.date() for h in series})))
        except (ValueError,KeyError,OSError) as exc:
            r.append(dict(year=y,status='UNAVAILABLE',url=url,detail=str(exc)[:170],valid_hours=0,valid_days=0))
    out=dict(receipts=r,seconds=perf_counter()-start,new_bytes=cache.received,issue_time_verified=False)
    write_json(OUT/'V70_AERONET_PROBE.json',out); print(json.dumps(out),flush=True)


def optical_daily():
    path=OUT/'V70_SOURCE_FORMAT_AMENDMENT.json'
    if digest(path)!=path.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('Daily diagnostic scope changed')
    start=perf_counter(); receipts=[]; cache=BoundedCache(CACHE/'aod_daily',1_000_000,timeout=18)
    for y in YEARS:
        url=aod_url(y,True)
        try:
            b,r=cache.get(url,480_000,request_class='v70_daily_privileged_optics')
            if b'Version 3: AOD Level 2.0' not in b:raise ValueError('Product quality level is unverified')
            d,status=aod_parse(b,y); receipts.append(dict(year=y,status=status,provider_days=len({t.date() for t in d}),url=url,sha256=r['sha256']))
        except (ValueError,OSError,KeyError) as e:receipts.append(dict(year=y,status='UNAVAILABLE',url=url,detail=str(e)[:170],provider_days=0))
    out=dict(receipts=receipts,seconds=perf_counter()-start,new_bytes=cache.received,deployable=False)
    write_json(OUT/'V70_AERONET_DAILY_RECEIPTS.json',out);print(json.dumps(out),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',choices=('monitor','aod','daily')); mode=p.parse_args().source
    if mode=='monitor':
        _,_,rows=monitors(True); print(json.dumps([(r['site'],r['year'],r['accepted_hours'],r['status']) for r in rows]))
    elif mode=='daily':optical_daily()
    else: optics()
