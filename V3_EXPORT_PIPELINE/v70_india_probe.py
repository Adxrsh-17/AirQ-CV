"""Authorization-bound one-shot monitor discovery and predictor-only capture."""

import argparse
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path

import requests

from .contract import ROOT, digest, utc
from .v68_capture import capture, clock_ok
from .v69_live import eligible_rows
from .v70_prospective import confirmation
from .v70_sources import OUT


def approved(scope_file,approval,stamp):
    text=json.loads(approval.read_bytes()); key=digest(scope_file)
    if key!=scope_file.with_suffix('.sha256').read_text('ascii').strip() or text.get('authorized_scope_sha256')!=key or text.get('approval')!='authorized_one_shot_predictors_only':
        raise ValueError('Exact scope authorization is missing')
    if not stamp<=utc(text['expiry_utc'])<=stamp+timedelta(hours=1) or text.get('provider_rights_verified') is not True:
        raise ValueError('Approval expired or source rights unverified')
    check=dict(measured_at=utc(text['clock_checked_utc']),offset_seconds=text['clock_offset_seconds']); clock_ok(stamp,check)
    return json.loads(scope_file.read_bytes()),check


def allowlisted_sensors(provider,expected):
    out=set()
    if len(provider['results'])>=100: raise ValueError('Incomplete sensor roster from provider')
    for s in provider['results']:
        p=s['parameter']; sid=s['id']
        if sid in expected and p['name']=='pm25' and p['units'].replace('μ','µ') in ('µg/m³','µg/m3','ug/m3'):out.add(sid)
    return out


def bounded_json(route, params, key, limit):
    headers={'X-API-Key':key,'Accept-Encoding':'identity'}
    with requests.get('https://api.openaq.org/v3/'+route,params=params,headers=headers,stream=True,allow_redirects=False,timeout=(8,12)) as reply:
        if reply.status_code!=200:return reply.status_code,None,None
        if reply.headers.get('Content-Encoding','identity').lower()!='identity':raise ValueError('Unexpected response encoding')
        body=reply.raw.read(limit,decode_content=False)
        if len(body)>=limit:raise ValueError('Bounded response body exceeded')
    return 200,json.loads(body),sha256(body).hexdigest()


def run(folder,auth):
    now=datetime.now(UTC); frozen,_,_=confirmation(); scope_file=OUT/'V70_INDIA_ONE_SHOT_SCOPE.json'; scope,check=approved(scope_file,auth,now)
    end=now.replace(minute=0,second=0,microsecond=0); start=end-timedelta(hours=6)
    if end>=utc(frozen['evaluation_start_utc']):raise ValueError('One-shot historical scope expired at confirmation boundary')
    base=folder.resolve()
    if base.is_relative_to(ROOT) or 'onedrive' in str(base).lower() or not base.is_dir():raise ValueError('Provide an existing non-sync local folder')
    key=os.environ.get('AIRQ_OPENAQ_KEY')
    if not key: raise ValueError('Set AIRQ_OPENAQ_KEY only in the authorized local process')
    use=base/('airq-v70-used-'+digest(scope_file))
    with use.open('x',encoding='ascii') as f:f.write(now.isoformat()+'\n')
    receipts=[]
    for station in scope['locations']:
        loc=station['openaq_location']; valid=set()
        def request_metadata():
            status,payload,body_hash=bounded_json(f'locations/{loc}/sensors',{'limit':100},key,scope['requests']['max_metadata_bytes_each'])
            if payload is None:return b'',status
            found=allowlisted_sensors(payload,set(station['pm25_sensors'])); valid.update(found)
            published=dict(location=loc,verified_pm25_sensor_ids=sorted(found),provider_body_sha256=body_hash)
            return json.dumps(published).encode(),200
        receipts.append(capture(base/f'metadata-{loc}.db','openaq_metadata',request_metadata,check))
        for sensor in sorted(valid):
            site=station['cpcb_site']
            def request_measurements():
                params=dict(datetime_from=start.isoformat(),datetime_to=end.isoformat(),limit=100)
                status,payload,body_hash=bounded_json(f'sensors/{sensor}/measurements',params,key,scope['requests']['max_measurement_bytes_each'])
                if payload is None:return b'',status
                rows=eligible_rows(payload,start,end)
                if len({r['end'] for r in rows})!=len(rows):raise ValueError('Ambiguous duplicate interval in provider response')
                body=dict(site=site,sensor=sensor,rows=rows,excluded=len(payload['results'])-len(rows),provider_body_sha256=body_hash)
                return json.dumps(body,allow_nan=False).encode(),200,dict(station=site,sensor=str(sensor),unit='ug/m3')
            receipts.append(capture(base/f'sensor-{sensor}.db','openaq_'+site,request_measurements,check))
    print(json.dumps(dict(request_receipts=len(receipts),successful=sum(r['result']=='ok' for r in receipts),chain_heads=[r['seal'] for r in receipts])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--local-folder',type=Path,required=True);p.add_argument('--approval-file',type=Path,required=True);a=p.parse_args();run(a.local_folder,a.approval_file)
