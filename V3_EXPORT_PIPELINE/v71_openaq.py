"""Execute the original V70 one-shot permissions and retain numeric-free probe evidence."""

import argparse
from collections import Counter
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import requests

from .contract import ROOT, digest, utc
from .v6_surface_pilot import write_json
from .v68_capture import capture, verify
from .v69_live import eligible_rows
from .v70_india_probe import allowlisted_sensors, approved
from .v70_prospective import confirmation
from .v70_sources import OUT as V70

OUT=ROOT/'experiments/AIRQ_ASTRA_V7_1_DELIVERY_AND_REVIEW_20261202'
EXPECTED='a22576b293ca4ec28cdfd98af90a751bb942b25c04d0c224973461d052be3d98'
HOUR=timedelta(hours=1)


def metadata(payload, expected):
    found=allowlisted_sensors(payload,expected)
    hits=[row for row in payload['results'] if row['id'] in found]
    if len(hits)!=len(found):raise ValueError('Duplicate bound sensor metadata')
    return {r['id']:dict(parameter=r['parameter']['name'],unit=r['parameter']['units'],
                         expected_interval=(r.get('coverage') or {}).get('expectedInterval'),
                         catalogue_last_utc=(r.get('datetimeLast') or {}).get('utc')) for r in hits}


def measurements(payload, start, stop, received):
    values=eligible_rows(payload,start,stop); seen=Counter(row['end'] for row in values)
    if any(n!=1 for n in seen.values()):raise ValueError('Duplicate interval')
    if any(utc(row['end'])!=utc(row['end']).replace(minute=0,second=0,microsecond=0) for row in values):
        raise ValueError('Expected whole-hour alignment')
    offered=payload['results']; durations=Counter(str((row.get('period') or {}).get('interval')) for row in offered)
    accepted=[row for row in values if row['available']]
    ages=[(received-utc(row['end'])).total_seconds() for row in accepted]
    ends={utc(row['end']) for row in accepted}
    frames={utc(row['end']):row for row in values}
    missing=[(start+i*HOUR).isoformat() for i in range(1,7) if start+i*HOUR not in ends]
    revisions=0; consistent=0
    for raw in offered:
        period=raw.get('period') or {}
        if not period.get('datetimeTo'):continue
        end=utc(period['datetimeTo']['utc'])
        if end not in frames:continue
        for bound in ('datetimeFrom','datetimeTo'):
            stamp=period[bound]; local=datetime.fromisoformat(stamp['local'])
            if local.utcoffset()!=timedelta(hours=5,minutes=30) or local.astimezone(UTC)!=utc(stamp['utc']):
                raise ValueError('India local/UTC interval mismatch')
        consistent+=1
        if any(raw.get(k) is not None for k in ('revision','revisionId','version','updatedAt','lastModified')):
            revisions+=1
    summary=dict(records_returned=len(offered),exact_hour_intervals=len(values),accepted=len(accepted),
                 qc_masked=len(values)-len(accepted),missing_interval_ends_utc=missing,reported_periods=durations,
                 ist_utc_pairs_verified=consistent,provider_revision_fields_present_rows=revisions,
                 newest_accepted_end_utc=max(ends).isoformat() if ends else None,
                 youngest_age_seconds=min(ages) if ages else None,oldest_age_seconds=max(ages) if ages else None)
    return values,summary


def body_result(http,route,params,key,limit):
    proof=dict(route=route,http=None,bytes=0,response_sha256=None,headers={},result='unavailable')
    try:
        with http.get('https://api.openaq.org/v3/'+route,params=params,headers={'X-API-Key':key,'Accept-Encoding':'identity'},
                      stream=True,allow_redirects=False,timeout=(8,12)) as response:
            proof['http']=response.status_code
            for k in ('ETag','Last-Modified','Date','Retry-After'):
                val=response.headers.get(k)
                if val is not None and 0<len(val)<=128 and val.isascii() and key not in val:proof['headers'][k]=val
            if response.headers.get('Content-Encoding','identity').lower()!='identity':
                proof['result']='unexpected_body_encoding'; return None,proof
            body=response.raw.read(limit,decode_content=False)
            proof.update(bytes=len(body), response_sha256=sha256(body).hexdigest(), result='http_error')
            if len(body)>=limit:
                proof.update(result='body_cap_partial_hash'); return None,proof
            if response.status_code!=200:return None,proof
            obj=json.loads(body)
            if not isinstance(obj,dict) or not isinstance(obj.get('results'),list):raise ValueError('expected_results')
            count=(obj.get('meta') or {}).get('found')
            if len(obj['results'])>=100 or isinstance(count,str) or isinstance(count,int) and count>len(obj['results']):
                proof['result']='single_page_incomplete'; return None,proof
            proof['result']='ok'; return obj,proof
    except (ValueError,requests.RequestException,OSError) as exc:
        proof['result']='response_or_transport_failure'; proof['exception_type']=type(exc).__name__
        return None,proof


def run(folder, approval):
    started=perf_counter(); now=datetime.now(UTC); choice,_,identity=confirmation()
    path=V70/'V70_INDIA_ONE_SHOT_SCOPE.json'
    if digest(path)!=EXPECTED:raise ValueError('Authorization digest differs')
    scope,check=approved(path,approval,now)
    stop=now.replace(minute=0,second=0,microsecond=0); start=stop-6*HOUR
    if stop>=utc(choice['evaluation_start_utc']):raise ValueError('Independent boundary reached')
    base=folder.resolve(); expected_dir=(Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V70-OpenAQ-One-Shot').resolve()
    if base!=expected_dir or base.is_relative_to(ROOT) or 'onedrive' in str(base).lower() or not base.is_dir():
        raise ValueError('Use the fixed unsynced one-shot directory')
    key=os.environ.get('AIRQ_OPENAQ_KEY','').strip()
    if not key:raise ValueError('One-shot credential absent')
    with (base/('airq-v70-used-'+EXPECTED)).open('x',encoding='ascii') as seal:
        seal.write(now.isoformat()+'\n')
    journal=base/'receipts.db'; summaries=[]; source=scope['requests']
    proof=dict(scope_sha256=EXPECTED,interval_protocol_sha256=identity,clock_offset_seconds=check['offset_seconds'],
               window_start_utc=start.isoformat(),window_stop_utc=stop.isoformat(),requests=summaries,
               measurement_values_exported=False,independent_targets_accessed=False)

    with requests.Session() as http:
        for station in scope['locations']:
            loc=station['openaq_location']; roster={}; site=station['cpcb_site']

            def observe(route,params,cap,transform):
                safe={}

                def fetch():
                    payload,status=body_result(http,route,params,key,cap); safe.update(status)
                    if payload is None:return b'',status['http'] or 503
                    try:
                        content,extra=transform(payload,datetime.now(UTC)); safe.update(extra)
                    except (ValueError,KeyError,TypeError,AttributeError) as exc:
                        safe.update(result='scientific_validation_failed',validation_exception=type(exc).__name__)
                        return b'',200
                    content['provider_response_sha256']=status['response_sha256']
                    return json.dumps(content,allow_nan=False).encode('utf-8'),200

                stamp=capture(journal,'openaq_'+site,fetch,check)
                summaries.append(dict(site=site,location=loc,requested_utc=stamp['requested'],received_utc=stamp['received'],
                                      local_seal=stamp['seal'],capture_status=stamp['result'],**safe))
                proof.update(request_count=len(summaries),response_body_bytes=sum(row['bytes'] for row in summaries),
                             wall_seconds=perf_counter()-started)
                write_json(OUT/'V71_OPENAQ_PROBE_RECEIPT.json',proof)

            def bind(payload,_):
                roster.update(metadata(payload,set(station['pm25_sensors'])))
                result=dict(sensors=roster,expected_sensors=station['pm25_sensors'])
                return result,result

            observe(f'locations/{loc}/sensors',{'limit':100},source['max_metadata_bytes_each'],bind)
            for sensor in sorted(roster):
                def assess(payload,received):
                    values,s=measurements(payload,start,stop,received)
                    return dict(sensor=sensor,obs=values),dict(sensor=sensor,**s)

                observe(f'sensors/{sensor}/measurements',dict(datetime_from=start.isoformat(),datetime_to=stop.isoformat(),limit=100),
                        source['max_measurement_bytes_each'],assess)
    proof['journal']=verify(journal,summaries[-1]['local_seal'])
    if len(summaries)>source['limit'] or proof['response_body_bytes']>source['maximum_response_body_budget_bytes']:
        raise ValueError('Request budget was exceeded')
    write_json(OUT/'V71_OPENAQ_PROBE_RECEIPT.json',proof)
    print(json.dumps(dict(request_count=len(summaries),response_body_bytes=proof['response_body_bytes'],
                          capture_status=[(r.get('http'),r['capture_status']) for r in summaries])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-folder',type=Path,required=True)
    parser.add_argument('--approval-file',type=Path,required=True)
    args=parser.parse_args(); run(args.local_folder,args.approval_file)
