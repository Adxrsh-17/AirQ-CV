"""Read-only analysis of finalized V71 predictor receipts. This module has no HTTP client."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from . import v71_collection as v71
from .v74_cadence import OUT, Series, private_dir, qualification_protocol, report_series

CONFIG_SHA='8a139b0ca8911aeaba44baa43b0103098bcfb8143a991d37457d8300f7bbb60b'
STATUSES={'missing','duplicate','eligible','qc_masked','schema_or_clock_masked'}


@dataclass(frozen=True)
class Snapshot:
    slot: int
    requested: datetime
    received: datetime
    masks: dict
    values: dict


def sealed(path, expected=None):
    if path.is_symlink() or path.resolve()!=path:
        raise ValueError('Linked capture path')
    raw=path.read_bytes()
    observed=sha256(raw).hexdigest()
    if expected is not None and observed!=expected:
        raise ValueError('Capture digest differs')
    return json.loads(raw),observed


def accepted_snapshot(base,row,slot):
    request=v71.ts(row['requested_utc'])
    received=v71.ts(row['received_utc'])
    start,stop=map(v71.ts,(row['start_utc'],row['stop_utc']))
    issue=v71.START+slot*v71.CADENCE
    if not (v71.slot_of(request)==slot and request<=received<v71.STOP and stop==issue.replace(minute=0)
            and stop-start==6*v71.HOUR and abs(row['clock_offset_seconds'])<=2
            and row.get('body_count_complete') is True and row['route']==v71.DATA_ROUTE):
        raise ValueError('Untrusted successful measurement receipt')
    expected=set(v71.endpoints(start))
    masks={}
    for p in row['quarters']:
        end=v71.ts(p['end_utc'])
        rev=p['revision_sha256']
        if (end not in expected or end in masks or v71.ts(p['start_utc'])!=end-v71.QUARTER or
                p['status'] not in STATUSES or (p['status']=='eligible' and not re.fullmatch('[0-9a-f]{64}',rev or ''))):
            raise ValueError('Invalid quarter receipt')
        masks[end]=(p['status'],rev)
    if set(masks)!=expected:
        raise ValueError('Incomplete quarter receipt map')
    expected_values={t for t,(status,_) in masks.items() if status=='eligible'}
    values={}
    if expected_values:
        name=f'{slot:03d}.json'
        data,_=sealed(base/'values'/name,row['values_sha256'])
        values={v71.ts(k):v for k,v in data['quarters_ug_m3'].items()}
        if set(values)!=expected_values or any(type(x) not in (int,float) or not isfinite(x) or x<0 for x in values.values()):
            raise ValueError('Values disagree with the registered eligibility masks')
        whole=v71.complete_hour_values(data['quarters_ug_m3'],start)
        if whole!=data['hourly_ug_m3']:
            raise ValueError('Recorded hourly averages differ')
    elif 'values_sha256' in row:
        raise ValueError('Unexpected values reference')
    return Snapshot(slot,request,received,masks,values)


def read_closed_capture(base, now):
    if now<v71.STOP:
        raise ValueError('Offline analysis waits for the authorized capture to close')
    v71.admitted_config(base,CONFIG_SHA)
    final,final_hash=sealed(base/'final.json')
    if (v71.ts(final['start_utc'])!=v71.START or v71.ts(final['stop_utc'])!=v71.STOP or
        final['scheduled_slots']!=v71.SLOTS or len(final['slots'])!=v71.SLOTS or
        not 0<=final['actual_recorded_gets']<=final['attempt_reservations_upper_bound']<=v71.SLOTS+1 or
        not 0<=final['recorded_response_bytes']<=v71.SLOTS*v71.DATA_LIMIT+v71.META_LIMIT):
        raise ValueError('Final capture differs from authorized scope')
    pins=final['receipt_sha256']
    if any(not re.fullmatch(r'(?:metadata|\d{3})\.json',n) for n in pins):
        raise ValueError('Unexpected receipt pin name')
    if {p.name for p in (base/'receipts').glob('*.json')}!=set(pins):
        raise ValueError('Post-final receipt inventory differs')
    data={}
    for name,wanted in pins.items():
        data[name],_=sealed(base/'receipts'/name,wanted)
    total_gets=int('route' in data.get('metadata.json',{}))
    total_bytes=sum(row.get('bytes',0) for row in data.values())
    if total_bytes!=final['recorded_response_bytes']:
        raise ValueError('Recorded response byte count differs')
    snapshots=[]
    for i,item in enumerate(final['slots']):
        issue=v71.START+i*v71.CADENCE
        if item['slot']!=i or v71.ts(item['issue_utc'])!=issue:
            raise ValueError('Forecast collection slot differs')
        row=data.get(f'{i:03d}.json')
        if row is None:
            if item['status'] not in ('interrupted_or_unrecorded','no_task_receipt'):
                raise ValueError('Missing receipt for recorded slot')
            continue
        if row['slot']!=i or row['status']!=item['status'] or v71.ts(row['issue_utc'])!=issue:
            raise ValueError('Receipt disagrees with sealed slot')
        total_gets+=bool(row.get('http_attempted'))
        if row['status']=='ok':
            if (not data.get('metadata.json',{}).get('sensor_verified') or
                data['metadata.json']['route']!=v71.META_ROUTE or not row.get('http_attempted')):
                raise ValueError('Missing successful station binding')
            snapshots.append(accepted_snapshot(base,row,i))
    if total_gets!=final['actual_recorded_gets']:
        raise ValueError('Recorded GET count differs')
    return final,final_hash,snapshots


def longest_false_run(values):
    longest=current=0
    for gap in values:
        current=current+1 if gap else 0
        longest=max(longest,current)
    return longest


def as_of(history,t):
    known=[status for snap,status in history if snap.received<=t]
    return known[-1] if known else None


def summarize(snapshots,start,stop,config):
    series=defaultdict(list)
    polls=sorted(snapshots,key=lambda s:s.slot)
    if any(b.received<a.received or b.slot<=a.slot for a,b in zip(polls,polls[1:])):
        raise ValueError('Chronological receipt order differs')
    masks=Counter()
    for snap in polls:
        for end,(status,_) in snap.masks.items():
            if start<end<=stop:
                if end>snap.requested:
                    raise ValueError('A response queried a future interval')
                series[end].append((snap,status))
                masks[status]+=1
    received_ages=[]
    lower_ages=[]
    upper_ages=[]
    cap_window_lag=[]
    changes=Counter()
    first_values=Series()
    latest_values=Series()
    first_exposure={}
    for end,history in series.items():
        positives=[(j,s) for j,(s,status) in enumerate(history) if status=='eligible']
        cap_window_lag.append((history[0][0].requested-end).total_seconds())
        if positives:
            j,first=positives[0]
            upper=(first.received-end).total_seconds()
            first_exposure[end]=first.received
            first_values.append(end,first.values[end])
            received_ages.append(upper)
            # Nearby missing proof bounds only the observed absent-to-present transition.
            if j and history[j-1][1]=='missing' and history[j-1][0].slot+1==first.slot:
                lower_ages.append(max(0,(history[j-1][0].requested-end).total_seconds()))
                upper_ages.append(upper)
        for (a,state_a),(b,state_b) in zip(history,history[1:]):
            if state_a!=state_b:
                changes['status_changes']+=1
            if state_a==state_b=='eligible':
                changes['eligible_overlap_pairs']+=1
                changes['eligible_revision_digest_changes']+=a.masks[end][1]!=b.masks[end][1]
                changes['eligible_numeric_changes']+=a.values[end]!=b.values[end]
        last,last_status=history[-1]
        if last_status=='eligible':
            latest_values.append(end,last.values[end])
    expected=[start+k*v71.QUARTER for k in range(1,int((stop-start)/v71.QUARTER)+1)]
    cutoffs={}
    for mins in (30,60,120):
        topics=Counter()
        for end in expected:
            deadline=end+timedelta(minutes=mins)
            if deadline>=stop:
                topics['right_censored_cutoff']+=1
                continue
            status=as_of(series.get(end,()),deadline)
            if status is None:
                topics['no_successful_in_scope_snapshot_by_cutoff']+=1
            else:
                topics['snapshot_available_by_cutoff']+=1
                topics['last_asof_eligible']+=status=='eligible'
            seen=first_exposure.get(end)
            topics['at_least_one_eligible_asof']+=seen is not None and seen<=deadline
        cutoffs[mins]=dict(topics)
    runs=[end in series and end not in first_exposure for end in expected]
    return dict(expected_scheduled_quarters=len(expected),queried_in_successful_snapshot=len(series),
                seen_eligible_distinct=len(first_exposure),latest_snapshot_eligible=len(latest_values.values),
                never_queried=len(expected)-len(series),queried_without_eligible=len(series)-len(first_exposure),
                longest_queried_but_never_eligible_run_quarters=longest_false_run(runs),
                observation_status_counts=dict(masks),snapshot_revisions=dict(changes),
                first_observed_age_seconds=v71.quantiles(received_ages),
                first_successful_in_scope_request_age_seconds=v71.quantiles(cap_window_lag),
                consecutive_missing_to_eligible_brackets=len(lower_ages),
                bracket_lower_age_seconds=v71.quantiles(lower_ages),bracket_upper_age_seconds=v71.quantiles(upper_ages),
                as_of_reporting_cutoffs=cutoffs,
                first_vintage_cadence=report_series(first_values,{},config),
                last_vintage_cadence=report_series(latest_values,{},config),
                actual_provider_publication_delay_identified=False,native_cadence_authenticated=False)


def run():
    config=qualification_protocol()['phase_screen']
    now=datetime.now(UTC)
    base=v71.safe_base()
    private=private_dir()
    final,final_hash,items=read_closed_capture(base,now)
    proof=summarize(items,v71.START,v71.STOP,config)
    issues=[x['status']!='ok' for x in final['slots']]
    result=dict(**proof,final_sha256=final_hash,source_protocol_sha256=v71.PROTOCOL,sensor=v71.SENSOR,
                poll_outage_longest_half_hours=longest_false_run(issues),successful_measurement_polls=len(items),
                scheduled_polls=v71.SLOTS,recorded_gets=final['actual_recorded_gets'],
                original_hourly_gate_passed=final['gate_passed'],analyzer_openaq_gets=0,predictor_targets_scored=0)
    p=private/'V74_DECEMBER_PREDICTOR_ANALYSIS.json'
    if p.exists():
        if v71.encode(v71.read(p))!=v71.encode(result):
            raise ValueError('Different aggregate analysis already exists')
    else:
        v71.write(p,result)
    print(json.dumps({'status':'VERIFIED_AGGREGATE_ANALYSIS','file':p.name,'sha256':sha256(p.read_bytes()).hexdigest()}))


if __name__=='__main__':
    run()
