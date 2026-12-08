"""Recover the measured acquisition timeline and bounded CAMS field diagnostics."""

from collections import defaultdict
import csv
from datetime import UTC,datetime,timedelta
from email.utils import parsedate_to_datetime
import json
from statistics import mean

import numpy as np

from .contract import ROOT,digest
from .v76_ads import atomically
from .v78_roster import write_csv
from .v80_acquire import OUT as V80
from .v81_acquire import OUT as V81, eea_path, private as v81_private, state
from .v81_panel import make_dates, observation_hours, point_archive
from .v81_verify import verify_prior
from .v82_diagnostics import OUT,allowed_sources,pinned


def timing(rows):
    valid=[(datetime.fromisoformat(r['start']),datetime.fromisoformat(r['end'])) for r in rows if r['end']]
    if not valid:
        raise ValueError('No complete request times')
    start,ender=min(a for a,_ in valid),max(b for _,b in valid)
    return dict(attempts=len(rows),received_bytes=sum(r['bytes'] or 0 for r in rows),
                first_start_utc=start.isoformat(),last_end_utc=ender.isoformat(),span_seconds=(ender-start).total_seconds(),
                sum_http_seconds=sum((b-a).total_seconds() for a,b in valid),
                failed_http=sum((r['status'] or 999)>=400 or r['error'] is not None for r in rows))


def audit_timing(hashes):
    ledger=json.loads(pinned(V81/'V81_REQUEST_LEDGER.json',hashes).read_bytes())
    jobs=[]
    final_name={'point_2024':'V81_POINT_2024.json','point_fit':'V81_POINT_FIT_RECOVERY.json',
                'point_spring':'V81_POINT_SPRING_RECOVERY.json','point_autumn':'V81_POINT_AUTUMN_RECOVERY.json',
                'regional':'V81_REGIONAL_RECOVERY.json'}
    for name,note in final_name.items():
        receipt=json.loads(pinned(V81/note,hashes).read_bytes())
        download=next(r for r in ledger if r['id']==receipt['attempt'])
        submitted=datetime.fromisoformat(receipt['submitted_utc']); ready=datetime.fromisoformat(receipt['checked_utc'])
        received=datetime.fromisoformat(receipt['received_utc']); written=parsedate_to_datetime(receipt['modified'])
        jobs.append(dict(dataset=name,recovery=('RECOVERY' in note),submitted_utc=submitted.isoformat(),
                         asset_last_modified_utc=written.isoformat(),ready_first_observed_utc=ready.isoformat(),
                         received_utc=received.isoformat(),submit_to_package_seconds=(written-submitted).total_seconds(),
                         package_to_ready_observed_seconds=(ready-written).total_seconds(),
                         submit_to_ready_observed_seconds=(ready-submitted).total_seconds(),
                         submit_to_receipt_seconds=(received-submitted).total_seconds(),
                         transfer_response_seconds=(datetime.fromisoformat(download['end'])-datetime.fromisoformat(download['start'])).total_seconds(),
                         bytes=receipt['bytes']))
    failed=[]
    reasons=json.loads(pinned(V81/'V81_PROVIDER_TERMINAL_EVIDENCE.json',hashes).read_bytes())
    for name in sorted(reasons):
        receipt=json.loads(pinned(V81/f'V81_{name.upper()}.json',hashes).read_bytes())
        a,b=(datetime.fromisoformat(receipt[k]) for k in ('submitted_utc','checked_utc'))
        failed.append(dict(dataset=name,provider_queue_rejection=True,elapsed_to_observed_terminal_seconds=(b-a).total_seconds()))
    execution=json.loads(pinned(V81/'V81_EXECUTION.json',hashes).read_bytes())
    channels={}
    for k in sorted({r['track'] for r in ledger}):
        channels[k]=timing([r for r in ledger if r['track']==k])
    write_csv(OUT/'V82_V81_PROVIDER_TIMELINE.csv',jobs)
    atomically(OUT/'V82_EXECUTION_TIMING_AUDIT.json',dict(all_main_requests=timing(ledger),by_channel=channels,
               successful_jobs=jobs,queue_rejections=failed,benchmark_decode_feature_fit_and_bootstrap_seconds=execution['scoring_seconds'],
               unseparated=['Actual queue versus ADS job processing','individual V8.1 scoring/decode/fit/bootstrapping times',
                            'V8.1 preflight and verification run times'],
               interpretation='Request intervals can overlap. The object timestamp is from current archive packaging and is not historical forecast release.',
               checkpoint_policy='V8.1 reuses original scope and handle. On pending provider state, reserve status/result/asset attempts and continue deterministic offline stages. Never duplicate a running job.'))


def cycle_rows(midnight):
    hour=timedelta(hours=1); rows=[]
    for offset in (-24,-12,0,12):
        init=midnight+offset*hour; nominated=init+10*hour; end=init+120*hour
        causal=nominated<=midnight
        usable=max(0.,(end-midnight)/hour) if causal else 0.
        rows.append(dict(init_utc=init.isoformat(),nominal_release_utc=nominated.isoformat(),
                         forecast_end_utc=end.isoformat(),earliest_delivery_verified=False,
                         available_by_nominal_midnight=causal,covered_hours_nominal_at_midnight=usable,
                         partial_gap_to_120=max(0,120-usable),geometry_96_pass=causal and usable>=96,geometry_120_pass=causal and usable>=120))
    return rows


def column(hashes):
    path=pinned(V80/'V80_CHENNAI_COLUMN_FIELDS.csv',hashes)
    with path.open(encoding='utf-8-sig',newline='') as stream:
        data=list(csv.DictReader(stream))
    ledger=defaultdict(dict)
    for row in data:
        key=row['species']; t=int(row['lead_from_nominal_issue']); location=(float(row['lat']),float(row['lon']))
        values=ledger[key].setdefault(t,{})
        if location in values or not np.isfinite(float(row['value'])):
            raise ValueError('Invalid published model field reconstruction')
        values[location]=float(row['value'])
    lines=[]
    expected=set(range(0,109,3)); unit={'NO2':'mol m-2','CO':'mol m-2','SO2':'mol m-2','sulphate_AOD':'dimensionless','boundary_layer_height':'m'}
    for species,fields in ledger.items():
        if set(fields)!=expected or len(set(map(frozenset,fields.values())))!=1:
            raise ValueError('Column support differs across leads')
        stats={}
        for h,grid in fields.items():
            stats[h]=np.average(list(grid.values()),weights=[np.cos(np.deg2rad(k[0])) for k in grid])
        def average(a,b):
            return float(np.trapezoid([stats[h] for h in range(a,b+1,3)],dx=3)/(b-a))
        lines.append(dict(quantity=species,unit=unit[species],cells=len(fields[0]),completeness_until_hour=108,
                          first_24h_model_mean=average(0,24),last_24h_model_mean=average(84,108),
                          model_96h_mean=average(0,96),model_108h_mean=average(0,108),
                          grid_min_all_hours=min(v for grid in fields.values() for v in grid.values()),
                          grid_max_all_hours=max(v for grid in fields.values() for v in grid.values())))
    write_csv(OUT/'V82_CHENNAI_COLUMN_MODEL_FIELDS.csv',lines)
    write_csv(OUT/'V82_CHENNAI_CYCLE_GEOMETRY.csv',cycle_rows(datetime(2023,8,23,tzinfo=UTC)))
    atomically(OUT/'V82_CHENNAI_OPERATOR_GATE.json',dict(field_rows=len(data),forecast_fields=sum(map(len,ledger.values())),
               forecast_hours=108,original_window_hours=120,independent_delivery_evidence=False,original_window_scorable=False,
               alternate_96h_geometric_support=True,alternate_96h_scoring_ready=False,
               reasons=['Full vertical profiles, pressure-interface geopotential, tropopause, or scene kernels unavailable in this payload',
                        'No validated same-issue operator-derived independent S5P target support for four days',
                        'Forecast initialization and nominal release cannot alone establish vintage availability'],
               fields=pinned(path,hashes).name,reads_of_column_target=0))


def preserve(hashes):
    outcome=verify_prior()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    recent=registry['v8_1_competitive_surface_gas_benchmark']
    for k,h in recent['artifacts_sha256'].items():
        if digest(ROOT/k)!=h:
            raise ValueError('Frozen V8.1 artifact altered')
    outcome['all_predecessor_entries']+=len(recent['artifacts_sha256'])
    previous=json.loads((V81/'V81_READONLY_CAPTURE_VERIFICATION.json').read_text('utf-8-sig'))
    current=json.loads((OUT/'V82_READONLY_CAPTURE_VERIFICATION.json').read_text('utf-8-sig'))
    keys=('tasks','authorized_protocol_sha256','sensor','budget_gets','budget_storage_bytes',
          'current_claims','current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(previous[k]!=current[k] for k in keys) or current['openaq_requests_from_this_check']:
        raise ValueError('Collection protocol differs from frozen state')
    result=dict(**outcome,v82_live_requests=0,independent_cohorts_read=False,read_only_capture=True)
    atomically(OUT/'V82_PRESERVATION_VERIFICATION.json',result)
    return result


def phase_falsification(hashes):
    import time

    from .v76_ads import sealed_scope
    from .v76_qualification import checked_asset

    start=time.perf_counter(); config,seal=sealed_scope(OUT/'V82_PHASE_BASELINE_PROTOCOL.json')
    plan,budget=state()
    screened,_=sealed_scope(V81/'V81_EVALUATION_PROTOCOL.json')
    zones=screened['active_panels']['NO2:6:primary']
    coords={s:plan['station_groups'][z][s] for z in zones for s in zones[z]}
    receipt=json.loads(pinned(V81/'V81_POINT_2024.json',hashes).read_bytes())
    days=make_dates(*config['period']); eligible=set(make_dates('2024-11-01','2024-12-31'))
    point,_=point_archive(checked_asset(v81_private(),receipt),eligible,coords,{15})
    times={d:datetime.fromisoformat(d).replace(tzinfo=UTC) for d in days}
    hour=timedelta(hours=1)
    scope={'periods':{'new':config['period']}}
    screening={}; assets={}
    for s in coords:
        assets[s]=eea_path(s,'NO2',budget)
        observed=observation_hours(assets[s],s,'NO2',scope,False)
        screening[s]=[d for d,t in times.items() if all(t+j*hour in observed for j in (3,6,15))
                      and all((d,s,15,p) in point for p in ('raw','mos'))]
    admitted={z:[s for s in members if len(screening[s])>=7] for z,members in zones.items()}
    days_by_key={s:subset for s,subset in screening.items() if any(s in v for v in admitted.values())}
    records=[]; results=[]
    passed=all(len(eligible_sites)>=2 for eligible_sites in admitted.values())
    if passed:
        for s,subset in days_by_key.items():
            obs=observation_hours(assets[s],s,'NO2',scope,True)
            for d in subset:
                t=times[d]
                records.append(dict(day=d,site=s,y=obs[t+15*hour],persist_03=obs[t+3*hour],persist_06=obs[t+6*hour],
                                    raw=point[d,s,15,'raw'],mos=point[d,s,15,'mos']))
        for name in ('persist_03','persist_06','raw','mos'):
            error=[row[name]-row['y'] for row in records]
            results.append(dict(method=name,cases=len(error),RMSE=np.sqrt(mean(x*x for x in error)), MAE=mean(map(abs,error)),bias=mean(error)))
        write_csv(OUT/'V82_NO2_FRESH_PHASE_PAIRS.csv',records)
        write_csv(OUT/'V82_NO2_FRESH_PHASE_SCORES.csv',results)
    elapsed=time.perf_counter()-start
    if elapsed>config['budget']['wall_seconds']:
        raise ValueError('Fresh diagnostic wall budget exceeded')
    atomically(OUT/'V82_NO2_FRESH_PHASE_VERIFICATION.json',dict(scope_sha256=seal,gate_pass=passed,admitted=admitted,
               site_days={s:len(v) for s,v in screening.items()},matched_pairs=len(records),
               distinct_dates=len({r['day'] for r in records}),five_day_blocks_max=2,inferential_promotion=False,
               requested_models_fitted=0,requests=0,elapsed_seconds=elapsed))


def run():
    hashes=allowed_sources(); audit_timing(hashes); column(hashes); phase_falsification(hashes); print(json.dumps(preserve(hashes)))


if __name__=='__main__':
    run()
