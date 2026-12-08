"""Verify the registered scores, requests, column recovery and frozen predecessors."""

from collections import Counter,defaultdict
import csv
from datetime import date
import gzip
import json
from math import isclose,sqrt
from statistics import mean

from .contract import ROOT, digest
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_acquire import OUT as V80,state as v80_state,private as prior_private
from .v80_close import preservation, table
from .v81_acquire import OUT,private,state
from .v81_panel import SCORE_PROTOCOL,SCORED
from .v81_score import specification


def verify_prior():
    result=preservation()
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    last=registry['v8_0_priority_gas_and_physics_feasibility']
    for name,want in last['artifacts_sha256'].items():
        if digest(ROOT/name)!=want:
            raise ValueError('Predecessor V8.0 artifact differs')
    result['all_predecessor_entries']+=len(last['artifacts_sha256'])
    old=json.loads((V80/'V80_SCHEDULER_VERIFY.json').read_text('utf-8-sig'))
    new=json.loads((OUT/'V81_READONLY_CAPTURE_VERIFICATION.json').read_text('utf-8-sig'))
    keys=('tasks','authorized_protocol_sha256','sensor','budget_gets','budget_storage_bytes','current_claims',
          'current_poll_receipts','current_final_exists','openaq_requests_from_this_check')
    if any(old[k]!=new[k] for k in keys):
        raise ValueError('Frozen scheduler differs')
    return result


def column_recovery():
    _,pin,budget=v80_state()
    previous=json.loads((V80/'V80_REQUEST_LEDGER.json').read_bytes())
    current=budget.records()
    if current[:len(previous)]!=previous or len(current)>budget.total:
        raise ValueError('Recovered job does not preserve acquisition ledger')
    added=current[len(previous):]
    if any(r['method']!='GET' or r['track']!='column' for r in added):
        raise ValueError('Unexpected predecessor recovery operation')
    item=json.loads((V80/'V80_ADS_COLUMN.json').read_bytes())
    if item['scope_sha256']!=pin:
        raise ValueError('Column acquisition receipt differs')
    asset=checked_asset(prior_private(),item)
    evidence=json.loads((V80/'V80_COLUMN_ADDENDUM.json').read_bytes())
    table_path=V80/'V80_CHENNAI_COLUMN_FIELDS.csv'
    if (evidence['payload_sha256']!=digest(asset) or evidence['decoded_table_sha256']!=digest(table_path)
        or evidence['scope_sha256']!=pin or evidence['complete_five_day_geometry']):
        raise ValueError('Column recovery changed the original scientific gate')
    return dict(**evidence,bytes=item['bytes'],added_attempts=added,total_column_attempts=sum(r['track']=='column' for r in current),
                original_provider_job_reused=True)


def independent_scores(predictions, metrics, transfer, intervals, plan):
    groups=defaultdict(list); seen=set()
    for row in predictions:
        key=tuple(row[k] for k in ('species','lead','panel','fold','fit_zone'))
        case=key+(row['issue'],row['site'])
        if case in seen or row['fit_zone']==row['zone']:
            raise ValueError('Repeated case or geographic holdout leakage')
        seen.add(case); groups[key].append(row)
    for score in metrics+transfer:
        key=tuple(score[k] for k in ('species','lead','panel','fold'))+(score.get('fit_zone','all'),)
        rows=[r for r in groups[key] if score.get('group','all') in ('all',r['site'])]
        errors=[float(r[score['method']])-float(r['y']) for r in rows]
        if (len(rows)!=int(score['rows']) or not isclose(mean(map(abs,errors)),float(score['MAE']),abs_tol=1e-8)
                or not isclose(sqrt(mean(e*e for e in errors)),float(score['RMSE']),abs_tol=1e-8)):
            raise ValueError('Metric under matched support does not reproduce')
    for c in intervals:
        key=tuple(c[k] for k in ('species','lead','panel','fold'))+('all',)
        rows=groups[key]; y=[float(r['y']) for r in rows]
        a=sum((float(r[c['candidate']])-t)**2 for r,t in zip(rows,y,strict=True))
        b=sum((float(r[c['control']])-t)**2 for r,t in zip(rows,y,strict=True))
        if not isclose(1-a/b,float(c['point']),abs_tol=1e-9):
            raise ValueError('Paired contrast point estimate differs')
    support=[]
    for (species,h,panel,fold,zone),rows in groups.items():
        if zone!='all':
            continue
        first=date.fromisoformat(plan['periods'][fold][0]); days={date.fromisoformat(r['issue']) for r in rows}
        events={date.fromisoformat(r['issue']) for r in rows if float(r['y'])>=float(r['pm_threshold'])}
        block_count=lambda dates,k:len({(d-first).days//k for d in dates})
        support.append(dict(species=species,lead=h,panel=panel,fold=fold,n=len(rows),origins=len(days),
                            sites=len({r['site'] for r in rows}),high_origins=len(events),
                            five_day_blocks=block_count(days,5),ten_day_blocks=block_count(days,10),
                            five_day_blocks_with_highs=block_count(events,5)))
    return support


def decision(scores, transfer, intervals, shifts):
    metrics={(r['species'],r['lead'],r['panel'],r['fold'],r['method']):r for r in scores if r['group']=='all'}
    candidates=sorted({(r['species'],r['lead'],r['panel'],r['candidate']) for r in intervals})
    out=[]
    for p,h,panel,m in candidates:
        base='mos' if p=='NO2' else 'raw'; refs=('raw','mos') if p=='NO2' else ('raw',)
        verified=[r for r in intervals if (r['species'],r['lead'],r['panel'],r['candidate'])==(p,h,panel,m)]
        contexts=[r for r in transfer if (r['species'],r['lead'],r['panel'])==(p,h,panel)]
        width=[]; tails=[]
        for fold in SCORED:
            a=metrics[p,h,panel,fold,m]; expected=[metrics[p,h,panel,fold,k] for k in refs]
            iso=min(expected,key=lambda r:float(r['RMSE']))
            width.append(float(a['interval_width'])<=1.25*float(iso['interval_width']))
            tails.append(int(a['high_origins'])>=20 and float(a['high_coverage'] or 0)>=.85
                         and abs(float(a['peak_bias'] or 0))<=abs(float(iso['peak_bias'] or 0))+.5
                         and int(a['false_alert'])<=int(iso['false_alert']))
        geo=True
        for f in SCORED:
            for z in ('north','south'):
                errors={r['method']:float(r['RMSE'])**2 for r in contexts if r['fold']==f and r['fit_zone']==z}
                geo&=all(errors[m]<=1.05*errors[b] for b in refs)
        following=[r for r in shifts if (r['species'],r['lead'],r['panel'],r['candidate'])==(p,h,panel,m) and r['control'] in refs]
        gates=dict(primary=all(float(r['point'])>=.05 and float(r['simultaneous_lo'])>0 for r in verified if r['block_days']=='5'),
                   block_sensitivity=all(float(r['simultaneous_lo'])>0 for r in verified),
                   geography=bool(geo),following_hour=bool(following) and all(float(r['following'])>0 for r in following),
                   peak_reliability=all(tails) and all(width))
        out.append(dict(species=p,lead=h,panel=panel,candidate=m,primary_reference=base,**gates,promote=all(gates.values())))
    return out


def matrix(scores,intervals):
    previous=table(V80/'V80_POLLUTANT_RESEARCH_MATRIX.csv')
    for a in scores:
        if a['group']!='all':
            continue
        found=next((r for r in intervals if r['species']==a['species'] and r['lead']==a['lead'] and r['panel']==a['panel']
                    and r['fold']==a['fold'] and r['candidate']==a['method'] and r['control']==a['baseline'] and r['block_days']=='5'),{})
        previous.append(dict(species=a['species'],target_kind='French EEA E1a surface hourly',unit='ug m-3',
                             horizon=a['lead'],horizon_unit='hours',source='V8.1 '+a['panel']+' '+a['fold'],method=a['method'],
                             evidence_status='RETROSPECTIVE_DEVELOPMENT',observations=a['rows'],origins=a['origins'],
                             MAE=a['MAE'],RMSE=a['RMSE'],pooled_R2=a['pooled_R2'],temporal_anomaly_R2=a['temporal_anomaly_R2'],
                             comparator=a['baseline'],relative_MSE_skill=a['skill'],skill_simultaneous_lo=found.get('simultaneous_lo',''),
                             skill_simultaneous_hi=found.get('simultaneous_hi',''),physical_predictors='Matched archive weather and lagged ozone ablations for NO2',
                             blockers='No historical operational delivery proof; sparse CO/SO2 spatial representation',
                             next_opportunity='See V8.1 promotion gates and held-out geographic results'))
    return previous


def site_residual_audit(predictions):
    groups=defaultdict(list)
    for row in predictions:
        if (row['lead'],row['panel'],row['fit_zone'])==('6','primary','all'):
            groups[row['species'],row['fold'],row['site']].append(row)
    result=[]
    for (species,fold,site),rows in groups.items():
        ref='mos' if species=='NO2' else 'raw'
        a=[float(r[ref])-float(r['y']) for r in rows]
        b=[float(r['history_correction'])-float(r['y']) for r in rows]
        errors=[after**2-before**2 for before,after in zip(a,b,strict=True)]
        adverse=max(range(len(rows)),key=errors.__getitem__)
        result.append(dict(species=species,fold=fold,site=site,rows=len(rows),mean_target=mean(float(r['y']) for r in rows),
                           baseline_bias=mean(a),corrected_bias=mean(b),delta_SSE=sum(errors),worst_date=rows[adverse]['issue'],
                           peak_days=sum(float(r['y'])>=float(r['pm_threshold']) for r in rows),
                           negative_signed_observations=sum(float(r['y'])<0 for r in rows)))
    return result


def run():
    plan,budget=state()
    signed,pin=sealed_scope(SCORE_PROTOCOL)
    proof=json.loads((OUT/'V81_EXECUTION.json').read_bytes()); prior=verify_prior(); column=column_recovery()
    if proof['protocol_sha256']!=pin:
        raise ValueError('Execution does not match registered design')
    with gzip.open(OUT/'V81_MATCHED_PREDICTIONS.csv.gz','rt',encoding='utf-8',newline='') as stream:
        predictions=list(csv.DictReader(stream))
    names=('V81_METRICS.csv','V81_GEOGRAPHY.csv','V81_PAIRED_UNCERTAINTY.csv','V81_CLOCK_SENSITIVITY.csv')
    scores,transfer,intervals,shift=[table(OUT/n) for n in names]
    support=independent_scores(predictions,scores,transfer,intervals,plan)
    write_csv(OUT/'V81_TEMPORAL_SUPPORT.csv',support)
    write_csv(OUT/'V81_SITE_RESIDUAL_DIAGNOSTICS.csv',site_residual_audit(predictions))
    gates=decision(scores,transfer,intervals,shift)
    write_csv(OUT/'V81_PROMOTION_GATES.csv',gates)
    rows=matrix(scores,intervals); write_csv(OUT/'V81_POLLUTANT_PERFORMANCE_MATRIX.csv',rows)
    ledger=budget.records(); pm=json.loads((OUT/'V81_PM25_ALTERNATIVE_FEASIBILITY.json').read_bytes())
    counts=Counter(r['track'] for r in ledger)
    if any(n>budget.limits[k] for k,n in counts.items()) or any(r['end'] is None for r in ledger):
        raise ValueError('Acquisition incomplete or out of limits')
    atomically(OUT/'V81_REQUEST_LEDGER.json',ledger)
    atomically(OUT/'V81_CHENNAI_RECOVERY.json',column)
    result=dict(**prior,numerical_score_rows_rechecked=len(scores)+len(transfer),paired_points_rechecked=len(intervals),
                matrix_rows=len(rows),signed_protocol_sha256=pin,forecast_rows=len(predictions),new_gas_requests=len(ledger),
                pm25_requests=len(pm['request_ledger']),v80_recovery_requests=len(column['added_attempts']),attempts_by_channel=dict(counts),
                bytes=sum(r['bytes'] or 0 for r in ledger+pm['request_ledger']+column['added_attempts']),
                failed_gas_http_attempts=sum((r['status'] or 999)>=400 or r['error'] is not None for r in ledger),
                promoted=sum(r['promote'] for r in gates),calibration_only_training_march=True,
                original_independent_targets_read=False,openaq_requests=0)
    atomically(OUT/'V81_VERIFICATION.json',result)
    log=OUT/'outputs'/'metrics'/'data_audit.json'; log.parent.mkdir(parents=True,exist_ok=True)
    preflight=json.loads((OUT/'V81_PREFLIGHT.json').read_bytes())
    atomically(log,dict(dataset='French verified hourly EEA station labels and CAMS forecast archives',status=result,
                        qualified=preflight,station_geometry='point; regional gas fields at nearest 0.1 deg grid cell',
                        signed_values_preserved=True,independent_verification='paired serialized forecasts and temporal support',
                        v80_archive_recovery=column))
    print(json.dumps(result))


if __name__=='__main__':
    run()
