"""Consolidate exact saved scores while retaining cohort and comparator labels."""

from time import process_time

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v78_roster import write_csv
from .v84_verify import table
from .v91_matrix import phase
from .v92_forecast import OUT as V92
from .v93_forecast import OUT as V93
from .v94_delivery import OUT,SCOPE


def eligible(row):
    cohort=row['cohort']
    if row['target_kind']=='S5P column':
        return True
    if cohort.startswith(('V8.0','V8.1 primary','V8.3','9.0','9.1')):
        return True
    if cohort.startswith(('V6.5','V6.6','V6.7','V7.0','V7.8','V7.9')):
        return row['species']=='PM25'
    return False


def example(metric,ci,edition,cohort,baseline,method,points,interval):
    return dict(species='NO2',target_kind='French EEA surface terminal hourly mean',unit='ug m-3',
                horizon=metric['lead'],horizon_unit='hours',cohort=cohort,method=method,method_role='comparison',
                evidence_status='SIMULATED_AVAILABILITY' if baseline.startswith('same model') else 'EQUAL_AVAILABILITY_TEST',
                observations=metric['rows'],origins=metric['dates'],MAE=metric['mae_ug_m3'],RMSE=metric['rmse_ug_m3'],
                pooled_R2=metric['pooled_r2'],temporal_anomaly_R2=metric['temporal_anomaly_r2'],
                registered_comparator=baseline,relative_MSE_skill=ci['skill'],interval_low=ci['lo95'],interval_high=ci['hi95'],
                dominant_evidence='Local recent observations; matched horizon and source-specific folds',
                missing_information='Original per-observation availability, plus a qualified new local predictor',
                operational_availability='Verified interval labels with simulated availability; no original receipt times',
                next_experiment='Confirm source availability before any new training',
                anomaly_definition='Within-station variance, station-centered forecast and target',
                uncertainty_definition=f'{edition} family-simultaneous 95% five-day paired date blocks',
                artifact=points.relative_to(ROOT).as_posix(),uncertainty_artifact=interval.relative_to(ROOT).as_posix())


def latest():
    result=[]
    metrics92=V92/'V92_METRICS.csv'
    u92=V92/'V92_LATENCY_UNCERTAINTY.csv'
    index={(r['lead'],r['fold'],r['method']):r for r in table(metrics92) if r['cohort']=='primary'}
    for r in table(u92):
        if r['block_days']!='5' or r['baseline']!='regional_180':
            continue
        label=f"V9.2 France {r['fold']}"
        d=r['candidate'].split('_')[-1]
        result.append(example(index[r['lead'],r['fold'],r['candidate']],r,'V9.2',label,'same model Regional Ridge, 180 min',
                              f'Regional Ridge, {d} min',metrics92,u92))
    metrics93=V93/'V93_METRICS.csv'
    u93=V93/'V93_UNCERTAINTY.csv'
    index={(r['panel'],r['lead'],r['fold'],r['delay'],r['method']):r for r in table(metrics93)}
    for r in table(u93):
        if r['block_days']!='5' or r['delay']!='60':
            continue
        method=r['candidate']
        baseline=r['baseline']
        head=f"V9.3 France {r['fold']} {r['cohort']}"
        if (method,baseline)==('regional_dense','regional_dense_delay_180'):
            label='same model dense Regional Ridge, 180 min'
        elif (method,baseline)==('adaptive_innovation','regional_dense'):
            label='dense Regional Ridge, 60 min'
        else:
            continue
        result.append(example(index[r['cohort'],r['lead'],r['fold'],'60',method],r,'V9.3',head,label,
                              method+', 60 min',metrics93,u93))
    return result


def build():
    start=process_time()
    cfg,pin=sealed_scope(SCOPE)
    inherited=phase('9_1','V91_POLLUTANT_EVIDENCE.csv')
    rows=[dict(r,uncertainty_artifact='See the named source phase for stored confidence intervals')
          for r in table(inherited) if eligible(r)]
    rows.extend(latest())
    write_csv(OUT/'V94_CROSS_POLLUTANT_EVIDENCE.csv',rows)
    targets=sorted({(r['species'],r['target_kind'],r['unit'],r['horizon'],r['horizon_unit']) for r in rows})
    summary=dict(scope_sha256=pin,numerical_rows=len(rows),separate_pollutant_target_horizon_keys=len(targets),
                 species=sorted({r['species'] for r in rows}),prior_evidence_sha256=digest(inherited),
                 site_provider_inputs_acquired=0,new_fits=0,new_scores=0,protected_targets_read=0,
                 status='NO_ADMITTED_NEW_FORECAST_FIT',processing_cpu_seconds=process_time()-start)
    if summary['processing_cpu_seconds']>cfg['budgets']['offline_cpu_seconds_per_stage']:
        raise ValueError('Synthesis exceeded local processing cap')
    atomically(OUT/'V94_EVIDENCE_RECEIPT.json',summary)
    return summary


if __name__=='__main__':
    print(build())
