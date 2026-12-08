"""Index pollutant-level evidence using only comparable archived panels."""

from collections import defaultdict
import csv
import gzip
from pathlib import Path

from .contract import ROOT
from .v78_roster import write_csv
from .v84_verify import table
from .v91_information import FRESH_LOCAL
from .v91_kernel import OUT

BASELINES = frozenset('B0 B1 B2 B3 raw mos persistence climatology history_ridge regional_ridge damped '
                      'damped_persistence early_persistence latest_persistence phase_persistence '
                      'diurnal_climatology local_ridge persist_03 persist_06 regional calendar ar regional_pm '
                      'ar_peer raw_gefs best_history v65_ar am3'.split())

PRIORITY = {
    'NO2': ('Local peak underprediction, with higher errors at FR21038 and season-specific clock phase',
            'Issue-stamped local state, source timing and local ventilation',
            'Test shorter lead and verified freshness against MOS and Regional Ridge on an untouched panel'),
    'CO': ('French regional baseline bias shifted from the spring mean offset to autumn common-date variation',
           'Independent upwind background and unit-matched local combustion tracer',
           'Stage a background-only ablation before learning local residuals'),
    'SO2': ('Measured monitor contrasts exceeded coarse model contrasts by several times',
            'Independent upwind monitor, verified instrument epoch, stack emission and transport measurements',
            'Suspend industrial forecasting until a source–receptor contrast is identifiable'),
    'PM25': ('Underprediction of emerging high concentrations, conditional interval failures and stale observations',
             'Actual receipt-time feed, genuinely native cadence and enough independently labelled episodes',
             'Compare calibrated short-horizon warnings against history and issued chemistry on qualified support'),
    'PM10': ('Small paired pilot leaves the dominant measured error unresolved',
             'Coarse/fine source separation, seasonally supported targets and matched external forecasts',
             'Build chronological PM10 competitive benchmark before fusion'),
    'O3': ('Small point pilot and zero qualified history support in the V8.1 expanded protocol',
           'Local NOx chemistry, verified ozone histories and issue-stamped boundary-layer/photochemical inputs',
           'Confirm matched measurement support and challenge raw/MOS persistence')
}


def phase(number, name):
    return next((ROOT/'experiments').glob(f'AIRQ_ASTRA_V{number}_*/{name}'))


def row(species, target, unit, horizon, horizon_unit, cohort, method, values, path, *,
        role=None, status='Retrospective development', availability=None, uncertainty='Archived simultaneous bounds if present'):
    column = 'column' in target.lower()
    error, gap, next_step = PRIORITY[species]
    if column:
        error = {'NO2':'Native retrieval pressure and kernel support, cloud/QA selection and representativeness',
                 'CO':'V5.2 interval coverage failures and no cross-season native operator sample',
                 'SO2':'Ground-sensitive retrieval, limited native overlap and weak independent source/transport support'}[species]
        gap = 'Verified issue-available observation history and matched native forecast profiles with full kernel support'
        next_step = 'Qualify complete date-level operators, then secure fresh chronological forecast dates and causal controls'
    if availability is None:
        availability = ('Historical release and operational skill unverified' if column else
                        'Historical monitor delivery unverified; archived forecasts have nominal issue clocks where applicable')
    names = ('observations','origins','MAE','RMSE','pooled_R2','temporal_anomaly_R2','registered_comparator',
             'relative_MSE_skill','interval_low','interval_high')
    anomaly_definition = ('Original frozen V5.2 target definition' if column else
        '1 - MSE / variance of observed anomaly relative to fit climatology' if cohort.startswith(('V6.5','V6.6','V6.7'))
        else 'Original source temporal-anomaly definition; generally within station')
    return dict(species=species,target_kind=target,unit=unit,horizon=horizon,horizon_unit=horizon_unit,
                cohort=cohort,method=method,method_role=role or ('control' if method in BASELINES else 'candidate'),
                evidence_status=status,**dict(zip(names,values,strict=True)),dominant_evidence=error,
                missing_information=gap,operational_availability=availability,next_experiment=next_step,
                anomaly_definition=anomaly_definition,uncertainty_definition=uncertainty if values[-1] else 'Unavailable for this row/comparator',
                artifact=Path(path).relative_to(ROOT).as_posix())


def bounds(path, fields):
    f,c,r,lead,group,block,lo,hi = fields
    return {(x[f],x[c],x[r],x.get(lead,''),x.get(group,'')):(x[lo],x[hi])
            for x in table(path) if not block or x.get(block,'5')=='5'}


def standard(path, species, target, cohort, fields, refs, intervals, keep=lambda _:True,
             status='Retrospective development', uncertainty='Archived simultaneous bounds if present'):
    fold,lead,method,n,origins,mae,rmse,r2,anomaly,skill = fields
    data = []
    for r in table(path):
        if not keep(r):
            continue
        h = r[lead] if lead in r else lead
        if not h.isdigit():
            continue
        case = r[fold]
        model = r[method]
        base = r.get(refs,refs)
        low,high = intervals.get((case,model,base,h,''),intervals.get((case,model,base,'',''),('','')))
        data.append(row(species,target,'ug m-3',h,'hours',f'{cohort} {case}',model,
                        (r[n],r.get(origins,''),r[mae],r[rmse],r[r2],r[anomaly],base,r.get(skill,''),low,high),
                        path,status=status,uncertainty=uncertainty))
    return data


def build():
    inherited = phase('8_2','V82_POLLUTANT_PERFORMANCE_MATRIX.csv')
    rows = []
    for r in table(inherited):
        if r['source'].startswith('V7.9 '):
            continue
        cells = tuple(r[k] for k in ('observations','origins','MAE','RMSE','pooled_R2','temporal_anomaly_R2',
                       'comparator','relative_MSE_skill','skill_simultaneous_lo','skill_simultaneous_hi'))
        rows.append(row(r['species'],r['target_kind'],r['unit'],r['horizon'],r['horizon_unit'],r['source'],r['method'],
                        cells,inherited,status=r['evidence_status']))
    hourly = 'French EEA E1a surface hourly'
    v78 = phase('7_8','V78_BENCHMARK_RESULTS.csv')
    v79 = phase('7_9','V79_REGIME_FUSION_RESULTS.csv')
    ci = bounds(phase('7_9','V79_PAIRED_UNCERTAINTY.csv'),('fold','candidate','control','lead_hours','','block_days',
                                                          'simultaneous_low','simultaneous_high'))
    rows.extend(standard(v79,'PM25',hourly,'V7.9',('fold','6','method','n','origins','MAE','RMSE','R2',
                        'temporal_anomaly_R2','skill_mos'),'mos',ci,lambda r:r['group']=='all'))
    with gzip.open(phase('7_8','V78_MATCHED_PREDICTIONS.csv.gz'),'rt',encoding='utf-8',newline='') as stream:
        v78_origins = defaultdict(set)
        for entry in csv.DictReader(stream):
            if entry['fit_group']=='all':
                v78_origins[entry['fold'],entry['lead']].add(entry['issue'])
    v78_rows = standard(v78,'PM25',hourly,'V7.8',('fold','lead_hours','method','n','origins','MAE','RMSE','pooled_R2',
                        'temporal_anomaly_R2','MSE_skill_vs_climatology'),'climatology',{},
                         lambda r:r['group']=='all' and r['fit_group']=='all')
    for r in v78_rows:
        r['origins'] = len(v78_origins[r['cohort'].split()[-1],r['horizon']])
    rows.extend(v78_rows)
    v83 = phase('8_3','V83_PHASE_RECOVERED_METRICS.csv')
    ci = bounds(phase('8_3','V83_PHASE_RECOVERED_UNCERTAINTY.csv'),('fold','candidate','control','','panel','block_days','lo','hi'))
    primary = {(k[0],k[1],k[2],'',''):v for k,v in ci.items() if k[4]=='primary'}
    rows.extend(standard(v83,'NO2',hourly,'V8.3',('fold','6','method','n','days','mae','rmse','pooled_r2',
                       'temporal_anomaly_r2','skill_vs_mos'),'mos',primary,
                       lambda r:r['panel']=='primary' and r['holdout']=='none'))
    for number,name,lead in [('9_0','V90_FRANCE_NO2','6'),('9_1','V91_FRESH','6')]:
        path = phase(number,name+'_METRICS.csv')
        lo,hi = ('lo95_simultaneous','hi95_simultaneous') if number=='9_0' else ('lo95','hi95')
        ci = bounds(phase(number,name+'_UNCERTAINTY.csv'),('fold','candidate','control','','','block_days',lo,hi))
        rows.extend(standard(path,'NO2',hourly,number.replace('_','.'),('fold',lead,'method','rows','dates',
                             'mae_ug_m3','rmse_ug_m3','pooled_r2','temporal_anomaly_r2','mse_skill_vs_regional_ridge'),
                             'regional_ridge',ci,lambda r:r['group']=='all',
                             'Retrospective fixed 09 UTC issue with hypothetical 1 h versus 3 h latency'
                             if number=='9_1' else 'Retrospective fixed 09 UTC issue'))
    daily = 'UK PM2.5 24-hour concentration window'
    v65dense = phase('6_5','UK_DENSE_METRICS.csv')
    v65chem = phase('6_5','UK_CHEMISTRY_METRICS.csv')
    for label,path in (('V6.5 dense',v65dense),('V6.5 chemistry matched',v65chem)):
        unc = path.with_name(path.name.replace('METRICS','UNCERTAINTY'))
        ci = bounds(unc,('year','model','reference','lead','','','skill_lower','skill_upper'))
        rows.extend(standard(path,'PM25',daily,label,('year','lead','method','n','origins','MAE','RMSE','R2',
                         'anomaly_R2','skill'),'climatology',ci,uncertainty='Original paired month-year interval'))
    v66 = phase('6_6','UK_HYBRID_METRICS.csv')
    ci = {('all',r['candidate'],r['reference'],r['lead'],''):(r['lower'],r['upper'])
          for r in table(phase('6_6','UK_HYBRID_UNCERTAINTY.csv'))}
    rows.extend(standard(v66,'PM25',daily,'V6.6 chemistry matched',('fold','lead','method','n','origins','MAE',
                         'RMSE','R2','anomaly_R2','skill_vs_ar'),'v65_ar',ci,uncertainty='Original paired 95% interval'))
    short = 'PM2.5 terminal hourly mean'
    v67 = phase('6_7','V67_SHORT_HORIZON_RESULTS.csv')
    short_fields = ('fold','lead','method','n','origins','mae','rmse','r2','anomaly_r2','mse_skill')
    for area in ('UK','India'):
        ci = {(r['fold'],r['candidate'],r['reference'],r['lead'],''):(r['lower99'],r['upper99'])
              for r in table(phase('6_7','V67_SHORT_UNCERTAINTY.csv')) if r['region']==area}
        rows.extend(standard(v67,'PM25',f'{area} {short}','V6.7 '+area,short_fields,'reference',ci,
                             lambda r:r['region']==area,
                             'Retrospective regional development' if area=='UK' else 'Historical research tier, monitoring provenance limited',
                             'Original paired 99% interval'))
    v70 = phase('7_0','V70_ARCHITECTURE_RESULTS.csv')
    ci = bounds(phase('7_0','V70_ARCHITECTURE_UNCERTAINTY.csv'),('fold','candidate','reference','lead','','','lower','upper'))
    rows.extend(standard(v70,'PM25',f'UK {short}','V7.0',short_fields,'reference',ci))
    native = OUT/'V91_NATIVE_KERNEL_EXACT_COST.json'
    rows.append(row('NO2','Chennai native tropospheric column','mol m-2','first overpass','forecast day',
                    'V9.1 model/retrieval physics only','none',('','2','','','','','','','',''),native,
                    role='no forecast',status='Four-date gate remains failed'))
    write_csv(OUT/'V91_POLLUTANT_EVIDENCE.csv',rows)
    by_cohort = defaultdict(list)
    group_keys = ('species','target_kind','unit','horizon','horizon_unit','cohort')
    for r in rows:
        by_cohort[tuple(r[k] for k in group_keys)].append(r)
    ranking = []
    columns = ('method','observations','origins','MAE','RMSE','pooled_R2','temporal_anomaly_R2','registered_comparator',
               'relative_MSE_skill','interval_low','interval_high','uncertainty_definition')
    for key, group in sorted(by_cohort.items()):
        def best(role):
            eligible = [r for r in group if r['method_role']==role and r['RMSE']!='']
            return min(eligible,key=lambda r:float(r['RMSE'])) if eligible else {}
        control,cand = best('control'),best('candidate')
        ranking.append(dict(zip(group_keys,key,strict=True)) |
                       {f'{label}_{field}':selected.get(field,'') for label,selected in (('control',control),('candidate',cand)) for field in columns}
                       | {k:group[0][k] for k in ('evidence_status','dominant_evidence','missing_information',
                                                  'operational_availability','next_experiment','anomaly_definition','artifact')})
    write_csv(OUT/'V91_POLLUTANT_RESEARCH_MATRIX.csv',ranking)
    return dict(evidence_rows=len(rows),panel_horizons=len(ranking),pollutants=sorted({r['species'] for r in rows}))


if __name__=='__main__':
    print(build())
