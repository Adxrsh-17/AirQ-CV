"""Diagnose exposed NO2 errors and test the value of earlier observations."""

import argparse
from collections import Counter
from time import perf_counter, process_time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v84_verify import table
from .v90_ads import OUT as V90, load
from .v90_forecast import (DAY, HOUR, PROTOCOL, V80, V81, cache80, cache81, climatology,
                            clock, dates, features, match, read_hours, score)
from .v91_kernel import OUT, PLAN91

FRESH = OUT/'V91_FRESH_DELAY_PROTOCOL.json'
REFERENCE = 'regional_ridge'
PHASE = 'phase_anomaly_ridge'
FRESH_LOCAL = 'local_07_08_scenario'
ORACLES = ('oracle_local_14','oracle_peer_15','oracle_joint')
CONTROLS = ('diurnal_climatology','damped_persistence','early_persistence','latest_persistence','phase_persistence')


def assemble(plan, start, stop, extra):
    observations, evidence = {}, []
    for site,(_,phase) in plan['stations'].items():
        project,cache = (V80,cache80()) if phase=='V80' else (V81,cache81())
        receipt = load(project/f'{phase}_EEA_{site}_NO2.json')
        p = checked_asset(cache,receipt)
        observations[site] = read_hours(p,site,start,stop,plan['issue_utc_hour'],
                                         plan['local_lags_hours_before_issue']+extra,plan['lead_hours'])
        evidence.append(dict(site=site,sha256=receipt['sha256'],bytes=p.stat().st_size,
                             qualified_hours=len(observations[site])))
    return observations,evidence


def same_masks(readings, days, plan, privileged):
    rows = match(readings,days,tuple(readings),plan)
    matched = []
    for r in rows:
        site, issue = r['site'], r['origin']
        data = readings[site]
        t7,t8 = issue-2*HOUR,issue-HOUR
        if not r['peers'] or t7 not in data or t8 not in data:
            continue
        r[FRESH_LOCAL] = [data[t7],data[t8]]
        if privileged:
            t14 = r['label']-HOUR
            peers = [values[r['label']] for peer,values in readings.items()
                     if peer!=site and plan['stations'][peer][0]==r['zone'] and r['label'] in values]
            if t14 not in data or not peers:
                continue
            r[ORACLES[0]] = [*r[FRESH_LOCAL],data[t14]]
            r[ORACLES[1]] = [*r[FRESH_LOCAL],float(np.mean(peers)),len(peers)]
            r[ORACLES[2]] = [*r[ORACLES[0]],*r[ORACLES[1]][2:]]
        matched.append(r)
    return matched


def fit_predict(train, validation, sites, privileged):
    season = climatology(train)
    matrix = lambda rows:np.array([features(r,sites,season) for r in rows],dtype=float)
    train_x,test_x = matrix(train),matrix(validation)
    y = np.array([r['y'] for r in train])
    mean_y = np.array([season(r['site'],r['label']) for r in train])
    previous_anomaly = np.array([r['local'][0]-season(r['site'],r['when'][0]) for r in train])
    slope = float(np.clip(previous_anomaly@(y-mean_y)/(previous_anomaly@previous_anomaly),0,1))
    for r in validation:
        clim = season(r['site'],r['label'])
        r.update(diurnal_climatology=clim,damped_persistence=clim+slope*(r['local'][0]-season(r['site'],r['when'][0])),
                 early_persistence=r['local'][1],latest_persistence=r['local'][0],phase_persistence=r['local'][3])
    models = [REFERENCE,FRESH_LOCAL,*ORACLES] if privileged else [REFERENCE,FRESH_LOCAL]
    for model in models:
        x,z = train_x,test_x
        if model!=REFERENCE:
            x = np.column_stack([x,[r[model] for r in train]])
            z = np.column_stack([z,[r[model] for r in validation]])
        fitter = make_pipeline(StandardScaler(),Ridge(alpha=15))
        fitter.fit(x,y)
        for r,value in zip(validation,fitter.predict(z),strict=True):
            r[model] = float(value)
    return models


def paired(folds, calendar, pairs, lengths, draws, seed):
    summary = []
    methods = list(dict.fromkeys(m for pair in pairs for m in pair))
    i,j = np.array([(methods.index(a),methods.index(b)) for a,b in pairs]).T
    for length in lengths:
        rng = np.random.default_rng(seed+length)
        records, replicates, estimates = [], [], []
        for name,rows in folds.items():
            cal = {d.date().isoformat():k for k,d in enumerate(calendar[name])}
            n = len(cal)
            errors = np.zeros((n,len(methods)))
            for r in rows:
                errors[cal[r['day']]] += [(r[m]-r['y'])**2 for m in methods]
            total = errors.sum(axis=0)
            point = 1-total[i]/total[j]
            runs = []
            for k in range(0,draws,500):
                count = min(500,draws-k)
                indexes=((rng.integers(n,size=(count,(n+length-1)//length,1))+np.arange(length))%n).reshape(count,-1)[:,:n]
                boot = errors[indexes].sum(axis=1)
                if np.any(boot[:,j]<=0):
                    raise ValueError('Bootstrap lacks matched denominator support')
                runs.append(1-boot[:,i]/boot[:,j])
            replicates.append(np.concatenate(runs))
            estimates.extend(point)
            records.extend(dict(fold=name,candidate=a,control=b,block_days=length,nominal_blocks=n//length,
                                draws=draws,mse_skill=float(p)) for (a,b),p in zip(pairs,point,strict=True))
        distribution = np.column_stack(replicates)
        sd = distribution.std(axis=0,ddof=1)
        d = np.divide(distribution-estimates,sd,where=sd>0,out=np.zeros_like(distribution))
        quantile = np.quantile(np.max(np.abs(d),axis=1),.95)
        for row,p,s in zip(records,estimates,sd,strict=True):
            row.update(lo95=float(p-quantile*s),hi95=float(p+quantile*s))
        summary.extend(records)
    return summary


def partition(residual, sites, days):
    """Orthogonal descriptive partition, with site projected before date."""
    raw = np.mean(residual**2)
    mean_term = residual.mean()**2
    centered = residual-residual.mean()
    site_design = np.array([sites==s for s in sorted(set(sites))]).T
    date_design = np.array([days==d for d in sorted(set(days))]).T
    spatial = site_design@np.linalg.lstsq(site_design,centered,rcond=None)[0]
    after_site = centered-spatial
    date_design = date_design-site_design@np.linalg.lstsq(site_design,date_design,rcond=None)[0]
    shared_date = date_design@np.linalg.lstsq(date_design,after_site,rcond=1e-10)[0]
    leftover = after_site-shared_date
    parts = {'bias_mse':mean_term,'station_offsets_mse':np.mean(spatial**2),
             'common_date_mse':np.mean(shared_date**2),'remainder_mse':np.mean(leftover**2)}
    if not np.isclose(sum(parts.values()),raw,atol=1e-9):
        raise ValueError('Error partition does not close')
    return {key:float(value) for key,value in parts.items()}


def attribution(folds, threshold):
    detail, decomposition, tails = [], [], []
    for fold,rows in folds.items():
        y = np.array([r['y'] for r in rows])
        primary = np.array([r[REFERENCE] for r in rows])-y
        candidate = np.array([r[PHASE] for r in rows])-y
        err = candidate**2-primary**2
        mae = np.abs(candidate)-np.abs(primary)
        site = np.array([r['site'] for r in rows])
        day = np.array([r['day'] for r in rows])
        high = np.array([r['y']>=threshold[r['site']] for r in rows])
        known_high = np.array([r['latest_persistence']>=threshold[r['site']] for r in rows])
        prior_high_days = {clock(r['day']).date() for r in rows if r['y']>=threshold[r['site']]}
        peak = np.array([clock(r['day']).date()-DAY in prior_high_days for r in rows])
        phases = np.array(['06_greater_than_03' if r['latest_persistence']>r['early_persistence']
                           else '06_at_or_below_03' for r in rows])
        by = {'station':site,'zone':np.array([r['zone'] for r in rows]),
              'train_site_p90':np.where(high,'high','below'),
              'latest_and_verifying_regime':np.select([high & known_high,high,known_high],
                                                        ['already_elevated','high_after_below_latest','only_latest_high'],'both_below'),
              'consecutive_regional_high':np.where(high,np.where(peak,'run_continuation','first_after_gap'),'unexceeded'),
              'diurnal_clock':phases,
              'calendar_day_type':np.array(['weekend' if clock(r['day']).weekday()>=5 else 'weekday' for r in rows]),
              'reference_error_tail':np.where(abs(primary)>=np.quantile(abs(primary),.9),'top_decile','other')}
        for name, groups in by.items():
            for label in sorted(set(groups)):
                mask = groups==label
                detail.append(dict(fold=fold,stratum=name,level=label,rows=int(sum(mask)),dates=len(set(day[mask])),
                    control_bias=float(primary[mask].mean()),candidate_bias=float(candidate[mask].mean()),
                    delta_mae=float(mae[mask].mean()),delta_mse=float(err[mask].mean()),
                    contribution_to_pooled_delta_mse=float(err[mask].sum()/len(rows)),
                    reference_mse=float(np.mean(primary[mask]**2)),candidate_mse=float(np.mean(candidate[mask]**2))))
        for method,error in ((REFERENCE,primary),(PHASE,candidate)):
            decomposition.append(dict(fold=fold,method=method,**partition(error,site,day)))
        positive = np.argsort(-err)[:5]
        positive = positive[err[positive]>0]
        tails.append(dict(fold=fold,rows=len(rows),date_blocks=len(set(day)),mae_delta=float(mae.mean()),
            mse_delta=float(err.mean()),fraction_abs_errors_smaller=float((mae<0).mean()),
            top_five_excess_mse_contribution=float(err[positive].sum()/len(rows)),
            rest_mse_contribution=float((err.sum()-err[positive].sum())/len(rows)),
            overall_error_cross_term=float(np.mean(2*primary*(candidate-primary))),
            overall_squared_adjustment=float(np.mean((candidate-primary)**2))))
    return detail,decomposition,tails


def run(fresh):
    start,cpu = perf_counter(),process_time()
    cfg,pin = sealed_scope(FRESH if fresh else PLAN91)
    plan,_ = sealed_scope(PROTOCOL)
    sites = tuple(plan['stations'])
    if fresh:
        first,stop = map(clock,cfg['fit'])
        calendar = {k:dates(clock(a)+2*DAY,clock(b)) for k,(a,b) in cfg['folds'].items()}
    else:
        first,stop = map(clock,plan['training'].values())
        calendar = {k:dates(clock(a)+2*DAY,clock(b)) for k,(a,b) in plan['evaluation'].items()}
    readings,sources = assemble(plan,first,max(d for ds in calendar.values() for d in ds)+DAY,[1,2] if fresh else [1,2,-5])
    fit_days = dates(first+2*DAY,stop)
    train = same_masks(readings,fit_days,plan,not fresh)
    panels = {k:same_masks(readings,v,plan,not fresh) for k,v in calendar.items()}
    prefix = 'V91_FRESH' if fresh else 'V91_DIAGNOSTIC'
    observed = {k:Counter(r['site'] for r in v) for k,v in dict(fit=train,**panels).items()}
    distinct = {k:len({r['day'] for r in v}) for k,v in panels.items()}
    supported = (len(train)>500 and all(observed['fit'][s]>=(200 if fresh else 100)
                 and all(observed[k][s]>=(50 if fresh else 15) for k in panels) for s in sites)
                 and all(n>=(75 if fresh else 24) for n in distinct.values()))
    audit = dict(protocol_sha256=pin,unique_dates=distinct,support=observed,sources=sources,qualified=bool(supported),
                 protected_accesses=0,source_requests=0)
    atomically(OUT/f'{prefix}_SUPPORT.json',audit)
    if not supported:
        return audit
    if not fresh:
        saved = table(V90/'V90_FRANCE_NO2_MATCHED_PREDICTIONS.csv')
        exposed = {key:[dict(r,**{m:float(r[m]) for m in ('y',REFERENCE,PHASE,'latest_persistence','early_persistence')},
                             zone=plan['stations'][r['site']][0]) for r in saved if r['fold']==key] for key in panels}
        eligible_fit = match(readings,fit_days,sites,plan)
        q90 = {s:float(np.quantile([r['y'] for r in eligible_fit if r['site']==s],.9)) for s in sites}
        strata,components,tails = attribution(exposed,q90)
        write_csv(OUT/'V91_NO2_ATTRIBUTION.csv',strata)
        write_csv(OUT/'V91_NO2_MSE_COMPONENTS.csv',components)
        atomically(OUT/'V91_NO2_TAIL_SUMMARY.json',dict(site_thresholds_fit_only=q90,folds=tails))
        lookup = {(r['day'],r['site']):r for rs in exposed.values() for r in rs}
        for k,v in panels.items():
            if any((r['day'],r['site']) not in lookup or r['y']!=lookup[r['day'],r['site']]['y'] for r in v):
                raise ValueError('Diagnostic new matches do not correspond to exposed V9.0 targets')
            for r in v:
                r['saved_v90_regional'] = lookup[r['day'],r['site']][REFERENCE]
    validation = [r for v in panels.values() for r in v]
    with threadpool_limits(limits=1):
        methods = fit_predict(train,validation,sites,not fresh)
        pairs = [(FRESH_LOCAL,REFERENCE)]
        if fresh:
            pairs.extend((a,REFERENCE) for a in CONTROLS[:-1])
            pairs.append(('early_persistence','latest_persistence'))
        else:
            pairs += [(m,c) for m in ORACLES for c in (REFERENCE,FRESH_LOCAL)]
        uncertainty = paired(panels,calendar,pairs,(3,5,10),50000,9107 if fresh else 9111)
    all_methods = methods+list(CONTROLS)+([] if fresh else ['saved_v90_regional'])
    metrics = []
    for k,values in panels.items():
        for group in ('all','north','south',*sites):
            rows = [r for r in values if group in ('all',r['site'],r['zone'])]
            metrics.extend(dict(fold=k,group=group,method=m,**score(rows,m)) for m in all_methods)
    seconds = process_time()-cpu
    wall = perf_counter()-start
    if seconds>120 or wall>150:
        raise ValueError('Information-value computation exceeded registered budget')
    write_csv(OUT/f'{prefix}_PREDICTIONS.csv',[dict(fold=k,day=r['day'],site=r['site'],y=r['y'],
        **{m:r[m] for m in all_methods}) for k,v in panels.items() for r in v])
    write_csv(OUT/f'{prefix}_METRICS.csv',metrics)
    write_csv(OUT/f'{prefix}_UNCERTAINTY.csv',uncertainty)
    positive = all(r['mse_skill']>=.05 and r['lo95']>0 for r in uncertainty if r['candidate']==FRESH_LOCAL)
    positive &= all(r['mse_skill_vs_regional_ridge']>0 for r in metrics
                    if r['method']==FRESH_LOCAL and r['group'] in ('north','south'))
    result = dict(scope_sha256=pin,matched_rows=len(validation),fit_rows=len(train),models=len(methods),
                  fold_dates=distinct,metrics=len(metrics),simultaneous_intervals=len(uncertainty),
                  passes_prospective_followup_scenario=bool(positive) if fresh else None,
                  diagnostic_oracle=not fresh,operational_validation=False,wall_seconds=wall,
                  cpu_seconds=seconds,source_requests=0,received_bytes=0)
    atomically(OUT/f'{prefix}_EXECUTION.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fresh',action='store_true')
    print(run(parser.parse_args().fresh))
