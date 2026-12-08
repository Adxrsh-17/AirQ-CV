"""Matched retrospective six-hour NO2 forecasts on an unscored chronology."""

from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from math import cos, pi, sin
from time import perf_counter, process_time
from zipfile import ZipFile
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_acquire import OUT as V80, private as cache80
from .v80_qualify import archived_hour
from .v81_acquire import OUT as V81, private as cache81
from .v81_panel import BASE_COLUMNS
from .v90_ads import OUT, load

PROTOCOL = OUT / 'V90_FRANCE_NO2_PROTOCOL.json'
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)
PAIRS = (('phase_anomaly_ridge','regional_ridge'), ('phase_anomaly_ridge','phase_persistence'),
         ('phase_anomaly_ridge','early_persistence'), ('early_persistence','latest_persistence'))


def clock(day):
    return datetime.fromisoformat(day).replace(tzinfo=UTC)


def dates(start, stop):
    return [start+i*DAY for i in range((stop-start).days)]


def read_hours(path, site, start, stop, issue, lags, lead):
    # V7.7 verified the E1a naive clock's UTC offset. Filter broadly enough for
    # that offset and the first fit lag, then admit only the scheduled hours.
    lower = start - 2*DAY
    allowed = {d+k*HOUR for d in dates(start, stop) for k in
               [issue-lead, issue+lead, *(issue-lag for lag in lags)]}
    table = pq.read_table(path, columns=BASE_COLUMNS,
                          filters=[('End','>=',lower.replace(tzinfo=None)),('End','<',stop.replace(tzinfo=None))])
    readings = {}
    for row in table.to_pylist():
        entry = archived_hour(row, site, 'NO2')
        if entry is not None and entry[0] in allowed:
            t, value = entry
            if t in readings:
                raise ValueError('Repeated station interval in verified E1a')
            readings[t] = value
    return readings


def match(readings, days, sites, plan):
    origins = [day+plan['issue_utc_hour']*HOUR for day in days]
    groups = plan['stations']
    rows = []
    for origin in origins:
        cutoff = origin-3*HOUR
        when = [origin-h*HOUR for h in plan['local_lags_hours_before_issue']]
        label = origin+plan['lead_hours']*HOUR
        if max(when)>cutoff or label<=origin:
            raise ValueError('Observation lag violates the nominal issue cutoff')
        for site in sites:
            local = readings[site]
            if label not in local or any(t not in local for t in when):
                continue
            peers = [other for other in sites if other!=site and groups[other][0]==groups[site][0]
                     and all(when[k] in readings[other] for k in (0,1,3))]
            rows.append(dict(site=site, zone=groups[site][0], day=origin.date().isoformat(),
                             origin=origin, label=label, when=when, y=local[label], local=[local[t] for t in when],
                             peers={s:[readings[s][when[i]] for i in (0,1,3)] for s in peers}))
    return rows


def seasonal_index(when):
    return when.month % 12 // 3, int(when.weekday() >= 5)


def climatology(training):
    unconditional = defaultdict(list)
    conditional = defaultdict(list)
    visited = set()
    for row in training:
        site = row['site']
        for when, value in zip([*row['when'],row['label']], [*row['local'],row['y']], strict=True):
            if (site,when) not in visited:
                visited.add((site,when))
                unconditional[site,when.hour].append(value)
                conditional[site,when.hour,*seasonal_index(when)].append(value)
    levels = {key:float(np.mean(x)) for key,x in unconditional.items()}
    conditional = {key:float((sum(x)+12*levels[key[:2]])/(len(x)+12)) for key,x in conditional.items()}
    return lambda site,when:conditional.get((site,when.hour,*seasonal_index(when)), levels[site,when.hour])


def features(row, site_order, climate, centered=False, regional=True):
    site, origin = row['site'], row['origin']
    angle = 2*pi*(origin.timetuple().tm_yday - 1)/365.25
    x = [float(site==other) for other in site_order] + [sin(angle),cos(angle),float(origin.weekday()>=5)]
    x.extend(v-(climate(site,t) if centered else 0) for t,v in zip(row['when'],row['local'],strict=True))
    if regional:
        hours = [row['when'][i] for i in (0,1,3)]
        peers = row['peers']
        x.append(len(peers))
        for k,t in enumerate(hours):
            x.append(float(np.mean([v[k]-(climate(s,t) if centered else 0) for s,v in peers.items()])))
    return x


def predict(train, evaluation, sites):
    climate = climatology(train)
    train_climate = np.array([climate(r['site'],r['label']) for r in train])
    target = np.array([r['y'] for r in train])
    anomaly = target-train_climate
    lag = np.array([r['local'][0]-climate(r['site'],r['when'][0]) for r in train])
    slope = float(np.clip(np.dot(lag,anomaly)/np.dot(lag,lag), 0, 1))
    candidates = [('local_ridge',False,False),('regional_ridge',False,True),
                  ('phase_anomaly_ridge',True,True)]
    for row in evaluation:
        value = climate(row['site'],row['label'])
        row.update(diurnal_climatology=value,latest_persistence=row['local'][0],early_persistence=row['local'][1],
                   phase_persistence=row['local'][3],
                   damped_persistence=value+slope*(row['local'][0]-climate(row['site'],row['when'][0])))
    for name, centered, regional in candidates:
        learner = make_pipeline(StandardScaler(),Ridge(alpha=15))
        learner.fit([features(r,sites,climate,centered,regional) for r in train], anomaly if centered else target)
        forecast = learner.predict([features(r,sites,climate,centered,regional) for r in evaluation])
        for row,value in zip(evaluation,forecast,strict=True):
            row[name] = float(value)+row['diurnal_climatology'] if centered else float(value)
    return slope


def score(rows, method, control='regional_ridge'):
    y = np.array([r['y'] for r in rows])
    p = np.array([r[method] for r in rows])
    c = np.array([r[control] for r in rows])
    site = np.array([r['site'] for r in rows])
    yt, pt = y.copy(), p.copy()
    for s in set(site):
        mask = site==s
        yt[mask] -= yt[mask].mean()
        pt[mask] -= pt[mask].mean()
    mse = np.mean((p-y)**2)
    return dict(rows=len(y), dates=len({r['day'] for r in rows}), sites=len(set(site)), mae_ug_m3=np.mean(abs(p-y)),
                rmse_ug_m3=np.sqrt(mse), bias_ug_m3=np.mean(p-y), pooled_r2=1-mse/np.var(y),
                temporal_anomaly_r2=1-np.mean((pt-yt)**2)/np.var(yt),
                mse_skill_vs_regional_ridge=1-mse/np.mean((c-y)**2))


def intervals(folds, plan, length):
    rng = np.random.default_rng(plan['uncertainty']['seed']+length)
    draws = plan['uncertainty']['draws']
    simulations, comparisons = [], []
    methods = list(dict.fromkeys(m for pair in PAIRS for m in pair))
    for fold,rows in folds.items():
        start, stop = map(clock, plan['evaluation'][fold])
        start += 2*DAY
        n = (stop-start).days
        errors = np.zeros((n,len(methods)))
        for r in rows:
            errors[(clock(r['day'])-start).days] += [(r[m]-r['y'])**2 for m in methods]
        a,b = np.array([(methods.index(a),methods.index(b)) for a,b in PAIRS]).T
        total = errors.sum(axis=0)
        points = 1-total[a]/total[b]
        samples = []
        for k in range(0,draws,1000):
            indexes = ((rng.integers(n,size=(min(1000,draws-k),(n+length-1)//length,1))
                        + np.arange(length)) % n).reshape(min(1000,draws-k),-1)[:,:n]
            simulated = errors[indexes].sum(axis=1)
            if np.any(simulated[:,b]<=0):
                raise ValueError('Temporal blocks lack matched comparator variance')
            samples.append(1-simulated[:,a]/simulated[:,b])
        simulations.append(np.concatenate(samples))
        comparisons.extend(dict(fold=fold, candidate=x, control=z, point=float(p), block_days=length,
                                nominal_nonoverlap_blocks=n//length, draws=draws)
                           for (x,z),p in zip(PAIRS,points,strict=True))
    points = np.array([r['point'] for r in comparisons])
    dist = np.concatenate(simulations,axis=1)
    sd = dist.std(axis=0,ddof=1)
    normalized = np.divide(dist-points,sd,out=np.zeros_like(dist),where=sd>0)
    critical = np.quantile(np.max(abs(normalized),axis=1),.95)
    for i,row in enumerate(comparisons):
        row.update(lo95_simultaneous=float(points[i]-critical*sd[i]),hi95_simultaneous=float(points[i]+critical*sd[i]))
    return comparisons


def run():
    start, cpu = perf_counter(), process_time()
    plan, pin = sealed_scope(PROTOCOL)
    first,last = map(clock, plan['training'].values())
    periods = {'fit':dates(first+2*DAY,last)}
    periods.update({k:dates(clock(x)+2*DAY,clock(z)) for k,(x,z) in plan['evaluation'].items()})
    max_day = max(d for part in periods.values() for d in part)+DAY
    readings, source = {}, []
    for site,(_,phase) in plan['stations'].items():
        files = (V80,cache80()) if phase=='V80' else (V81,cache81())
        receipt = load(files[0]/f'{phase}_EEA_{site}_NO2.json')
        path = checked_asset(files[1],receipt)
        readings[site] = read_hours(path, site, first, max_day, plan['issue_utc_hour'],
                                    plan['local_lags_hours_before_issue'],plan['lead_hours'])
        source.append(dict(site=site,phase=phase,bytes=path.stat().st_size,sha256=digest(path),
                           eligible_retained_hours=len(readings[site])))
    emitted = Counter()
    for f in cache81().glob('point*.zip'):
        with ZipFile(f) as archive:
            days = {member.group(1) for n in archive.namelist()
                    if (member:=re.search(r'NO2_hourly_(2025-0[78]-\d{2})_FR.csv$',n))}
            emitted[f.name] = len(days)
    if sum(emitted.values()) != 0:
        raise ValueError('New matched CAMS support needs its own frozen acquisition and evaluation scope')
    initial = {k:match(readings,d,tuple(readings),plan) for k,d in periods.items()}
    counts = {k:Counter(r['site'] for r in v) for k,v in initial.items()}
    floors = plan['support']
    sites = [s for s in readings if counts['fit'][s]>=floors['fit_dates_per_site']
             and all(counts[k][s]>=floors['fold_dates_per_site'] for k in plan['evaluation'])]
    admitted_zones = Counter(plan['stations'][s][0] for s in sites)
    panels = {k:[r for r in match(readings,d,sites,plan) if r['peers']] for k,d in periods.items()}
    matched_counts = {k:Counter(r['site'] for r in v) for k,v in panels.items()}
    ok = all(admitted_zones[z]>=floors['regional_sites_per_zone'] for z in ('south','north'))
    ok &= all(matched_counts['fit'][s]>=floors['fit_dates_per_site']
              and all(matched_counts[k][s]>=floors['fold_dates_per_site'] for k in plan['evaluation']) for s in sites)
    ok &= all(len({r['day'] for r in panels[k]})>=floors['fold_dates_overall'] for k in plan['evaluation'])
    audit = dict(scope_sha256=pin,source=source,raw_support=counts,matched_support=matched_counts,admitted_sites=sites,
                 matched_unique_dates={k:len({r['day'] for r in v}) for k,v in panels.items()},
                 fresh_cycle_members_by_cache=emitted,requests=0,fits=0,forecast_scores=0,admitted=bool(ok))
    atomically(OUT/'V90_FRANCE_NO2_SUPPORT.json',audit)
    if not ok:
        return audit
    folds = {k:panels[k] for k in plan['evaluation']}
    evaluation = [r for rs in folds.values() for r in rs]
    with threadpool_limits(limits=1):
        slope = predict(panels['fit'],evaluation,sites)
        uncertainty = [row for length in plan['uncertainty']['block_days'] for row in intervals(folds,plan,length)]
    methods = [*plan['controls'],plan['candidate']]
    metrics = []
    for k,v in folds.items():
        subsets = {'all':v}
        subsets.update({z:[r for r in v if r['zone']==z] for z in ('north','south')})
        subsets.update({s:[r for r in v if r['site']==s] for s in sites})
        for region,rows in subsets.items():
            metrics.extend(dict(pollutant='NO2',lead_hours=6,fold=k,group=region,method=m,**score(rows,m)) for m in methods)
    wall, use = perf_counter()-start, process_time()-cpu
    if wall>plan['budget']['max_wall_seconds'] or use>plan['budget']['max_cpu_seconds']:
        raise ValueError('Compute bounds exceeded')
    write_csv(OUT/'V90_FRANCE_NO2_METRICS.csv',metrics)
    write_csv(OUT/'V90_FRANCE_NO2_UNCERTAINTY.csv',uncertainty)
    write_csv(OUT/'V90_FRANCE_NO2_MATCHED_PREDICTIONS.csv',[
        dict(fold=k, day=r['day'], site=r['site'], y=r['y'], **{m:r[m] for m in methods})
        for k,v in folds.items() for r in v])
    decision = all(r['point']>=.05 and r['lo95_simultaneous']>0 for r in uncertainty
                   if (r['candidate'],r['control'])==PAIRS[0])
    decision &= all(r['mse_skill_vs_regional_ridge']>0 for r in metrics
                    if r['method']==plan['candidate'] and r['group'] in ('north','south'))
    result = dict(scope_sha256=pin, rows=len(evaluation),fit_rows=len(panels['fit']),damped_slope=slope,
                  metric_rows=len(metrics),fits=3,bootstrap_rows=len(uncertainty),retrospective_development=True,
                  promotion=bool(decision),requests=0,bytes=0,cpu_seconds=use,wall_seconds=wall)
    atomically(OUT/'V90_FRANCE_NO2_EXECUTION.json',result)
    return result


if __name__ == '__main__':
    print(run())
