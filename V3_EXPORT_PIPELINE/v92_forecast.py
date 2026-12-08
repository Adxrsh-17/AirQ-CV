"""Matched French NO2 forecasts under explicit measurement-delay scenarios."""

from collections import Counter, defaultdict
from time import perf_counter, process_time

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import ROOT
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_qualify import archived_hour
from .v84_verify import table
from .v90_ads import OUT as V90, load
from .v90_forecast import (DAY,HOUR,PROTOCOL,V80,V81,cache80,cache81,climatology,clock,dates,features,match,score)
from .v91_information import OUT as V91

OUT = ROOT/'experiments/AIRQ_ASTRA_V9_2_FRESHNESS_AND_TAILS_20261207'
RULES = OUT/'V92_FORECAST_PROTOCOL.json'
DELAYS = (0,60,120,180)
FAMILIES = ('persistence','damped','local_ar','regional')
TAIL = ('ridge','huber','weighted','residual_conditional')


def boundary(a,b,lead):
    first,last = clock(a),clock(b)
    return [d for d in dates(first+2*DAY,last) if d+(9+lead)*HOUR<last]


def archived_stations(cfg, plan):
    out,receipts = {},[]
    sql = []
    for a,b in (cfg['fit'],cfg['calibration'],*cfg['folds'].values()):
        sql.append([('End','>=',clock(a).replace(tzinfo=None)),('End','<',clock(b).replace(tzinfo=None)+HOUR)])
    for site in cfg['sites']:
        phase = plan['stations'][site][1]
        folder,cache = (V80,cache80()) if phase=='V80' else (V81,cache81())
        receipt = load(folder/f'{phase}_EEA_{site}_NO2.json')
        f = checked_asset(cache,receipt)
        rows = pq.read_table(f,columns=['Samplingpoint','Pollutant','Unit','AggType','Start','End','Validity','Verification','Value'],
                             filters=sql)
        readings = {}
        for row in rows.to_pylist():
            valid = archived_hour(row,site,'NO2')
            if valid is not None:
                t,y = valid
                if t in readings:
                    raise ValueError('Duplicate verified station hour')
                readings[t]=y
        out[site] = readings
        receipts.append(dict(site=site,asset_sha256=receipt['sha256'],retained_verified_hours=len(readings),cache_size=f.stat().st_size))
    return out,receipts


def panel(data, days, cfg, h):
    rows = []
    for r in match(data,days,tuple(data),dict(cfg,lead_hours=h)):
        times = [r['origin']-i*HOUR for i in (2,1,0)]
        local = data[r['site']]
        if r['peers'] and all(t in local for t in times):
            r['recent'] = [local[t] for t in times]
            rows.append(r)
    return rows


def extra(row, delay):
    if delay not in DELAYS:
        raise ValueError('Only whole-hour delay scenarios are supported')
    return row['recent'][:3-delay//60]


def design(rows,sites,climate,delay,regional):
    return np.array([features(r,sites,climate,regional=regional)+extra(r,delay) for r in rows])


def slope(x,y):
    denominator = x@x
    return float(np.clip(x@y/denominator,0,1)) if denominator else 0.


def seasonal_clock(train):
    clock_rows = [dict(r,when=[*r['when'],*(r['origin']-i*HOUR for i in (2,1,0))],
                       local=[*r['local'],*r['recent']]) for r in train]
    return climatology(clock_rows)


def lagpoint(r, delay, climate):
    extended = extra(r,delay)
    t = r['origin']-delay//60*HOUR
    return (extended[-1] if extended else r['local'][0]),climate(r['site'],t)


def sweep(train,test,sites):
    met = seasonal_clock(train)
    y = np.asarray([r['y'] for r in train])
    clim_fit = np.asarray([met(r['site'],r['label']) for r in train])
    for r in test:
        r['diurnal_climatology'] = met(r['site'],r['label'])
    for delay in DELAYS:
        x = np.asarray([a-b for a,b in (lagpoint(r,delay,met) for r in train)])
        decay = slope(x,y-clim_fit)
        for r in test:
            obs,season = lagpoint(r,delay,met)
            r[f'persistence_{delay}'] = obs
            r[f'damped_{delay}'] = r['diurnal_climatology']+decay*(obs-season)
        for model,regional in [('local_ar',False),('regional',True)]:
            fit = make_pipeline(StandardScaler(),Ridge(alpha=15)).fit(design(train,sites,met,delay,regional),y)
            z = fit.predict(design(test,sites,met,delay,regional))
            for r,v in zip(test,z,strict=True):
                r[f'{model}_{delay}'] = float(v)
    return met


def alarm_cut(prob, event):
    negatives = np.sort(np.asarray(prob)[~np.array(event,dtype=bool)])[::-1]
    if not len(negatives):
        return float('inf')
    return float(np.nextafter(negatives[len(negatives)//10],np.inf))


def distribution(cal, model, conditional):
    fallback = np.asarray([r['y']-r[model] for r in cal])
    models = {}
    for state in (False,True):
        matched = [r for r in cal if r['preissue_elevated']==state]
        if conditional and len(matched)>=80 and len({r['day'] for r in matched})>=25:
            models[state] = np.asarray([r['y']-r[model] for r in matched])
        else:
            models[state] = fallback
    return models


def apply_distribution(r, point, dist, out):
    delta = dist[r['preissue_elevated']]
    a,b = np.quantile(delta,[.05,.95])
    pred = r[point]
    r[out+'_lo'],r[out+'_hi'] = float(pred+a),float(pred+b)
    r[out+'_prob'] = float(np.mean(delta>=r['p90']-pred))


def tail_predictions(train,cal,test,sites,climate):
    q = {s:float(np.quantile([r['y'] for r in train if r['site']==s],.9)) for s in sites}
    xx = design(train,sites,climate,60,True)
    clip = StandardScaler().fit(xx)
    x = clip.transform(xx)
    z = clip.transform(design(cal+test,sites,climate,60,True))
    y = np.array([r['y'] for r in train])
    weights = np.asarray([2.5 if r['y']>=q[r['site']] else 1. for r in train])
    models = {'huber':HuberRegressor(epsilon=1.35,alpha=.001,max_iter=400).fit(x,y),
              'weighted':Ridge(alpha=15).fit(x,y,sample_weight=weights)}
    for name,model in models.items():
        for r,p in zip(cal+test,model.predict(z),strict=True):
            r[name] = float(p)
    for r in cal+test:
        t = q[r['site']]
        r['p90'] = t
        r['ridge'] = r['regional_60']
        r['residual_conditional'] = r['ridge']
        r['high'] = r['y']>=t
        r['risk'] = r['recent'][1]<t
        r['onset'] = r['recent'][2]<t and r['high']
        r['issue_high_label'] = r['recent'][2]>=t
        r['preissue_elevated'] = r['recent'][1]>=.75*t
    for arm in TAIL:
        dist = distribution(cal,arm,arm=='residual_conditional')
        for r in cal+test:
            apply_distribution(r,arm,dist,arm)
        risk = [r for r in cal if r['risk']]
        cut = alarm_cut([r[arm+'_prob'] for r in risk],[r['onset'] for r in risk])
        for r in test:
            r[arm+'_alert'] = r[arm+'_prob']>=cut
    return q


def tail_score(rows, m):
    y,p = (np.asarray([r[k] for r in rows]) for k in ('y',m))
    high = np.asarray([r['high'] for r in rows])
    risk = np.asarray([r['risk'] for r in rows])
    onsets = np.asarray([r['onset'] for r in rows])
    issued_high = np.asarray([r['issue_high_label'] for r in rows])
    pr = np.asarray([r[m+'_prob'] for r in rows])
    alert = np.asarray([r[m+'_alert'] for r in rows])
    contains = np.asarray([r[m+'_lo']<=r['y']<=r[m+'_hi'] for r in rows])
    error = p-y
    ratio = lambda val, eligible:float(np.mean(val[eligible])) if eligible.any() else None
    maximum = [max((r for r in rows if r['site']==s),key=lambda r:r['y']) for s in sorted({r['site'] for r in rows})]
    return dict(n=len(rows),dates=len({r['day'] for r in rows}),mae=float(np.mean(abs(error))),
                rmse=float(np.sqrt(np.mean(error**2))),ordinary_rmse=ratio(error**2,~high)**.5 if (~high).any() else None,
                high_count=int(high.sum()),high_dates=len({r['day'] for r in rows if r['high']}),
                high_mae=ratio(abs(error),high),high_bias=ratio(error,high),
                station_peak_mae=float(np.mean([abs(r[m]-r['y']) for r in maximum])),
                station_peak_bias=float(np.mean([r[m]-r['y'] for r in maximum])),
                high_AP=float(average_precision_score(high,pr)) if high.any() else None,
                high_brier=float(np.mean((pr-high)**2)),
                onset_risk_count=int(risk.sum()),onset_count=int((risk & onsets).sum()),
                onset_AP=float(average_precision_score(onsets[risk],pr[risk])) if (risk & onsets).any() else None,
                onset_recall=ratio(alert,risk & onsets),onset_fpr=ratio(alert,risk & ~onsets),
                onset_precision=ratio(onsets,risk & alert),false_alarms=int((risk & ~onsets & alert).sum()),
                hidden_current_high=int((risk & issued_high).sum()),hidden_current_high_alert_share=ratio(alert,risk & issued_high),
                interval_coverage=float(contains.mean()),ordinary_coverage=ratio(contains,~high),high_coverage=ratio(contains,high),
                avg_interval_width=float(np.mean([r[m+'_hi']-r[m+'_lo'] for r in rows])))


def effect(rows, days, candidate, baseline, loss, tail):
    k = {d.date().isoformat():i for i,d in enumerate(days)}
    p = np.zeros((len(k),2))
    support = set()
    for r in rows:
        if tail and not r['high']:
            continue
        support.add(r['day'])
        errors = [r[name]-r['y'] for name in (candidate,baseline)]
        p[k[r['day']]] += [abs(e) if loss=='MAE' else e*e for e in errors]
    return p,len(support)


def blocks(n,b,draws,rng):
    slots = (n+b-1)//b
    return rng.integers(n,size=(draws,slots))


def sampled_total(error,length,starts):
    n = len(error)
    cumulative = np.vstack([np.zeros((1,2)),np.cumsum(np.tile(error,(2,1)),axis=0)])
    full = cumulative[length:length+n]-cumulative[:n]
    q,r = divmod(n,length)
    sample = full[starts[:,:q]].sum(axis=1)
    if r:
        remainder = cumulative[r:r+n]-cumulative[:n]
        sample += remainder[starts[:,-1]]
    return sample


def simultaneous(effects, params, seed_offset):
    output = []
    for length in params['block_days']:
        rng = np.random.default_rng(params['seed']+seed_offset+length)
        keys = {}
        records,sims,valid = [],[],[]
        for meta,error,count in effects:
            total = error.sum(axis=0)
            point = float(1-total[0]/total[1]) if total[1] else None
            record = dict(meta,skill=point,paired_dates=count,nominal_blocks=len(error)//length,
                          block_days=length,draws=params['draws'],lo95=None,hi95=None)
            zone = (meta['cohort'],meta['fold'],len(error))
            if zone not in keys:
                keys[zone] = blocks(len(error),length,params['draws'],rng)
            trials = sampled_total(error,length,keys[zone])
            if point is not None and count>=10 and not np.any(trials[:,1]<=0):
                sims.append(1-trials[:,0]/trials[:,1])
                valid.append(record)
            records.append(record)
        if valid:
            results = np.column_stack(sims)
            center = np.asarray([r['skill'] for r in valid])
            sd = results.std(axis=0,ddof=1)
            standardized = np.divide(results-center,sd,out=np.zeros_like(results),where=sd>0)
            crit = np.quantile(np.max(abs(standardized),axis=1),.95)
            for row,sigma in zip(valid,sd,strict=True):
                row.update(lo95=float(row['skill']-crit*sigma),hi95=min(1.,float(row['skill']+crit*sigma)))
        output.extend(records)
    return output


def run():
    tick,cpu = perf_counter(),process_time()
    protocol,pin = sealed_scope(RULES)
    plan,_ = sealed_scope(PROTOCOL)
    past_issues = {r['day'] for r in table(V90/'V90_FRANCE_NO2_MATCHED_PREDICTIONS.csv')}
    past_issues.update(r['day'] for r in table(V91/'V91_FRESH_PREDICTIONS.csv'))
    forecast_rows, tail_rows, tail_details, values, support, provenance = [],[],[],[],[],[]
    delays,tail_effects = [],[]
    methods = [f'{name}_{d}' for d in DELAYS for name in FAMILIES]+['diurnal_climatology']
    for cname,cfg in protocol['cohorts'].items():
        readings,proof = archived_stations(cfg,plan)
        provenance.extend(dict(r,cohort=cname) for r in proof)
        for h in cfg['horizons']:
            times = {k:boundary(*v,h) for k,v in dict(fit=cfg['fit'],calibration=cfg['calibration'],**cfg['folds']).items()}
            if any((d+((9+h)//24)*DAY).date().isoformat() in past_issues or d.date().isoformat() in past_issues
                   for key in cfg['folds'] for d in times[key]):
                raise ValueError('Previously scored French dates in fresh validation')
            sets = {k:panel(readings,days,plan,h) for k,days in times.items()}
            passed = True
            for name,rows in sets.items():
                per_site = Counter(r['site'] for r in rows)
                unique = len({r['day'] for r in rows})
                floor = {'fit':160,'calibration':45}.get(name,40)
                passed &= (all(per_site[s]>=floor for s in cfg['sites']) and unique>=45)
                support.append(dict(cohort=cname,lead=h,split=name,rows=len(rows),dates=unique,
                                    min_station_dates=min(per_site.get(s,0) for s in cfg['sites']),calendar_size=len(times[name])))
            if not passed:
                continue
            train,cal = sets['fit'],sets['calibration']
            test = [r for fold in cfg['folds'] for r in sets[fold]]
            with threadpool_limits(limits=1):
                climate = sweep(train,cal+test,tuple(cfg['sites']))
                if h==6:
                    tail_predictions(train,cal,test,tuple(cfg['sites']),climate)
            for fold in cfg['folds']:
                rows = sets[fold]
                forecast_rows.extend(dict(cohort=cname,lead=h,fold=fold,method=m,**score(rows,m,'regional_180')) for m in methods)
                values.extend(dict(cohort=cname,lead=h,fold=fold,site=r['site'],day=r['day'],y=r['y'],
                                   **{m:r[m] for m in methods}) for r in rows)
                if cname=='primary':
                    for better,other in ((0,60),(60,120),(120,180),(0,180),(60,180)):
                        a,b = f'regional_{better}',f'regional_{other}'
                        array,n = effect(rows,boundary(*cfg['folds'][fold],1),a,b,'MSE',False)
                        delays.append((dict(cohort=cname,lead=h,fold=fold,candidate=a,baseline=b,loss='MSE'),array,n))
                if h==6:
                    for method in TAIL:
                        for group in ('all','FR21038') if cname=='fr21038' else ('all',):
                            matched = rows if group=='all' else [r for r in rows if r['site']==group]
                            tail_rows.append(dict(cohort=cname,fold=fold,group=group,lead=h,method=method,**tail_score(matched,method)))
                        if method in ('weighted','huber'):
                            for loss,high in (('MSE',False),('MAE',True)):
                                a,n = effect(rows,times[fold],method,'ridge',loss,high)
                                tail_effects.append((dict(cohort=cname,fold=fold,lead=h,candidate=method,baseline='ridge',
                                                          loss='High MAE' if high else 'MSE'),a,n))
                    tail_details.extend(dict(cohort=cname,fold=fold,site=r['site'],day=r['day'],y=r['y'],p90=r['p90'],
                                             high=r['high'],risk=r['risk'],onset=r['onset'],issue_high=r['issue_high_label'],
                                             **{k:r[k] for m in TAIL for k in (m,m+'_lo',m+'_hi',m+'_prob',m+'_alert')})
                                        for r in rows)
    atomically(OUT/'V92_SUPPORT.json',dict(scope_sha256=pin,source=provenance,masks=support))
    if not values or not delays or not tail_rows:
        raise ValueError('No scientifically admitted support for complete V9.2 execution')
    uncertainty = simultaneous(delays,protocol['uncertainty'],0)
    interval_tail = simultaneous(tail_effects,protocol['uncertainty'],300)
    admitted = {}
    for lead in protocol['cohorts']['primary']['horizons']:
        candidates = []
        for d in (0,60,120):
            pairs = [r for r in uncertainty if r['lead']==lead and r['candidate']==f'regional_{d}'
                     and r['baseline']=='regional_180']
            if len(pairs)==6 and all(r['skill']>=.05 and r['lo95'] is not None and r['lo95']>0 for r in pairs):
                candidates.append(d)
        admitted[lead]=max(candidates,default=None)
    for name,dataset in (('METRICS',forecast_rows),('PREDICTIONS',values),('LATENCY_UNCERTAINTY',uncertainty),
                         ('TAIL_METRICS',tail_rows),('TAIL_PREDICTIONS',tail_details),('TAIL_UNCERTAINTY',interval_tail)):
        write_csv(OUT/f'V92_{name}.csv',dataset)
    wall,used = perf_counter()-tick,process_time()-cpu
    limits = protocol['limits']
    if wall>limits['max_wall_seconds'] or used>limits['max_cpu_seconds']:
        raise ValueError('V9.2 research runtime exceeded sealed limit')
    tail_pass = {}
    for name,cfg in protocol['cohorts'].items():
        for method in TAIL[1:]:
            satisfies = True
            for fold in cfg['folds']:
                metrics = {r['method']:r for r in tail_rows if r['cohort']==name and r['fold']==fold and r['group']=='all'}
                if method not in metrics:
                    satisfies = False
                    continue
                c,b = metrics[method],metrics['ridge']
                pair = [r for r in interval_tail if r['cohort']==name and r['fold']==fold
                        and r['candidate']==method and r['loss']=='High MAE']
                satisfies &= (len(pair)==3 and all(r['skill']>=.05 and r['lo95'] is not None and r['lo95']>0 for r in pair)
                              and c['ordinary_rmse']<=b['ordinary_rmse']*1.02 and c['rmse']<=b['rmse']*1.02
                              and c['onset_fpr']<=b['onset_fpr']+.02 and c['high_coverage']>=b['high_coverage']-.05
                              and c['avg_interval_width']<=b['avg_interval_width']*1.10)
            tail_pass[f'{name}_{method}']=bool(satisfies)
    status = dict(scope_sha256=pin,rows=len(values),metric_rows=len(forecast_rows),latency_interval_rows=len(uncertainty),
                  tail_rows=len(tail_details),tail_metric_rows=len(tail_rows),tail_interval_rows=len(interval_tail),
                  largest_supported_simulated_delay_mins=admitted,tail_promotions=tail_pass,cpu_seconds=used,wall_seconds=wall,
                  research_acquisition_requests=0,openaq_requests=0,protected_target_access=0)
    atomically(OUT/'V92_EXECUTION.json',status)
    return status


if __name__=='__main__':
    print(run())
