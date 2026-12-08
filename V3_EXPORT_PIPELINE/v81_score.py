"""Run the sealed lightweight gas benchmark with matched ablations and paired uncertainty."""

from collections import defaultdict
import csv
import gzip
import json
from datetime import datetime, timedelta
from statistics import mean
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v78_roster import write_csv
from .v79_fusion import apply_calibration
from .v81_panel import OUT, SCORED, SCORE_PROTOCOL, build, masks
from .v81_acquire import state

DESIGN=OUT/'V81_EVALUATION_DESIGN.json'
PRIMARY=('raw','persistence','climatology','history_ridge','regional_ridge','fixed','history_correction')


def specification(species,panel):
    ext='mos' if species=='NO2' else 'raw'
    methods=(*PRIMARY,'mos') if ext=='mos' else PRIMARY
    required=('raw','history_ridge','regional_ridge','fixed')+ (('mos',) if ext=='mos' else ())
    contrasts=[('history_correction',m) for m in required]
    if panel!='primary':
        alternative=panel+'_correction'
        methods+=alternative,
        contrasts.extend((alternative,m) for m in (*required,'history_correction'))
    elif species=='NO2':
        contrasts.extend(('fixed',m) for m in required if m!='fixed')
    return methods,contrasts,ext


def features(row,name,external,panel):
    past=row['history']; timing=row['timing']
    local=(*past,past[0]-past[2],past[0]-past[3],*timing)
    if name=='history_ridge':
        return local
    regional=(*local,row['peer'],row['peer_count'],past[0]-row['peer'])
    if name=='regional_ridge':
        return regional
    chemistry=(*regional,row[external],past[0]-row[external],row['raw']-row[external])
    if name=='weather_correction' and panel=='weather':
        boundary,vent,speed,u,v,temp,rh,solar,rain,pressure=row['weather']
        return (*chemistry,np.log1p(max(0,boundary)),np.log1p(max(0,vent)),speed,u,v,temp,rh,solar,
                np.log1p(rain),pressure,past[0]/max(boundary,40),temp*rh/100)
    if name=='ozone_correction' and panel=='ozone':
        ozone=row['ozone']
        return (*chemistry,*ozone,ozone[0]-ozone[2],past[0]/46.0055+ozone[0]/47.9982)
    return chemistry


def fit_models(rows,methods,external,panel,alpha):
    models={}
    norm=defaultdict(list)
    concentrations=defaultdict(list)
    for r in rows:
        norm[r['site'],r['timing'][0]].append(r['y'])
        concentrations[r['site']].append(r['y'])
    y=np.asarray([r['y'] for r in rows])
    clip=float(np.quantile(abs(y-np.asarray([r[external] for r in rows])),.90))
    for m in methods:
        if m.endswith(('_ridge','_correction')):
            x=[features(r,m,external,panel) for r in rows]
            target=y-np.asarray([r[external] for r in rows]) if m.endswith('_correction') else y
            models[m]=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,target)
    normals={(s,d):mean(v) for (s,d),v in norm.items() if len(v)>=10}
    fallback={s:mean(v) for s,v in concentrations.items()}
    thresholds={s:float(np.quantile(v,.90)) for s,v in concentrations.items()}
    return models,normals,fallback,thresholds,float(y.mean()),float(np.quantile(y,.90)),clip


def predict(rows,params,external,panel,amount):
    models,norms,local,thresholds,overall,threshold,clip=params
    network={m:estimator.predict([features(r,m,external,panel) for r in rows]) for m,estimator in models.items()}
    out=[]
    for i,r in enumerate(rows):
        p={k:r[k] for k in ('issue','site','zone','lead','y','alternate','raw')}
        if external=='mos':
            p['mos']=r['mos']
        p.update(persistence=r['history'][0],climatology=norms.get((r['site'],r['timing'][0]),local.get(r['site'],overall)),
                 pm_threshold=thresholds.get(r['site'],threshold))
        for m,v in network.items():
            p[m]=float(r[external]+amount*np.clip(v[i],-clip,clip) if m.endswith('_correction') else v[i])
        p['fixed']=mean([r['raw'],r['mos'],p['regional_ridge']]) if external=='mos' else mean([r['raw'],p['regional_ridge']])
        out.append(p)
    return out


def calibration(rows,methods):
    bank={}
    for m in methods:
        p=np.asarray([r[m] for r in rows]); d=np.asarray([r['y']-r[m] for r in rows])
        cut=float(np.quantile(p,.75))
        bank[m]=(cut,np.sort(d),(np.sort(d[p<cut]),np.sort(d[p>=cut])))
    return bank


def metrics(rows,method,external):
    y=np.asarray([r['y'] for r in rows]); p=np.asarray([r[method] for r in rows]); e=p-y
    codes=np.asarray([r['site'] for r in rows]); within_y=y.copy(); within_e=e.copy()
    for site in set(codes):
        selected=codes==site
        within_y[selected]-=np.mean(y[selected]); within_e[selected]-=np.mean(e[selected])
    events=np.asarray([r['y']>=r['pm_threshold'] for r in rows])
    lower=np.asarray([r[method+'_lo'] for r in rows]); upper=np.asarray([r[method+'_hi'] for r in rows])
    prob=np.asarray([r[method+'_prob'] for r in rows]); coverage=(lower<=y)&(upper>=y)
    yvar=np.var(y); avar=np.mean(within_y**2); mse=np.mean(e**2)
    ref=np.mean([(r[external]-r['y'])**2 for r in rows]); alerts=prob>=.5
    p90=np.asarray([r[method+'_p90'] for r in rows]); dq=y-p90
    rate=np.mean(events)
    return dict(rows=len(rows),origins=len({r['issue'] for r in rows}),sites=len(set(codes)),MAE=float(np.mean(abs(e))),
                RMSE=float(np.sqrt(mse)),bias=float(e.mean()),pooled_R2=float(1-mse/yvar) if yvar>0 else None,
                temporal_anomaly_R2=float(1-np.mean(within_e**2)/avar) if avar>0 else None,
                baseline=external,skill=float(1-mse/ref) if ref>0 else None,high_events=int(events.sum()),
                high_origins=len({r['issue'] for r,hi in zip(rows,events,strict=True) if hi}),
                peak_MAE=float(np.mean(abs(e[events]))) if events.any() else None,
                peak_bias=float(np.mean(e[events])) if events.any() else None,
                interval_coverage=float(coverage.mean()),interval_width=float(np.mean(upper-lower)),
                high_coverage=float(coverage[events].mean()) if events.any() else None,
                AP=float(average_precision_score(events,prob)) if 0<rate<1 else None,
                Brier=float(np.mean((prob-events)**2)),CRPS=float(np.mean([r[method+'_crps'] for r in rows])),
                q90_pinball=float(np.mean(np.maximum(.9*dq,-.1*dq))),
                true_alert=int(np.sum(alerts&events)),false_alert=int(np.sum(alerts&~events)),
                precision=float(np.mean(events[alerts])) if alerts.any() else None,
                false_alarm_rate=float(np.mean(alerts[~events])) if (~events).any() else None)


def covariate_subsets(panel, rows):
    return rows if panel=='primary' else [r for r in rows if r[panel] is not None]


def calendar(bounds):
    start,end=map(datetime.fromisoformat,bounds)
    return [(start+timedelta(days=j)).date().isoformat() for j in range((end-start).days)]


def paired_family(series,plan,config,block):
    draws=config['draws']; rng=np.random.default_rng(config['seed']+block)
    points=[]; all_samples=[]; keys=[]
    for fold in SCORED:
        dates=calendar(plan['periods'][fold]); clock={d:i for i,d in enumerate(dates)}
        buffers=[]; selectors=[]
        for (species,lead,panel,phase),rows in series.items():
            if phase!=fold:
                continue
            methods,contrasts,_=specification(species,panel)
            offset=sum(a.shape[1] for a in buffers)
            error=np.zeros((len(dates),len(methods)))
            for r in rows:
                error[clock[r['issue']]]+=np.square([r[m]-r['y'] for m in methods])
            buffers.append(error)
            for left,right in contrasts:
                keys.append((species,lead,panel,fold,left,right))
                selectors.append((offset+methods.index(left),offset+methods.index(right)))
        if not selectors:
            continue
        e=np.column_stack(buffers); a,b=np.asarray(selectors).T
        total=e.sum(axis=0); points.extend(1-total[a]/total[b]); n=len(dates)
        simulations=np.empty((draws,len(a)))
        for start in range(0,draws,1000):
            k=min(1000,draws-start)
            starts=rng.integers(0,n,(k,(n+block-1)//block,1))
            ix=((starts+np.arange(block))%n).reshape(k,-1)[:,:n]
            w=np.zeros((k,n)); np.add.at(w,(np.arange(k)[:,None],ix),1)
            sq=w@e
            if np.any(sq[:,b]<=0):
                raise ValueError('Inadequate paired block support')
            simulations[start:start+k]=1-sq[:,a]/sq[:,b]
        all_samples.append(simulations)
    if not keys:
        return []
    p=np.asarray(points); sim=np.column_stack(all_samples); sigma=sim.std(axis=0,ddof=1)
    z=np.divide(sim-p,sigma,where=sigma>0,out=np.zeros_like(sim)); critical=np.quantile(np.max(abs(z),axis=1),.95)
    return [dict(species=s,lead=h,panel=panel,fold=f,candidate=a,control=b,block_days=block,draws=draws,
                 point=float(x),simultaneous_lo=float(x-critical*sigma[i]),simultaneous_hi=float(x+critical*sigma[i]))
            for i,((s,h,panel,f,a,b),x) in enumerate(zip(keys,p,strict=True))]


def seam_score(rows,method,reference):
    eligible=[r for r in rows if r['alternate'] is not None]
    return dict(n=len(eligible),**{label:1-mean((r[method]-r[k])**2 for r in eligible)/mean((r[reference]-r[k])**2 for r in eligible)
                                   for label,k in (('preceding','y'),('following','alternate'))}) if eligible else None


def register():
    plan,budget=state()
    design,dpin=sealed_scope(DESIGN)
    view=OUT/'V81_PREFLIGHT.json'
    report=json.loads(view.read_bytes())
    if SCORE_PROTOCOL.exists() or report['scope_sha256']!=budget.pin or not report['active_panels']:
        raise ValueError('No qualified novel panel or protocol already sealed')
    seal=dict(scope_sha256=budget.pin,preflight_sha256=digest(view),design_sha256=dpin,
              coverage_sha256=digest(OUT/'V81_MATCHED_COVERAGE.csv'),active_panels=report['active_panels'],design=design)
    atomically(SCORE_PROTOCOL,seal)
    SCORE_PROTOCOL.with_suffix('.sha256').write_text(digest(SCORE_PROTOCOL)+'\n','ascii')


def run():
    start=perf_counter(); plan,budget=state(); execution=OUT/'V81_EXECUTION.json'
    registered,pin=sealed_scope(SCORE_PROTOCOL)
    if execution.exists() or registered['scope_sha256']!=budget.pin or digest(OUT/'V81_PREFLIGHT.json')!=registered['preflight_sha256']:
        raise ValueError('Benchmark has already run or its upstream seal differs')
    design=registered['design']; choices=design['components']; panels,lineage=build(plan,budget,True)
    preflight=json.loads((OUT/'V81_PREFLIGHT.json').read_bytes())
    if any(lineage[k]!=preflight[k] for k in lineage):
        raise ValueError('Input receipts or station lineage changed after the mask gate')
    _,admitted=masks(panels,plan)
    if admitted!=registered['active_panels']:
        raise ValueError('Numeric matched panel disagrees with metadata screen')
    all_scores=[]; geo=[]; shift=[]; predictions=[]; series={}
    with threadpool_limits(limits=2):
        for key,zones in admitted.items():
            species,h,panel=key.split(':'); lead=int(h); methods,contrasts,external=specification(species,panel)
            roster=set(zones['north']+zones['south'])
            available={f:covariate_subsets(panel,[r for r in panels[species,f,lead] if r['site'] in roster]) for f in plan['periods']}
            for zone in ('all','north','south'):
                train=[r for r in available['fit'] if zone in ('all',r['zone'])]
                cal=[r for r in available['calibrate'] if zone in ('all',r['zone'])]
                chosen=fit_models(train,methods,external,panel,choices['Ridge_alpha'])
                amount=choices['correction_shrinkage']
                bank=calibration(predict(cal,chosen,external,panel,amount),methods)
                for fold in SCORED:
                    test=[r for r in available[fold] if zone=='all' or r['zone']!=zone]
                    cases=predict(test,chosen,external,panel,amount)
                    apply_calibration(cases,bank)
                    status=dict(species=species,lead=lead,panel=panel,fold=fold)
                    if zone=='all':
                        series[species,lead,panel,fold]=cases
                        labels={'all':cases,**{s:[r for r in cases if r['site']==s] for s in sorted(roster)}}
                        for m in methods:
                            all_scores.extend(dict(**status,method=m,group=g,**metrics(recs,m,external)) for g,recs in labels.items())
                        for a,b in contrasts:
                            rates=seam_score(cases,a,b)
                            if rates:
                                shift.append(dict(**status,candidate=a,control=b,**rates))
                    else:
                        geo.extend(dict(**status,fit_zone=zone,test_zone='south' if zone=='north' else 'north',method=m,
                                        **metrics(cases,m,external)) for m in methods)
                    predictions.extend(dict(**status,fit_zone=zone,**{k:v for k,v in r.items() if k!='lead'}) for r in cases)
        intervals=[]
        for block in design['uncertainty']['block_days']:
            intervals.extend(paired_family(series,plan,design['uncertainty'],block))
    for name,rows in [('V81_METRICS.csv',all_scores),('V81_GEOGRAPHY.csv',geo),('V81_PAIRED_UNCERTAINTY.csv',intervals),
                      ('V81_CLOCK_SENSITIVITY.csv',shift)]:
        if rows:
            write_csv(OUT/name,rows)
    fields=list(dict.fromkeys(k for row in predictions for k in row))
    with gzip.open(OUT/'V81_MATCHED_PREDICTIONS.csv.gz','wt',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(predictions)
    outcome=dict(protocol_sha256=pin,scoring_seconds=perf_counter()-start,metric_rows=len(all_scores),intervals=len(intervals),
                 transfer_rows=len(geo),prediction_rows=len(predictions),fixed_training=True,archived_tier_only=True)
    atomically(execution,outcome); print(json.dumps(outcome))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--register',action='store_true')
    if p.parse_args().register:
        register()
    else:
        run()
