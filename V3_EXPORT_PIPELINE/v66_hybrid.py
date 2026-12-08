"""Train small conditional fusions on 2022 and assess original 2023 issues."""

import json
from math import hypot, log1p
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .contract import digest, utc
from .v6_surface_pilot import write_csv, write_json
from .v6_uk_benchmark import records
from .v66_common import HOURS, OUT, calendar, scope
from .v66_history import METHODS, aurn, build_panel, forecast, interval, point_tables


MODELS=['raw_gefs','residual_chem','conditional_residual','constant_blend','adaptive_blend','mixing_blend']
SPEC=OUT/'UK_HYBRID_HEAD_PROTOCOL.json'


def features(rows, use_rain):
    return np.asarray([[hypot(r['u'],r['v']),log1p(r['pblh']),float(r['v']>abs(r['u'])),
                        *([float(r['rain']*3600>.1)] if use_rain else [])] for r in rows])


def convex(contrast,residual,prior=0.,alpha=0.):
    return float(np.clip((contrast@residual+alpha*prior)/(contrast@contrast+alpha),0,1)) if contrast@contrast+alpha else prior


def blend(train,test,use_rain):
    base=np.array([r['best_history'] for r in train]); estimate=np.array([r['best_history'] for r in test]);
    y=np.array([r['pm25'] for r in train])-base; chem=np.array([r['raw_gefs'] for r in train])-base
    new=np.array([r['raw_gefs'] for r in test])-estimate
    train_w=features(train,use_rain); test_w=features(test,use_rain)
    cent=train_w.mean(0); sd=np.maximum(train_w.std(0),1e-6)
    w=(train_w-cent)/sd; z=(test_w-cent)/sd
    scaling=max(float(chem.std()),1.); x=(chem-chem.mean())/scaling; v=(new-chem.mean())/scaling
    slope=convex(chem,y)
    linear=Ridge(alpha=30).fit(x[:,None],y).predict(v[:,None])
    pair=lambda p,q: np.c_[p,q,p[:,None]*q]
    conditional=Ridge(alpha=30).fit(pair(x,w),y).predict(pair(v,z))
    a=np.c_[np.ones(len(w)),w]; b=np.c_[np.ones(len(z)),z]
    base_logit=np.log(np.clip(slope,.02,.98)/np.clip(1-slope,.02,.98))
    prior=np.r_[base_logit,np.zeros(w.shape[1])]
    def objective(theta):
        err=chem*expit(a@theta)-y
        return float(np.mean(err**2)/max(float(np.mean(y**2)),1.)+2*np.sum((theta-prior)**2))
    fit=minimize(objective,prior,method='L-BFGS-B',bounds=[(-6,6)]+[(-2,2)]*w.shape[1])
    if not fit.success and not np.isfinite(fit.fun):
        raise ValueError('Conditional weight fit failed')
    threshold=float(np.median(train_w[:,1])); weak=train_w[:,1]<=threshold; wt=test_w[:,1]<=threshold
    weight=np.where(wt,convex(chem[weak],y[weak],slope,30),convex(chem[~weak],y[~weak],slope,30))
    corrections=(linear,conditional,slope*new,expit(b@fit.x)*new,weight*new)
    out=[]
    for i,r in enumerate(test):
        row=dict({k:v for k,v in r.items() if k!='x'},fold='2023',weak_pbl=int(wt[i]),south_sector=int(r['v']>abs(r['u'])))
        for k,q in zip(MODELS[1:],corrections,strict=True):
            row[k]=float(max(0.,estimate[i]+q[i]))
        out.append(row)
    return out,dict(constant_weight=slope,weak_pbl_log_threshold=threshold,adaptive_converged=bool(fit.success),rain_interactions=use_rain)


def run():
    start=perf_counter(); spec=scope()
    if digest(SPEC)!=SPEC.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Hybrid protocol changed')
    issued=json.loads((OUT/'UK_ISSUED_WEATHER_RECEIPTS.json').read_bytes())
    weather={(utc(r['issue']),s):values for r in issued if 'values' in r for s,values in r['values'].items()}
    chemistry={(utc(r['issue']),r['site'],int(r['lead'])):float(r['raw_gefs']) for r in records(OUT/'UK_HYBRID_CHEMISTRY_POINTS.csv')}
    obs=aurn(); sites=sorted(obs)
    dense=build_panel(obs,calendar([2022],range(1,13),*spec['uk']['issue_days']))
    data=build_panel(obs,sorted({i for i,_,_ in chemistry}))
    anchors=[]
    for r in data:
        i=utc(r['issue_utc']); site=r['site']; key=(i,site,r['lead'])
        if key in chemistry and (i,site) in weather:
            anchors.append(dict(r,raw_gefs=chemistry[key],**weather[i,site]))
    train=[r for r in anchors if r['year']==2022 and utc(r['target_end_utc']).year==2022]
    test=[r for r in anchors if r['year']==2023]
    support=[dict(origins=len({r['issue_utc'] for r in s}),months=len({r['month'] for r in s}),rows=len(s)) for s in (train,test)]
    if support[0]['origins']<15 or support[0]['months']<8 or support[1]['origins']<18 or support[1]['months']<10:
        write_json(OUT/'UK_HYBRID_EXECUTION.json',dict(status='SUPPORT_GATE_FAILED',support=support,wall_seconds=perf_counter()-start))
        return
    use_rain=all('rain' in r for r in anchors)
    out=[]; selections=[]; fits=[]
    with threadpool_limits(limits=2):
        for h in HOURS:
            broad=[r for r in dense if r['lead']==h]; a=[r for r in train if r['lead']==h]; v=[r for r in test if r['lead']==h]
            cut='2022-10-01T00:00:00+00:00'
            pre=[r for r in broad if r['target_end_utc']<=cut]; selection=[r for r in broad if r['issue_utc']>=cut]
            pred=forecast(pre,selection,sites,METHODS)
            error={model:float(np.mean([(r[model]-r['pm25'])**2 for r in pred])) for model in METHODS if model!='climatology'}
            selected=min(error,key=error.get)
            selections.append(dict(lead=h,selected=selected,training_only_mse=error))
            controls=list(dict.fromkeys(['climatology','damped','v65_ar',selected]))
            recovered=[]
            for quarter in range(4):
                group=[r for r in a if (r['month']-1)//3==quarter]
                baseline=[r for r in broad if (r['month']-1)//3!=quarter and (utc(r['target_end_utc']).month-1)//3!=quarter]
                if group:
                    recovered.extend(forecast(baseline,group,sites,controls))
            hist=forecast(broad,v,sites,controls)
            future=[dict(r,best_history=r[selected]) for r in hist]
            candidates,params=blend([dict(r,best_history=r[selected]) for r in recovered],future,use_rain)
            out.extend(candidates); fits.append(dict(lead=h,best_history=selected,**params))
    all_models=['climatology','damped','v65_ar','best_history',*MODELS]
    # Candidate-specific history columns are only internal. Preserve common column structure across leads.
    keys={'issue_utc','site','lead','year','month','season','pm25','target_end_utc','issue_cutoff','fold',
          'pblh','rain','u','v','weak_pbl','south_sector',*all_models}
    out=[{k:r.get(k) for k in sorted(keys)} for r in out]
    pairs=[dict(lead=h,**interval([r for r in out if h in ('all',r['lead'])],model,ref,'early'))
        for h in ('all',*HOURS) for model in MODELS for ref in ('best_history','damped','v65_ar')]
    diagnostics=[]
    for h in HOURS:
        cohort=[r for r in out if r['lead']==h]
        cutoff=float(np.quantile([r['pm25'] for r in train if r['lead']==h],.9))
        conditions={'south_sector':lambda r:r['south_sector']==1,'other_wind':lambda r:r['south_sector']==0,
                    'shallow_pbl':lambda r:r['weak_pbl']==1,'deep_pbl':lambda r:r['weak_pbl']==0,
                    'high_concentration':lambda r:r['pm25']>=cutoff,'other_concentration':lambda r:r['pm25']<cutoff}
        if use_rain:
            conditions.update(wet=lambda r:r['rain']*3600>.1,dry=lambda r:r['rain']*3600<=.1)
        for condition,predicate in conditions.items():
            group=[r for r in cohort if predicate(r)]
            if not group: continue
            for model in ('raw_gefs','best_history','conditional_residual','adaptive_blend'):
                y=np.asarray([x['pm25'] for x in group]); p=np.asarray([x[model] for x in group]);
                diagnostics.append(dict(lead=h,regime=condition,model=model,rows=len(group),origins=len({r['issue_utc'] for r in group}),
                    bias=float((p-y).mean()),rmse=float(np.sqrt(np.mean((p-y)**2))),target_mean=float(y.mean())))
    write_csv(OUT/'UK_HYBRID_PREDICTIONS.csv',out)
    write_csv(OUT/'UK_HYBRID_METRICS.csv',point_tables(out,all_models))
    write_csv(OUT/'UK_HYBRID_UNCERTAINTY.csv',pairs)
    write_csv(OUT/'UK_HYBRID_REGIME_ERRORS.csv',diagnostics)
    write_json(OUT/'UK_HYBRID_TRAINING_SELECTION.json',dict(history=selections,fit=fits))
    status=dict(status='COMPLETED_EXPLORATORY',support=support,rain_used=use_rain,wall_seconds=perf_counter()-start)
    write_json(OUT/'UK_HYBRID_EXECUTION.json',status)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    run()
