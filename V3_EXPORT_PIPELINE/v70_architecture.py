"""Small fixed spatial learners and masked state-space replay for V7.0."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
import json
from math import hypot
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .contract import digest
from .v6_observation_evidence import cache_index
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v67_short import design, merge, panel, scale, score, serial
from .v68_transport import offset
from .v69_network import add_context, extra_point, gzip_csv, histories
from .v70_sources import CAL_END, FIT_END, HALF, STOP, TARGETS, CACHE, OUT, aod_parse, monitors, protocol

LEADS=(1,3,6)
BASE='regional_pm'
ARMS=('masked_pm','pca_pm','gp_pm','state_pm','graph_pm','travel_pm')


def dates():
    start=datetime(2018,1,1,tzinfo=UTC)
    return [start+k*HOUR for k in range(int((STOP-start)/HOUR))]


def split(data,lead,extra=0):
    rows=[r for r in data if r['lead']==lead]; delta=extra*HOUR
    return ([r for r in rows if r['terminal']+delta<FIT_END],
            [r for r in rows if FIT_END<=r['issue'] and r['terminal']+delta<CAL_END],
            [r for r in rows if CAL_END<=r['issue'] and r['terminal']+delta<=STOP])


def paired(data,a,b,family):
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(3))); out=np.zeros((2500,3)); rng=np.random.default_rng(7007)
    for r,x,y in zip(data,a,b,strict=True):
        t=r['issue']; groups[t.month][(t.day-1)//7]+=(x,y,1.)
    counts=[]; total=np.zeros(3)
    for m in sorted(groups):
        v=np.array([groups[m][k] for k in sorted(groups[m])]); total+=v.sum(0); counts.extend(v[:,2]);
        out+=v[rng.integers(len(v),size=(len(out),len(v)))].sum(1)
    if not total[1]:return dict(skill=None,lower=None,upper=None,blocks=len(counts),effective_weight_blocks=None)
    ends=np.quantile(1-out[:,0]/out[:,1],[.05/(2*family),1-.05/(2*family)]) if np.all(out[:,1]>0) else (np.nan,np.nan)
    return dict(skill=float(1-total[0]/total[1]),lower=float(ends[0]) if np.isfinite(ends[0]) else None,
                upper=float(ends[1]) if np.isfinite(ends[1]) else None,blocks=len(counts),effective_weight_blocks=float(sum(counts)**2/np.dot(counts,counts)))


def station_scope(obs):
    ids=[]; coverage=[]
    for site,series in sorted(obs.items()):
        a=sum(t<FIT_END for t in series); b=sum(CAL_END<t<=HALF for t in series); c=sum(HALF<t<=STOP for t in series); approved=min(a,b,c)>=1000
        if site in TARGETS and not approved: raise ValueError(f'Frozen target support failed at {site}: {(a,b,c)}')
        if approved: ids.append(site)
        coverage.append(dict(site=site,fit_hours=a,dev_h1=b,dev_h2=c,active=approved,is_target=site in TARGETS))
    if len(ids)<4: raise ValueError('Regional geometry support failed')
    return ids,coverage


def season_hour(obs,ids):
    result={};
    for s in ids:
        x=obs[s]; result[s]=np.array([np.mean([v for t,v in x.items() if t<FIT_END and t.hour==h]) for h in range(24)])
    return result


def state_model(obs,ids,mean,issues):
    array=np.array([[obs[s].get(t,np.nan)-mean[s][t.hour] for s in ids] for t in issues if t<FIT_END]); complete=np.isfinite(array).all(1)
    pair=complete[1:]&complete[:-1]
    if sum(pair)<200: raise ValueError('Insufficient complete pairs for registered state-space model')
    a,b=array[:-1][pair],array[1:][pair]; A=Ridge(alpha=25,fit_intercept=False).fit(a,b).coef_
    A*=min(1.,.98/max(abs(np.linalg.eigvals(A))))
    Q=np.cov((b-a@A.T).T)+.1*np.eye(len(ids)); P=np.cov(array[complete].T)+.1*np.eye(len(ids)); R=.05*np.diag(P)+.01
    return A,Q,P,R,int(sum(pair))


def filter_step(x,pred,A,Q,R,values):
    x=A@x; pred=A@pred@A.T+Q; active=np.flatnonzero(np.isfinite(values))
    if active.size:
        cross=pred[:,active]; mat=pred[np.ix_(active,active)]+np.diag(R[active]); K=np.linalg.solve(mat,cross.T).T
        x=x+K@(values[active]-x[active]); pred=pred-K@cross.T
    return x,pred


def dynamic_points(obs,ids,mean,issues,state):
    A,Q,P,R,_=state; powers={h:np.linalg.matrix_power(A,h+1) for h in range(8)}; result={}
    for i in issues:
        v=np.zeros(len(ids)); cov=P
        for j in range(6,0,-1):
            t=i-j*HOUR; reading=np.array([obs[s].get(t,np.nan)-mean[s][t.hour] for s in ids])
            v,cov=filter_step(v,cov,A,Q,R,reading)
        for h in powers:
            vals=powers[h]@v
            for k,s in enumerate(ids):result[i,s,h]=max(0.,float(vals[k]+mean[s][(i+h*HOUR).hour]))
    return result


def regional_inputs(row,past,obs,ids,means,geometry,kernel):
    s=row['site']; tr=row['issue']; present=past[tr]; cut=row['cutoff']; recent=[]; masks=[]; geo=[]; history_j=[]; aligned=[]
    for p in ids:
        v=present.get(p); exist=v is not None and s!=p; masks.append(float(exist))
        value=v[0]-means[p][(cut-int(v[6])*HOUR).hour] if exist else 0.
        recent.append(value)
        if not exist: continue
        d=hypot(*offset(geometry[s],geometry[p])); history_j.append(ids.index(p)); geo.append((value,v[6],d))
        when=row['terminal']-timedelta(hours=d/18.)
        when=when.replace(minute=0,second=0,microsecond=0)
        if when<=cut and when in obs[p]: aligned.append((obs[p][when]-row['x'][0],1/max(d,1)))
    if geo:
        dat=np.asarray(geo); age=dat[:,1]; w=np.exp(-age/2.); count=len(geo)
        masked=(float(np.average(dat[:,0],weights=w)),float(count),float(age.mean()),*masks)
        k=kernel[ids.index(s),history_j]; kp=kernel[np.ix_(history_j,history_j)]+.15*np.eye(count)
        beta=np.linalg.solve(kp,k); gp=(float(beta@dat[:,0]),float(max(0.,1-beta@k)),float(count))
        radial=np.exp(-.5*(dat[:,2]/50)**2)*w; graph=(float(np.average(dat[:,0],weights=radial)),float(np.max(dat[:,0])),float(np.min(dat[:,0])),float(count),float(age.mean()))
    else:
        masked=(0.,0.,0.,*masks); gp=(0.,1.,0.); graph=(0.,0.,0.,0.,0.)
    guide=float(sum(x*w for x,w in aligned)/sum(w for _,w in aligned)) if aligned else 0.
    return dict(masked=masked,gp=gp,graph=graph,pca=recent,travel=(guide,len(aligned)))


def core_fit(fit,cal,test,ids,active,dynamic):
    all_rows=fit+cal+test; n=len(fit); a=extra_point(fit,all_rows,active,('regional',)); local=np.c_[design(all_rows,active),[r['x'][:7] for r in all_rows]]
    y=np.array([r['y'] for r in fit]); data={k:np.array([r[k] for r in all_rows]) for k in ('masked','gp','graph','pca','travel')}
    pca=PCA(n_components=2,svd_solver='full').fit(data['pca'][:n]); data['pca']=pca.transform(data['pca']); prediction={}
    for name,vector in data.items():
        if name=='travel':
            x=vector; baseline=np.array([r[BASE] for r in a]); z,q=scale(x[:n],x)
            value=baseline+Ridge(alpha=30).fit(z,y-baseline[:n]).predict(q)
        else:
            x=np.c_[local,vector]; z,q=scale(x[:n],x)
            if name=='graph':
                value=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=9,min_samples_leaf=80,l2_regularization=4,
                    early_stopping=False,random_state=7007).fit(z,y).predict(q)
            else: value=Ridge(alpha=15).fit(z,y).predict(q)
        prediction[name+'_pm']=np.maximum(0.,value)
    prediction['state_pm']=np.array([dynamic[r['issue'],r['site'],r['lead']] for r in a]); result=merge(a,prediction)
    m=n+len(cal); return result[:n],result[n:m],result[m:]


def optical(obs,data,past,km):
    assay=json.loads((OUT/'V70_AERONET_PROBE.json').read_bytes()); series={}; receipts=cache_index(CACHE/'aod')
    for r in assay['receipts']:
        if r['status']!='VERIFIED':continue
        body,_=receipts[r['sha256']]; assert digest(body)==r['sha256']; a,_=aod_parse(body.read_bytes(),r['year']); series.update(a)
    summaries=[]; values=[]
    for lead in LEADS:
        f,_,t=split([r for r in data if r['site']=='CHBO' and r['terminal'] in series],lead)
        nf=len({r['terminal'].date() for r in f}); nt=len({r['terminal'].date() for r in t}); passed=nf>=100 and nt>=60 and all(any((r['issue']<HALF)==h for r in t) for h in (False,True))
        summaries.append(dict(lead=lead,train_days=nf,development_days=nt,run=passed,deployable=False))
        if passed:
            a,b=([dict(r,optical=(series[r['terminal']],*r['regional'])) for r in add_context(x,past,km)] for x in (f,t))
            test=extra_point(a,b,['CHBO'],('regional','optical')); p=paired(test,[(r['optical_pm']-r['y'])**2 for r in test],[(r[BASE]-r['y'])**2 for r in test],3)
            values.append(dict(lead=lead,cases=len(test),deployable=False,**p))
    if values:write_csv(OUT/'V70_PRIVILEGED_OPTICAL_RESULTS.csv',values)
    write_csv(OUT/'V70_OPTICAL_SUPPORT_GATE.csv',summaries)


def prepare():
    obs,geometry,_=monitors(); ids,coverage=station_scope(obs); obs={s:obs[s] for s in ids}; geo={s:geometry[s] for s in ids};
    schedule=dates(); past,km=histories(obs,schedule,geo); data=[r for r in panel(obs,schedule,1) if r['site'] in TARGETS and r['lead'] in LEADS];
    return obs,ids,coverage,schedule,past,km,data,geo


def run():
    protocol(); start=perf_counter(); obs,ids,coverage,schedule,past,km,data,geo=prepare(); means=season_hour(obs,ids)
    kernel=np.exp(-.5*np.array([[0 if p==q else km[p,q] for q in ids] for p in ids])**2/50**2)
    state=state_model(obs,ids,means,schedule); dyn=dynamic_points(obs,ids,means,schedule,state)
    metrics=[]; uncertainty=[]; predicted=[]; calpred=[]
    with threadpool_limits(limits=2):
        for h in LEADS:
            fit,cal,test=split(data,h); threshold={s:float(np.quantile([r['y'] for r in fit if r['site']==s],.9)) for s in TARGETS}
            chunks=[add_context(x,past,km,threshold) for x in (fit,cal,test)]
            parts=[[dict(r,**regional_inputs(r,past,obs,ids,means,geo,kernel)) for r in x] for x in chunks]
            _,validation,rows=core_fit(*parts,ids,list(TARGETS),dyn); predicted.extend(rows); calpred.extend(validation)
            for label,v in [('all',rows),('H1',[r for r in rows if r['issue']<HALF]),('H2',[r for r in rows if r['issue']>=HALF])]:
                for method in ('damped','ar','ar_peer',BASE,*ARMS):
                    metrics.append(dict(lead=h,fold=label,method=method,**score(v,method,BASE)))
                    if method in ARMS:
                        ci=paired(v,[(r[method]-r['y'])**2 for r in v],[(r[BASE]-r['y'])**2 for r in v],18)
                        uncertainty.append(dict(lead=h,fold=label,candidate=method,reference=BASE,**ci))
        optical(obs,data,past,km)
    for name,v in [('STATION_SUPPORT',coverage),('ARCHITECTURE_RESULTS',metrics),('ARCHITECTURE_UNCERTAINTY',uncertainty)]:write_csv(OUT/f'V70_{name}.csv',v)
    gzip_csv(OUT/'V70_ARCHITECTURE_PREDICTIONS.csv.gz',serial(predicted)); gzip_csv(CACHE/'calibration_predictions.csv.gz',serial(calpred))
    receipt=dict(seconds=perf_counter()-start,matched=len(predicted),active_stations=ids,complete_fit_transition_pairs=state[-1],protected_targets_opened=False)
    write_json(OUT/'V70_ARCHITECTURE_EXECUTION.json',receipt); print(json.dumps(receipt),flush=True)
    return obs,data,past,km,dyn


if __name__=='__main__': run()
