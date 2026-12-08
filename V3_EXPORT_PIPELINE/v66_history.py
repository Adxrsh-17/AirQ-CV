"""Rolling UK history ablations, latency and outage tests."""

from collections import defaultdict
from datetime import UTC, datetime, timedelta
import json
from math import sqrt
from time import perf_counter
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from .contract import digest, utc
from .v6_observation_evidence import OUT as V62, PM, cache_index
from .v6_recovery_sources import CACHE as V64_CACHE
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import CACHE as V63_CACHE, config
from .v6_uk_benchmark import SEASONS, read_defra_pm25
from .v65_uk_information import residual_ridge
from .v66_common import HOURS, OUT, calendar, scope

METHODS=['climatology','damped','v65_ar','multiscale','dynamics','neighbours','hgb','temporal_mlp']


def aurn():
    sources={r['url']:(p,r) for folder in (V62/'cache',V63_CACHE/'observations',V64_CACHE/'observations')
             for p,r in cache_index(folder).values()}
    data={}; evidence=[]
    for s in config()['sites']:
        site=s['id']; data[site]={}
        for y in (2022,2023):
            url=f'https://uk-air.defra.gov.uk/datastore/data_files/site_data/{site}_{y}.csv?v=1'
            path,receipt=sources[url]
            if digest(path)!=receipt['sha256']:
                raise ValueError('AURN observation body changed')
            year=datetime(y,1,1,tzinfo=UTC); next_year=datetime(y+1,1,1,tzinfo=UTC)
            ends={year+k*HOUR for k in range(1,int((next_year-year)/HOUR)+1)}
            (hours,_,_),_,_=read_defra_pm25(path.read_bytes(),s,ends)
            data[site].update({t:v[PM] for t,v in hours.items() if PM in v})
            evidence.append(dict(site=site,year=y,sha256=receipt['sha256'],url=url))
    write_csv(OUT/'UK_AURN_REUSED_RECEIPTS.csv',evidence)
    return data


def temporal_features(obs,issue,lag,phase=None,history_days=7):
    cutoff=issue-lag*HOUR
    values=np.array([obs.get(t,np.nan) if phase is None or int(t.timestamp()//3600)%4!=phase else np.nan
                     for j in range(history_days*24) for t in [cutoff-j*HOUR]])
    d=values.reshape((history_days,24)); six=values[:72].reshape((12,6))
    if ((np.isfinite(d).sum(axis=1)<18).any() or (np.isfinite(six).sum(axis=1)<4).any()):
        return None
    daily=np.nanmean(d,axis=1); short=np.nanmean(six,axis=1)
    return np.r_[daily[:3],short[0],daily[3:],np.zeros(7-history_days),
                 short[0]-short[1],short[0]-short[4],float(np.nanstd(d[0])),short[:4].max()-short[:4].min(),short]


def build_panel(data,issues,lag=3,censor=False,history_days=7):
    panel=[]
    for t in issues:
        features={s:a for i,(s,o) in enumerate(sorted(data.items()))
                  if (a:=temporal_features(o,t,lag,i%4 if censor else None,history_days)) is not None}
        total=sum(a[0] for a in features.values()); n=len(features)
        for s,a in features.items():
            peer=total-a[0]
            x=np.r_[a,peer/(n-1)-a[0] if n>1 else 0.,(n-1)/max(len(data)-1,1)]
            obs=data[s]
            for h in HOURS:
                end=t+h*HOUR
                target=[obs[stamp] for k in range(24) if (stamp:=end-k*HOUR) in obs]
                if len(target)>=18:
                    panel.append(dict(issue_utc=t.isoformat(),site=s,lead=h,year=t.year,month=t.month,season=SEASONS[t.month-1],
                                      pm25=float(np.mean(target)),target_end_utc=end.isoformat(),
                                      issue_cutoff=(t-lag*HOUR).isoformat(),x=x))
    return panel


def row_id(r):
    return (r['issue_utc'],r['site'],r['lead'])


def design(rows,sites):
    # Empty sites means location-free geographic transfer with a shared intercept.
    coords=[]
    for r in rows:
        time=utc(r['issue_utc']); start=datetime(time.year,1,1,tzinfo=UTC)
        phase=2*np.pi*((time-start)/(datetime(time.year+1,1,1,tzinfo=UTC)-start))
        static=[float(r['site']==s) for s in sites] if sites else [1.]
        coords.append([*static,np.sin(phase),np.cos(phase)])
    return np.asarray(coords)


def matrices(train,test,sites):
    a,b=design(train,sites),design(test,sites)
    x,v=(np.array([r['x'] for r in samples]) for samples in (train,test))
    y=np.array([r['pm25'] for r in train]); coefficients=np.linalg.lstsq(a,y,rcond=None)[0]
    return (a,b,x,v,y-a@coefficients,b@coefficients,a@coefficients)


def forecast(train,test,sites,methods):
    a,b,x,v,y,centre,base_train=matrices(train,test,sites)
    anom=x[:,0]-base_train
    beta=float(np.clip(anom@y/(anom@anom),0,1)) if anom@anom else 0.
    estimates={'climatology':centre,'damped':centre+beta*(v[:,0]-centre)}
    cols={'v65_ar':[0,1,2,3], 'multiscale':list(range(8)), 'dynamics':list(range(12)), 'neighbours':list(range(12))+[24,25]}
    for name,subset in cols.items():
        if name in methods:
            estimates[name]=centre+residual_ridge(a,b,y,x[:,subset],v[:,subset])
    if 'hgb' in methods:
        inputs=np.r_[np.arange(12),24,25] if sites else np.arange(12)
        hg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,min_samples_leaf=24,l2_regularization=2,
                                        early_stopping=False,random_state=6601)
        estimates['hgb']=centre+hg.fit(np.c_[a,x[:,inputs]],y).predict(np.c_[b,v[:,inputs]])
    if 'temporal_mlp' in methods:
        tr=np.c_[a,x[:,0:4],x[:,12:24]]; te=np.c_[b,v[:,0:4],v[:,12:24]]
        mean=tr.mean(0); sd=tr.std(0); sd[sd==0]=1
        scale=max(y.std(),1.)
        mlp=MLPRegressor(hidden_layer_sizes=(8,),max_iter=160,alpha=.05,random_state=6601,
                         learning_rate_init=.003,early_stopping=False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',ConvergenceWarning)
            mlp.fit((tr-mean)/sd,y/scale)
        estimates['temporal_mlp']=centre+scale*mlp.predict((te-mean)/sd)
    return [dict({k:v for k,v in r.items() if k!='x'},**{name:float(max(0.,estimates[name][i])) for name in methods})
            for i,r in enumerate(test)]


def interval(rows,candidate,reference,mode='daily'):
    groups=defaultdict(lambda:defaultdict(lambda:np.zeros(2)))
    for r in rows:
        t=utc(r['issue_utc'])
        stratum=(t.month,) if mode=='early' else (t.year,t.month)
        if mode=='early':
            stratum=(r['season'],); block=t.month
        else:
            block=(t.day-(3 if mode=='india' else 6))//7
        groups[stratum][block]+=[(r[candidate]-r['pm25'])**2,(r[reference]-r['pm25'])**2]
    rng=np.random.default_rng(6607)
    sim=np.zeros((4000,2)); total=np.zeros(2); n=0
    for j in sorted(groups):
        data=np.array([groups[j][k] for k in sorted(groups[j])]); n+=len(data)
        total+=data.sum(0)
        sim+=data[rng.integers(0,len(data),(4000,len(data)))].sum(1)
    lo,hi=np.quantile(1-sim[:,0]/sim[:,1],[.025,.975])
    return dict(candidate=candidate,reference=reference,skill=float(1-total[0]/total[1]),lower=float(lo),upper=float(hi),blocks=n)


def point_tables(rows,methods,ref='v65_ar'):
    result=[]
    for fold in ('all',*sorted({r['fold'] for r in rows})):
        for lead in ('all',*HOURS):
            s=[r for r in rows if fold in ('all',r['fold']) and lead in ('all',r['lead'])]
            if not s:
                continue
            y=np.array([r['pm25'] for r in s]); base=np.array([r['climatology'] for r in s]); control=np.array([r[ref] for r in s]); damp=np.array([r['damped'] for r in s])
            for method in methods:
                p=np.array([r[method] for r in s]); err=p-y; mse=float(np.mean(err**2))
                result.append(dict(fold=fold,lead=lead,method=method,n=len(s),origins=len({r['issue_utc'] for r in s}),
                    RMSE=sqrt(mse),MAE=float(np.mean(abs(err))),bias=float(err.mean()),R2=1-mse/float(y.var()),
                    anomaly_R2=1-mse/float((y-base).var()),skill_vs_ar=1-mse/float(np.mean((control-y)**2)),
                    skill_vs_damped=1-mse/float(np.mean((damp-y)**2))))
    return result


def split_sets(panel,fold):
    begin=fold['begin']+'T00:00:00+00:00'; stop=fold['stop']+'T00:00:00+00:00'
    train=[r for r in panel if r['target_end_utc']<=begin]
    test=[r for r in panel if begin<=r['issue_utc']<stop and r['target_end_utc']<=stop]
    return train,test


def run():
    start=perf_counter(); spec=scope()['uk']; data=aurn(); sites=sorted(data)
    dates=calendar((2022,2023),range(1,13),*spec['issue_days'])
    panels={str(lag):build_panel(data,dates,lag) for lag in spec['latencies_h']}
    panels['outage12']=build_panel(data,dates,15)
    panels['censor25']=build_panel(data,dates,3,True)
    primary=[]; stress=[]; support=[]
    with threadpool_limits(limits=2):
        for fold in spec['folds']:
            train, test=split_sets(panels['3'],fold)
            if len({r['issue_utc'] for r in test})<spec['minimum_pair_per_fold']:
                raise ValueError('UK evaluation temporal support too small')
            scenarios={k:split_sets(p,fold) for k,p in panels.items()}
            common=set.intersection(*[{row_id(r) for r in val} for tr,val in scenarios.values()])
            for name,(tr,val) in scenarios.items():
                support.append(dict(fold=fold['begin'],scenario=name,fit=len(tr),validation=len(val),common=len(common)))
            for h in HOURS:
                primary.extend(dict(r,fold=fold['begin']) for r in forecast([r for r in train if r['lead']==h],
                    [r for r in test if r['lead']==h],sites,METHODS))
                for name,(tr,val) in scenarios.items():
                    training=train if name in ('outage12','censor25') else tr
                    vt=[r for r in val if r['lead']==h and row_id(r) in common]
                    if vt:
                        stress.extend(dict(r,fold=fold['begin'],scenario=name) for r in forecast([r for r in training if r['lead']==h],vt,sites,METHODS[:3]))
    measures=point_tables(primary,METHODS)
    sensitivity=[dict(scenario=name,**r) for name in panels if any(x['scenario']==name for x in stress)
                 for r in point_tables([x for x in stress if x['scenario']==name],METHODS[:3])]
    intervals=[]
    for fold in ('all',*sorted({r['fold'] for r in primary})):
        for lead in ('all',*HOURS):
            group=[r for r in primary if fold in ('all',r['fold']) and lead in ('all',r['lead'])]
            for name in METHODS:
                if name not in ('climatology','damped','v65_ar'):
                    intervals.append(dict(fold=fold,lead=lead,**interval(group,name,'v65_ar')))
                if name not in ('climatology','damped'):
                    intervals.append(dict(fold=fold,lead=lead,**interval(group,name,'damped')))
    for name,table in [('UK_HISTORY',measures),('UK_HISTORY_UNCERTAINTY',intervals),('UK_HISTORY_PREDICTIONS',primary),
                       ('UK_LATENCY_STRESS',sensitivity),('UK_LATENCY_SUPPORT',support)]:
        write_csv(OUT/(name+'.csv'),table)
    status=dict(rows=len(primary),unique_origins=len({r['issue_utc'] for r in primary}),
                matched_stress_rows=sum(r['scenario']=='3' for r in stress),wall_seconds=perf_counter()-start)
    write_json(OUT/'UK_HISTORY_EXECUTION.json',status)
    print(json.dumps(status),flush=True)


if __name__=='__main__':
    run()
