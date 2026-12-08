"""Fixed, convex, conditional and robust V7.9 forecast combinations."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


CONTROLS=('raw','mos','persistence','history_ridge','regional_ridge','climatology')
CANDIDATES=('equal_mix','convex_mix','regime_mix','robust_mix','shrunken_residual','adaptive_residual')
METHODS=CONTROLS+CANDIDATES
COMPONENTS=('raw','mos','regional_ridge')


def blend_loss(x,y,w):
    return float(np.mean((x@w-y)**2))


def convex(x,y,anchor=(1/3,1/3,1/3),partitions=(),penalty=0.03):
    """Simplex blend, optionally minimizing the worst normalized subgroup error."""
    x,y=np.asarray(x,float),np.asarray(y,float)
    prior=np.asarray(anchor,float)
    scale=max(float(np.var(y)),1.)
    loss=lambda w:blend_loss(x,y,w)/scale+penalty*float(np.sum((w-prior)**2))
    if partitions:
        pieces=[(x[mask],y[mask],max(blend_loss(x[mask],y[mask],prior),1.))
                for mask in partitions if np.sum(mask)>=20]
    else:
        pieces=[]
    if pieces:
        constraints=[{'type':'eq','fun':lambda z:z[:3].sum()-1}]
        for d,q,base in pieces:
            constraints.append({'type':'ineq','fun':lambda z,d=d,q=q,base=base:z[3]-blend_loss(d,q,z[:3])/base})
        found=minimize(lambda z:z[3]+0.2*loss(z[:3]),np.r_[prior,max(blend_loss(d,q,prior)/b for d,q,b in pieces)],
                       method='SLSQP',bounds=[(0,1)]*3+[(0,None)],constraints=constraints,
                       options={'ftol':1e-11,'maxiter':100})
    else:
        found=minimize(loss,prior,method='SLSQP',bounds=[(0,1)]*3,
                       constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],
                       options={'ftol':1e-11,'maxiter':100})
    if not found.success or np.min(found.x[:3])< -1e-8 or abs(found.x[:3].sum()-1)>1e-6:
        raise ValueError('Convex combination did not converge on the registered support')
    result=np.clip(found.x[:3],0,1)
    return result/result.sum()


def features(row):
    return tuple(row['history'])


def region_features(row):
    latest=features(row)[0]
    return (*features(row),row['peer'],latest-row['peer'])


def residual_features(row):
    a,_,c,d,e=features(row)
    return (a-row['mos'],a-c,a-d,d-e,row['raw']-row['mos'],a-row['peer'])


@dataclass
class Model:
    local: object
    regional: object
    residual: object
    norms: dict
    thresholds: dict
    overall: float
    overall_threshold: float
    blend: np.ndarray | None=None
    robust: np.ndarray | None=None
    branches: tuple | None=None
    split: float=0.
    upper_split: float=0.


def train(rows):
    y=np.asarray([r['y'] for r in rows])
    x=(features,region_features,residual_features)
    targets=(y,y,y-np.asarray([r['mos'] for r in rows]))
    estimators=[make_pipeline(StandardScaler(),Ridge(alpha=10.)).fit([fn(r) for r in rows],t) for fn,t in zip(x,targets,strict=True)]
    bysite=defaultdict(list)
    for row in rows:
        bysite[row['site']].append(row['y'])
    return Model(*estimators,{s:float(np.mean(a)) for s,a in bysite.items()},
                 {s:float(np.quantile(a,.9)) for s,a in bysite.items()},float(y.mean()),float(np.quantile(y,.9)))


def components(model,rows):
    current=np.asarray([r['history'][0] for r in rows])
    local=model.local.predict([features(r) for r in rows])
    regional=model.regional.predict([region_features(r) for r in rows])
    return current,local,regional,np.asarray([[r['raw'],r['mos'],z] for r,z in zip(rows,regional,strict=True)])


def fit_weights(model,selection):
    _,_,_,panel=components(model,selection)
    target=np.array([r['y'] for r in selection])
    spread=np.abs(panel[:,0]-panel[:,1])
    model.split=float(np.quantile(spread,.7))
    model.upper_split=float(np.quantile((panel[:,0]+panel[:,1])/2,.75))
    model.blend=convex(panel,target)
    disagreement=spread>=model.split
    high=(panel[:,0]+panel[:,1])/2>=model.upper_split
    regions=np.array([r['zone'] for r in selection])
    model.robust=convex(panel,target,anchor=model.blend,partitions=(
        regions=='south',regions=='north',high,~high,disagreement,~disagreement))
    weights=[]
    for sub in (~disagreement,disagreement):
        w=convex(panel[sub],target[sub],anchor=model.blend,penalty=.12) if sub.sum()>=35 else model.blend
        weights.append(.6*w+.4*model.blend)
    model.branches=tuple(weights)
    return model


def predict(model,rows):
    persistence,local,regional,x=components(model,rows)
    corrections=model.residual.predict([residual_features(r) for r in rows])
    compared=np.abs(x[:,0]-x[:,1])
    forecast=[]
    for j,row in enumerate(rows):
        raw,mos,history=x[j]
        hi=compared[j]>=model.split
        cold=int(row['issue'][5:7]) in (11,12,1,2,3)
        stale=row.get('age',3)>3
        upper=(raw+mos)/2>=model.upper_split
        correction=float(np.clip(corrections[j],-4.,4.))
        if stale:
            guarded=(raw+mos)/2
        elif hi:
            guarded=.5*(raw+mos)+float(np.clip(.2*correction,-.75,1.0))
        else:
            # A higher background forecast limits negative corrections, not the target-based risk set.
            guarded=(.8*mos+.2*raw)+float(np.clip((.65 if cold else .30)*correction,-.75 if upper else -2.,2.5))
        issue={k:v for k,v in row.items() if k not in ('history','peer')}
        issue.update(raw=raw,mos=mos,persistence=float(persistence[j]),history_ridge=float(local[j]),
                     regional_ridge=float(regional[j]),climatology=model.norms.get(row['site'],model.overall),
                     pm_threshold=model.thresholds.get(row['site'],model.overall_threshold),
                     equal_mix=float(x[j].mean()),convex_mix=float(x[j]@model.blend),
                     regime_mix=float(x[j]@model.branches[int(hi)]),robust_mix=float(x[j]@model.robust),
                     shrunken_residual=float(mos+.5*correction),adaptive_residual=float(guarded))
        forecast.append(issue)
    return forecast


def calibration(rows):
    bank={}
    for name in METHODS:
        prediction=np.array([r[name] for r in rows])
        errors=np.array([r['y'] for r in rows])-prediction
        threshold=float(np.quantile(prediction,.75))
        converted=tuple(np.sort(errors[mask]) for mask in (prediction<threshold,prediction>=threshold))
        bank[name]=(threshold,np.sort(errors),converted)
    return bank


def apply_calibration(rows,bank):
    for row in rows:
        for name,(cut,default,groups) in bank.items():
            p=row[name]
            conditioned=groups[int(p>=cut)]
            residual=conditioned if len(conditioned)>=35 else default
            lower,upper=np.quantile(residual,[.05,.95])
            p90=np.quantile(residual,.9)
            estimate=(1+len(residual)-np.searchsorted(residual,row['pm_threshold']-p,side='left'))/(len(residual)+2)
            scores=row['y']-p
            pair_dispersion=float(np.dot(np.arange(1,len(residual)+1)*2-len(residual)-1,residual))/len(residual)**2
            row.update({name+'_lo':float(p+lower),name+'_hi':float(p+upper),name+'_p90':float(p+p90),
                        name+'_prob':float(estimate),name+'_crps':float(np.mean(np.abs(residual-scores))-pair_dispersion),
                        name+'_pool_coverage':bool(p+np.quantile(default,.05)<=row['y']<=p+np.quantile(default,.95))})
