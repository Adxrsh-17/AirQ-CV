"""Held-out NO2 phase checks anchored to matched archived raw and MOS forecasts."""

from collections import defaultdict
import argparse
from datetime import UTC, datetime, timedelta
import json
from statistics import mean, median
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v81_acquire import eea_path, state, station_coords
from .v81_panel import SCORE_PROTOCOL, make_dates, observation_hours, point_archive
from .v83_acquire import OUT, PHASE_SCOPE, private

DESIGN = OUT/'V83_PHASE_DESIGN.json'
FOLDS = ('early_summer', 'autumn')
HOUR = timedelta(hours=1)
METHODS = ('raw', 'mos', 'persist06', 'persist05', 'persist03', 'prior15', 'two_prior15',
           'calendar', 'history', 'regional', 'periodic', 'mos_history', 'mos_phase')
REQUIRED = ('mos', 'regional', 'periodic', 'mos_history')


def match(days, sites, gas, ozone, cam, design, excluded):
    result=[]
    for day in days:
        start=datetime.fromisoformat(day).replace(tzinfo=UTC)
        ends=[start+h*HOUR for h in design['history_hours']]
        if day in excluded or any(e.date().isoformat() in excluded for e in ends):
            continue
        available={s: tuple(gas[s].get(e) for e in ends) for s in sites}
        for site,zone in sites.items():
            h=available[site]
            y=gas[site].get(start+design['target_hour']*HOUR)
            raw=cam.get((day,site,15,'raw'))
            mos=cam.get((day,site,15,'mos'))
            if None in (*h,y,raw,mos):
                continue
            peer=[data[0] for s,data in available.items()
                  if s!=site and sites[s]==zone and data[0] is not None]
            ox=tuple(ozone[site].get(start+n*HOUR) for n in (6,3))
            result.append(dict(issue=day,site=site,zone=zone,y=y,raw=raw,mos=mos,h=h,
                               peer=median(peer) if peer else h[0],peers=len(peer),
                               ozone=ox if None not in ox else None))
    return result


def support(panels, sites, design):
    admitted={}
    audit=[]
    for panel in ('primary','ozone'):
        kept=set()
        for site,zone in sorted(sites.items()):
            counts={p:sum(r['site']==site and (panel=='primary' or r['ozone'] is not None)
                          for r in rows) for p,rows in panels.items()}
            valid=all(counts.get(p,0)>=floor for p,floor in design['min_by_period'].items())
            if valid:
                kept.add(site)
            audit.append(dict(panel=panel,site=site,zone=zone,**counts,admitted=valid))
        if all(sum(sites[s]==z for s in kept)>=design['min_sites_per_zone'] for z in ('north','south')):
            admitted[panel]={p:[r for r in rows if r['site'] in kept and
                                 (panel=='primary' or r['ozone'] is not None)]
                             for p,rows in panels.items()}
    return admitted,audit


def phase_norms(rows, hours):
    values=defaultdict(list)
    # Count each available site-hour once, even when used as a lag at several origins.
    seen=set()
    for r in rows:
        t=datetime.fromisoformat(r['issue'])
        for n,x in (*zip(hours,r['h'],strict=True),(15,r['y'])):
            stamp=t+n*HOUR
            key=(r['site'],stamp)
            if key in seen:
                continue
            seen.add(key)
            k=(stamp.hour,stamp.weekday()>=5)
            values[(r['site'],*k)].append(x)
            values[(None,*k)].append(x)
    return {k:mean(v) for k,v in values.items()}


def features(row, method, norms, hours):
    t=datetime.fromisoformat(row['issue'])
    annual=2*np.pi*(t.timetuple().tm_yday-1)/365.25
    calendar=(np.sin(annual),np.cos(annual),*(float(t.weekday()==d) for d in range(6)))
    if method=='calendar':
        return calendar
    h=row['h']
    local=(*calendar,*h[:3],h[0]-h[2],h[0]-h[4])
    if method=='history':
        return local
    reg=(*local,row['peer'],row['peers'],h[0]-row['peer'])
    if method=='regional':
        return reg
    phase=[]
    for n,value in zip(hours,h,strict=True):
        stamp=t+n*HOUR
        k=(stamp.hour,stamp.weekday()>=5)
        phase.append(value-norms.get((row['site'],*k),norms.get((None,*k),0.0)))
    periodic=(*reg,h[3],h[5],*phase)
    if method=='periodic':
        return periodic
    base=(row['raw'],row['mos'],h[0]-row['mos'])
    if method=='mos_history':
        return (*reg,*base)
    if method=='mos_ozone':
        oz3,oz6=row['ozone'][1],row['ozone'][0]
        return (*periodic,*base,oz6,oz3,oz6-oz3,h[0]/46.0055+oz6/47.9982)
    return (*periodic,*base)


def predict(train, calibrate, panels, design, methods):
    hours=design['history_hours']
    norms=phase_norms(train,hours)
    y=np.array([r['y'] for r in train])
    off=np.array([r['mos'] for r in train])
    clip=np.quantile(abs(y-off),.9)
    models={}
    with threadpool_limits(limits=1):
        for m in methods[7:]:
            f=[features(r,m,norms,hours) for r in train]
            models[m]=make_pipeline(StandardScaler(),Ridge(alpha=12)).fit(f,y-off if m.startswith('mos_') else y)
        out={}
        for fold,rows in {'calibrate':calibrate,**panels}.items():
            if not rows:
                continue
            predicted={m:model.predict([features(r,m,norms,hours) for r in rows]) for m,model in models.items()}
            out[fold]=[]
            for i,r in enumerate(rows):
                h=r['h']
                base={k:r[k] for k in ('issue','site','zone','y','raw','mos')}
                base.update(persist06=h[0],persist05=h[1],persist03=h[2],prior15=h[3],two_prior15=h[5])
                base.update({m:float(r['mos']+.75*np.clip(v[i],-clip,clip) if m.startswith('mos_') else v[i])
                             for m,v in predicted.items()})
                out[fold].append(base)
    cal=out.pop('calibrate')
    for m in methods:
        residual=sorted(abs(r['y']-r[m]) for r in cal)
        # This is nominal marginal split-conformal calibration. Temporal dependence
        # and seasonal shifts prevent a finite-sample coverage guarantee here.
        width=residual[min(len(residual),int(np.ceil(.90*(len(residual)+1))))-1]
        for rows in out.values():
            for r in rows:
                r[m+'_half_width']=width
    return out


def score(rows, method):
    y=np.array([r['y'] for r in rows],dtype=float); p=np.array([r[method] for r in rows],dtype=float)
    e=p-y
    half=np.array([r[method+'_half_width'] for r in rows])
    mos=np.mean([(r['mos']-r['y'])**2 for r in rows])
    within_y=y.copy(); within_e=e.copy(); sites=np.array([r['site'] for r in rows])
    for s in set(sites):
        group=sites==s
        within_y[group]-=y[group].mean()
        within_e[group]-=e[group].mean()
    mse=np.mean(e**2)
    pooled=np.var(y); within=np.mean(within_y**2)
    return dict(n=len(y),days=len({r['issue'] for r in rows}),sites=len(set(sites)),
                mae=float(np.mean(abs(e))),rmse=float(np.sqrt(mse)),bias=float(mean(e)),
                pooled_r2=float(1-mse/pooled) if pooled>0 else None,
                temporal_anomaly_r2=float(1-np.mean(within_e**2)/within) if within>0 else None,
                skill_vs_mos=float(1-mse/mos) if mos>0 else None,
                interval_coverage=float(np.mean(abs(e)<=half)),mean_interval_width=float(2*np.mean(half)))


def block_intervals(primary, design, length):
    """Use a joint studentized family for each predeclared block sensitivity."""
    params=design['uncertainty']; draws=params['draws']
    rng=np.random.default_rng(params['seed']+length)
    keys=[]; points=[]; collected=[]
    for fold in FOLDS:
        start,end=map(datetime.fromisoformat,design['periods'][fold])
        n=(end-start).days
        errors=[]
        contrasts=[]
        for panel,rows in primary.items():
            pairs=[('mos_phase',m) for m in REQUIRED]
            if panel=='primary':
                pairs.extend((('persist03','persist06'),('persist05','persist06'),('prior15','two_prior15')))
            else:
                pairs.extend(('mos_ozone',m) for m in ('mos','mos_phase'))
            methods=list(dict.fromkeys(m for pair in pairs for m in pair))
            matrix=np.zeros((n,len(methods)))
            for r in rows[fold]:
                idx=(datetime.fromisoformat(r['issue'])-start).days
                matrix[idx]+=np.square([r[m]-r['y'] for m in methods])
            shift=sum(x.shape[1] for x in errors)
            errors.append(matrix)
            contrasts.extend((shift+methods.index(a),shift+methods.index(b)) for a,b in pairs)
            keys.extend((panel,fold,a,b) for a,b in pairs)
        a,b=np.asarray(contrasts).T
        e=np.column_stack(errors)
        total=e.sum(axis=0)
        points.extend(1-total[a]/total[b])
        sims=np.empty((draws,len(a)))
        with threadpool_limits(limits=1):
            for start_draw in range(0,draws,1000):
                k=min(1000,draws-start_draw)
                starts=rng.integers(0,n,(k,(n+length-1)//length,1))
                ix=((starts+np.arange(length))%n).reshape(k,-1)[:,:n]
                weights=np.zeros((k,n))
                np.add.at(weights,(np.arange(k)[:,None],ix),1)
                sums=weights@e
                if np.any(sums[:,b]<=0):
                    raise ValueError('Empty or zero-error bootstrap control')
                sims[start_draw:start_draw+k]=1-sums[:,a]/sums[:,b]
        collected.append(sims)
    p=np.array(points); values=np.column_stack(collected)
    sigma=values.std(axis=0,ddof=1)
    student=np.divide(values-p,sigma,where=sigma>0,out=np.zeros_like(values))
    critical=np.quantile(np.max(abs(student),axis=1),.95)
    return [dict(panel=panel,fold=fold,candidate=a,control=b,block_days=length,draws=draws,
                 mse_skill=float(x),lo=float(x-critical*sigma[i]),hi=float(x+critical*sigma[i]))
            for i,((panel,fold,a,b),x) in enumerate(zip(keys,p,strict=True))]


def run(recovery=False):
    started=perf_counter()
    design,dp=sealed_scope(DESIGN)
    scope,sp=sealed_scope(PHASE_SCOPE)
    if any(not (OUT/f'V83_NO2_{p}_RECEIPT.json').exists() for p in scope['scopes']):
        raise ValueError('Required ADS phase receipts are still pending')
    entries={p:json.loads((OUT/f'V83_NO2_{p}_RECEIPT.json').read_bytes()) for p in scope['scopes']}
    suffix='RECOVERED_' if recovery else ''
    extra_pin=None
    if recovery:
        extra,extra_pin=sealed_scope(OUT/'V83_PHASE_RECOVERY.json')
        prior=json.loads((OUT/'V83_PHASE_VERIFICATION.json').read_bytes())
        if prior['state']!='BLOCKED_MATCHED_SUPPORT' or prior['design_sha256']!=dp:
            raise ValueError('Primary support failure was not preserved')
        extra_name='V83_NO2_recovery_RECEIPT.json'
        entries['recovery']=json.loads((OUT/extra_name).read_bytes())
        design={**design,'periods':extra['periods']}
    if any(e['state']!='DOWNLOADED' or e['scope_sha256']!=sp for e in entries.values()):
        raise ValueError('Four sealed archived forecast blocks are required')
    v81,budget=state()
    groups=json.loads(SCORE_PROTOCOL.read_bytes())['active_panels']['NO2:6:primary']
    sites={s:z for z,group in groups.items() for s in group}
    coords={s:station_coords(v81)[s] for s in sites}
    forecasts={}; archive={}
    acquired={p:set(make_dates(*bounds)) for p,bounds in scope['scopes'].items()}
    if recovery:
        acquired['recovery']=set(make_dates('2024-01-01','2024-01-31')+make_dates('2024-08-01','2024-08-31'))
    days={p:make_dates(lo,(datetime.fromisoformat(hi)-timedelta(days=1)).date().isoformat())
          for p,(lo,hi) in design['periods'].items()}
    universe=set().union(*acquired.values())
    if not set().union(*map(set,days.values()))<=universe:
        raise ValueError('Evaluation dates outside acquisition scope')
    for p,entry in entries.items():
        path=checked_asset(private(),entry)
        values,archive[p]=point_archive(path,acquired[p],coords,{15})
        forecasts.update(values)
    paths={(s,g):eea_path(s,g,budget) for s in sites for g in ('NO2','O3')}
    excluded=set(scope['excluded_origins'])

    def panel(materialize):
        no2={s:observation_hours(paths[s,'NO2'],s,'NO2',design,materialize) for s in sites}
        ozone={s:observation_hours(paths[s,'O3'],s,'O3',design,materialize) for s in sites}
        return support({p:match(d,sites,no2,ozone,forecasts,design,excluded) for p,d in days.items()},sites,design)

    admitted,audit=panel(False)
    write_csv(OUT/f'V83_PHASE_{suffix}SUPPORT.csv',audit)
    proof=dict(design_sha256=dp,acquisition_sha256=sp,archive=archive,admitted=sorted(admitted),
               input_hashes={f'{s}:{gas}':digest(path) for (s,gas),path in paths.items() if path},
               actual_delivery_verified=False,protected_target_access=False,recovery_sha256=extra_pin)
    if not admitted:
        proof.update(state='BLOCKED_MATCHED_SUPPORT',seconds=perf_counter()-started)
        atomically(OUT/f'V83_PHASE_{suffix}VERIFICATION.json',proof)
        return proof
    admitted_again,audit_again=panel(True)
    if audit_again!=audit or set(admitted_again)!=set(admitted):
        raise ValueError('Support changed when reading values')
    primary={}; metrics=[]; rows=[]
    for name,matched in admitted_again.items():
        methods=(*METHODS,'mos_ozone') if name=='ozone' else METHODS
        for holdout in ('none','north','south'):
            train=[r for r in matched['fit'] if r['zone']!=holdout]
            calibrate=[r for r in matched['calibrate'] if r['zone']!=holdout]
            verify={p:[r for r in matched[p] if holdout=='none' or r['zone']==holdout] for p in FOLDS}
            forecast=predict(train,calibrate,verify,design,methods)
            if holdout=='none':
                primary[name]=forecast
            for p,pred in forecast.items():
                for m in methods:
                    metrics.append(dict(panel=name,fold=p,holdout=holdout,method=m,**score(pred,m)))
                fields=('issue','site','zone','y',*METHODS,'mos_ozone',
                        *(m+'_half_width' for m in (*METHODS,'mos_ozone')))
                rows.extend(dict(panel=name,fold=p,holdout=holdout,**{m:r.get(m) for m in fields}) for r in pred)
    intervals=[r for k in design['uncertainty']['block_days'] for r in block_intervals(primary,design,k)]
    write_csv(OUT/f'V83_PHASE_{suffix}METRICS.csv',metrics)
    write_csv(OUT/f'V83_PHASE_{suffix}UNCERTAINTY.csv',intervals)
    matched_path=private()/f'phase_{suffix.lower()}matched.csv'
    write_csv(matched_path,rows)
    proof.update(state='SCORED_RETROSPECTIVE_DEVELOPMENT',metrics=len(metrics),intervals=len(intervals),
                 matched_rows=len(rows),matched_sha256=digest(matched_path),seconds=perf_counter()-started)
    atomically(OUT/f'V83_PHASE_{suffix}VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--recover',action='store_true')
    print(json.dumps(run(cli.parse_args().recover)))
