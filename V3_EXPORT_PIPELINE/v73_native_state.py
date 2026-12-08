"""Nested chronological native-cadence, current-state and forecast development."""

from datetime import UTC, datetime, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .contract import ROOT, digest
from .v6_surface_pilot import write_csv, write_json
from .v67_short import design, scale, score
from .v69_network import gzip_csv, peer_features
from .v72_diagnostics import block_range
from .v72_native import STORE, aggregate, read_native


OUT=ROOT/'experiments/AIRQ_ASTRA_V7_3_NATIVE_STATE_20261204'
PRIOR=ROOT/'experiments/AIRQ_ASTRA_V7_2_INDEPENDENT_FOLLOWUP_20261203'
PRIVATE=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V7-3-Private'
SITE='site_5361'
PEER='site_293'
TRANSFER='site_5092'
T0=datetime(2022,1,1,tzinfo=UTC)
END=datetime(2023,1,1,tzinfo=UTC)
QUARTER=timedelta(minutes=15)
HOUR=4*QUARTER
FOLDS=(('A',datetime(2022,5,1,tzinfo=UTC),datetime(2022,7,1,tzinfo=UTC),datetime(2022,10,1,tzinfo=UTC)),
       ('B',datetime(2022,8,1,tzinfo=UTC),datetime(2022,10,1,tzinfo=UTC),END))
LEADS=(0,15,30,60,120,180,360)
SCENARIOS=(('lag30',2,False),('lag120',8,False),('irregular30',2,True))
BLOCKS=('level','acceleration','volatility','trends','age','regional_interactions')


def verified_scope():
    path=OUT/'V73_DEVELOPMENT_PROTOCOL.json'
    if digest(path)!=path.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('Native-state scope seal differs')
    owner=PRIVATE.resolve()
    if owner!=PRIVATE or owner.is_relative_to(ROOT) or 'onedrive' in str(owner).casefold() or not owner.is_dir():
        raise ValueError('Private matched-output destination is unavailable')
    return owner


def open_cache():
    gate=json.loads((PRIOR/'V72_NATIVE_DATA_GATE.json').read_bytes())
    receipt=json.loads((PRIOR/'V72_NATIVE_ACQUISITION.json').read_bytes())
    q={}; seals={}
    for r in receipt['files']:
        s=r['site']
        if r['year']!=2022 or s not in (SITE,PEER,TRANSFER):continue
        if gate[f'{s}/2022']['clock']!='period_start':raise ValueError('2022 clock gate differs')
        path=STORE/f'{s}_2022.csv'
        if digest(path)!=r['sha256']:raise ValueError('2022 CPCB source hash differs')
        series,_,_=read_native(path.read_bytes(),2022)
        q[s]={t+QUARTER:v for t,v in series.items() if T0<=t+QUARTER<END}
        seals[s]=r['sha256']
    return q,seals


def vintage(source,site,irregular):
    if not irregular:return source
    return {t:v for t,v in source.items() if
            not ((t-T0).days%9==0 and 6<=t.hour<9) and sha256(f'{site}/{t.isoformat()}'.encode()).digest()[0]>=64}


def proxy_noise(q, fit_end):
    dx=[v-q[t-QUARTER] for t,v in q.items() if t<fit_end and t-QUARTER in q]
    if len(dx)<200:raise ValueError('Insufficient train-only innovations')
    med=np.median(dx)
    return max(1.,float(np.median((np.asarray(dx)-med)**2)))/2


def filtered(q, dates, noise, robust=False):
    level=None; velocity=0.; var_scale=noise/8; p0=noise; p1=0.; p2=noise
    snapshots={}
    for t in dates:
        value=q.get(t)
        if level is None:
            if value is None:continue
            level=value
        else:
            level+=velocity
            p0,p1,p2=p0+2*p1+p2+var_scale/3,p1+p2+var_scale/2,p2+var_scale
            if value is not None:
                scale_=p0+noise; k0,k1=p0/scale_,p1/scale_; error=value-level
                if robust:
                    cap=2.5*scale_**.5
                    error=max(-cap,min(cap,error))
                level+=k0*error; velocity+=k1*error
                p0,p1,p2=(1-k0)*p0,(1-k0)*p1,max(0.,p2-k1*p1)
        snapshots[t]=(level,velocity,p0,p1,p2,var_scale)
    return snapshots


def state_at(state, steps):
    level,velocity,p0,p1,p2,var=state
    sd=max(0.,p0+2*steps*p1+steps**2*p2+var*steps**3/3)**.5
    return max(0.,level+steps*velocity),velocity,float(np.log1p(sd))


def hours_at(series, cutoff):
    edge=cutoff.replace(minute=30)
    if edge>cutoff:edge-=HOUR
    q=[(j,series[t]) for j in range(24) if (t:=edge-j*HOUR) in series]
    if not q:return None
    age,last=q[0]
    def avg(n):
        x=[v for j,v in q if j<n]
        return float(np.mean(x)) if x else last
    m3,m6,m24=[avg(n) for n in (3,6,24)]
    return (last,m3,m6,m24,last-m6,m6-m24,age),len(q)/24


def history_blocks(q, peer, hourly, cutoff):
    # Indexed measurement ages are intervals on the established quarter-hour clock.
    a=[(j,q[k]) for j in range(24) if (k:=cutoff-j*QUARTER) in q]
    if len(a)<4 or a[0][0]>8:return None
    age,last=a[0]; k,v=a[1]; j,z=a[2]
    d0=(last-v)/(k-age); d1=(v-z)/(j-k)
    gap_normalized=[(x-y)/(ib-ia) for (ia,x),(ib,y) in zip(a,a[1:])]
    med=[np.mean(w) if (w:=[value for i,value in a if i<steps]) else last for steps in (2,4,12,24)]
    near=[(i,peer[t]) for i in range(16) if (t:=cutoff-i*QUARTER) in peer]
    p_age,p_last=near[0] if near else (16,last)
    if len(near)>1:
        end=near[-1]; change=(p_last-end[1])/(end[0]-p_age)
    else:change=0.
    delta=p_last-last
    return last,dict(level=(last,last-hourly[0],float(med[1])),
                     acceleration=(d0,d0-d1),
                     volatility=(float(np.std(gap_normalized)),float(np.mean(np.abs(gap_normalized)))),
                     trends=tuple(last-v for v in med),
                     age=(age,len(a)/24,k-age,p_age),
                     regional_interactions=(delta,change,len(near)/16,delta*d0))


def fold_features(source,peer,receiver,name,lag,irregular,fit_end,threshold):
    s=vintage(source,receiver,irregular); p=vintage(peer,'peer:'+receiver,irregular)
    sh=aggregate(s,timedelta())[1]; ph=aggregate(p,timedelta())[1]
    quarters=[T0+j*QUARTER for j in range(int((END-T0)/QUARTER))]
    R=proxy_noise(s,fit_end)
    standard=filtered(s,quarters,R); robust=filtered(s,quarters,R,True)
    output={}
    for t in quarters[::2]:
        cut=t-lag*QUARTER; hourly=hours_at(sh,cut)
        if hourly is None or cut not in standard:continue
        base,quality=hourly
        blocks=history_blocks(s,p,base,cut)
        if blocks is None:continue
        last,features=blocks; peer_history=hours_at(ph,cut)
        context,*_=peer_features(base,[(20.7036,peer_history[0])] if peer_history else [],threshold)
        output[t]=dict(issue=t,cutoff=cut,site=SITE,receptor=receiver,last=last,base=base,block=features,
                       hourly_region=(*base,quality,*context),state_regular=state_at(standard[cut],lag),state_robust=state_at(robust[cut],lag))
    stat=dict(site=receiver,scenario=name,noise_proxy=R,maiden_slots=len(output),eligible_local_quarters=len(s),eligible_peer_quarters=len(p))
    return output,stat


def matrix(rows, arm):
    calendar=design(rows,[SITE])
    if arm=='calendar':return calendar
    hourly=np.asarray([r['hourly_region'] for r in rows])
    if arm=='hourly_region':return np.c_[calendar,hourly]
    excluded=arm.removeprefix('omit_') if arm.startswith('omit_') else ''
    names=[s for s in BLOCKS if s!=excluded and (s!='regional_interactions' or arm!='native_ar')]
    if arm=='native_ar':hourly=hourly[:,:8]
    # The local autoregression must not inherit the peer-age field.
    features=[np.asarray([r['block'][b] for r in rows]) for b in names]
    if arm=='native_ar':
        age=names.index('age')
        features[age]=features[age][:,:3]
    a=np.c_[calendar,hourly,*features]
    if arm in ('regular','robust'):a=np.c_[a,[r['state_'+arm] for r in rows]]
    return a


def point_predictions(fit,query,arms):
    y=np.asarray([r['y'] for r in fit]); fit_c=matrix(fit,'calendar'); pred_c=matrix(query,'calendar')
    coef=np.linalg.lstsq(fit_c,y,rcond=None)[0]
    center=fit_c@coef
    deviation=np.asarray([r['last'] for r in fit])-center
    beta=np.clip(np.dot(deviation,y-center)/np.dot(deviation,deviation),0,1) if deviation.any() else 0.
    calendar=pred_c@coef; last=np.asarray([r['last'] for r in query])
    p=dict(calendar=calendar,persistence=last,damped=calendar+beta*(last-calendar))
    if query[0]['issue']==query[0]['terminal']:
        p['kalman_now']=np.asarray([r['state_regular'][0] for r in query])
        p['robust_now']=np.asarray([r['state_robust'][0] for r in query])
    for arm in arms:
        x,v=scale(matrix(fit,arm),matrix(query,arm))
        p[arm]=Ridge(alpha=15).fit(x,y).predict(v)
    return [dict(r,**{key:float(max(0,value[j])) for key,value in p.items()}) for j,r in enumerate(query)]


def target_mean(q, end, duration):
    span=[q.get(end-j*QUARTER) for j in range(duration//15)]
    return None if None in span else sum(span)/len(span)


def cases(history,q,lead,window,left,right):
    delta=timedelta(minutes=lead)
    return [dict(r,terminal=end,y=y) for t,r in history.items()
            if left<=t and (end:=t+delta)<right and (y:=target_mean(q,end,window)) is not None]


def selected_contrasts(point):
    out=[]
    for (scenario,lead,window),p in point.items():
        if window!=15:continue
        arms=[]
        if scenario in ('lag30','lag120') and lead in (0,15,60):arms+=['regular','robust']
        if scenario=='lag30' and lead in (15,60):arms+=['omit_'+x for x in BLOCKS]
        for arm in arms:
            vals=[(r['issue'],(r[arm]-r['y'])**2,(r['native_region']-r['y'])**2) for r in p]
            for size in (7,14,28):
                out.append(dict(scenario=scenario,lead_min=lead,averaging_minutes=window,candidate=arm,reference='native_region',
                                **block_range(vals,size,family=12)))
    return out


def run():
    from .v73_warning import warning_suite, interval_suite

    if (OUT/'V73_EXECUTION.json').exists():
        raise FileExistsError('V7.3 execution is sealed. Use v73_verify for read-only checks.')
    start=perf_counter(); private=verified_scope(); raw,seals=open_cache()
    p_out=[]; ir=[]; er=[]; eb=[]; ub=[]; sources=[]; warnings=[]; pooled={}
    with threadpool_limits(limits=2):
        for tag,fit_end,begin,end in FOLDS:
            threshold=float(np.quantile([v for t,v in raw[SITE].items() if t<fit_end],.9))
            for scenario,lag,irregular in SCENARIOS:
                h,details=fold_features(raw[SITE],raw[PEER],SITE,scenario,lag,irregular,fit_end,threshold)
                sources.append(dict(fold=tag,**details))
                th=None
                if scenario=='lag30':
                    th,_=fold_features(raw[TRANSFER],raw[SITE],TRANSFER,scenario,lag,False,fit_end,threshold)
                for lead,span in [(n,15) for n in LEADS]+[(n,60) for n in (60,180,360)]:
                    train=cases(h,raw[SITE],lead,span,T0,fit_end)
                    check=cases(h,raw[SITE],lead,span,begin,end)
                    if len(train)<500 or len(check)<300:raise ValueError('Native fold support insufficient')
                    arms=['hourly_region','native_ar','native_region','regular','robust']
                    if scenario=='lag30' and span==15 and lead in (15,60):arms+=['omit_'+x for x in BLOCKS]
                    val=point_predictions(train,check,arms); p_out.append((tag,scenario,lead,span,val))
                    pooled.setdefault((scenario,lead,span),[]).extend(val)
                    if scenario=='lag30' and span==15 and lead in (60,180):
                        t_cases=cases(th,raw[TRANSFER],lead,span,begin,end)
                        if len(t_cases)>=100:p_out.append((tag,'manali_transfer_lag30',lead,span,point_predictions(train,t_cases,arms)))
                        calibration=cases(h,raw[SITE],lead,span,fit_end,begin)
                        cal=point_predictions(train,calibration,arms)
                        stat,loss=interval_suite(cal,val,threshold,tag,lead); ir.extend(stat); ub.extend(loss)
                        stat,loss,event=warning_suite(train,calibration,check,raw[SITE],threshold,tag,lead,fit_end,begin,end)
                        er.extend(stat); eb.extend(loss); warnings.extend(event)
        point=[]; all_predictions=[]
        for tag,scenario,lead,span,p in p_out:
            methods=[k for k in ('persistence','damped','hourly_region','native_ar','native_region','regular','robust','kalman_now','robust_now',
                                *['omit_'+b for b in BLOCKS]) if k in p[0]]
            for name in methods:
                result=score(p,name,'native_region')
                point.append(dict(fold=tag,scenario=scenario,lead_min=lead,averaging_minutes=span,method=name,**result))
            for r in p:
                record={k:r[k] for k in ('issue','cutoff','terminal','receptor','y','calendar',*methods)}
                all_predictions.append(dict(fold=tag,scenario=scenario,lead_min=lead,averaging_minutes=span,**record))

    for filename,value in [('POINT_RESULTS',point),('POINT_UNCERTAINTY',selected_contrasts(pooled)),('SOURCE_SUPPORT',sources),
                           ('ONSET_RESULTS',er),('INTERVAL_RESULTS',ir)]:
        if value:write_csv(OUT/f'V73_{filename}.csv',value)
    for label,values,family in [('ONSET',eb,4),('INTERVAL',ub,2)]:
        result=[]
        for lead,key in sorted({(x[0],x[1]) for x in values}):
            pairs=[x[2] for x in values if (x[0],x[1])==(lead,key)]
            for size in (7,14,28):result.append(dict(lead_min=lead,candidate=key,**block_range(pairs,size,family=family)))
        if result:write_csv(OUT/f'V73_{label}_UNCERTAINTY.csv',result)
    calibration=[]
    for fold,lead in sorted({(r['fold'],r['lead_min']) for r in warnings}):
        panel=[r for r in warnings if (r['fold'],r['lead_min'])==(fold,lead)]
        edges=(0.,.025,.05,.1,.2,.4,1.000001)
        for head in ('native','robust_state','latent_mixture'):
            for lower,upper in zip(edges[:-1],edges[1:],strict=True):
                keep=[r for r in panel if lower<=r[head]<upper]
                if keep:
                    calibration.append(dict(fold=fold,lead_min=lead,method=head,lower=lower,upper=upper,n=len(keep),
                        mean_probability=float(np.mean([r[head] for r in keep])),observed_fraction=float(np.mean([r['y'] for r in keep]))))
    if calibration:write_csv(OUT/'V73_EVENT_RELIABILITY.csv',calibration)
    # All case-level labels/predictions and temporaries stay in the independently protected local root.
    def private_rows(items):
        columns=list(dict.fromkeys(k for r in items for k in r))
        return [{k:r.get(k) for k in columns} for r in items]
    gzip_csv(private/'V73_POINT_MATCHED.csv.gz',private_rows(all_predictions))
    if warnings:gzip_csv(private/'V73_ONSET_MATCHED.csv.gz',private_rows(warnings))
    private_hashes={p.name:digest(p) for p in sorted(private.glob('V73_*.csv.gz'))}
    report=dict(seconds=perf_counter()-start,private_sha256=private_hashes,validation_points=len(all_predictions),
                warning_cases=len(warnings),source_sha256=seals,validation_years=[2022],native_repeat_2023_read=False,
                protected_targets_accessed=False,openaq_requests=0)
    write_json(OUT/'V73_EXECUTION.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':run()
