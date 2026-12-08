"""Causal native onset probabilities and calibration-only asymmetric intervals."""

from datetime import timedelta
from math import log

import numpy as np
from sklearn.metrics import average_precision_score

from .v68_benchmark import logistic
from .v73_native_state import QUARTER, matrix


def new_onsets(rows, quarters, threshold, lead, right):
    selected=[]; steps=lead//15
    for r in rows:
        origin=r['issue']
        if r['last']>threshold or origin+(steps+3)*QUARTER>=right:continue
        path=[quarters.get(origin+j*QUARTER) for j in range(steps+4)]
        if None in path:continue
        episodes=[origin+j*QUARTER for j in range(1,steps+1)
                  if path[j-1]<=threshold and all(v>threshold for v in path[j:j+4])]
        selected.append(dict(r,actual_at_issue=path[0],onset=bool(episodes),future_onsets=episodes))
    return selected


def event_metrics(p, scores, label, cutoff):
    y=np.array([r['onset'] for r in p]); above=scores>=cutoff
    tp=int(np.sum(above&y)); fp=int(np.sum(above&~y))
    seen={}; eligible=set(); groups=0; false_groups=0; last=None; hit=False
    for r,alert in zip(p,above,strict=True):
        times=r['future_onsets']; eligible.update(times)
        if not alert:continue
        if last is None or r['issue']-last!=timedelta(minutes=30):
            if last is not None and not hit:false_groups+=1
            groups+=1; hit=False
        hit=hit or bool(times); last=r['issue']
        for t in times:seen[t]=max(seen.get(t,0),(t-r['issue'])/timedelta(minutes=1))
    if last is not None and not hit:false_groups+=1
    return dict(n=len(p),positives=int(y.sum()),tp=tp,fp=fp,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/int(y.sum()) if y.any() else None,fpr=fp/int((~y).sum()) if (~y).any() else None,
                brier=float(np.mean((scores-y)**2)),
                log_loss=float(np.mean([-log(max(1e-15,s if truth else 1-s)) for s,truth in zip(scores,y,strict=True)])),
                ap=float(average_precision_score(y,scores)) if y.any() else None,
                mean_probability=float(scores.mean()),observed_rate=float(y.mean()),
                alert_rate=float(above.mean()),alert_groups=groups,groups_without_hit=false_groups,
                episodes=len(eligible),episodes_detected=len(seen),
                median_warning_min=float(np.median(list(seen.values()))) if seen else None)


def warning_suite(train,cal,held,q,threshold,fold,lead,fit_end,cal_end,end):
    fit,check,test=[new_onsets(a,q,threshold,lead,right) for a,right in ((train,fit_end),(cal,cal_end),(held,end))]
    if any(len(g)<100 or sum(r['onset'] for r in g)<5 for g in (fit,check,test)):
        raise ValueError('Emerging-event support gate failed for a registered fold')
    y=np.array([r['onset'] for r in fit]); cy=np.array([r['onset'] for r in check])
    high=np.array([r['actual_at_issue']>threshold for r in fit])
    merged=check+test; n=len(check)
    a,b=matrix(fit,'native_region'),matrix(merged,'native_region')
    c,d=matrix(fit,'robust'),matrix(merged,'robust')
    p0=logistic(a,y,b); p1=logistic(c,y,d); active=logistic(c,high,d)

    def conditional(mask):
        actual=y[mask]
        if len(actual)<40 or np.unique(actual).size<2:
            return np.full(len(merged),(actual.sum()+.5)/(len(actual)+1))
        return logistic(c[mask],actual,d)

    mixture=(1-active)*conditional(~high)+active*conditional(high)
    proof=[]; comparisons=[]; saved=[]
    predictions=dict(native=p0,robust_state=p1,latent_mixture=mixture)
    cutoff={}
    for key,p in predictions.items():
        no=np.sort(p[:n][~cy])[::-1]
        cutoff[key]=float(np.nextafter(no[int(.05*len(no))],np.inf)) if len(no) else 1.
        held_p=p[n:]
        st=event_metrics(test,held_p,key,cutoff[key])
        active_mask=np.array([r['actual_at_issue']>threshold and not r['onset'] for r in test])
        hidden_fpr=float(np.mean(held_p[active_mask]>=cutoff[key])) if np.any(active_mask) else None
        proof.append(dict(fold=fold,lead_min=lead,method=key,cutoff=cutoff[key],p90=threshold,
                          unreported_active_false_case_fpr=hidden_fpr,unreported_active_negatives=int(active_mask.sum()),**st))
        if key!='native':
            comparisons.extend((lead,key,(r['issue'],(z-r['onset'])**2,(v-r['onset'])**2))
                               for r,z,v in zip(test,held_p,p0[n:],strict=True))
    for i,r in enumerate(test,n):
        saved.append(dict(fold=fold,lead_min=lead,issue=r['issue'].isoformat(),cutoff=r['cutoff'].isoformat(),
                          y=r['onset'],actual_at_issue=r['actual_at_issue'],predicted_elevated=float(active[i]),
                          **{k:float(v[i]) for k,v in predictions.items()},
                          **{k+'_alert':bool(v[i]>=cutoff[k]) for k,v in predictions.items()}))
    return proof,comparisons,saved


def asymmetry_group(row,threshold):
    level,velocity,_=row['state_robust']
    return level>=threshold,velocity>0


def interval_suite(cal,held,p90,fold,lead):
    groups={}; residual=np.array([r['y']-r['native_region'] for r in cal])
    signed=np.quantile(residual,[.1,.9])
    for pair in ((False,False),(False,True),(True,False),(True,True)):
        subset=np.array([r['y']-r['native_region'] for r in cal if asymmetry_group(r,p90)==pair])
        if len(subset)>=100:groups[pair]=np.quantile(subset,[.1,.9])
    values=[]; loss=[]
    for r in held:
        label='newly_elevated' if r['last']<=p90<r['y'] else 'other'
        t=r['native_region']; actual=r['y']

        def stats(q):
            lo,hi=np.maximum(0,t+q)
            width=float(hi-lo)
            return lo<=actual<=hi,width,width+10*max(lo-actual,actual-hi,0.)

        a=stats(signed); b=stats(groups.get(asymmetry_group(r,p90),signed))
        values.append((label,a,b))
        loss.append((lead,'conditional',(r['issue'],b[2],a[2])))
    output=[]
    for label in ('all','newly_elevated','other'):
        mask=[r for r in values if label=='all' or r[0]==label]
        if not mask:continue
        for i,key in [(1,'signed'),(2,'conditional')]:
            c,w,s=np.mean([r[i] for r in mask],0)
            output.append(dict(fold=fold,lead_min=lead,averaging_minutes=15,stratum=label,method=key,n=len(mask),
                               coverage=float(c),mean_width=float(w),winkler=float(s),calibration_groups=len(groups)))
    return output,loss
