"""Matched Chennai native-cadence development screen with conditional onset warnings."""

from datetime import UTC, datetime, timedelta
import json
from time import perf_counter

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .contract import digest
from .v6_surface_pilot import write_csv, write_json
from .v66_events import false_alarm_cutoff
from .v67_short import design, forecast, history, scale, score, serial
from .v68_benchmark import logistic
from .v69_network import gzip_csv, peer_features
from .v70_events import onset_steps
from .v72_diagnostics import OUT, alarm_runs, block_range, proportions
from .v72_native import HOUR, QUARTER, STORE, aggregate, read_native


RECEPTOR='site_5361'
PEER='site_293'
START=datetime(2022,1,1,tzinfo=UTC)
FIT_END=datetime(2022,10,1,tzinfo=UTC)
TRAIN_END=datetime(2023,1,1,tzinfo=UTC)
STOP=datetime(2024,1,1,tzinfo=UTC)
HORIZONS=(1,3,6)
LAGS=(30,120)
DEV_MONTHS=(2,3,5,6,8,9,11,12)


def evaluate_scope():
    f=OUT/'V72_NATIVE_BENCHMARK_PROTOCOL.json'
    if digest(f)!=f.with_suffix('.sha256').read_text().strip():raise ValueError('Benchmark registration differs')
    gate=json.loads((OUT/'V72_NATIVE_DATA_GATE.json').read_bytes())
    if not all(gate[f'{s}/{y}']['clock']=='period_start' for s in (RECEPTOR,PEER) for y in (2022,2023)):
        raise ValueError('Pinned regional station clocks failed')
    network={s:({}, {}) for s in (RECEPTOR,PEER)}
    receipts=json.loads((OUT/'V72_NATIVE_ACQUISITION.json').read_bytes())
    for r in receipts['files']:
        s,y=r['site'],r['year']
        if s not in network:continue
        p=STORE/f'{s}_{y}.csv'
        if digest(p)!=r['sha256']:raise ValueError('Native observations changed')
        native,_,_=read_native(p.read_bytes(),y)
        q,h,_=aggregate(native,QUARTER)
        for aggregate_,part in zip(network[s],(q,h),strict=True):aggregate_.update(part)
    return network


def native_features(q,anchor):
    path=[q.get(anchor+j*QUARTER) for j in range(-7,1)]
    if None in path:return None
    transitions=np.diff(path)
    return (path[-1],path[-1]-float(np.mean(path)),float(transitions[-1]),
            float(transitions[-1]-transitions[-2]),float(np.std(transitions)),float(path[-1]-path[0]))


def predictor(network,issue,minutes,threshold):
    q,local=network[RECEPTOR]; _,peer=network[PEER]
    cutoff=issue-timedelta(minutes=minutes)
    hour_end=cutoff.replace(minute=30)-HOUR if cutoff.minute<30 else cutoff.replace(minute=30)
    hist=history(local,hour_end)
    if hist is None:return None
    recent=hour_end-hist[6]*HOUR
    same=native_features(q,recent); awake=native_features(q,cutoff)
    if same is None or awake is None:return None
    ph=history(peer,hour_end)
    regional,*_=peer_features(hist,[(20.7036,ph)] if ph is not None else [],threshold)
    return dict(site=RECEPTOR,issue=issue,cutoff=cutoff,x=(*hist,(ph[0]-hist[0]) if ph is not None else 0.,int(ph is not None)),
                regional=regional,same=same,fresh=awake,quarter_persistence=awake[0])


def development_issue(t,terminal):
    return TRAIN_END<=t<STOP and t.month in DEV_MONTHS and (terminal.year,terminal.month)==(t.year,t.month)


def matrix(panel,native=None):
    a=np.c_[design(panel,[RECEPTOR]),[r['x'][:7] for r in panel],[r['regional'] for r in panel]]
    return np.c_[a,[r[native] for r in panel]] if native else a


def concentration(train,test):
    predictions=forecast(train,test,[RECEPTOR])
    for name,features in [('hourly_regional',None),('native_same','same'),('native_fresh','fresh')]:
        fit,dev=scale(matrix(train,features),matrix(test,features))
        pred=Ridge(alpha=15).fit(fit,[r['y'] for r in train]).predict(dev)
        predictions[name]=np.maximum(0,pred)
    return [dict(r,**{k:float(v[i]) for k,v in predictions.items()}) for i,r in enumerate(test)]


def incident_panel(source,obs,lead,threshold):
    out=[]
    for r in source:
        issue=r['issue']
        if r['x'][0]>threshold:continue
        q=[obs.get(issue+j*HOUR) for j in range(lead+2)]
        if None in q:continue
        offsets=[j for j,v in enumerate(onset_steps(q,threshold),1) if v]
        out.append(dict(r,active_at_issue=q[0]>threshold,onset_window=bool(offsets),
                        true_onsets=[(issue+j*HOUR).isoformat() for j in offsets]))
    return out


def event_scores(train,cal,test,h):
    future=cal+test; labels=np.asarray([r['onset_window'] for r in train])
    active=np.asarray([r['active_at_issue'] for r in train])
    hour,dev=matrix(train),matrix(future)
    native,next_native=matrix(train,'fresh'),matrix(future,'fresh')
    plain=logistic(hour,labels,dev); refined=logistic(native,labels,next_native)
    now=logistic(native,active,next_native) if active.any() and (~active).any() else np.full(len(future),float(active.mean()))

    def head(verify,restriction=False):
        if restriction:return np.zeros(len(future))
        y=labels[verify]
        if len(y)<40 or np.unique(y).size<2:return np.full(len(future),(y.sum()+.5)/(len(y)+1))
        return logistic(native[verify],y,next_native)

    mixed=(1-now)*head(~active)+now*head(active,h==1)
    predictions=dict(hourly_event=plain,native_event=refined,native_state_event=mixed)
    q=len(cal); observed=np.array([r['onset_window'] for r in cal])
    cuts={name:false_alarm_cutoff(values[:q],observed) for name,values in predictions.items()}
    rows=[]
    for i,r in enumerate(test,q):
        p=dict(r,hidden_elevated_probability=float(now[i]))
        for name,value in predictions.items():
            p[name]=float(value[i]); p[name+'_alert']=bool(cuts[name] is not None and value[i]>=cuts[name])
        rows.append(p)
    return rows,{k:float(v) if v is not None else None for k,v in cuts.items()}


def episodes(panel,method):
    times={t for r in panel for t in r['true_onsets']}; warned={}
    for r in panel:
        if not r[method+'_alert']:continue
        for t in r['true_onsets']:
            delay=(datetime.fromisoformat(t)-r['issue'])/HOUR
            warned[t]=max(delay,warned.get(t,0))
    return dict(eligible_episodes=len(times),detected_episodes=len(warned),episode_recall=len(warned)/len(times) if times else None,
                median_first_warning_h=float(np.median(list(warned.values()))) if warned else None)


def groups(panel):
    return [('all',panel),('H1',[r for r in panel if r['issue'].month<=6]),('H2',[r for r in panel if r['issue'].month>6])]


def uncertainty(p, lead, lag, modes, control, event=False):
    out=[]
    for method in modes:
        paired=[(r['issue'],(r[method]-r['y' if not event else 'onset_window'])**2,
                 (r[control]-r['y' if not event else 'onset_window'])**2) for r in p]
        for width in (7,14,28):
            out.append(dict(lead=lead,delay_min=lag,candidate=method,reference=control,**block_range(paired,width,family=12)))
    return out


def run():
    tic=perf_counter(); network=evaluate_scope(); _,obs=network[RECEPTOR]
    threshold=float(np.quantile([v for k,v in obs.items() if START<=k<FIT_END],.9))
    dates=[START+(i+.5)*HOUR for i in range(int((STOP-START)/HOUR))]
    stats=[]; es=[]; cp=[]; ep=[]; st=[]; et=[]; supports=[]
    with threadpool_limits(limits=2):
        for lag in LAGS:
            p={i:r for i in dates if (r:=predictor(network,i,lag,threshold)) is not None}
            for h in HORIZONS:
                rows_h=[dict(r,terminal=end,lead=h,delay_min=lag,y=obs[end]) for i,r in p.items()
                        if (end:=i+h*HOUR) in obs]
                fit=[r for r in rows_h if r['terminal']<TRAIN_END]
                val=[r for r in rows_h if development_issue(r['issue'],r['terminal'])]
                if len(fit)<1000 or min(len(g) for _,g in groups(val))<1000:raise ValueError('Matched development support fails')
                result=concentration(fit,val); cp.extend(result)
                supports.append(dict(lead=h,delay_min=lag,train=len(fit),test=len(val),
                    scheduled_test=sum(development_issue(i,i+h*HOUR) for i in dates),peer_available=sum(r['regional'][1]>0 for r in val)))
                for g,items in groups(result):
                    for m in ('calendar','persistence','damped','ar','hourly_regional','native_same','native_fresh','quarter_persistence'):
                        stats.append(dict(lead=h,delay_min=lag,fold=g,method=m,**score(items,m,'hourly_regional')))
                st.extend(uncertainty(result,h,lag,('native_same','native_fresh'),'hourly_regional'))
                train=[r for r in incident_panel(fit,obs,h,threshold) if r['terminal']+HOUR<FIT_END]
                cal=[r for r in incident_panel(fit,obs,h,threshold) if r['issue']>=FIT_END and r['terminal']+HOUR<TRAIN_END]
                held=[r for r in incident_panel(val,obs,h,threshold) if development_issue(r['issue'],r['terminal']+HOUR)]
                if min(sum(x['onset_window'] for x in s) for s in (train,cal,held))<5:continue
                event,cuts=event_scores(train,cal,held,h); ep.extend(event)
                et.extend(uncertainty(event,h,lag,('native_event','native_state_event'),'hourly_event',event=True))
                for label,g in groups(event):
                    for method in cuts:
                        serial_g=[{**r,'issue':r['issue'].isoformat(),'onset_window':str(r['onset_window']),method+'_alert':str(r[method+'_alert'])} for r in g]
                        starts=alarm_runs(serial_g,method)
                        seen=[float(r[method]) for r in g]
                        result=proportions(serial_g,method)
                        active=[r for r in serial_g if r['active_at_issue']]
                        hidden=proportions(active,method) if active else {}
                        es.append(dict(lead=h,delay_min=lag,fold=label,method=method,cutoff=cuts[method],
                            ap=float(average_precision_score([r['onset_window'] for r in g],seen)),**result,
                            hindsight_active_cases=len(active),hindsight_active_fpr=hidden.get('fpr'),
                            alert_runs=len(starts),false_alert_runs=sum(s['hits']==0 for s in starts),**episodes(g,method)))
    for name,table in [('SUPPORT',supports),('RESULTS',stats),('UNCERTAINTY',st),('ONSET_RESULTS',es),('ONSET_UNCERTAINTY',et)]:
        if table:write_csv(OUT/f'V72_NATIVE_{name}.csv',table)
    gzip_csv(STORE/'V72_NATIVE_MATCHED_PREDICTIONS.csv.gz',serial(cp))
    if ep:gzip_csv(STORE/'V72_NATIVE_MATCHED_ONSET.csv.gz',serial(ep))
    proof=dict(seconds=perf_counter()-tic,concentration_prediction_cases=len(cp),onset_prediction_cases=len(ep),
               threshold_2022_ugm3=threshold,chronological_native_years=[2022,2023],
               openaq_calls=0,independent_targets_accessed=False,operational_latency_verified=False)
    write_json(OUT/'V72_NATIVE_BENCHMARK_EXECUTION.json',proof); print(json.dumps(proof))


if __name__=='__main__':run()
