"""Exact V6.8 interval reconstruction and prospective confirmation registration."""

from datetime import UTC, datetime
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .contract import digest, utc
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_benchmark import records
from .v67_short import design, panel
from .v68_benchmark import CAL_END, FIT_END, finite_quantile, ordered
from .v68_inputs import OUT as V68, monitor_inputs
from .v69_sources import OUT


def rebuild(fit,cal,sites,lead):
    a,b=(np.c_[design(s,sites),[r['x'][:7] for r in s]] for s in (fit,cal)); y=np.array([r['y'] for r in fit]); yc=np.array([r['y'] for r in cal]);
    centre=a.mean(0); sd=a.std(0); sd[sd<1e-9]=1
    model=Ridge(alpha=15).fit((a-centre)/sd,y)
    fitted=np.maximum(0.,model.predict((a-centre)/sd)); cal_point=np.maximum(0.,model.predict((b-centre)/sd)); residual=yc-cal_point
    global_q=np.quantile(residual,[.1,.9]); cuts=np.unique(np.quantile(fitted,[.2,.4,.6,.8])); group=np.searchsorted(cuts,cal_point)
    conditional=[]
    for i in range(len(cuts)+1):
        local=residual[group==i]; weight=len(local)/(len(local)+80)
        conditional.append(weight*np.quantile(local,[.1,.9])+(1-weight)*global_q if len(local) else global_q)
    q=[]; correction=None
    if lead==1:
        a,b=(np.c_[design(s,sites),[r['x'] for r in s]] for s in (fit,cal))
        q=[HistGradientBoostingRegressor(loss='quantile',quantile=level,max_iter=80,max_leaf_nodes=9,min_samples_leaf=40,
               l2_regularization=2.,early_stopping=False,random_state=6807).fit(a,y) for level in (.1,.9)]
        p,qq=[head.predict(b) for head in q]
        correction=max(0.,finite_quantile(np.maximum(np.minimum(p,qq)-yc,yc-np.maximum(p,qq)),.8))
    return dict(local=model,center=centre,sd=sd,global_q=global_q,cuts=cuts,conditional=np.asarray(conditional),quantile_heads=q,cqr=correction)


def predict(bundle,panel_,lead):
    b=bundle['leads'][lead]; nodes=bundle['sites']; a=design(panel_,nodes)
    x=np.array([r['x'] for r in panel_]); pp=np.c_[a,x[:,:7]]; local=np.maximum(0.,b['local'].predict((pp-b['center'])/b['sd']))
    condition=b['conditional'][np.searchsorted(b['cuts'],local)]; result={}
    for name,offsets in [('signed',b['global_q']),('conditional',condition)]:
        bounds=np.maximum(0.,local[:,None]+offsets); result[name]=bounds
    if b['quantile_heads']:
        p,q=(h.predict(np.c_[a,x]) for h in b['quantile_heads']); d=b['cqr']
        result['cqr']=np.maximum(0.,np.c_[np.minimum(p,q)-d,np.maximum(p,q)+d])
    return result


def run():
    start=perf_counter(); plan=OUT/'V69_INTERVAL_FREEZE_PLAN.json'
    if digest(plan)!=plan.with_suffix('.sha256').read_text('ascii').strip():raise ValueError('Interval freeze plan changed')
    planned=json.loads(plan.read_bytes()); obs,receipts,_=monitor_inputs(); active=sorted(obs); keys=[]
    begin=datetime(2020,1,1,tzinfo=UTC); p=panel(obs,[begin+i*HOUR for i in range(int((CAL_END-begin)/HOUR))],1)
    earlier=records(V68/'V68_FRESH_PREDICTIONS.csv'); bounds={}; checked=0; max_diff=0.; coverage=[]
    bundle=dict(sites=active,leads=bounds,sklearn=sklearn_version)
    thresholds={int(r['lead']):r['thresholds'] for r in json.loads((V68/'V68_TRAINING_CUTOFFS.json').read_bytes()) if r['lead'] in (1,3)}
    with threadpool_limits(limits=2):
        for lead in (1,3):
            fit,cal,_=ordered(p,lead); keys.append(dict(lead=lead,fit_rows=len(fit),calibration_rows=len(cal)))
            bounds[lead]=rebuild(fit,cal,active,lead)
            source=[r for r in earlier if int(r['lead'])==lead]; probe=source[::337]
            ids={(utc(r['issue']),r['site']):r for r in probe}
            test=[r for r in panel(obs,sorted({t for t,s in ids}),1) if r['lead']==lead and (r['issue'],r['site']) in ids]
            assert len(test)==len(probe)
            for name,result in predict(bundle,test,lead).items():
                expect=np.array([[float(ids[r['issue'],r['site']][f'{name}_{edge}']) for edge in ('lo','hi')] for r in test]);
                max_diff=max(max_diff,float(np.max(np.abs(expect-result)))); checked+=expect.size
                assert np.allclose(expect,result,rtol=0,atol=1e-9)
            for label,selection in [('ongoing',[r for r in source if r['state']=='ongoing']),('new',[r for r in source if r['state']=='new'])]:
                for name in ('signed','conditional',*(['cqr'] if lead==1 else [])):
                    coverage.append(dict(lead=lead,state=label,method=name,n=len(selection),
                        coverage=float(np.mean([float(r[name+'_lo'])<=float(r['y'])<=float(r[name+'_hi']) for r in selection]))))
    bundle['training_event_thresholds']=thresholds
    model=OUT/'V69_V68_INTERVAL_BUNDLE.joblib'; joblib.dump(bundle,model,compress=3)
    result=planned|dict(status='sealed_pending_predictor_delivery_and_target_authorization',proposed_station_ids=active,
       bundle_sha256=digest(model),source_code_sha256={str(path.name):digest(path) for path in [V68/'V68_PROTOCOL.json',V68/'V68_PROMOTION_GATES.json',V68/'V68_TRAINING_CUTOFFS.json',V68.parent.parent/'V3_EXPORT_PIPELINE/v68_benchmark.py',V68.parent.parent/'V3_EXPORT_PIPELINE/v67_short.py']},
       authorized_2020_inputs=[r for r in receipts if r['year']==2020],sklearn_version=sklearn_version,fit_calibration=keys,
       candidates=[{'lead_h':1,'method':'cqr'},{'lead_h':1,'method':'conditional'},{'lead_h':3,'method':'conditional'}],reference='signed V6.8 residual at matched lead',
       support={'scheduled':'hourly UTC with as-of cutoff issue minus 1h; frozen V6.8 completeness and same-site peer/zero fallback',
                'minimum_schedule_days':365,'min_matched_weeks':40,'min_region_episode_starts_per_lead':30,'min_matched_issue_fraction':.8,
                'matched_fraction_applies':'per site and lead',
                'last_target_window_end_utc':'2028-02-01T02:00:00+00:00',
                'regional_episode':'A station crosses its fit-only P90 and stays above for at least two consecutive observed hours. Merge station starts within 24 hours regionally; no gaps treated as below threshold.',
                'missing':'Explicit masks. No imputation beyond frozen feature rules. Keep both schedule coverage and matched coverage.'},
       acceptance={'nominal':.8,'minimum_marginal_coverage':.78,'maximum_marginal_coverage':.9,'minimum_observed_event_coverage':.60,
                   'maximum_mean_width_ratio':1.2,'minimum_proper_interval_score_gain':.05,'alpha_family':.05,'family_tests':3,
                   'method':'One-sided Bonferroni lower bounds on paired Winkler score skill, 5000 seed 6911 draws of 7-day contiguous regional blocks stratified by meteorological season. Preserve contemporaneous sites. Report 14-day sensitivity and halves, require both half-years positive. Assess P90 event thresholds defined before exposure.'},
       holdout_status={'targets_acquired':False,'predictor_receipt_probe_executed':False,'forecast_schedule_started':False})
    protocol=OUT/'V69_INTERVAL_CONFIRMATION_PROTOCOL.json'; write_json(protocol,result); protocol.with_suffix('.sha256').write_text(digest(protocol)+'\n',encoding='ascii')
    write_csv(OUT/'V69_DEVELOPMENT_INTERVAL_SUBGROUPS.csv',coverage)
    receipt=dict(coefficients_frozen=True,numerical_bounds_checked=checked,max_prediction_delta=max_diff,confirmation_targets=False,seconds=perf_counter()-start)
    write_json(OUT/'V69_INTERVAL_FREEZE_VERIFICATION.json',receipt); print(json.dumps(receipt),flush=True)


if __name__=='__main__': run()
