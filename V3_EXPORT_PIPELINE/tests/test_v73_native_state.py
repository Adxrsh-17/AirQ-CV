from datetime import timedelta

from V3_EXPORT_PIPELINE.v73_cadence import phase_counts, same_end
from V3_EXPORT_PIPELINE.v73_native_state import HOUR, QUARTER, T0, cases, filtered, hours_at, state_at
from V3_EXPORT_PIPELINE.v73_native_state import BLOCKS, SITE, history_blocks, matrix, target_mean, vintage
from V3_EXPORT_PIPELINE.v73_warning import asymmetry_group, new_onsets


def test_filter_never_reaches_a_future_measurement():
    date=[T0+j*QUARTER for j in range(7)]
    q={date[0]:10.,date[2]:20.,date[-1]:10_000.}
    fixed=filtered(q,date,4,True)
    earlier=filtered({k:v for k,v in q.items() if k<date[-1]},date,4,True)
    assert all(fixed[t]==earlier[t] for t in date[:-1])
    assert state_at(fixed[date[3]],2)[2]>state_at(fixed[date[3]],0)[2]


def test_irregular_history_never_reads_after_cutoff_and_uses_real_gaps():
    t=T0+HOUR
    vals={t:20.,t-QUARTER:15.,t-3*QUARTER:10.,t-HOUR:10.,t+QUARTER:999.}
    assert history_blocks(vals,{},(10.,),t)==history_blocks({k:v for k,v in vals.items() if k<=t},{},(10.,),t)
    assert history_blocks(vals,{},(10.,),t)[1]['acceleration']==(5.,2.5)
    hours={T0+timedelta(minutes=30):12.,T0+timedelta(minutes=90):99.}
    assert hours_at(hours,T0+HOUR)[0][0]==12.


def test_case_averaging_and_split_do_not_treat_15min_as_hourly_lead():
    q={T0+j*QUARTER:float(j) for j in range(7)}
    assert target_mean(q,T0+HOUR,15)==4
    assert target_mean(q,T0+HOUR,60)==2.5
    assert not cases({T0+HOUR:{}},q,15,15,T0,T0+5*QUARTER)


def test_hindsight_already_active_is_not_an_issue_time_exclusion():
    t=T0+HOUR
    q={t+j*QUARTER:v for j,v in enumerate([12,2,12,13,14,15,18,19])}
    result=new_onsets([dict(last=1.,issue=t)],q,10.,60,t+8*QUARTER)
    assert result[0]['actual_at_issue']==12 and result[0]['onset']
    assert result[0]['future_onsets']==[t+2*QUARTER]


def test_conditional_groups_depend_on_estimate_not_future_observed_target():
    a=dict(state_robust=(11.,.1,1.),robust=91.,y=40.)
    assert asymmetry_group(a,10.)==asymmetry_group(dict(a,y=0.),10.)


def test_simulated_outages_are_fixed_under_value_changes():
    q={T0+i*QUARTER:0. for i in range(200)}
    selected=vintage(q,'test',True)
    assert set(selected)==vintage({k:80. for k in q},'test',True).keys()
    assert all(not ((t-T0).days%9==0 and 6<=t.hour<9) for t in selected)


def test_local_autoregression_does_not_use_peer_age_or_peer_concentration():
    blocks={b:(1.,2.) for b in BLOCKS}
    blocks['age']=(1.,2.,3.,4.)
    row=dict(issue=T0,terminal=T0+QUARTER,site=SITE,hourly_region=(1.,)*13,block=blocks)
    change=dict(row,block=dict(blocks,age=(1.,2.,3.,99.),regional_interactions=(99.,100.)))
    assert (matrix([row],'native_ar')==matrix([change],'native_ar')).all()
    assert (matrix([row],'native_region')!=matrix([change],'native_region')).any()


def test_shifted_hourly_repetitions_can_mimic_native_variation():
    beginning=T0+2*QUARTER
    series={beginning+i*QUARTER:float(i//4) for i in range(12)}
    assert phase_counts(series,30)==(3,3)
    assert phase_counts(series,45)==(2,0)
    assert same_end(series,beginning+HOUR)
    assert not same_end(series,beginning+HOUR+QUARTER)
