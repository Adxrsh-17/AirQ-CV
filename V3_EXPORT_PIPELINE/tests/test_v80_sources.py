from datetime import UTC, datetime

import pytest

from V3_EXPORT_PIPELINE.v80_acquire import Budget, field_bounds
from V3_EXPORT_PIPELINE.v80_qualify import archived_hour, describe, paired
from V3_EXPORT_PIPELINE.v80_tail import daily_event_array, describe as tail_summary


def test_failed_and_interrupted_requests_count_across_restarts(tmp_path):
    path=tmp_path/'count.sqlite'
    config={'request_limit_by_track':{'weather':2,'point':1},'total_attempt_limit':3}
    budget=Budget(path,config,'pin')
    first=budget.reserve('weather','GET','provider','lookup')
    budget.finish(first,404,64,None)
    budget.reserve('weather','GET','provider','range')
    resumed=Budget(path,config,'pin')
    with pytest.raises(ValueError,match='exhausted'):
        resumed.reserve('weather','GET','provider','retry')
    assert [a['bytes'] for a in resumed.records()]==[64,None]


def test_ambiguous_post_cannot_be_repeated(tmp_path):
    config={'request_limit_by_track':{'point':3},'total_attempt_limit':3}
    budget=Budget(tmp_path/'count.sqlite',config,'pin')
    budget.reserve('point','POST','provider','submit')
    with pytest.raises(ValueError,match='Duplicate'):
        budget.reserve('point','POST','provider','submit')
    budget.reserve('point','GET','provider','poll')


def test_pressure_index_requires_exact_lead_and_level():
    index=b'1:0:d=2025112100:TMP:925 mb:15 hour fcst:\n2:100:d=2025112100:TMP:850 mb:15 hour fcst:\n'
    assert list(field_bounds(index,[('TMP','925 mb')],15,300))==[('TMP','925 mb',0,99)]
    with pytest.raises(ValueError,match='Missing'):
        list(field_bounds(index,[('TMP','925 mb')],21,300))


def test_verified_co_clock_unit_and_signed_value():
    row=dict(Samplingpoint='FR/SPO-FR03043_10',Pollutant=10,Unit='mg.m-3',AggType='hour',
             Start=datetime(2024,4,16,15),End=datetime(2024,4,16,16),Validity=1,Verification=1,Value=-.010)
    assert archived_hour(row,'FR03043','CO')==(datetime(2024,4,16,15,tzinfo=UTC),-10)
    assert archived_hour(dict(row,Verification=0),'FR03043','CO') is None
    with pytest.raises(ValueError,match='unit'):
        archived_hour(dict(row,Unit='ug.m-3'),'FR03043','CO')


def test_matching_preserves_competing_forecasts_and_persistence_cutoff():
    day='2024-04-16'; site='FR03043'; species='NO2'
    obs={(site,species):{datetime(2024,4,16,h,tzinfo=UTC):float(h) for h in [6,8,15,16]}}
    clocks={(day,site,species,15,'raw'):21.}
    assert paired(clocks,obs,[15])==[]
    clocks[day,site,species,15,'mos']=16.
    panel=paired(clocks,obs,[15])
    assert panel[0]['persistence']==6 and panel[0]['y']==15 and panel[0]['following_hour_y']==16
    assert {r['method']:r['RMSE'] for r in describe(panel)}=={'raw':6.,'mos':1.,'persistence':9.}


def test_fixed_blend_peak_decomposition_and_block_additive_stats():
    def example(y):
        row=dict(y=str(y),issue='2025-05-01',pm_threshold='15',zone='south',era5_diagnostic='dry')
        for name,value in [('raw',13.),('mos',19.),('regional_ridge',16.),('equal_mix',16.)]:
            row[name]=str(value)
            row[name+'_prob']='.55'
            row[name+'_lo']='10'
            row[name+'_hi']='21'
        return row
    cases=[example(5),example(20)]
    summary,parts=tail_summary(cases,'spring',.5)
    assert len(summary)==4 and parts[0]['equal_minus_mos']==-3
    assert parts[0]['raw_component']==-2 and parts[0]['history_component']==-1
    assert daily_event_array(cases,['2025-05-01']).tolist()==[[1.,-3.,3.,15.,0.]]
