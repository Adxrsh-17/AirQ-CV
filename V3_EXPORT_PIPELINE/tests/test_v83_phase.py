from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v83_acquire import request
from V3_EXPORT_PIPELINE.v83_phase import match, phase_norms, score
from V3_EXPORT_PIPELINE.v83_sources import operations, partial_column


def test_only_sealed_no2_raw_mos_day_zero_archives():
    r=request(['06','07'])['inputs']
    assert r['type']==['raw','mos_optimised'] and r['leadtime_hour']==['0-23']
    assert r['variable']==['nitrogen_dioxide'] and r['country']==['france']
    assert r['year']==['2024'] and r['month']==['06','07']


def test_matching_keeps_exact_preissue_phase_and_does_not_require_ozone():
    day='2024-06-10'
    origin=datetime.fromisoformat(day).replace(tzinfo=UTC)
    hours=[6,5,3,-9,-18,-33]
    design=dict(history_hours=hours,target_hour=15)
    values={'a':{origin+timedelta(hours=h):float(h) for h in (*hours,15)}}
    cams={(day,'a',15,product):10 for product in ('raw','mos')}
    rows=match([day],{'a':'north'},values,{'a':{}},cams,design,[])
    assert rows[0]['h']==tuple(hours) and rows[0]['y']==15
    assert rows[0]['ozone'] is None
    assert phase_norms(rows,hours)[None,15,False]==15
    assert not match([day],{'a':'north'},values,{'a':{}},cams,design,['2024-06-09'])


def test_matched_level_and_anomaly_r2_remain_distinct():
    rows=[dict(site='a',issue='x',y=2,mos=1,test=12,test_half_width=5),
          dict(site='a',issue='y',y=4,mos=0,test=14,test_half_width=5)]
    result=score(rows,'test')
    assert result['temporal_anomaly_r2']==1
    assert result['pooled_r2']==-99
    assert result['interval_coverage']==0


def test_hybrid_column_conversion_and_incomplete_interfaces():
    q=partial_column([1e-9,2e-9],[0,40000,100000],.064066)
    np.testing.assert_allclose(q,[.00004,.00012]/np.array(9.80665*.064066))
    with pytest.raises(ValueError):
        partial_column([1e-9,2e-9],[0,100000,40000],.064066)


def test_source_proxy_does_not_pass_as_measured_pollutant():
    result=operations(b'{"data":[{"bmUnit":"A","publishTime":"2024-07-01T00:00:00Z","quantity":100}]}','A')
    assert result['verified_unit_rows']==1
    assert not result['pollutant_emission_mass_observed']
