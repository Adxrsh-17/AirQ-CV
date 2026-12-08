from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v79_acquire import request
from V3_EXPORT_PIPELINE.v79_benchmark import history_at, put_rain
from V3_EXPORT_PIPELINE.v79_fusion import apply_calibration, convex
from V3_EXPORT_PIPELINE.v79_weather import extract


def test_acquisition_keeps_both_products_and_excludes_exposed_cycles():
    query=request(dict(year='2025',month=['04'],days=30,omit=['01','08']))
    assert len(query['day'])==28
    assert not {'01','08'} & set(query['day'])
    assert query['leadtime_hour']==['0-23']
    assert query['type']==['raw','mos_optimised']


def test_history_cutoff_and_outage_do_not_admit_future_records():
    day=datetime(2025,3,1,tzinfo=UTC)
    history={day+timedelta(hours=h):float(h) for h in range(-80,25)}
    assert history_at(history,day)==(6.,5.,3.,-18.,-66.)
    assert history_at(history,day,6)==(3.,2.,0.,-21.,-69.)
    del history[day+timedelta(hours=6)]
    assert history_at(history,day) is None
    with pytest.raises(ValueError):
        history_at(history,day,2)


def test_convex_robust_blends_use_only_simplex_weights():
    target=np.linspace(5.,15.,60)
    x=np.column_stack((target,target+8,target+14))
    mask=np.arange(60)<30
    for weights in (convex(x,target),convex(x,target,partitions=(mask,~mask))):
        assert weights.sum()==pytest.approx(1.)
        assert np.min(weights)>=0
        assert weights[0]>.95


def test_empirical_probability_and_crps_agree_with_definition():
    errors=np.asarray([-2.,0.,1.,4.])
    row=dict(y=3.,pm_threshold=4.,test=1.)
    apply_calibration([row],{'test':(3.,errors,(errors,errors))})
    wanted=np.mean(np.abs(errors-2))-np.mean(np.abs(errors[:,None]-errors))/2
    assert row['test_crps']==pytest.approx(wanted)
    assert row['test_prob']==pytest.approx(2/6)
    assert row['test_lo']<row['y']<row['test_hi']


def test_exact_weather_clock_and_missing_rain_stay_explicit():
    cell=dict(utc_offset_seconds=0,hourly_units={'precipitation':'mm'},
              hourly={'time':['2025-03-01T09:00','2025-03-01T15:00'],'precipitation':[0.,1.]})
    assert extract(cell,'2025-03-01',{'precipitation':'mm'},(15,))=={'precipitation':[1.]}
    with pytest.raises(ValueError):
        extract(cell,'2025-03-01',{'precipitation':'inches'},(15,))
    rows=[dict(site='A',issue='2025-03-01'),dict(site='B',issue='2025-03-01')]
    put_rain(rows,{('A','2025-03-01'):0.})
    assert [x['era5_diagnostic'] for x in rows]==['dry','unavailable']
