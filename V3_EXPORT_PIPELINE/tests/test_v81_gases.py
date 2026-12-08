from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v81_acquire import WEATHER_FIELDS, jobs, schedule
from V3_EXPORT_PIPELINE.v81_panel import matched, weather_features
from V3_EXPORT_PIPELINE.v81_score import paired_family


def test_schedule_purges_fold_boundaries_and_exposed_origins():
    plan={'periods':{'fit':['2024-11-15','2024-11-20'], 'spring':['2025-04-01','2025-04-03']},
          'exclude_as_origin':['2024-11-16']}
    assert schedule(plan)=={'fit':['2024-11-15','2024-11-17','2024-11-18','2024-11-19'],
                            'spring':['2025-04-01','2025-04-02']}


def test_regional_and_station_datasets_keep_distinct_variable_domains():
    config=dict(point_batches={'point_a':['2025',['04']]},point_variables=['nitrogen_dioxide'],
                point_dataset='point',point_body_cap_bytes=32,region_dataset='regional',
                region_variables=['carbon_monoxide','sulphur_dioxide'],region_bounds_nwse=[50,0,43,5],
                region_body_cap_bytes=32,periods={'fit':['2024-12-01','2024-12-31']})
    planned=jobs(config)
    assert planned['point_a'][1]['leadtime_hour']==['0-23','24-47']
    assert planned['regional'][1]['leadtime_hour']==['15']
    assert 'type' in planned['regional'][1] and planned['regional'][1]['type']==['forecast']


def test_day_one_target_history_uses_latest_eligible_prior_reading():
    day='2025-04-02'; clock=datetime.fromisoformat(day).replace(tzinfo=UTC)
    observations={'site':{clock+timedelta(hours=j):float(j) for j in range(-80,36)}}
    forecasts={(day,'site',33,'raw'):40.,(day,'site',33,'mos'):41.}
    row=matched([day],24,{'site':'south'},observations,{},forecasts,{},'NO2')[0]
    assert row['y']==33 and row['alternate']==34
    assert row['history'][0]==6 and row['history'][-1]==-15
    assert row['ozone'] is None


def test_weather_features_use_precipitation_intervals_and_wind_vectors():
    contents={'time':['2025-04-02T09:00','2025-04-02T10:00','2025-04-02T11:00','2025-04-02T12:00']}
    contents.update({k:[9.,1.,2.,3.] for k in WEATHER_FIELDS})
    contents['wind_direction_10m']=[0.,90.,90.,90.]
    cell=dict(utc_offset_seconds=0,latitude=49.,longitude=3.,hourly_units=WEATHER_FIELDS,hourly=contents)
    result=weather_features('X','2025-04-02',3,(49.,3.),cell)
    assert result[8]==6 and result[3]==pytest.approx(-2.)
    assert result[4]==pytest.approx(0.)
    assert weather_features('X','2025-04-02',6,(49.,3.),cell) is None


def test_paired_block_bounds_reduce_to_exact_constant_relative_skill():
    plan={'periods':{'spring':['2025-04-01','2025-04-05'],'autumn':['2025-10-01','2025-10-05']}}
    series={}
    for phase,(start,_) in plan['periods'].items():
        base=datetime.fromisoformat(start)
        series['CO',6,'primary',phase]=[dict(issue=(base+timedelta(days=i)).date().isoformat(),y=1.,
            raw=3.,persistence=3.,climatology=3.,history_ridge=3.,regional_ridge=3.,fixed=3.,history_correction=2.)
            for i in range(4)]
    result=paired_family(series,plan,dict(draws=100,seed=12),3)
    assert len(result)==8
    assert all(r['point']==r['simultaneous_lo']==r['simultaneous_hi']==.75 for r in result)
