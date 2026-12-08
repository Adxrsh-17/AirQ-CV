from datetime import datetime,timedelta

from V3_EXPORT_PIPELINE.v85_stacks import plans
from shapely.geometry import Point

from V3_EXPORT_PIPELINE.v85_support import activity_diagnostics,available,smoke_rings
from V3_EXPORT_PIPELINE.v85_transport import sector


def test_alternate_requires_two_adequate_windows_and_preserves_gate_radius():
    row=dict(site='a',cluster='X',parameter='42401',poc=1,role='receptor',method_codes='100',
             source_distance_km=24.9,expected_hours=72,finite_designated_method_hours=54)
    assert available({'alpha':[row,row]})=={'X':['a']}
    assert available({'alpha':[row,{**row,'finite_designated_method_hours':53}]})=={}
    assert available({'alpha':[{**row,'source_distance_km':25.1}]*2})=={}


def test_plan_activity_uses_reporting_epoch_not_current_active_flag():
    base=dict(orisCode=1,id='a',name='unit1',monitoringLocationData=[dict(unitId='1',stackPipeId=None)],
              unitStackConfigurationData=[])
    before=dict(base,beginReportPeriodDescription='2020 Q1',endReportPeriodDescription='2023 Q3',active=True)
    actual=dict(base,beginReportPeriodDescription='2023 Q4',endReportPeriodDescription=None,active=False)
    selected,_=plans([before,actual],(2024,3))
    assert selected[1]==[actual]


def test_emission_lags_use_clock_pairs_and_do_not_bridge_gaps():
    z=datetime(2024,7,1)
    r=activity_diagnostics({z:(1,3), z+timedelta(hours=1):(2,4), z+timedelta(hours=3):(1,3)})
    assert r['lag1_pairs']==1 and r['lag6_pairs']==0


def test_smoke_winding_does_not_invert_covered_area_or_hole():
    shell=[(0,0),(0,2),(2,2),(2,0),(0,0)]
    hole=[(.5,.5),(.5,1.5),(1.5,1.5),(1.5,.5),(.5,.5)]
    p=smoke_rings([shell,hole])
    assert p.area==3 and p.covers(Point(.25,.25)) and not p.covers(Point(1,1))


def test_transport_time_requires_a_downwind_receiver():
    assert sector(2,0,90,2)['kinematic_time_seconds']==1000
    assert sector(2,0,270,2)['kinematic_time_seconds'] is None
