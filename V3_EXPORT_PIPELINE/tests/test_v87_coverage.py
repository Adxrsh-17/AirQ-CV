import pytest

from V3_EXPORT_PIPELINE.v87_coverage import asset_id
from V3_EXPORT_PIPELINE.v87_industrial import pair
from V3_EXPORT_PIPELINE.v87_profile import bracket_height


def test_exact_original_id_keeps_date_orbit_and_version():
    d,o,v=asset_id('OFFL/L2__SO2___/2023/08/22/S5P_OFFL_L2__SO2____20230822T073052_20230822T091221_30346_03_020500_20230824T053957.nc','SO2')
    assert d.isoformat()=='2023-08-22'
    assert (o,v)==('30346','020500')
    with pytest.raises(ValueError):
        asset_id('S5P_RPRO_L2__SO2____20230822T073052_20230822T091221_30346_03_020500_20230824T053957.nc','SO2')


def test_height_brackets_never_extrapolate():
    assert bracket_height([(3,110),(4,190)],130)==(3,4,.25)
    assert bracket_height([(3,110),(4,190)],220) is None
    with pytest.raises(ValueError,match='do not increase'):
        bracket_height([(3,180),(4,160)],150)


def test_contrast_requires_synchronized_hour_and_uses_signed_values():
    base=dict(cluster='martin',local_day='2024-04-09',wind_from_deg='100',ppb='-.4',
              downwind_surface_proxy='True',matched_observed_emissions='True',below_mdl='True')
    first=dict(base,station='tatum',start_utc='2024-04-09T13:00:00+00:00')
    second=dict(base,station='longview',start_utc='2024-04-09T14:00:00+00:00',ppb='.2',
                downwind_surface_proxy='False',matched_observed_emissions='False')
    assert pair([first,second],'tatum','longview')==[]
    second['start_utc']=first['start_utc']
    row=pair([first,second],'tatum','longview')[0]
    assert row['difference_ppb']==pytest.approx(-.6)
    assert row['differential_downwind'] and row['differential_emissions_screen']
    assert not row['both_at_or_above_mdl']
