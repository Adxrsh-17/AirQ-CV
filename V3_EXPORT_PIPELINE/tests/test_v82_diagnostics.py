from datetime import UTC,datetime

import pytest

from V3_EXPORT_PIPELINE.v82_diagnostics import energy, headroom, lag_intervals, tail
from V3_EXPORT_PIPELINE.v82_provenance import cycle_rows


def test_unbalanced_error_decomposition_closes_without_spatially_confounded_date_terms():
    result=energy([3.,4.,5.,6.],['A','A','B','B'],['1','2','1','3'])
    assert result['bias']==4.5
    assert sum(result[k] for k in result if k.endswith('_fraction'))==pytest.approx(1.)
    assert result['interaction_and_noise_fraction']==pytest.approx(0.,abs=1e-10)


def test_case_oracle_and_peer_correction_do_not_label_timing_difference_as_noise():
    rows=[dict(site=s,zone='Z',day='01',y=1.,alternate=3.,ref='mos',prediction={'mos':3.,'raw':2.}) for s in ['A','B']]
    result=headroom(rows)
    assert result['case_oracle_mse_skill']==.75
    assert result['coincident_peer_unit_correction_skill']==1.
    assert result['adjacent_hour_target_RMS_difference']==2.
    assert result['diagnostic_only']


def test_joint_latency_resampling_preserves_common_station_dates():
    cases={('V81',p,'spring',6):[(f'2025-04-0{i}',4.,9.) for i in range(1,7)] for p in ('NO2','SO2')}
    records=lag_intervals(cases,{'inference':{'replications':100,'seed':6,'block_days':[3]}})
    assert len(records)==2
    assert all(r['point']==r['lower']==r['upper']==-1.25 for r in records)


def test_emerging_high_is_a_diagnostic_of_saved_forecast_probabilities():
    row=dict(day='2025-04-01',y=21.,high_cut=20.,ref='fixed',prediction={'fixed':18.,'persistence':19.},lo=12.,hi=20.,prob=.75)
    result=tail([row])
    assert result==[dict(regime='emerging',events=1,origins=1,bias=-3.,cover=0,recall_p50=1)]


def test_nominal_cycle_geometry_keeps_the_120_hour_gate_failed():
    source=cycle_rows(datetime(2023,8,23,tzinfo=UTC))
    assert [r['covered_hours_nominal_at_midnight'] for r in source]==[96.,108.,0.,0.]
    assert not any(r['geometry_120_pass'] for r in source)
