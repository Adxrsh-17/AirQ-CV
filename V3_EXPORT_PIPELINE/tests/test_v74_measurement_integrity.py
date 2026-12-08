from datetime import UTC, datetime, timedelta

from V3_EXPORT_PIPELINE.v74_cadence import Q, Series, phase_screen, report_series, qualification_protocol


T0=datetime(2022,1,1,0,30,tzinfo=UTC)
CONFIG=qualification_protocol()['phase_screen']


def make_series(values):
    s=Series()
    for j,value in enumerate(values):
        s.append(T0+j*Q,value)
    return s


def test_catches_shifted_hourly_holds_that_a_wall_hour_appears_to_vary():
    s=make_series(j//4 for j in range(1100))
    result=phase_screen(s.values,CONFIG)
    assert result['phase']==30 and result['phase_locked']
    assert result['phase_groups'][0]['constant']==0
    assert report_series(s,{},CONFIG)['cadence_gate']=='NATIVE_CADENCE_REJECTED_PHASE_LOCKED'


def test_quantized_constant_series_is_not_evidence_of_hourly_forward_fill():
    s=make_series(0 for _ in range(1100))
    assert not phase_screen(s.values,CONFIG)['phase_locked']
    result=report_series(s,{},CONFIG)
    assert result['cadence_gate']=='INSUFFICIENT_OR_QUARANTINED'
    assert result['on_integer_grid']==len(s.values)


def test_good_timestamps_alone_cannot_qualify_real_time_use():
    s=make_series(j%29 for j in range(1100))
    assert report_series(s,{},CONFIG)['cadence_gate']=='VARIABLE_UNVERIFIED_PROVENANCE'
    evidence=dict(averaging_minutes=15,actual_averaging_verified=True,anchor_verified=True,qc_verified=True,
                  channel_verified=True,permitted_use=True,independent_corroboration=True)
    assert report_series(s,evidence,CONFIG)['cadence_gate']=='RETROSPECTIVE_NATIVE_QUALIFIED'
    assert report_series(s,dict(evidence,receipt_vintages_verified=True),CONFIG)['cadence_gate']=='OPERATIONAL_NATIVE_QUALIFIED'


def test_conflicting_duplicate_never_reenters_and_signed_values_are_kept():
    s=Series()
    s.append(T0,-1.)
    s.append(T0+Q,7.)
    s.append(T0+Q,8.)
    s.append(T0+Q,7.)
    s.append(T0+2*Q,'-99999')
    assert s.values=={T0:-1.}
    assert len(s.labels)==3 and len(s.conflicts)==1


def test_documented_hourly_support_overrides_label_density():
    s=make_series(j%29 for j in range(1100))
    assert report_series(s,{'averaging_minutes':60},CONFIG)['cadence_gate']=='HOURLY_OR_COARSER'


def test_ten_minute_campaign_uses_six_phases_without_resampling():
    s=Series()
    for i in range(1500):
        s.append(T0+i*timedelta(minutes=10),i//6)
    result=phase_screen(s.values,CONFIG,10)
    assert result['phase']==30 and result['phase_locked'] and result['comparable_phases']==6
