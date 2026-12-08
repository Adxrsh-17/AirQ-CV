from V3_EXPORT_PIPELINE.v94_delivery import Schedule,offline_thinning


def test_calendar_budgets_exclude_right_censored_60_minute_slots():
    result=Schedule('triage',3,15,16_000_000).budget()
    assert result['max_gets']==289
    assert result['nominal_60min_followed_quarters_per_channel']==283
    assert result['complete_deadline_slots_four_channels']==1132
    assert result['body_ceiling_bytes']==9469952


def test_thinning_uses_only_available_saved_receipts():
    r=[dict(slot=i,status='ok',received_utc=f'2026-12-07T0{i}:00:02+00:00',
            quarters=[dict(end_utc='2026-12-07T00:00:00+00:00',status='eligible')])
       for i in (1,2)]
    even,odd=offline_thinning(r)
    assert even['extra_delay']['median_seconds']==3600
    assert odd['extra_delay']['median_seconds']==0
