from datetime import datetime

from V3_EXPORT_PIPELINE.v91_collector import horizon_context


def test_receipt_after_scheduled_issue_cannot_be_used():
    stamps = [datetime.fromisoformat(x) for x in
              ('2026-12-07T01:00:00+00:00','2026-12-07T01:30:00+00:00')]
    rows = [dict(status='ok',received_utc='2026-12-07T01:00:06+00:00',
                 quarters=[dict(end_utc='2026-12-07T00:00:00+00:00',status='eligible')])]
    report = horizon_context(rows,stamps)
    assert report['issues_with_any_history']==1
    assert report['horizons']['1']['history_age_at_most_lead']==0
    assert report['horizons']['3']['time_from_latest_measurement_to_target_seconds']['min_seconds']==16200
