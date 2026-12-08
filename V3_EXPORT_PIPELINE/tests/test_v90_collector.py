from V3_EXPORT_PIPELINE.v90_collector import freshness


def test_freshness_distinguishes_floor_and_poll_time():
    rows = []
    for slot,status,issue in [(1,'missing','10:00'),(2,'eligible','10:30')]:
        stamp=lambda hm,sec:'2026-12-07T'+hm+':'+sec+'+00:00'
        rows.append(dict(slot=slot,status='ok',issue_utc=stamp(issue,'00'),requested_utc=stamp(issue,'02'),
                         received_utc=stamp(issue,'05'),start_utc=stamp('04:00','00'),stop_utc=stamp('10:00','00'),
                         quarters=[dict(end_utc=stamp('09:30','00'),status=status,revision_sha256=None)]))
    proof = freshness(rows)
    assert proof['first_observed_admissible_age']['min_seconds']==3605
    assert proof['previous_query_request_age']['min_seconds']==1802
    assert proof['latency_components']['query_cutoff_to_scheduled_poll']['min_seconds']==1800
    assert proof['first_captured_by_60min']==0
