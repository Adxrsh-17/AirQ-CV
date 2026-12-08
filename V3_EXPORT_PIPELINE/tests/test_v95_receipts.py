from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v95_receipts import Plan, Probe, STEP, summarize


@pytest.fixture
def plan():
    start = datetime(2026, 12, 18, tzinfo=UTC)
    return Plan(start, start + timedelta(days=3), ("synthetic-a", "synthetic-b"))


def probe(plan, slot, versions=None, status="complete", received_seconds=3, wire_bytes=30):
    requested = plan.start + slot * STEP
    return Probe(slot, status, requested, requested + timedelta(seconds=received_seconds), wire_bytes, versions or {})


def test_schedule_and_window_caps(plan):
    b = plan.budget()
    assert b["maximum_gets"] == 289
    assert b["body_ceiling_bytes"] == 9_469_952
    assert b["minimum_complete_probes"] == 274
    assert b["quarters_with_planned_deadline_probe_per_channel"] == {"15": 286, "30": 285, "60": 283}


def test_receipt_after_deadline_and_revisions_never_backfill(plan):
    key = plan.channels[0], plan.start + STEP
    result = summarize(plan, [probe(plan, 1), probe(plan, 2, {key: "v1"}), probe(plan, 3, {key: "v2"})])
    row = result["intervals"][0]
    assert row["censor"] == "interval"
    assert row["first_version"] == "v1"
    assert row["distinct_versions_seen"] == 2
    assert row["deadlines"]["15"]["classification"] == "unresolved"
    assert row["deadlines"]["30"]["classification"] == "observed_by_deadline"


def test_failed_missing_and_right_censored_probes_keep_denominator(plan):
    result = summarize(plan, [probe(plan, 1, status="failed"), probe(plan, 3)])
    row = result["intervals"][0]
    assert row["censor"] == "right"
    assert row["deadlines"]["15"] == {
        "classification": "negative_at_or_after_deadline", "deadline_probe_incomplete": True,
    }
    assert row["deadlines"]["60"]["classification"] == "unresolved"
    assert result["missing_probes"] == 286
    assert not result["probe_support_gate_passed"]
    assert result["deadline_counts"]["60"]["administrative_censor"] == 8
    assert sum(result["deadline_counts"]["60"].values()) == 574
    assert result["incomplete_deadline_probe_counts"]["60"] == 566


def test_unattempted_reserved_probe_has_no_negative_evidence(plan):
    result = summarize(plan, [probe(plan, 0), Probe(1, "reserved_no_http", None, None, 0, {})])
    assert result["intervals"][0]["censor"] == "unobserved"
    assert result["measurement_gets_recorded"] == 1
    assert result["probe_status_counts"]["reserved_no_http"] == 1


@pytest.mark.parametrize("fault", ["duplicate", "oversize", "out_of_scope", "future_row", "failed_evidence"])
def test_bad_receipts_fail_closed(plan, fault):
    key = plan.channels[0], plan.start + 2 * STEP
    samples = {
        "duplicate": [probe(plan, 1), probe(plan, 1)],
        "oversize": [probe(plan, 1, wire_bytes=32_769)],
        "out_of_scope": [probe(plan, 288)],
        "future_row": [probe(plan, 1, {key: "v"})],
        "failed_evidence": [probe(plan, 2, {key: "v"}, status="failed")],
    }
    with pytest.raises(ValueError):
        summarize(plan, samples[fault])
