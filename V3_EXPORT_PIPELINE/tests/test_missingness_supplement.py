from datetime import timedelta

import numpy as np

from V3_EXPORT_PIPELINE import missingness_supplement as s
from V3_EXPORT_PIPELINE.contract import utc


def test_overlap_support_keeps_empty_slots_and_unknown_targets_distinct():
    runner = s.study.frozen_runner
    first = utc("2025-03-05T00:00:00Z")
    issues = [first + timedelta(days=i * 5) for i in range(3)]
    targets = [runner.gas_row(product, start) for product, start in runner.target_rows(issues)]
    support = {
        runner.gas_row("NO2", issues[0])["directory"]: {"valid_cells": 0},
        runner.gas_row("NO2", issues[1])["directory"]: {"valid_cells": 42},
    }
    cases = s.overlap_support(issues, targets, support)
    no2 = next(row for row in cases if row["product"] == "NO2" and row["horizon_days"] == 5)
    assert no2["scheduled"] == 3
    assert no2["overlap_verified_empty"] == no2["overlap_positive_support"] == no2["target_only_unknown"] == 1
    assert sum(row["excluded"] for row in cases) == 1


def test_empty_window_does_not_replace_causal_predictor():
    first = utc("2025-03-05T00:00:00Z")
    second = first + timedelta(days=5)
    day = int(first.timestamp()) // 86400
    released = [(first, day - 15, 0, np.array([[-0.01]], np.float32)),
                (second, day - 10, 0, np.array([[np.nan]], np.float32))]
    a, b = s.study.frozen_runner.replay_states([first, second], released, (1, 1, 1))
    np.testing.assert_array_equal(a.history, b.history)
    np.testing.assert_array_equal(a.released, b.released)
    np.testing.assert_array_equal(a.ages + 5, b.ages)
