from datetime import timedelta

import numpy as np

from V3_EXPORT_PIPELINE import missingness_metrics as m
from V3_EXPORT_PIPELINE.contract import utc


def example():
    first = utc("2025-03-05T00:00:00Z")
    dates = [first + timedelta(days=i * 5) for i in range(96)]
    truth = np.linspace(-2, 3, 384, dtype=np.float32).reshape(96, 2, 2)
    pred = truth + np.linspace(.05, .4, 96, dtype=np.float32)[:, None, None]
    maps = (pred, pred - .5, pred + .5, np.zeros_like(pred, dtype=np.int8),
            np.stack([pred + 1, pred + .2, pred + .3]))
    return truth, np.ones_like(truth, dtype=np.uint16), maps, dates, np.ones((2, 2), dtype=bool)


def test_empty_issue_is_kept_in_paired_loss_calendar(monkeypatch):
    truth, contributors, maps, dates, domain = example()
    truth[26] = np.nan
    reference = m.primary_result

    def observe(candidate, baseline, index, lead, **kwargs):
        assert len(index) == 96 and np.all(np.diff(index) == 1)
        assert baseline[26] == candidate[26] == 0
        return reference(candidate, baseline, index, lead, **kwargs)

    monkeypatch.setattr(m, "primary_result", observe)
    detail = m.evaluate_case(truth, contributors, maps, "B0", "B2", dates, 120, domain)
    assert detail["support"]["scorable_issues"] == 95
    assert detail["support"]["observed_cells"] == 380
    assert detail["support"]["supported_temporal_blocks"] == 4
    assert detail["primary"]["status"] == "PASS"


def test_empty_block_and_empty_case_are_inconclusive():
    truth, contributors, maps, dates, domain = example()
    truth[24:48] = np.nan
    detail = m.evaluate_case(truth, contributors, maps, "B0", "B2", dates, 120, domain)
    assert detail["support"]["supported_temporal_blocks"] == 3
    assert detail["primary"]["status"] == detail["band"]["status"] == "INCONCLUSIVE"
    truth[:] = np.nan
    detail = m.evaluate_case(truth, contributors, maps, "B0", "B2", dates, 120, domain)
    assert detail["support"]["scorable_issues"] == 0
    assert detail["primary"]["status"] == "INCONCLUSIVE"
