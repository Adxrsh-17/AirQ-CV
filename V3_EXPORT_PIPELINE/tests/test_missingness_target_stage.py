from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from V3_EXPORT_PIPELINE import missingness_target_scoring as score
from V3_EXPORT_PIPELINE.missingness_target_stage import TargetStage
from V3_EXPORT_PIPELINE.contract import utc


def test_wrong_scope_is_rejected_before_creating_authorization():
    with pytest.raises(PermissionError, match="three literal digests"):
        TargetStage.authorize(SimpleNamespace(), {"config_sha256": "a"}, {"config_sha256": "b"}, "ref", True)


def test_independent_arithmetic_checks_skill_and_coverage_with_a_missing_issue():
    first = utc("2025-03-05T00:00:00Z")
    dates = [first + timedelta(days=i * 5) for i in range(96)]
    y = np.linspace(-2, 3, 384, dtype=np.float32).reshape(96, 2, 2)
    prediction = y + np.linspace(.05, .4, 96, dtype=np.float32)[:, None, None]
    controls = np.stack([prediction + 1, prediction + .2, prediction + .3])
    maps = (prediction, prediction - .5, prediction + .5, np.zeros_like(y, np.int8), controls)
    y[26] = np.nan
    domain = np.ones((2, 2), bool)
    detail = score.metrics.evaluate_case(y, np.isfinite(y).astype(np.uint16), maps, "B0", "B2", dates, 120, domain)
    score.independent_check(y, maps, np.isfinite(y), "B0", 120, detail)
    detail["metrics"]["mae"] += .01
    with pytest.raises(AssertionError):
        score.independent_check(y, maps, np.isfinite(y), "B0", 120, detail)


@pytest.mark.parametrize(("month","expected"), [(2,"DJF"),(3,"MAM"),(6,"JJA"),(9,"SON"),(12,"DJF")])
def test_seasonal_support_groups_follow_target_midpoint(month, expected):
    assert score.season(SimpleNamespace(month=month)) == expected
