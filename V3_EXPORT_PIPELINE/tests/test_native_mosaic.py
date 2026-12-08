import numpy as np
import pytest

from V3_EXPORT_PIPELINE.s2_native_mosaic import check_ownership


def test_mosaic_ownership_detects_missing_duplicates_and_short_edges():
    domain = np.ones((3, 3), bool)
    expected = [(0, 0, 2, 2), (0, 2, 2, 1), (2, 0, 1, 2), (2, 2, 1, 1)]
    check_ownership(domain, 2, expected)
    with pytest.raises(ValueError, match="1 missing"):
        check_ownership(domain, 2, expected[:-1])
    with pytest.raises(ValueError, match="1 duplicate"):
        check_ownership(domain, 2, expected + [expected[-1]])
