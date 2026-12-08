import numpy as np
import pytest

from V3_EXPORT_PIPELINE.single_analyst_replay_verification import check_arrays


def test_replayed_arrays_preserve_missingness_and_signed_float_bits(tmp_path):
    path = tmp_path / "forecast.npz"
    expected = np.array([np.nan, -0.0, -0.01], dtype=np.float32)
    np.savez(path, prediction=expected)
    check_arrays(path, {"prediction": expected.copy()})

    changed = expected.copy()
    changed[1] = 0.0
    with pytest.raises(ValueError, match="Recomputed forecast differs"):
        check_arrays(path, {"prediction": changed})

    with pytest.raises(ValueError, match="schema differs"):
        check_arrays(path, {"mean": expected})
