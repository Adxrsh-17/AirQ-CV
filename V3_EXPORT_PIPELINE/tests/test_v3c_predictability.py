import numpy as np

from V3_EXPORT_PIPELINE.contract import utc
from V3_EXPORT_PIPELINE.v3c_predictability import arm_columns, available_history, design, pooled_history


def test_history_uses_released_observations_only():
    dates=[utc(f"2023-01-{day:02}T00:00:00Z") for day in (1,6,11,16,21)]
    data=dict(dates=dates,ready={(0,0):dates[2],(1,0):dates[4],(2,0):dates[3]})
    np.testing.assert_array_equal(available_history(data,0,3,3),[0,2])
    np.testing.assert_array_equal(available_history(data,0,3,1),[2])


def test_pool_preserves_missing_and_support_cap():
    y=np.array([[2.,np.nan],[6.,np.nan]])
    a,b,n=pooled_history(y,np.array([[1,0],[9,0]]),4)
    np.testing.assert_allclose(a,[4.,np.nan],equal_nan=True)
    np.testing.assert_allclose(b,[5.2,np.nan],rtol=1e-6,equal_nan=True)
    np.testing.assert_array_equal(n,[2,0])


def test_equal_weight_and_support_weight_have_same_latest_columns():
    d=design(np.arange(18,dtype=float).reshape(9,1,2),np.ones((1,2),bool))
    arms=arm_columns()
    np.testing.assert_array_equal(d[:,arms["long"]][:,[0,1,2,4,5]],d[:,arms["weighted"]][:,[0,1,2,4,5]])
