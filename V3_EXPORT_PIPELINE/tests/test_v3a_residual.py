import numpy as np

from V3_EXPORT_PIPELINE.contract import utc
from V3_EXPORT_PIPELINE.v3a_residual import nearby, probe, scoped_rows


def test_cutoff_checks_gas_target_end_and_weather_issue():
    rows=[
        dict(kind="s5p",start="2023-12-26T00:00:00Z",end="2024-01-01T00:00:00Z"),
        dict(kind="s5p",start="2023-12-31T00:00:00Z",end="2024-01-05T00:00:00Z"),
        dict(kind="weather",issue="2023-12-31T00:00:00Z"),
        dict(kind="weather",issue="2024-01-01T00:00:00Z",end="2023-09-01T00:00:00Z"),
        dict(kind="weather",issue="2023-12-26T00:00:00Z"),
        dict(kind="s2"),
    ]
    assert scoped_rows(rows,utc("2024-01-01T00:00:00Z"))==[rows[0],rows[4]]


def test_neighbors_exclude_center_missing_and_wrapped_cells():
    x=np.array([[1,np.nan,np.nan],[3,np.nan,99.]])
    mean,support=nearby(x,1)
    np.testing.assert_allclose(mean[0,0],3)
    np.testing.assert_allclose(support[0,0],1/8)


def test_moment_ridge_keeps_intercept_and_physical_scale():
    x=np.column_stack((np.ones(4),[1,2,3,4],np.zeros(4)))
    y=3+2*x[:,1]
    weights=probe(x.T@x,x.T@y,0.01)
    np.testing.assert_allclose(x@weights, y, atol=0.04)
