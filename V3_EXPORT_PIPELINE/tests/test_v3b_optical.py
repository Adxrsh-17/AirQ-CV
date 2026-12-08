import numpy as np
import pytest

from V3_EXPORT_PIPELINE.contract import utc
from V3_EXPORT_PIPELINE.v3b_optical import check_vintage, spatial_fit, spatial_groups


def test_spatial_fit_cannot_use_target_strip_residuals():
    left,right=spatial_groups((2,5),dict(left_fit_columns=[0,1],right_fit_columns=[3,4]))
    fields=np.indices((2,5),dtype=float)
    y=np.ones((4,2,5))
    baseline=spatial_fit(y,fields,left,right,.1)
    y[:,right]=900
    np.testing.assert_array_equal(spatial_fit(y,fields,left,right,.1),baseline)


def test_vintage_rejects_replaced_or_late_used_objects():
    url="https://test.example/a/SCL.tif"
    record=dict(sources=[dict(assets={"scl":{"href":url}},generation="2020-12-02T00:00:00Z",
                              acquisition="2020-12-01T00:00:00Z")])
    receipt={url:dict(status=200,modified="Sat, 26 Dec 2020 11:14:28 GMT",etag='"a"')}
    captured={"/a/SCL.tif":'"a"'}
    check_vintage(record,receipt,captured,utc("2021-01-20T00:00:00Z"))
    with pytest.raises(ValueError,match="modified after"):
        check_vintage(record,receipt,captured,utc("2020-12-23T00:00:00Z"))
    with pytest.raises(ValueError,match="ETag"):
        check_vintage(record,receipt,{"/a/SCL.tif":'"z"'},utc("2021-01-20T00:00:00Z"))
