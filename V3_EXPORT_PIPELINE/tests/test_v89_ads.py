import pytest

from V3_EXPORT_PIPELINE.v89_ads import verify_job


def test_identical_saved_handle_only():
    saved={'scope_sha256':'sealed','job':'12345678-A1B2-C3D4'}
    assert verify_job(saved,'sealed','job')==saved['job']
    with pytest.raises(ValueError):
        verify_job(saved,'other','job')
    with pytest.raises(ValueError):
        verify_job(dict(saved,job='../executable'),'sealed','job')
