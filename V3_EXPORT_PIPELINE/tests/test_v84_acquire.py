from V3_EXPORT_PIPELINE.v84_acquire import SCOPE, request
from V3_EXPORT_PIPELINE.v76_ads import sealed_scope


def test_cams_profile_and_pressure_request_share_brackets():
    spec,_=sealed_scope(SCOPE)
    profile=request(spec,'profile')['inputs']
    surface=request(spec,'surface')['inputs']
    assert profile['model_level']==[str(n) for n in range(1,138)]
    assert 'model_level' not in surface
    assert profile['date']==surface['date']==['2023-08-21/2023-08-21']
    assert profile['leadtime_hour']==surface['leadtime_hour']==['18','21','90','93']
    assert 'surface_pressure' in surface['variable']
