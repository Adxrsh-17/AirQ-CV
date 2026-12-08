from datetime import UTC,datetime,timedelta
import json
from io import BytesIO
from zipfile import ZipFile

import pytest
import numpy as np

from V3_EXPORT_PIPELINE.v76_ads import sealed_scope
from V3_EXPORT_PIPELINE import v77_cams
from V3_EXPORT_PIPELINE.v77_cams_fields import grib1_headers
from V3_EXPORT_PIPELINE.v77_french_benchmark import interval_family, paired_skill
from V3_EXPORT_PIPELINE.v77_france_acquire import PLAN, completed_zip, schedule
from V3_EXPORT_PIPELINE.v77_french_targets import verified_hour


def test_batched_ledger_is_exact_and_excludes_pilot():
    plan,_=sealed_scope(PLAN)
    batches=list(schedule(plan))
    assert [len(dates) for _,dates in batches]==[60,62,93,28]
    assert not ({'2025-04-01','2025-04-08'} & set().union(*(dates for _,dates in batches)))
    plan['acquisition_batches'][0]['days']=31
    with pytest.raises(ValueError,match='broadens'):
        list(schedule(plan))


def test_verified_hour_keeps_signed_values_and_explicit_offset():
    site='FR03027'
    raw=dict(Samplingpoint=f'FR/SPO-{site}_6001',Pollutant=6001,Unit='ug.m-3',
             Start=datetime(2025,4,1,10),End=datetime(2025,4,1,11),AggType='hour',
             Value=-2,Validity=1,Verification=1)
    assert verified_hour(raw,site)==(datetime(2025,4,1,10,tzinfo=UTC),-2)
    assert verified_hour(dict(raw,Verification=2),site) is None
    assert verified_hour(dict(raw,Validity=-99),site) is None
    with pytest.raises(ValueError,match='exact one-hour'):
        verified_hour(dict(raw,Start=raw['Start']+timedelta(minutes=15)),site)
    with pytest.raises(ValueError,match='physical parameter'):
        verified_hour(dict(raw,Pollutant=5),site)


def test_surface_recovery_must_match_predecessor_receipts(tmp_path,monkeypatch):
    monkeypatch.setattr(v77_cams,'V76',tmp_path)
    monkeypatch.setattr(v77_cams,'predecessor_private',lambda:tmp_path)
    item=dict(scope_sha256='scope',submitted_utc='test-time',submit_http_status=201)
    state={'GLOBAL_SURFACE':{'retry':item}}
    (tmp_path/'V76_GRIDDED_STATUS.json').write_text(json.dumps(state))
    (tmp_path/'GLOBAL_SURFACE_RETRY_job.json').write_text(json.dumps(dict(item,job_id='test-job-private')))
    assert v77_cams.original_surface_handle('scope')['job_id']=='test-job-private'
    with pytest.raises(ValueError,match='does not match'):
        v77_cams.original_surface_handle('different')


def test_grib1_reads_time_support_without_gdal_coercion():
    pds=bytearray.fromhex('000034d2629eff80490100001904010000010c000000000015000000')
    msg=b'GRIB'+(40).to_bytes(3,'big')+bytes((1,))+pds+b'7777'
    assert grib1_headers(msg)==[(210,73,12)]
    pds[20]=3
    with pytest.raises(ValueError,match='instantaneous'):
        grib1_headers(msg[:8]+pds+msg[-4:])


def test_paired_skill_resamples_days_and_preserves_horizons():
    y=np.ones((12,3,2))
    added=np.broadcast_to(np.array([1,2,4])[None,:,None],y.shape)
    raw=y+added
    mos=y+np.broadcast_to(np.array([1,1,2])[None,:,None],y.shape)
    panel=dict(target=y,raw=raw,mos=mos)
    np.testing.assert_allclose(paired_skill(panel),[0,.75,.75])
    center,low,high=interval_family([panel,panel],100,3,17)
    np.testing.assert_allclose(center,[0,.75,.75,0,.75,.75])
    np.testing.assert_allclose(center,low)
    np.testing.assert_allclose(center,high)


@pytest.mark.parametrize('corrupt',[False,True])
def test_resumed_zip_checks_provider_overlap_before_appending(tmp_path,corrupt):
    source=BytesIO()
    with ZipFile(source,'w') as z:
        z.writestr('example.csv','x'*210_000)
    body=source.getvalue()
    name=tmp_path/'result.zip'
    prefix=105_000
    start=prefix-65_536
    partial=bytearray(body[:prefix])
    if corrupt:
        partial[start]=ord('y')
    name.with_suffix('.zip.part').write_bytes(partial)

    class Response:
        def __init__(self,code,headers,chunk=b''):
            self.status_code=code
            self.headers=headers
            self.raw=BytesIO(chunk)

        def __enter__(self):
            return self

        def __exit__(self,*args):
            self.raw.close()

        def iter_content(self,chunk_size):
            while data:=self.raw.read(chunk_size):
                yield data

    class Client:
        def head(self,*args,**kwargs):
            return Response(200,{'Content-Length':str(len(body)),'ETag':'test'})

        def get(self,*args,**kwargs):
            assert kwargs['headers']=={'Accept-Encoding':'identity','If-Match':'test','Range':f'bytes={start}-'}
            return Response(206,{'Content-Range':f'bytes {start}-{len(body)-1}/{len(body)}','ETag':'test'},body[start:])

    if corrupt:
        with pytest.raises(ValueError,match='prefix differs'):
            completed_zip(Client(),'https://example.org/asset',name,len(body))
        assert name.with_suffix('.zip.part').stat().st_size==prefix
        assert not name.exists()
    else:
        proof=completed_zip(Client(),'https://example.org/asset',name,len(body))
        assert proof['reused_prefix_bytes']==prefix and proof['zip_crc_verified']
        assert name.read_bytes()==body
