from datetime import UTC, datetime, timedelta
from io import BytesIO
from zipfile import ZipFile

import pytest

from V3_EXPORT_PIPELINE.v71_openaq import body_result, measurements, metadata
from V3_EXPORT_PIPELINE.v71_diagnose import contribution, isd_temperature_dewpoint, rh
from V3_EXPORT_PIPELINE.v71_review import verify_zip, write_zip


def test_probe_reports_age_missing_and_matches_ist_without_exporting_values():
    start=datetime(2026,12,2,12,tzinfo=UTC); stop=start+timedelta(hours=6)
    measurement={'parameter':{'name':'pm25','units':'µg/m³'},'value':19.,'flagInfo':{'hasFlags':False},
                 'period':{'interval':'01:00:00','datetimeFrom':{'utc':(stop-timedelta(hours=1)).isoformat(),
                            'local':'2026-12-02T22:30:00+05:30'},'datetimeTo':{'utc':stop.isoformat(),
                            'local':'2026-12-02T23:30:00+05:30'}}}
    values,summary=measurements({'results':[measurement]},start,stop,stop+timedelta(minutes=7))
    assert values[0]['pm25']==19 and summary['youngest_age_seconds']==420 and summary['accepted']==1
    assert len(summary['missing_interval_ends_utc'])==5 and 'pm25' not in summary
    measurement['period']['datetimeTo']['local']='2026-12-02T23:30:00+05:00'
    with pytest.raises(ValueError,match='UTC interval mismatch'):
        measurements({'results':[measurement]},start,stop,stop+timedelta(minutes=7))


def test_metadata_will_not_add_the_same_pollutant_from_an_unapproved_sensor():
    data={'results':[{'id':i,'parameter':{'name':'pm25','units':'µg/m³'}} for i in (39335,111)]}
    assert list(metadata(data,{39335}))==[39335]


def test_response_cap_and_no_follow_up_request_or_secret_in_proof():
    class Reply:
        status_code=200
        headers={'ETag':'test-local-key'}
        stream=BytesIO(b'{"results": []}')

        def read(self, limit, decode_content):
            assert not decode_content
            return self.stream.read(limit)

        def __enter__(self):return self

        def __exit__(self,*_):pass

    reply=Reply(); reply.raw=reply

    class Client:
        def get(self,url,**kwargs):
            assert url=='https://api.openaq.org/v3/locations/11581/sensors'
            assert not kwargs['allow_redirects']
            return reply

    result,receipt=body_result(Client(),'locations/11581/sensors',{},'test-local-key',10)
    assert result is None and receipt['result']=='body_cap_partial_hash' and reply.stream.tell()==10
    assert not receipt['headers']


def test_optical_error_decomposition_and_humidity_units():
    benefit,penalty=contribution(12,7,10)
    assert benefit-penalty==(12-7)**2-(12-10)**2
    assert rh(15,15)==100 and 50 < rh(15,10) < 100


def test_proxy_temperature_uses_last_quality_checked_reading_in_hour():
    csv=b'STATION,NAME,LATITUDE,LONGITUDE,DATE,TMP,DEW\n1,SITE,50.95,-1.35,2019-02-03T10:20:00,"+0100,1","+0050,1"\n1,SITE,50.95,-1.35,2019-02-03T10:30:00,"+0110,5","+0070,1"\n1,SITE,50.95,-1.35,2019-02-03T10:40:00,"+0120,3","+0080,1"\n'
    hours,_,n=isd_temperature_dewpoint(csv,'1',2019)
    assert n==2 and hours[datetime(2019,2,3,11,tzinfo=UTC)]==(None,None,11.,4.)


def test_archive_verifier_checks_member_set_and_path(tmp_path):
    archive=tmp_path/'sample.zip'
    wanted=write_zip(archive,{}, {'README.md':'fixture'})
    assert verify_zip(archive)==wanted
    with ZipFile(archive,'a') as stream:stream.writestr('unregistered.txt','x')
    with pytest.raises(ValueError,match='membership'):
        verify_zip(archive)
    unsafe=tmp_path/'unsafe.zip'
    write_zip(unsafe,{}, {'../README.md':'fixture'})
    with pytest.raises(ValueError,match='Unsafe archive path'):
        verify_zip(unsafe)
