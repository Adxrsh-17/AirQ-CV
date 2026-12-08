"""One-message US forecast and AirNow feasibility probe with strict transfer limits."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import re

import requests

from .v76_ads import OUT, atomically, private, sealed_scope, utcnow


def read_range(session,url,last,limit):
    with session.get(url,headers={'Range':f'bytes=0-{last}','Accept-Encoding':'identity'},
                     stream=True,timeout=(10,25),allow_redirects=False) as response:
        range_header=response.headers.get('Content-Range','')
        if response.status_code!=206 or not re.fullmatch(fr'bytes 0-{last}/[0-9]+',range_header):
            raise ValueError('Archive did not honor the byte range')
        raw=response.raw.read(limit+1)
        if len(raw)!=last+1:
            raise ValueError('Archive range length does not match')
        return raw,dict(http_status=response.status_code,content_range=range_header,last_modified=response.headers.get('Last-Modified'))


def grib2_length(header):
    if len(header)!=16 or header[:4]!=b'GRIB' or header[7]!=2:
        raise ValueError('Archive header is not a GRIB2 indicator')
    return int.from_bytes(header[8:16],'big')


def forecast(scope):
    with requests.Session() as session:
        session.auth=lambda request:request
        url=scope['forecast_object']
        head, _=read_range(session,url,15,16)
        n=grib2_length(head)
        if not 20<=n<=scope['forecast_limit_bytes']:
            raise ValueError('Single message exceeds the forecast probe scope')
        data, headers=read_range(session,url,n-1,n)
    if data[:16]!=head or data[-4:]!=b'7777':
        raise ValueError('Object version changed or GRIB2 message is incomplete')
    path=private()/'US_NAQFC_first_message.grib'
    with path.open('xb') as target:
        target.write(data)
    return dict(**headers,bytes=len(data),initial_header_bytes=16,sha256=sha256(data).hexdigest(),
                file=path.name,received_utc=utcnow())


def airnow(scope):
    from .v76_atmosud import acquire

    return acquire(scope['observation_object'],{},private()/'US_AIRNOW_H18.dat',scope['observation_limit_bytes'])


def aqs(scope):
    with requests.Session() as session:
        session.auth=lambda request:request
        response=session.head(scope['epa_inventory'],timeout=(10,20),allow_redirects=False)
        return dict(http_status=response.status_code,content_length=response.headers.get('Content-Length'),
                    last_modified=response.headers.get('Last-Modified'),downloaded_body_bytes=0,checked_utc=utcnow())


def run():
    out=OUT/'V76_US_PROBE.json'
    if out.exists():
        raise FileExistsError('US probe already recorded')
    scope, seal=sealed_scope(OUT/'V76_US_SCOPE.json')

    def check(func):
        try:
            return func(scope)
        except (requests.RequestException,OSError,ValueError) as exc:
            return dict(status='NOT_ACQUIRED',exception_type=type(exc).__name__)
    with ThreadPoolExecutor(max_workers=3) as pool:
        proofs=dict(zip(('naqfc','airnow','aqs'),pool.map(check,(forecast,airnow,aqs)),strict=True))
    result=dict(scope_sha256=seal,**proofs)
    atomically(out,result)
    print(json.dumps(result))


if __name__=='__main__':
    run()
