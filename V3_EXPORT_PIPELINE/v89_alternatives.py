"""Verify public source metadata without opening any target concentrations."""

import json
from time import monotonic
from zipfile import BadZipFile,ZipFile

import requests

from .v76_ads import atomically,sealed_scope
from .v80_acquire import Budget,send
from .v85_l2 import RangeReader
from .v89_ads import OUT,load,private


def run():
    scope,pin=sealed_scope(OUT/'V89_ALTERNATIVE_SCOPE.json')
    result_path=OUT/'V89_ALTERNATIVE_PROBES.json'
    if result_path.exists():
        return load(result_path)
    budget=Budget(private()/'alternatives.sqlite3',scope,pin)
    started=monotonic()
    proof=dict(concentration_arrays_read=0)
    try:
        with requests.Session() as session:
            session.auth=lambda r:r
            pgn=scope['pgn_locations']
            def call(mode,url,key,cap,headers=None):
                if url not in (pgn,scope['cci_daily_zip']) or monotonic()-started+52>scope['max_wall_seconds']:
                    raise ValueError('Metadata request left its registered scope')
                remaining=scope['max_received_bytes']-sum(r['bytes'] or 0 for r in budget.records())
                return send(session,budget,'metadata',mode,url,key,min(cap,remaining-1),headers)

            note,data=call('GET',pgn,'pgn station inventory',165000)
            if note['code']==200:
                sites=json.loads(data)
                names=[str(v.get('name') or v.get('location') or v.get('location_name')) for v in sites if isinstance(v,dict)]
                proof['pgn']=dict(http=200,locations=len(sites),fields=sorted(sites[0]) if sites else [],
                                  chennai_label_matches=[v for v in names if any(key in v.casefold() for key in ('chennai','madras'))],
                                  observations_read=0)
            else:
                proof['pgn']=dict(http=note['code'],location_inventory_unverified=True)
            url=scope['cci_daily_zip']
            head,_=call('HEAD',url,'cci daily zip HEAD',0)
            info=dict(http=head['code'],bytes=head.get('length'),etag=head.get('etag'),metadata_only=True)
            proof['cci_daily']=info
            if head['code']!=200 or not head['etag'] or not head['length']:
                return proof
            total=int(head['length'])
            def read(first,last):
                m,body=call('GET',url,f'cci zip directory bytes {first}-{last}',last-first+1,
                            {'Range':f'bytes={first}-{last}','If-Match':head['etag'],'Accept-Encoding':'identity'})
                if m['code']!=206 or m.get('range')!=f'bytes {first}-{last}/{total}' or m.get('etag')!=head['etag'] or len(body)!=last-first+1:
                    raise ValueError('Provider did not return exact immutable ZIP metadata range')
                return body
            with RangeReader(total,65536,read) as reader:
                with ZipFile(reader) as bundle:
                    files=[p for p in bundle.infolist() if p.filename.endswith('.nc')]
                    info.update(indexed_days=len(files),min_member_compressed_bytes=min(p.compress_size for p in files),
                                max_member_compressed_bytes=max(p.compress_size for p in files),
                                min_member_uncompressed_bytes=min(p.file_size for p in files),
                                max_member_uncompressed_bytes=max(p.file_size for p in files),
                                sample_member=files[0].filename,range_supported=True,opened_members=0)
    except (ValueError,KeyError,BadZipFile,OSError,requests.RequestException) as exc:
        proof['failure']=type(exc).__name__
    finally:
        atomically(OUT/'V89_ALTERNATIVE_LEDGER.json',budget.records())
        atomically(result_path,proof)
    return proof


if __name__=='__main__':
    print(run())
