"""Recover only the exact missing original March orbit kernel chunks."""

import re
import sys

import requests

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget,retain,send
from .v85_acquire import private as private85
from .v85_l2 import RangeReader
from .v86_acquire import load,sparse_field
from .v88_scope import OUT,SCOPE,private


def fill(reader,first,body):
    if first % reader.block:
        raise ValueError('Misaligned cached HDF block')
    for offset in range(0,len(body),reader.block):
        index=(first+offset)//reader.block
        block=body[offset:offset+reader.block]
        if index in reader.cache and reader.cache[index]!=block:
            raise ValueError('Overlapping source blocks disagree')
        reader.cache[index]=block


def run():
    sys.path.insert(0,str(private85()/'reader'))
    import h5py

    scope,pin=sealed_scope(OUT/'V88_KERNEL_RECOVERY_SCOPE.json')
    parent,parent_pin=sealed_scope(SCOPE)
    orbit=scope['orbit']
    src=OUT/f'V88_NATIVE_NO2_{orbit}.json'
    basis=load(src)
    dest=OUT/f'V88_NATIVE_NO2_{orbit}_RECOVERED.json'
    if dest.exists():
        return load(dest)['kernel_recovery_status']
    if (basis['scope_sha256']!=parent_pin or basis['day']!=scope['day'] or basis['target_variables_read'] or
            scope['target_arrays_authorized'] or not any(x['asset']['orbit']==orbit for x in parent['initial'])):
        raise ValueError('Native recovery scope differs')
    store=private()/f'NO2_{orbit}'
    head=load(store/'head.json')
    oid=head['etag']
    length=int(head['length'])
    if oid!=basis['object_etag'] or length!=basis['object_length']:
        raise ValueError('The retrieved product version changed')
    url=head['url']
    def offline(first,last):
        raise ValueError(f'Unregistered byte request {first}-{last}')
    reader=RangeReader(length,scope['block_bytes'],offline)
    for file in store.glob('b_*.json'):
        note=load(file)
        if note['code']!=206 or 'file' not in note:
            continue
        if note['etag']!=oid or note['url']!=url:
            raise ValueError('Cached product differs from recovery pin')
        begin,end,total=map(int,re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',note['range']).groups())
        actual=checked_asset(store,note).read_bytes()
        if total!=length or len(actual)!=end-begin+1:
            raise ValueError('Pinned native cached body changed')
        fill(reader,begin,actual)
    target='averaging_kernel'
    candidates=[q for q in basis['pixels'] if q['qa_value']>.75]
    with h5py.File(reader,'r') as f:
        ds=f[scope['dataset']]
        if list(ds.shape)!=scope['dataset_shape'] or list(ds.chunks)!=scope['compressed_chunk_shape']:
            raise ValueError('Actual kernel chunk layout differs')
        offsets=set()
        for p in candidates:
            for layer in range(0,ds.shape[-1],ds.chunks[-1]):
                c=ds.id.get_chunk_info_by_coord((0,p['scanline'],p['ground_pixel'],layer))
                offsets.add((c.byte_offset,c.size))
        if [list(q) for q in sorted(offsets)]!=scope['compressed_chunk_offsets_and_lengths']:
            raise ValueError('HDF5 kernel chunk coordinates differ')
        missing={n for start,size in offsets for n in range(start//reader.block,(start+size-1)//reader.block+1) if n not in reader.cache}
        locked={n for a,b in scope['exact_missing_ranges'] for n in range(a//reader.block,b//reader.block+1)}
        if missing!=locked:
            raise ValueError('Recovered range roster is broader than the missing blocks')
    budget=Budget(store/'kernel_recovery.sqlite3',scope,pin)
    try:
        with requests.Session() as session:
            session.auth=lambda req:req
            for begin,end in scope['exact_missing_ranges']:
                name=f'kernel_recovery_{begin}_{end}'
                receipt_path=store/f'{name}.json'
                if receipt_path.exists():
                    receipt=load(receipt_path)
                    raw=checked_asset(store,receipt).read_bytes()
                else:
                    receipt,raw=send(session,budget,'recovery','GET',url,name,end-begin+1,
                                     {'Range':f'bytes={begin}-{end}','If-Match':oid,'Accept-Encoding':'identity'})
                    receipt=retain(raw,store/f'{name}.payload',receipt)
                    atomically(receipt_path,dict(receipt,scope_sha256=pin,url=url))
                if receipt['code']!=206 or receipt['etag']!=oid or receipt['range']!=f'bytes {begin}-{end}/{length}' or len(raw)!=end-begin+1:
                    raise ValueError('Exact native kernel recovery failed')
                fill(reader,begin,raw)
        with h5py.File(reader,'r') as f:
            basis['metadata'][target]=sparse_field(f,target,candidates,basis['native_axes'])
        basis['kernel_recovery_status']='RECOVERED_NATIVE_KERNEL'
    except (OSError,ValueError,requests.RequestException) as exc:
        basis['kernel_recovery_status']=f'{type(exc).__name__}: {str(exc)[:140]}'
    finally:
        reader.close()
        atomically(OUT/'V88_KERNEL_RECOVERY_LEDGER.json',budget.records())
    atomically(dest,dict(basis,kernel_recovery_scope_sha256=pin))
    return basis['kernel_recovery_status']


if __name__=='__main__':
    print(run())
