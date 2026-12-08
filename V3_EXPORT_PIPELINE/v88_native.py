"""Inspect original native ancillary fields with sealed exact ranges."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC,datetime
import json
import re
import sys
from urllib.parse import quote

import requests

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v80_acquire import Budget,retain,send
from .v85_acquire import private as v85_private
from .v85_l2 import MEEO,RangeReader,clean,locate,numeric
from .v85_operator import QA
from .v86_acquire import load
from .v86_acquire import sparse_field
from .v87_acquire import PRODUCT
from .v88_scope import OUT,PROTO,SCOPE,private

PIXEL_FIELDS=('time','delta_time','latitude_bounds','longitude_bounds','qa_value')
NO2=('tm5_constant_a','tm5_constant_b','tm5_tropopause_layer_index','surface_pressure',
     'air_mass_factor_total','air_mass_factor_troposphere','cloud_fraction_crb','averaging_kernel')
CO=('layer','surface_altitude','pressure_levels','column_averaging_kernel','carbonmonoxide_profile_apriori',
    'cloud_height','cloud_optical_thickness')
SO2=('tm5_constant_a','tm5_constant_b','tm5_tropopause_layer_index','surface_pressure','cloud_fraction_crb',
     'averaging_kernel','sulfurdioxide_averaging_kernel_scaling_box_1km')


class Native:
    def __init__(self,label,scope,pin):
        self.label=label
        self.store=private()/label
        self.store.mkdir(exist_ok=True)
        self.resource=scope['resource_limits']
        n=self.resource['per_scene_requests']
        self.budget=Budget(self.store/'attempts.sqlite3',dict(request_limit_by_track={'native':n},total_attempt_limit=n),pin)
        self.session=requests.Session()
        self.session.auth=lambda req:req

    def get(self,key,url,cap,method='GET',headers=None,recover=False):
        path=self.store/f'{key}.json'
        if path.exists():
            p=load(path)
            if (p['url'],p['scope_sha256'],p['method'])!=(url,self.budget.pin,method):
                raise ValueError('Different native source receipt')
            if recover and p.get('failure') in ('ConnectionError','ReadTimeout','ProtocolError') and p['code'] is None:
                return self.get(key+'_retry',url,cap,method,headers)
            return p,checked_asset(self.store,p).read_bytes() if 'file' in p else b''
        past=self.budget.records()
        used=sum(r['bytes'] or 0 for r in past)
        remaining=self.resource['per_scene_bytes']-used
        age=(datetime.now(UTC)-datetime.fromisoformat(past[0]['start'])).total_seconds() if past else 0
        if (any(not r['end'] or r['purpose']==key for r in past) or len(past)>=self.budget.total or
                cap>remaining-1 or age+52>=self.resource['per_scene_wall_seconds']):
            raise ValueError('Sealed native scene budget or duplicate attempt limit')
        try:
            data,body=send(self.session,self.budget,'native',method,url,key,cap,headers)
        except (ValueError,OSError,requests.RequestException) as exc:
            attempted=self.budget.records()[-1]
            data,body=dict(code=attempted['status'],bytes=attempted['bytes'],failure=type(exc).__name__),b''
        if body:
            data=retain(body,self.store/f'{key}.payload',data)
        atomically(path,dict(data,url=url,scope_sha256=self.budget.pin,method=method))
        return data,body

    def release(self):
        self.session.close()
        atomically(OUT/f'V88_{self.label}_RANGE_LEDGER.json',self.budget.records())


def read_first_fields(file,selection,keep):
    prod=file['PRODUCT']
    lat,lon=prod['latitude'],prod['longitude']
    slices,points=locate(lat,lon,selection,keep)
    pixels=[dict(scanline=int(slices[0].start+i),ground_pixel=int(slices[1].start+j),latitude=float(y),longitude=float(x))
            for i,j,y,x in points]
    return dict(native_axes=list(lat.shape),pixels=pixels,metadata={},target_variables_read=0)


def basic_fields(file,packet):
    meta=packet['metadata']
    rows=packet['pixels']
    for name in PIXEL_FIELDS:
        if name=='delta_time':
            p=file['PRODUCT'][name]
            for row in rows:
                coordinate=(0,row['scanline'],row['ground_pixel']) if tuple(p.shape)==tuple(packet['native_axes']) else (0,row['scanline'])
                value,unit=numeric(p,coordinate)
                row[name]=clean(value)
            meta[name]=dict(path=p.name,units=unit,shape=list(p.shape),varying='footprint' if len(coordinate)==3 else 'scanline')
        else:
            value=sparse_field(file,name,rows,packet['native_axes'])
            if value is None:
                raise ValueError(f'Required basic ancillary is missing: {name}')
            meta[name]=value


def scene(entry,recover=False):
    scope,pin=sealed_scope(SCOPE)
    protocol,policy_pin=sealed_scope(PROTO)
    if policy_pin!=scope['protocol_sha256'] or scope['target_arrays_authorized'] or entry not in scope['initial']:
        raise ValueError('Native target boundary differs')
    sys.path.insert(0,str(v85_private()/'reader'))
    import h5py

    gas=entry['gas']
    asset=entry['asset']
    label=f'{gas}_{asset["orbit"]}'
    result=OUT/f'V88_NATIVE_{label}{"_RECOVERED" if recover else ""}.json'
    if result.exists():
        saved=load(result)
        if saved['scope_sha256']!=pin:
            raise ValueError('Scene receipt outside the current scope')
        return saved['status']
    name=asset['name']
    stamp=entry['day'].replace('-','')
    if not re.fullmatch(rf'S5P_OFFL_{PRODUCT[gas]}_{stamp}T\d{{6}}_{stamp}T\d{{6}}_{asset["orbit"]}_\d{{2}}_{asset["version"]}_\d{{8}}T\d{{6}}\.nc',name.rsplit('/',1)[-1]):
        raise ValueError('Native filename is outside the frozen orbital identity')
    key=name if name.startswith('OFFL/') else f'OFFL/{PRODUCT[gas]}/{entry["day"].replace("-","/")}/{name}'
    url=MEEO+quote(key,safe='/')
    a=Native(label,scope,pin)
    evidence=dict(gas=gas,day=entry['day'],cycle=entry['cycle'],scope_sha256=pin,asset_key=key,target_variables_read=0)
    reader=None
    packet={}
    try:
        head,_=a.get('head',url,0,method='HEAD')
        if head['code']!=200 or not head.get('etag') or not head.get('length'):
            raise ValueError(f'Original OFFL HEAD did not qualify ({head["code"]})')
        length=int(head['length'])
        evidence.update(object_etag=head['etag'],object_length=length)
        def get(start,end):
            note,data=a.get(f'b_{start}_{end}',url,end-start+1,headers={
                'Range':f'bytes={start}-{end}','If-Match':head['etag'],'Accept-Encoding':'identity'},recover=recover)
            if note['code']!=206 or note.get('etag')!=head['etag'] or note.get('range')!=f'bytes {start}-{end}/{length}' or len(data)!=end-start+1:
                raise ValueError('Exact immutable ancillary range unavailable')
            return data
        reader=RangeReader(length,131072,get)
        with h5py.File(reader,'r',rdcc_nbytes=45_000_000) as file:
            spec=protocol['sample_policy']
            packet=read_first_fields(file,spec['site_lat_lon'],spec['native_footprints'])
            basic_fields(file,packet)
            admitted=[r for r in packet['pixels'] if r['qa_value'] is not None and r['qa_value']>QA[gas]]
            evidence['qa_pass']=len(admitted)
            fields={'NO2':NO2,'CO':CO,'SO2':SO2}[gas]
            for field in fields:
                if len(admitted)<protocol['quality']['minimum_supported_pixels_per_origin'] and field not in ('tm5_constant_a','tm5_constant_b','cloud_fraction_crb'):
                    continue
                rows=packet['pixels'] if field.startswith('cloud') else admitted or packet['pixels'][:1]
                try:
                    result_meta=sparse_field(file,field,rows,packet['native_axes'])
                    if result_meta is not None:
                        packet['metadata'][field]=result_meta
                except (ValueError,OSError,KeyError) as exc:
                    packet.setdefault('field_failures',{})[field]=str(exc)[:150]
        evidence['status']='NATIVE_QA_AND_ANCILLARIES_READ'
    except (ValueError,OSError,KeyError) as exc:
        evidence['status']=f'{type(exc).__name__}: {str(exc)[:150]}'
    finally:
        if reader is not None:
            reader.close()
        a.release()
    atomically(result,dict(packet,**evidence))
    return evidence['status']


def recoverable(entry):
    label=f'{entry["gas"]}_{entry["asset"]["orbit"]}'
    prior=OUT/f'V88_NATIVE_{label}.json'
    if not prior.exists():
        return False
    return any(load(p).get('failure') in ('ConnectionError','ReadTimeout','ProtocolError') and load(p)['code'] is None
               for p in (private()/label).glob('b_*.json') if not p.stem.endswith('_retry'))


def retry(entry):
    return scene(entry,recover=True)


def run(recover=False):
    scope,_=sealed_scope(SCOPE)
    entries=[r for r in scope['initial'] if recoverable(r)] if recover else scope['initial']
    with ProcessPoolExecutor(max_workers=scope['resource_limits']['concurrent_native_workers']) as pool:
        results=list(pool.map(retry if recover else scene,entries))
    outcome={f'{r["gas"]}_{r["asset"]["orbit"]}':status for r,status in zip(entries,results,strict=True)}
    atomically(OUT/('V88_L2_RECOVERY_STATUS.json' if recover else 'V88_L2_STATUS.json'),outcome)
    return outcome


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--recover',action='store_true')
    print(json.dumps(run(parser.parse_args().recover)))
