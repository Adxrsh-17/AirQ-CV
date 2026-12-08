"""Read only approved unprotected native S5P ancillary variables by sealed S3 ranges."""

import argparse
import io
import json
from math import cos,radians
import re
import sys
from urllib.parse import quote,urlencode
from xml.etree import ElementTree as ET

import numpy as np

from .v76_ads import atomically
from .v76_qualification import checked_asset
from .v85_acquire import OUT,call,http,private,state

MEEO='https://meeo-s5p.s3.eu-central-1.amazonaws.com/'
GROUPS=('PRODUCT','PRODUCT/SUPPORT_DATA/GEOLOCATIONS',
        'PRODUCT/SUPPORT_DATA/DETAILED_RESULTS','PRODUCT/SUPPORT_DATA/INPUT_DATA')


class RangeReader(io.RawIOBase):
    def __init__(self, length, block, get):
        self.length=length
        self.block=block
        self.get=get
        self.at=0
        self.cache={}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=io.SEEK_SET):
        base={io.SEEK_SET:0,io.SEEK_CUR:self.at,io.SEEK_END:self.length}[whence]
        end=base+offset
        if end<0:
            raise ValueError('Negative offset')
        self.at=end
        return end

    def readinto(self, buffer):
        n=max(0,min(len(buffer),self.length-self.at))
        if not n:
            return 0
        stop=self.at+n
        first=self.at//self.block
        last=(stop-1)//self.block
        index=first
        while index<=last:
            if index not in self.cache:
                to=index+1
                while to<=last and to not in self.cache and to-index<12:
                    to+=1
                start=index*self.block
                finish=min(self.length,to*self.block)
                content=self.get(start,finish-1)
                if len(content)!=finish-start:
                    raise ValueError('Wrong response length for HDF5 read')
                for k in range(index,to):
                    left=(k-index)*self.block
                    self.cache[k]=content[left:left+self.block]
            index+=1
        pieces=b''.join(self.cache[index] for index in range(first,last+1))
        delta=self.at-first*self.block
        buffer[:n]=pieces[delta:delta+n]
        self.at=stop
        return n


def read_block(session,scope,budget,gas,url,head,start,end,phase='l2'):
    if not 0<=start<=end<int(head['length']):
        raise ValueError('Byte range outside pinned object')
    key=f'{phase}_{gas}_bytes_{start}_{end}'
    rows=budget.records()
    fresh=not (OUT/f'V85_{key.upper()}_RECEIPT.json').exists()
    used=sum((r['bytes'] or 0) for r in rows if r['purpose'].startswith(f'{phase}_{gas}_bytes_'))
    if fresh and used+end-start+1>scope['per_scene_range_max_bytes']:
        raise ValueError('Per-scene ancillary byte cap')
    note,body=call(session,scope,budget,key,url,cap=end-start+1,
                   headers={'Range':f'bytes={start}-{end}','If-Match':head['etag'],'Accept-Encoding':'identity'})
    if (note['code']!=206 or note.get('etag')!=head['etag'] or
            note.get('range')!=f'bytes {start}-{end}/{head["length"]}' or len(body)!=end-start+1):
        raise ValueError('Server did not honor exact immutable byte range')
    return body


def numeric(ds,key):
    a=np.asarray(ds[key])
    unit=ds.attrs.get('units','')
    if isinstance(unit,(bytes,np.bytes_)):
        unit=unit.decode('ascii')
    fill=ds.attrs.get('_FillValue')
    scalar=lambda k,default: float(np.asarray(ds.attrs.get(k,default)).reshape(-1)[0])
    finite=np.isfinite(a)
    if fill is not None:
        finite&=a!=np.asarray(fill).reshape(-1)[0]
    data=np.where(finite,a.astype(float)*scalar('scale_factor',1)+scalar('add_offset',0),np.nan)
    return data,str(unit)


def locate(lat,lon,point,keep):
    if lat.shape!=lon.shape or len(lat.shape)!=3 or lat.shape[0]!=1:
        raise ValueError('Unexpected native geolocation axes')
    _,rows,cols=lat.shape
    mid=cols//2
    centre=lambda j: float(numeric(lat,(0,j,mid))[0])
    lo,hi=0,rows-1
    ascending=centre(lo)<centre(hi)
    while hi-lo>96:
        k=(lo+hi)//2
        if (centre(k)<point[0])==ascending:
            lo=k
        else:
            hi=k
    r=min(rows-1,max(0,(lo+hi)//2))
    left=max(0,r-180); right=min(rows,r+181)
    y,_=numeric(lat,(0,slice(left,right,12),slice(None,None,15)))
    x,_=numeric(lon,(0,slice(left,right,12),slice(None,None,15)))
    delta=(y-point[0])**2+((x-point[1])*cos(radians(point[0])))**2
    dy,dx=np.unravel_index(np.nanargmin(delta),delta.shape)
    anchor=(left+dy*12,dx*15)
    a=max(0,anchor[0]-14); b=max(0,anchor[1]-14)
    slices=(slice(a,min(rows,anchor[0]+15)),slice(b,min(cols,anchor[1]+15)))
    y,_=numeric(lat,(0,*slices)); x,_=numeric(lon,(0,*slices))
    delta=(y-point[0])**2+((x-point[1])*cos(radians(point[0])))**2
    selected=[]
    for flat in np.argsort(delta,axis=None)[:keep]:
        i,j=np.unravel_index(flat,delta.shape)
        if (not np.isfinite(delta[i,j]) or not 12.6<=y[i,j]<=13.8 or not 79.6<=x[i,j]<=80.8):
            continue
        selected.append((int(i),int(j),float(y[i,j]),float(x[i,j])))
    if len(selected)!=keep:
        raise ValueError('Bounded strip did not locate complete Chennai ancillary sample')
    return slices,selected


def clean(value):
    arr=np.asarray(value)
    if arr.ndim:
        return [clean(x) for x in arr]
    scalar=float(arr.item())
    return scalar if np.isfinite(scalar) else None


def read_scene(f,gas,scope,allowed,checkpoint=None):
    product=f['PRODUCT']
    lat,lon=product['latitude'],product['longitude']
    slices,selected=locate(lat,lon,scope['preferred_point'],scope['representative_footprints_per_product'])
    pixel_as_shape=lat.shape
    ancillary={}
    rows=[dict(scanline=int(slices[0].start+i),ground_pixel=int(slices[1].start+j),latitude=y,longitude=x)
          for i,j,y,x in selected]
    seen=set()
    mappings={}
    for group in GROUPS:
        if group not in f:
            continue
        loc=f[group]
        for k in allowed:
            if k in loc and k not in mappings and k not in ('latitude','longitude'):
                mappings[k]=loc[k]
    packet=dict(gas=gas,native_axes=list(lat.shape),metadata=ancillary,pixels=rows,
                available_ancillary_names=sorted(mappings),target_variables_read=0)
    if checkpoint:
        checkpoint(packet)
    for k in allowed:
        if k not in mappings or k in seen:
            continue
        ds=mappings[k]
        seen.add(k)
        if ds.shape[:3]==pixel_as_shape:
            values,unit=numeric(ds,(0,*slices))
            for row,(i,j,*_) in zip(rows,selected,strict=True):
                row[k]=clean(values[i,j])
            ancillary[k]=dict(path=ds.name,units=unit,shape=list(ds.shape),varying='footprint')
        elif ds.shape[:2]==pixel_as_shape[:2]:
            values,unit=numeric(ds,(0,slices[0]))
            for row,(i,*_) in zip(rows,selected,strict=True):
                row[k]=clean(values[i])
            ancillary[k]=dict(path=ds.name,units=unit,shape=list(ds.shape),varying='scanline')
        elif 0<ds.size<=2048:
            values,unit=numeric(ds,())
            ancillary[k]=dict(path=ds.name,units=unit,shape=list(ds.shape),constant=clean(values))
        if checkpoint:
            checkpoint(packet)
    return packet


def reuse_ranges(gas,head,block,include_recovery=False,include_final=False,include_pressure=False):
    cache={}
    files=list(OUT.glob(f'V85_L2_{gas}_BYTES_*_RECEIPT.json'))
    if include_recovery:
        files.extend(OUT.glob(f'V85_L2_RECOVERY_{gas}_BYTES_*_RECEIPT.json'))
    if include_final:
        files.extend(OUT.glob(f'V85_L2_FINAL_{gas}_BYTES_*_RECEIPT.json'))
    if include_pressure:
        files.extend(OUT.glob(f'V85_CO_PRESSURE_{gas}_BYTES_*_RECEIPT.json'))
    for note in sorted(files):
        raw=json.loads(note.read_bytes())
        if raw.get('etag')!=head['etag'] or not raw.get('range') or raw['code']!=206 or 'file' not in raw:
            continue
        m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',raw['range'])
        if m is None:
            continue
        start,end,length=map(int,m.groups())
        if length!=int(head['length']) or start%block or end-start+1!=raw['bytes'] or raw['url']!=head['url']:
            raise ValueError('Old ranged data differ from pinned object')
        data=checked_asset(private(),raw).read_bytes()
        for off in range(0,len(data),block):
            cache[(start+off)//block]=data[off:off+block]
    return cache


def list_so2(session,scope,budget):
    prefix='OFFL/L2__SO2___/2023/08/22/S5P_OFFL_L2__SO2____20230822T073052_20230822T091221_30346'
    url=MEEO+'?'+urlencode({'list-type':'2','max-keys':'3','prefix':prefix})
    note,body=call(session,scope,budget,'l2_so2_list',url,cap=70000)
    if note['code']!=200:
        return None
    root=ET.fromstring(body)
    keys=[e.text for e in root.iter() if e.tag.endswith('}Key')]
    if len(keys)!=1 or not keys[0].startswith(prefix) or not keys[0].endswith('.nc'):
        return None
    return keys[0]


def run(recovery=False,final=False):
    sys.path.insert(0,str(private()/'reader'))
    import h5py
    scope,budget=state('native_scene')
    prior,_=state('satellite')
    scope['assets']=dict(scope['asset_keys'])
    result={}
    supplementary=None
    stage='NATIVE_SCENE'
    if recovery or final:
        stage='NATIVE_FINAL' if final else 'NATIVE_RECOVERY'
        supplementary,budget=state(stage.lower())
    if final:
        scope['representative_footprints_per_product']=1
    with http() as session:
        try:
            if recovery or final:
                old=json.loads((OUT/'V85_L2_HEAD_SO2_RECEIPT.json').read_bytes())
                found=old['url'].removeprefix(MEEO) if old['code']==200 else None
            else:
                found=list_so2(session,scope,budget)
            if found:
                scope['assets']['SO2']=found
            else:
                result['SO2']='NO_ORIGINAL_OFFL_MATCH'
            for gas,key in scope['assets'].items():
                if not re.fullmatch(r'OFFL/L2__[A-Z0-9_]+/2023/08/22/S5P_OFFL_L2__[A-Z0-9_]+20230822T\d{6}_20230822T\d{6}_30346_\d{2}_\d{6}_\d{8}T\d{6}\.nc',key):
                    raise ValueError('Native object must be on the exact unprotected 30346 orbit')
                path=OUT/(f'V85_NATIVE_{gas}_FINAL.json' if final else f'V85_NATIVE_{gas}.json')
                url=MEEO+quote(key,safe='/')
                if recovery or final:
                    head=json.loads((OUT/f'V85_L2_HEAD_{gas}_RECEIPT.json').read_bytes())
                    if head['url']!=url:
                        raise ValueError('Supplementary asset differs from the original pin')
                else:
                    head,_=call(session,scope,budget,f'l2_head_{gas}',url,cap=20000,method='HEAD')
                if head['code']!=200 or not head.get('etag') or not head.get('length'):
                    result[gas]=f'ARCHIVE_ACCESS_{head["code"]}'
                    continue
                if path.exists():
                    item=json.loads(path.read_bytes())
                    if item['object_etag']!=head['etag'] or item['scope_sha256']!=budget.pin:
                        raise ValueError('The previously read native scene differs')
                    result[gas]=f'CACHED_{len(item["pixels"])}_PIXELS'
                    continue
                get=lambda a,b: read_block(session,supplementary or scope,budget,gas,url,head,a,b,
                                           phase='l2_final' if final else 'l2_recovery' if recovery else 'l2')
                reader=RangeReader(int(head['length']),scope['response_range_preferred_bytes'],get)
                if recovery or final:
                    reader.cache=reuse_ranges(gas,head,scope['response_range_preferred_bytes'],include_recovery=final)
                checkpoint=OUT/(f'V85_NATIVE_{gas}_FINAL_PARTIAL.json' if final else f'V85_NATIVE_{gas}_PARTIAL.json')
                allowed=supplementary['fields'][gas] if (recovery or final) else prior['authorized_ancillaries']
                if not set(allowed)<=set(prior['authorized_ancillaries']):
                    raise ValueError('Supplement included unapproved retrieval array')
                evidence=dict(asset_key=key,object_etag=head['etag'],scope_sha256=budget.pin,
                              object_bytes=int(head['length']),archive_modified=head.get('modified'))
                def save_partial(data):
                    atomically(checkpoint,dict(**data,**evidence))
                try:
                    with h5py.File(reader,'r',rdcc_nbytes=32_000_000) as f:
                        payload=read_scene(f,gas,scope,allowed,save_partial)
                    payload.update(evidence)
                    atomically(path,payload)
                    result[gas]=f'READ_{len(payload["pixels"])}_PIXELS'
                except (ValueError,OSError,KeyError) as exc:
                    result[gas]=f'{type(exc).__name__}: {str(exc)[:160]}'
                finally:
                    reader.close()
        finally:
            atomically(OUT/f'V85_{stage}_LEDGER.json',budget.records())
            atomically(OUT/f'V85_{stage}_STATUS.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--recover',action='store_true')
    parser.add_argument('--finalize',action='store_true')
    args=parser.parse_args()
    print(json.dumps(run(args.recover,args.finalize)))
