"""Screen original native QA using cached blocks and strictly bounded missing ranges."""

from collections import Counter
from datetime import datetime
import re
import sys
from time import monotonic

import numpy as np
from pyproj import Geod
import requests

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_acquire import Budget,retain,send
from .v85_acquire import private as old_hdf5
from .v85_l2 import RangeReader,numeric
from .v85_operator import footprint,overlap_profile,tm5_layers
from .v86_acquire import sparse_field
from .v86_operator import op_inputs
from .v88_kernel_recovery import fill
from .v88_operator import (
    evaluate,model_closure,native_scan_time,preferred_scene,read_models,
)
from .v88_scope import SCOPE,private as private88
from .v84_operator import bracket,pressure_interfaces
from .v89_ads import OUT,load,private

GEOD=Geod(ellps='WGS84')
PLAN=OUT/'V89_SUPPLEMENTARY_PROTOCOL.json'


def selection(lat,lon,qa,start_row,start_col,centre,radius,threshold,keep):
    _,_,distance=GEOD.inv(np.full(lat.shape,centre[1]),np.full(lat.shape,centre[0]),lon,lat)
    overlap=np.isfinite(distance)&(distance<=1000*radius)
    passed=overlap&np.isfinite(qa)&(qa>threshold)
    edge=np.r_[overlap[0,:],overlap[-1,:],overlap[:,0],overlap[:,-1]].any()
    grid=np.argwhere(passed)
    ordered=sorted(grid,key=lambda ij:(distance[tuple(ij)],int(ij[0]),int(ij[1])))[:keep]
    rows=[dict(scanline=int(i)+start_row,ground_pixel=int(j)+start_col,latitude=float(lat[i,j]),longitude=float(lon[i,j]),
               qa_value=float(qa[i,j]),centre_distance_km=float(distance[i,j]/1000)) for i,j in ordered]
    return rows,int(overlap.sum()),int(passed.sum()),bool(edge)


class Scene:
    def __init__(self,orbit,scope,pin,mode):
        self.mode=mode
        self.orbit=orbit
        self.scope=scope
        self.old=private88()/f'NO2_{orbit}'
        self.root=private()/f'NO2_{orbit}'
        self.root.mkdir(exist_ok=True)
        self.head=load(self.old/'head.json')
        self.original=preferred_scene('NO2',orbit)
        self.length=int(self.head['length'])
        self.etag=self.head['etag']
        self.url=self.head['url']
        if (self.original['object_etag']!=self.etag or self.original['object_length']!=self.length
                or not self.url.startswith('https://meeo-s5p.s3.eu-central-1.amazonaws.com/OFFL/')):
            raise ValueError('Original public OFFL identity changed')
        self.cap=scope[f'max_native_{mode}_bytes_per_orbit']
        attempts=scope[f'max_native_{mode}_gets_per_orbit']
        self.budget=Budget(self.root/f'{mode}.sqlite3',dict(request_limit_by_track={mode:attempts},total_attempt_limit=attempts),pin)
        self.reader=RangeReader(self.length,131072,self.get)
        self.cached_bytes=0
        for where,root in (('b_*.json',self.old),('screen_*.json',self.root),('ancillary_*.json',self.root)):
            for path in root.glob(where):
                info=load(path)
                if info['code']!=206 or 'file' not in info:
                    continue
                raw=checked_asset(root,info).read_bytes()
                r=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',info['range'])
                a,b,n=map(int,r.groups())
                if (info['etag']!=self.etag or info['url']!=self.url or n!=self.length or len(raw)!=b-a+1):
                    raise ValueError('Cached native blocks differ from the original pin')
                fill(self.reader,a,raw)
                self.cached_bytes+=len(raw)
        self.started=monotonic()
        self.session=requests.Session()
        self.session.auth=lambda req:req

    def get(self,a,b):
        key=f'{self.mode}_{a}_{b}'
        past=self.budget.records()
        remaining=self.cap-sum(r['bytes'] or 0 for r in past)
        if (len(past)>=self.budget.total or b-a+1>remaining-1 or any(r['purpose']==key or r['end'] is None for r in past)
                or monotonic()-self.started+52>self.scope['max_native_wall_seconds_per_stage']):
            raise ValueError(f'{self.mode} bounds reached before range {a}-{b}')
        try:
            note,raw=send(self.session,self.budget,self.mode,'GET',self.url,key,b-a+1,
                          {'Range':f'bytes={a}-{b}','If-Match':self.etag,'Accept-Encoding':'identity'})
        except (ValueError,OSError,requests.RequestException) as exc:
            row=self.budget.records()[-1]
            note,raw=dict(code=row['status'],bytes=row['bytes'],failure=type(exc).__name__),b''
        if note['code']==206 and note['etag']==self.etag and note['range']==f'bytes {a}-{b}/{self.length}' and len(raw)==b-a+1:
            note=retain(raw,self.root/f'{key}.payload',note)
        atomically(self.root/f'{key}.json',dict(note,url=self.url,scope_sha256=self.budget.pin))
        if 'file' not in note:
            raise ValueError('Exact missing native range response did not qualify')
        return raw

    def close(self):
        self.reader.close()
        self.session.close()
        atomically(OUT/f'V89_NATIVE_{self.orbit}_{self.mode.upper()}_LEDGER.json',self.budget.records())


def screen(scene,h5py):
    with h5py.File(scene.reader,'r') as nc:
        prod=nc['PRODUCT']
        near=scene.original['pixels'][0]
        nrow,ncol=scene.original['native_axes'][1:]
        r=scene.scope['native_index_radius']
        a,b=int(max(0,near['scanline']-r)),int(max(0,near['ground_pixel']-r))
        v=(0,slice(a,min(nrow,near['scanline']+r+1)),slice(b,min(ncol,near['ground_pixel']+r+1)))
        lat,lon,qa=(numeric(prod[name],v)[0] for name in ('latitude','longitude','qa_value'))
        chosen,interest,count,edge=selection(lat,lon,qa,a,b,scene.scope['fixed_center'],scene.scope['radius_km'],
                                     scene.scope['minimum_native_QA_exclusive'],scene.scope['max_ranked_qa_footprints'])
        return dict(geographically_inside_pixels=interest,qa_pass=count,edge_intersects_radius=edge,pixels=chosen)


def prefetch_kernel(scene,file,pixels):
    kernel=file['PRODUCT/averaging_kernel']
    if kernel.chunks is None:
        raise ValueError('Cannot preflight required native HDF chunks')
    absent=set()
    for row in pixels:
        for level in range(0,kernel.shape[-1],kernel.chunks[-1]):
            chunk=kernel.id.get_chunk_info_by_coord((0,row['scanline'],row['ground_pixel'],level))
            if chunk.byte_offset is None or chunk.size<=0:
                raise ValueError('Unexpected missing native kernel chunk')
            absent.update(b for b in range(chunk.byte_offset//scene.reader.block,
                         (chunk.byte_offset+chunk.size-1)//scene.reader.block+1) if b not in scene.reader.cache)
    ranges=[]
    for b in sorted(absent):
        first=b*scene.reader.block
        last=min(scene.length,(b+1)*scene.reader.block)-1
        if ranges and ranges[-1][1]+1==first:
            ranges[-1][1]=last
        else:
            ranges.append([first,last])
    if sum(b-a+1 for a,b in ranges)>scene.cap-sum(r['bytes'] or 0 for r in scene.budget.records())-1:
        raise ValueError('The exact remaining compressed kernel exceeds the recorded byte allocation')
    for a,b in ranges:
        fill(scene.reader,a,scene.get(a,b))
    return ranges


def pressure_ready(row,record,cycle,preds,coeff,xy,steps):
    lo,hi=steps
    t=(native_scan_time(record,row)-cycle).total_seconds()/3600
    if not lo<=t<=hi or (coeff and not np.array_equal(coeff[cycle,lo],coeff[cycle,hi])):
        return None
    weights,_=footprint(row,xy,min(np.diff(sorted(set(xy[:,0])))),min(np.diff(sorted(set(xy[:,1])))))
    p=preds[cycle,lo,'sp',0],preds[cycle,hi,'sp',0]
    ps=bracket(*p,(t-lo)/(hi-lo))
    actual=pressure_interfaces(*coeff[cycle,lo].reshape(2,-1),ps) if coeff else np.stack((np.zeros_like(ps),ps))
    a,b=(record['metadata'][k]['constant'] for k in ('tm5_constant_a','tm5_constant_b'))
    edges,_,trop=tm5_layers(a,b,row['surface_pressure'],row['tm5_tropopause_layer_index'])
    return max(float(overlap_profile(np.zeros(len(actual)-1),actual[:,i],edges)[1][trop].sum())
               for i in np.flatnonzero(weights))


def admitted_native(scene,screen_result,h5py,models,steps):
    preds,coeff,xy,missing=models
    packet={**scene.original,'metadata':{},'pixels':screen_result['pixels'],'target_variables_read':0}
    rows=packet['pixels']
    cycle=datetime.fromisoformat(packet['cycle'])
    fields=('time','latitude_bounds','longitude_bounds','tm5_constant_a','tm5_constant_b',
            'tm5_tropopause_layer_index','surface_pressure')
    if coeff:
        fields+=('air_mass_factor_total','air_mass_factor_troposphere')
    with h5py.File(scene.reader,'r') as f:
        prod=f['PRODUCT']['delta_time']
        for r in rows:
            r['delta_time']=float(numeric(prod,(0,r['scanline']))[0])
        packet['metadata']['delta_time']=dict(units=numeric(prod,(0,rows[0]['scanline']))[1],
                                               shape=list(prod.shape),varying='scanline')
        for k in fields:
            packet['metadata'][k]=sparse_field(f,k,rows,packet['native_axes'])
            if packet['metadata'][k] is None:
                raise ValueError(f'Operator input absent: {k}')
        for r in rows:
            r['measured_uncovered_pressure_pa']=pressure_ready(r,packet,cycle,preds,coeff,xy,steps)
        qualified=[r for r in rows if r['measured_uncovered_pressure_pa'] is not None
                   and r['measured_uncovered_pressure_pa']<=scene.scope['maximum_uncovered_pressure_pa']]
        packet['pressure_complete']=len(qualified)
        packet['kernel_ranges_requested']=[]
        if coeff and len(qualified)>=scene.scope['minimum_full_pressure_footprints_per_origin']:
            packet['kernel_ranges_requested']=prefetch_kernel(scene,f,qualified)
            packet['metadata']['averaging_kernel']=sparse_field(f,'averaging_kernel',qualified,packet['native_axes'])
    packet['operators']=[evaluate(row,packet,{},'NO2',cycle,*steps,preds,coeff,xy) for row in qualified
                         if 'averaging_kernel' in row]
    return packet


def load_models():
    original,_=sealed_scope(SCOPE)
    inputs={}
    for label in ('profile','surface'):
        receipt=OUT/f'V89_ADS_{label.upper()}_RECEIPT.json'
        if label=='profile':
            supplement=OUT/'V89_ADS_FINAL_PROFILE_RECEIPT.json'
            if supplement.exists() and load(supplement)['state']=='DOWNLOADED':
                receipt=supplement
        if not receipt.exists() or load(receipt)['state']!='DOWNLOADED':
            return None,original
        inputs[label]=checked_asset(private(),load(receipt))
    return read_models(inputs,original),original


def load_surface():
    original,_=sealed_scope(SCOPE)
    p=OUT/'V89_ADS_SURFACE_RECEIPT.json'
    if not p.exists() or load(p)['state']!='DOWNLOADED':
        return None
    return read_models({'surface':checked_asset(private(),load(p))},original)


def surface_support(surface,original,scope,pin,h5py,existing):
    """A pressure-domain check on archived surface pressure alone."""
    vals,_,xy,_=surface
    rows=[]
    for case in original['initial']:
        cycle=datetime.fromisoformat(case['cycle'])
        lo,hi=original['steps']
        if not all((cycle,k,'sp',0) in vals for k in (lo,hi)):
            continue
        gas=case['gas']
        orbit=case['asset']['orbit']
        record=preferred_scene(gas,orbit)
        ref=preferred_scene('NO2',orbit)['metadata'] if gas=='SO2' else {}
        for q in record['pixels']:
            if q['qa_value'] is None or q['qa_value']<=({'NO2':.75,'CO':.50,'SO2':.50}[gas]):
                continue
            out=dict(gas=gas,date=case['day'],orbit=orbit,source='V88_POINT_SAMPLE',
                     scanline=q['scanline'],ground_pixel=q['ground_pixel'],gap_pa=None,status=None)
            rows.append(out)
            try:
                pressure,kernel,trop,required,kw=op_inputs(gas,q,record,ref)
                t=(native_scan_time(record,q)-cycle).total_seconds()/3600
                values=bracket(vals[cycle,lo,'sp',0],vals[cycle,hi,'sp',0],(t-lo)/(hi-lo))
                coverage,_=footprint(q,xy,min(np.diff(sorted(set(xy[:,0])))),min(np.diff(sorted(set(xy[:,1])))))
                missing=max(float(overlap_profile([0.],[0.,ps],pressure)[1][required].sum())
                            for ps in values[coverage>0])
                out.update(gap_pa=missing,status='FULL_PRESSURE_DOMAIN' if missing<=.01 else 'PARTIAL_PRESSURE_DOMAIN')
            except (ValueError,KeyError,TypeError) as exc:
                out.update(status=f'INCOMPLETE_{type(exc).__name__}')
    for orbit,r in existing.items():
        if r.get('qa_pass',0)<scope['minimum_full_pressure_footprints_per_origin']:
            continue
        hot=Scene(orbit,scope,pin,'ancillary')
        path=OUT/f'V89_NATIVE_{orbit}_PRESSURE.json'
        try:
            if path.exists():
                checked=load(path)
            else:
                checked=admitted_native(hot,r,h5py,surface,original['steps'])
                atomically(path,checked)
        except (ValueError,OSError,KeyError,requests.RequestException) as exc:
            if not path.exists():
                atomically(path,dict(status='PRESSURE_UNVERIFIED',reason=str(exc)[:140]))
            continue
        finally:
            hot.close()
        for p in checked.get('pixels',[]):
            gap=p.get('measured_uncovered_pressure_pa')
            rows.append(dict(gas='NO2',date=checked['day'],orbit=orbit,source='V89_AUXILIARY_REGION',
                         scanline=p['scanline'],ground_pixel=p['ground_pixel'],gap_pa=gap,
                         status='OUTSIDE_TIME_BRACKET' if gap is None else
                            'FULL_PRESSURE_DOMAIN' if gap<=scope['maximum_uncovered_pressure_pa'] else 'PARTIAL_PRESSURE_DOMAIN'))
    if rows:
        write_csv(OUT/'V89_SURFACE_PRESSURE_CLEARANCE.csv',rows)
    return dict(rows=len(rows),full_domain_by_gas=dict(Counter(r['gas'] for r in rows if r['status']=='FULL_PRESSURE_DOMAIN')),
                full_domain_by_date=dict(Counter(r['date'] for r in rows if r['gas']=='NO2' and r['status']=='FULL_PRESSURE_DOMAIN')))


def do_screen():
    scope,pin=sealed_scope(PLAN)
    sys.path.insert(0,str(old_hdf5()/'reader'))
    import h5py
    result={}
    for orbit in scope['orbits']:
        pending=Scene(orbit,scope,pin,'screen')
        answer=dict(orbit=orbit,scope_sha256=pin,day=pending.original['day'],cache_available_bytes=pending.cached_bytes)
        try:
            answer.update(screen(pending,h5py),status='SCREENED')
        except (ValueError,OSError,requests.RequestException) as exc:
            answer.update(status='SCREEN_INCOMPLETE',reason=str(exc)[:155])
        finally:
            pending.close()
        result[orbit]=answer
    atomically(OUT/'V89_NATIVE_QA_SCREEN.json',result)
    return {k:{n:r.get(n) for n in ('status','geographically_inside_pixels','qa_pass','edge_intersects_radius')} for k,r in result.items()}


def operators():
    scope,pin=sealed_scope(PLAN)
    models,original=load_models()
    by_gas=Counter()
    proof=[]
    native=[]
    if models:
        preds,coeff,xy,missing=models
        for case in original['initial']:
            gas=case['gas']
            orbit=case['asset']['orbit']
            record=preferred_scene(gas,orbit)
            ref=preferred_scene('NO2',orbit)['metadata'] if gas=='SO2' else {}
            row=[evaluate(p,record,ref,gas,datetime.fromisoformat(case['cycle']),*original['steps'],preds,coeff,xy) for p in record['pixels']]
            n=sum(r['status']=='COMPLETE_NATIVE_PRESSURE' for r in row)
            proof.append(dict(gas=gas,date=case['day'],orbit=orbit,source='V88_POINT_SAMPLE',pressure_complete=n,
                             origin_qualified=n>=scope['minimum_full_pressure_footprints_per_origin']))
            native.extend(row)
            by_gas[gas]+=n
    existing=load(OUT/'V89_NATIVE_QA_SCREEN.json')
    surface=load_surface() if not models else None
    pressure_proof=None
    if surface:
        sys.path.insert(0,str(old_hdf5()/'reader'))
        import h5py
        pressure_proof=surface_support(surface,original,scope,pin,h5py,existing)
    if models:
        sys.path.insert(0,str(old_hdf5()/'reader'))
        import h5py
        for orbit,result in existing.items():
            if result.get('qa_pass',0)<scope['minimum_full_pressure_footprints_per_origin']:
                continue
            hot=Scene(orbit,scope,pin,'ancillary')
            path=OUT/f'V89_NATIVE_{orbit}_OPERATOR.json'
            try:
                record=load(path) if path.exists() else admitted_native(hot,result,h5py,models,original['steps'])
            except (ValueError,OSError,KeyError,requests.RequestException) as exc:
                record=dict(operators=[],status='INCOMPLETE',reason=str(exc)[:150])
            finally:
                hot.close()
            if not path.exists():
                atomically(path,record)
            n=sum(r['status']=='COMPLETE_NATIVE_PRESSURE' for r in record['operators'])
            native.extend(record['operators'])
            proof.append(dict(gas='NO2',date=result['day'],orbit=orbit,source='V89_AUXILIARY_REGION',
                              pressure_complete=n,origin_qualified=n>=scope['minimum_full_pressure_footprints_per_origin']))
            by_gas['NO2']+=n
    if native:
        fields=dict.fromkeys(k for r in native for k in r)
        write_csv(OUT/'V89_MODEL_EQUIVALENTS.csv',[{k:r.get(k) for k in fields} for r in native])
    if proof:
        write_csv(OUT/'V89_ORIGIN_QUALIFICATION.csv',proof)
    dates={r['date'] for r in proof if r['gas']=='NO2' and r['origin_qualified']}
    evidence=dict(cams_profile_surface_pair_available=bool(models),surface_batch_available=bool(surface or models),
                  pressure_domain_screen_only=pressure_proof,model_fields_missing=len(missing) if models else None,
                  internal_column_closure=model_closure(preds,coeff) if models else {},
                  qa_candidates_in_late_year=[r['day'] for r in existing.values() if r.get('qa_pass',0)>=3],
                  pressure_complete_pixels=dict(by_gas),qualified_no2_dates=sorted(dates),
                  operator_gate_passed=len(dates)>=scope['min_operator_origins'] and len({d[5:7]<'07' for d in dates})==2,
                  concentration_arrays_read=0,scoring_origins=0,forecast_scores=0,fits=0)
    atomically(OUT/'V89_PHYSICAL_QUALIFICATION.json',evidence)
    return evidence


if __name__=='__main__':
    print(do_screen() if '--screen' in sys.argv else operators())
