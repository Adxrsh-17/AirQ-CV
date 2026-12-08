"""Check model-column closure and apply explicit pressure-space scene operators."""

from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_profile import read_messages
from .v78_roster import write_csv
from .v80_qualify import COLUMNS, clock, codec, field
from .v84_acquire import OUT, SCOPE, private

PROFILE={'no2':'NO2','co':'CO','so2':'SO2'}
MOLE={species:molar for species,_,molar in COLUMNS.values() if molar}
G=9.80665


def pressure_interfaces(a, b, sp):
    a=np.asarray(a,float)
    b=np.asarray(b,float)
    sp=np.asarray(sp,float)
    if (a.shape!=b.shape or a.ndim!=1 or not len(a)>1 or sp.ndim!=1 or
            not np.isfinite(np.r_[a,b,sp]).all() or np.any(sp<=0)):
        raise ValueError('Invalid hybrid pressure input')
    p=a[:,None]+b[:,None]*sp
    if not np.allclose(p[0],0,atol=.1) or not np.allclose(p[-1],sp,atol=.1) or np.any(np.diff(p,axis=0)<=0):
        raise ValueError('Incomplete or reversed pressure column')
    return p


def partial_moles(q, p, species):
    q=np.asarray(q,float); p=np.asarray(p,float)
    dp=np.diff(p,axis=0)
    if q.shape!=dp.shape or not np.isfinite(q).all() or not np.isfinite(dp).all() or np.any(dp<=0):
        raise ValueError('Mass mixing ratios and pressure thickness differ')
    return q*dp/(G*MOLE[species])


def remap(parts, source, destination):
    """Integrate over overlap in pressure with constant mixing ratio per source layer."""
    parts=np.asarray(parts,float); source=np.asarray(source,float); dest=np.asarray(destination,float)
    if parts.ndim!=1 or source.ndim!=1 or dest.ndim!=1 or len(parts)+1!=len(source) or len(dest)<2:
        raise ValueError('Conservative remap expects complete one-dimensional columns')
    if (not np.isfinite(np.r_[parts,source,dest]).all() or np.any(np.diff(source)<=0) or
            np.any(np.diff(dest)<=0) or dest[0]<source[0]-.01 or dest[-1]>source[-1]+.01):
        raise ValueError('Scene interfaces extend beyond valid model air mass')
    upper=np.minimum(dest[1:,None],source[None,1:])
    lower=np.maximum(dest[:-1,None],source[None,:-1])
    fraction=np.maximum(upper-lower,0)/np.diff(source)
    return fraction@parts


def retrieval_column(species, parts, kernel, *, tropopause=None, amf_total=None, amf_trop=None,
                     prior=None, prior_column=None, so2_mode=None):
    """Apply a documented linear observable on already co-located retrieval layers."""
    q=np.asarray(parts,float); k=np.asarray(kernel,float)
    if q.ndim!=1 or q.shape!=k.shape or not len(q) or not np.isfinite(np.r_[q,k]).all():
        raise ValueError('Missing or incompatible retrieval kernel')
    if species=='NO2':
        troposphere=np.asarray(tropopause)
        if (troposphere.dtype!=bool or troposphere.shape!=q.shape or
                np.any(np.diff(troposphere.astype(int))<0) or not np.any(troposphere) or
                amf_total is None or amf_trop is None or
                not (np.isfinite(amf_total) and np.isfinite(amf_trop) and amf_total>0 and amf_trop>0)):
            raise ValueError('NO2 requires a contiguous lower troposphere and positive paired AMFs')
        return float((k[troposphere]@q[troposphere])*amf_total/amf_trop)
    if species=='CO':
        a=np.asarray(prior,float)
        if a.shape!=q.shape or prior_column is None or not np.isfinite(a).all() or not np.isfinite(prior_column):
            raise ValueError('CO requires the product-consistent reference column and profile')
        return float(prior_column+k@(q-a))
    if species=='SO2' and so2_mode in ('operational_prior','1km','7km','15km'):
        return float(k@q)
    raise ValueError('SO2 requires a kernel matched to the declared plume product')


def bracket(low, high, fraction):
    if not np.isfinite(fraction) or not 0<=fraction<=1:
        raise ValueError('Scene time lies outside an exact forecast cycle bracket')
    low=np.asarray(low,float); high=np.asarray(high,float)
    if low.shape!=high.shape or not np.isfinite(low).all() or not np.isfinite(high).all():
        raise ValueError('Forecast bracket has incomplete fields')
    return low*(1-fraction)+high*fraction


def footprint_weights(latlon, lat_step, lon_step, footprint):
    """Intersect a common lon/lat footprint with the cell envelopes in equal-area space."""
    projected=Transformer.from_crs('EPSG:4326','EPSG:6933',always_xy=True).transform
    sensor=transform(projected,footprint)
    if not footprint.is_valid or sensor.area<=0 or lat_step<=0 or lon_step<=0:
        raise ValueError('Invalid footprint or grid spacing')
    areas=[]
    for lat,lon in latlon:
        cell=box(lon-lon_step/2,lat-lat_step/2,lon+lon_step/2,lat+lat_step/2)
        areas.append(transform(projected,cell).intersection(sensor).area)
    weights=np.array(areas)/sensor.area
    if not np.isclose(weights.sum(),1,rtol=0,atol=1e-8):
        raise ValueError('Footprint coverage is incomplete')
    return weights


@contextmanager
def grib_input(source,stem):
    with source.open('rb') as f:
        head=f.read(4)
    if head==b'GRIB':
        yield source
        return
    with ZipFile(source) as bundle:
        files=[x for x in bundle.infolist() if not x.is_dir()]
        if len(files)!=1 or files[0].file_size>12_000_000:
            raise ValueError('Unexpected CAMS GRIB wrapper')
        data=bundle.read(files[0])
    if not data.startswith(b'GRIB'):
        raise ValueError('Wrapper did not contain GRIB')
    path=private()/f'cams_{stem}.decode.part'
    with path.open('xb') as stream:
        stream.write(data)
    try:
        yield path
    finally:
        path.unlink()


def read_fields(api,scope,paths):
    fields={}
    coefficients={}
    coords=None
    expected=set(scope['bracket_steps'])
    cycle=datetime.fromisoformat(scope['cycle'])
    headers={}
    for kind,path in paths.items():
        with grib_input(path,kind) as file:
            for m in read_messages(api,file):
                init,step,_=clock(api,m)
                tag=field(api,m,'shortName')
                level=field(api,m,'level')
                units=field(api,m,'units')
                field_kind=field(api,m,'typeOfLevel')
                if kind=='profile':
                    source_ids={'no2':210121,'so2':210122,'co':210123}
                    if (tag not in PROFILE or units!='kg kg**-1' or field_kind!='hybrid' or
                            field(api,m,'paramId')!=source_ids[tag]):
                        raise ValueError(f'Unexpected CAMS profile header {tag} {units} {field_kind}')
                    key=(step,PROFILE[tag],level)
                    pv=api.codes_get_array(m,'pv')
                    if len(pv)!=2*(scope['profile_levels']+1):
                        raise ValueError('Full IFS half-level coefficients missing')
                    if step in coefficients and not np.array_equal(pv,coefficients[step]):
                        raise ValueError('Cycle varies hybrid vertical coefficients across fields')
                    coefficients[step]=pv
                else:
                    required={'sp':('Pa',134),'tcno2':('kg m**-2',210125),
                              'tcco':('kg m**-2',210127),'tcso2':('kg m**-2',210126)}
                    if (tag not in required or (units,field(api,m,'paramId'))!=required[tag] or field_kind!='surface'):
                        raise ValueError(f'Unexpected CAMS surface/column header {tag} {units}')
                    key=(step,tag,0)
                if init!=cycle or step not in expected or key in fields or api.codes_get(m,'numberOfMissing'):
                    raise ValueError('Duplicate, missing or out-of-scope grid field')
                xy=np.column_stack([api.codes_get_array(m,'latitudes'),api.codes_get_array(m,'longitudes')])
                data=api.codes_get_values(m)
                if len(xy)!=len(data) or not np.isfinite(data).all() or (coords is not None and
                        not np.allclose(xy,coords,rtol=0,atol=1e-8)):
                    raise ValueError('Profile columns and surface pressure are not co-located')
                coords=xy
                fields[key]=data
                headers[tag]=(units,field_kind,field(api,m,'paramId'))
    expected_profile={(s,g,i) for s in expected for g in MOLE for i in range(1,scope['profile_levels']+1)}
    expected_surface={(s,n,0) for s in expected for n in ('sp','tcno2','tcco','tcso2')}
    if fields.keys()!=(expected_profile|expected_surface):
        raise ValueError('Incomplete vertical or bracket inventory')
    return fields,coefficients,coords,headers


def run():
    start=perf_counter()
    scope,pin=sealed_scope(SCOPE)
    proofs={k:json.loads((OUT/f'V84_ADS_{k.upper()}_RECEIPT.json').read_bytes()) for k in ('profile','surface')}
    if any(r['scope_sha256']!=pin or r['state']!='DOWNLOADED' for r in proofs.values()):
        raise ValueError('Both profile and pressure/column assets must be verified')
    assets={k:checked_asset(private(),p) for k,p in proofs.items()}
    fields,coeff,xy,headers=read_fields(codec(),scope,assets)
    results=[]
    summ={}
    steps=scope['bracket_steps']
    def layers(step,species):
        return np.stack([fields[step,species,i] for i in range(1,scope['profile_levels']+1)])
    for step in steps:
        a,b=coeff[step].reshape(2,-1)
        p=pressure_interfaces(a,b,fields[step,'sp',0])
        for tc,(species,units,molar) in COLUMNS.items():
            if not molar:
                continue
            model=partial_moles(layers(step,species),p,species).sum(axis=0)
            archived=fields[step,tc,0]/molar
            for (lat,lon),forward,raw,sp in zip(xy,model,archived,p[-1],strict=True):
                rel=float((forward-raw)/raw) if raw!=0 else None
                results.append(dict(species=species,step=step,lat=lat,lon=lon,surface_pressure_pa=sp,
                                    integrated_mol_m2=forward,archived_mol_m2=raw,relative_delta=rel))
    for gas in MOLE:
        selected=[abs(r['relative_delta']) for r in results if r['species']==gas and r['relative_delta'] is not None]
        summ[gas]=dict(cases=len(selected),median_absolute_relative_delta=float(np.median(selected)),
                       p95_absolute_relative_delta=float(np.quantile(selected,.95)),max_absolute_relative_delta=max(selected))
    sensitivity=[]
    lat_step=min(np.diff(sorted(set(xy[:,0]))))
    lon_step=min(np.diff(sorted(set(xy[:,1]))))
    synthetic_footprint=box(80.17,13.37,80.23,13.43)
    footprint=footprint_weights(xy,lat_step,lon_step,synthetic_footprint)
    for lo,hi in zip(steps[::2],steps[1::2],strict=True):
        if not np.array_equal(coeff[lo],coeff[hi]):
            raise ValueError('Forecast bracket has different hybrid coordinate revisions')
        a,b=coeff[lo].reshape(2,-1)
        sp=bracket(fields[lo,'sp',0],fields[hi,'sp',0],.5)
        pressure=pressure_interfaces(a,b,sp)
        # Synthetic footprints spanning each grid cell. The operator is exercised
        # on actual forecast profiles without reading any observed retrieval.
        for gas in MOLE:
            partial=partial_moles(bracket(layers(lo,gas),layers(hi,gas),.5),pressure,gas)
            ratios=[]
            columns=[]
            for i in range(len(xy)):
                edge=np.linspace(0,sp[i],21)
                q=remap(partial[:,i],pressure[:,i],edge)
                if not np.isclose(sum(q),sum(partial[:,i]),rtol=1e-12,atol=1e-15):
                    raise ValueError('Pressure remap lost column mass')
                k=np.linspace(1.1,.35,len(q))
                kw={'NO2':dict(tropopause=edge[1:]>=30000,amf_total=1.5,amf_trop=1.2),
                    'CO':dict(prior=.8*q,prior_column=float(k@(.8*q))),
                    'SO2':dict(so2_mode='1km')}[gas]
                visible=retrieval_column(gas,q,k,**kw)
                columns.append(visible)
                if q.sum()!=0:
                    ratios.append(float(visible/q.sum()))
            sensitivity.append(dict(species=gas,bracket=f'{lo}-{hi}',grid_cells=len(xy),
                                    synthetic_median_weighted_over_unsmoothed=float(np.median(ratios)),
                                    footprint_intersected_cells=int(np.count_nonzero(footprint)),
                                    footprint_model_equivalent_mol_m2=float(footprint@columns)))
    csv_path=OUT/'V84_CHENNAI_MASS_CLOSURE.csv'
    write_csv(csv_path,results)
    proof=dict(scope_sha256=pin,payloads={k:v['sha256'] for k,v in proofs.items()},expected_fields=len(fields),
               cells=len(xy),grid_latitudes=sorted(set(xy[:,0])),grid_longitudes=sorted(set(xy[:,1])),
               geometry_receipt_sha256=sha256(csv_path.read_bytes()).hexdigest(),unit='mol m-2',
               headers=headers,closure=summ,synthetic_sensitivity=sensitivity,
               mass_closure_within_predeclared_p95_one_percent={g:r['p95_absolute_relative_delta']<=.01 for g,r in summ.items()},
               synthetic_footprint_wgs84_bbox=list(synthetic_footprint.bounds),
               forecast_bracket_leads=steps,retrieval_payloads_read=0,protected_target_access=False,
               historical_issue_time_delivery_verified=False,elapsed_seconds=perf_counter()-start)
    atomically(OUT/'V84_CHENNAI_OPERATOR_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(json.dumps(run()))
