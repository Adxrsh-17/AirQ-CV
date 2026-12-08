"""Apply scene-specific TROPOMI operators to the protected-independent CAMS predictor pilot."""

from datetime import UTC,datetime,timedelta
import json
import sys

import numpy as np
from pyproj import Geod
from shapely.geometry import Point,Polygon

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_qualify import codec
from .v84_acquire import OUT as V84, SCOPE as CAMS,private as cams_private
from .v84_operator import bracket,footprint_weights,partial_moles,pressure_interfaces,read_fields,retrieval_column
from .v85_acquire import OUT,private
from .v85_l2 import RangeReader,read_scene,reuse_ranges

QA={'NO2':.75,'CO':.50,'SO2':.50}


def dataclock(scene,row):
    spec=scene['metadata']
    base_fmt=spec['time']['units']
    delta_fmt=spec['delta_time']['units']
    if not base_fmt.startswith('seconds since ') or not delta_fmt.startswith('milliseconds since '):
        raise ValueError('Native scene clock has unsupported units')
    base=datetime.fromisoformat(base_fmt.split(' since ')[1]).replace(tzinfo=UTC)
    after=datetime.fromisoformat(delta_fmt.split(' since ')[1]).replace(tzinfo=UTC)
    times=spec['time']['constant']
    if len(times)!=1 or base+timedelta(seconds=times[0])!=after:
        raise ValueError('Time reference does not match the native offset epoch')
    return after+timedelta(milliseconds=row['delta_time'])


def tm5_layers(a,b,ps,tropopause_index):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a+b).all() or ps<=0:
        raise ValueError('Invalid TM5 hybrid interface coefficients')
    pressure=a+b*ps
    if np.all(np.diff(pressure.mean(axis=1))<0):
        order=np.arange(len(a)-1,-1,-1)
    else:
        raise ValueError('TM5 native layer index must begin at the surface')
    edges=np.sort(pressure[order],axis=1)
    if (not np.allclose(edges[:-1,1],edges[1:,0],atol=.01,rtol=0) or
            not np.all(edges[:,1]>edges[:,0]) or not np.isclose(edges[-1,1],ps,atol=.01) or
            not 0<=tropopause_index<len(a) or int(tropopause_index)!=tropopause_index):
        raise ValueError('TM5 pressure bounds or tropopause identifier differ')
    return np.r_[edges[:,0],edges[-1,1]],order,order<=tropopause_index


def overlap_profile(column,source_edges,target_edges):
    """Integrate only physically supported air mass and report any unfilled pressure."""
    column=np.asarray(column,float); source_edges=np.asarray(source_edges,float); target_edges=np.asarray(target_edges,float)
    src_dp=np.diff(source_edges); dst_dp=np.diff(target_edges)
    if (not np.isfinite(np.r_[column,source_edges,target_edges]).all() or len(src_dp)!=len(column)
            or not np.all(src_dp>0) or not np.all(dst_dp>0)):
        raise ValueError('Vertical overlap requires finite pressure boundaries and positive layer thickness')
    a=np.minimum(target_edges[1:,None],source_edges[None,1:])
    b=np.maximum(target_edges[:-1,None],source_edges[None,:-1])
    coverage=np.maximum(a-b,0)
    missing=np.maximum(0,dst_dp-coverage.sum(axis=1))
    return (coverage/src_dp)@column,missing


def footprint(row,coords,dy,dx):
    lat,lon=row['latitude_bounds'],row['longitude_bounds']
    if len(lat)!=4 or len(lon)!=4:
        raise ValueError('Native pixel does not have four corners')
    shape=Polygon(list(zip(lon,lat,strict=True)))
    if not shape.is_valid or not shape.covers(Point(row['longitude'],row['latitude'])):
        raise ValueError('Footprint centre or corners are inconsistent')
    square_m=abs(Geod(ellps='WGS84').polygon_area_perimeter(lon,lat)[0])
    return footprint_weights(coords,dy,dx,shape),square_m/1e6


def cached_scene(gas, keep, use_full):
    head=json.loads((OUT/f'V85_L2_HEAD_{gas}_RECEIPT.json').read_bytes())
    geometry=json.loads((OUT/f'V85_NATIVE_{gas}_PARTIAL.json').read_bytes())
    finished=OUT/f'V85_NATIVE_{gas}_FINAL.json'
    if not use_full or not finished.exists():
        return geometry
    default=json.loads(finished.read_bytes())
    scope,_=sealed_scope(OUT/'V85_NATIVE_SCENE_SCOPE.json')
    scope['representative_footprints_per_product']=keep
    fields=list(default['metadata'])
    sys.path.insert(0,str(private()/'reader'))
    import h5py
    def offline(a,b):
        raise ValueError('Exact ancillary is absent in local ranged cache')
    reader=RangeReader(int(head['length']),scope['response_range_preferred_bytes'],offline)
    reader.cache=reuse_ranges(gas,head,reader.block,include_recovery=True,include_final=True)
    try:
        with h5py.File(reader,'r',rdcc_nbytes=32_000_000) as file:
            decoded=read_scene(file,gas,scope,fields)
            if [(r['scanline'],r['ground_pixel']) for r in decoded['pixels']]!=[
                    (r['scanline'],r['ground_pixel']) for r in geometry['pixels']]:
                raise ValueError('Offline ancillary replay changed geometry-selected footprints')
    except (OSError,ValueError):
        decoded=geometry
        first=decoded['pixels'][0]
        if (first['scanline'],first['ground_pixel'])!=(default['pixels'][0]['scanline'],default['pixels'][0]['ground_pixel']):
            raise ValueError('Nearest registered native footprint changed')
        first.update(default['pixels'][0])
        decoded['metadata'].update(default['metadata'])
    finally:
        reader.close()
    return decoded


def run():
    prior,_=sealed_scope(CAMS)
    inventory={}
    for kind in ('profile','surface'):
        record=json.loads((V84/f'V84_ADS_{kind.upper()}_RECEIPT.json').read_bytes())
        inventory[kind]=checked_asset(cams_private(),record)
    values,coeff,xy,_=read_fields(codec(),prior,inventory)
    lo,hi=prior['bracket_steps'][:2]
    if not np.array_equal(coeff[lo],coeff[hi]):
        raise ValueError('CAMS vertical grid changed within the overpass bracket')
    cycle=datetime.fromisoformat(prior['cycle'])
    start,end=cycle+timedelta(hours=lo),cycle+timedelta(hours=hi)
    a,b=coeff[lo].reshape(2,-1)
    dy=min(np.diff(sorted(set(xy[:,0])))); dx=min(np.diff(sorted(set(xy[:,1]))))
    cp={}
    for name in ('V85_CO_PRESSURE_RECOVERY_VERIFICATION.json','V85_CO_PRESSURE_VERIFICATION.json'):
        path=OUT/name
        if path.exists():
            cp=json.loads(path.read_bytes())
            if cp['state']=='NATIVE_PRESSURE_AVAILABLE':
                break
    co={(r['scanline'],r['ground_pixel']):r['layers_pa'] for r in cp.get('pressure_rows',[])}
    cases=[]; preserved={}
    for gas in ('NO2','CO','SO2'):
        scene=cached_scene(gas,12,True)
        preserved[gas]=scene
        for row in scene['pixels']:
            stamp=dataclock(scene,row)
            scale=(stamp-start)/(end-start)
            weights,area=footprint(row,xy,dy,dx)
            qa=row['qa_value']
            eligible=isinstance(qa,(float,int)) and qa>QA[gas]
            out=dict(species=gas,scanline=row['scanline'],ground_pixel=row['ground_pixel'],
                     overpass_utc=stamp.isoformat(),qa_value=qa,qa_eligible=eligible,geo_area_km2=area,
                     cells=int(np.count_nonzero(weights)),grid_weight_max=float(weights.max()),fraction=float(scale),
                     scene_pressure_surface_pa=None,maximum_pressure_gap_pa=None,pressure_gap_area_weighted_pa=None,
                     model_pressure_surface_min_pa=None,model_pressure_surface_max_pa=None,
                     geometric_mapped_column=None,observable_mol_m2=None,strict_complete_operator=False,
                     geometry_status='REAL_NATIVE_PIXEL',evidence_tier='NATIVE_GEOMETRY_ONLY')
            cases.append(out)
            if not 0<=scale<=1:
                out['evidence_tier']='OUTSIDE_FORECAST_BRACKET'
                continue
            if not eligible:
                out['evidence_tier']='QA_EXCLUDED'
                continue
            if gas=='NO2' and all(k in row for k in ('surface_pressure','averaging_kernel','tm5_tropopause_layer_index',
                                                   'air_mass_factor_total','air_mass_factor_troposphere')):
                sun=scene['metadata']
                edges,order,trop=tm5_layers(sun['tm5_constant_a']['constant'],sun['tm5_constant_b']['constant'],
                                          row['surface_pressure'],row['tm5_tropopause_layer_index'])
                kernel=np.asarray(row['averaging_kernel'])[order]
                kw=dict(tropopause=trop,amf_total=row['air_mass_factor_total'],amf_trop=row['air_mass_factor_troposphere'])
            elif gas=='CO' and co.get((row['scanline'],row['ground_pixel'])) and all(k in row for k in
                    ('column_averaging_kernel','carbonmonoxide_profile_apriori')):
                edges=np.r_[.001,co[(row['scanline'],row['ground_pixel'])]]
                kernel=np.asarray(row['column_averaging_kernel'])
                apr=np.asarray(row['carbonmonoxide_profile_apriori'])
                kw=dict(prior=apr,prior_column=float(kernel@apr))
                trop=np.ones(len(kernel),bool)
            else:
                continue
            sp=bracket(values[lo,'sp',0],values[hi,'sp',0],scale)
            pressure=pressure_interfaces(a,b,sp)
            levels=lambda step: np.stack([values[step,gas,l] for l in range(1,prior['profile_levels']+1)])
            columns=partial_moles(bracket(levels(lo),levels(hi),scale),pressure,gas)
            modeled=0.0; equivalent=0.0; max_gap=0.0; avg_gap=0.0
            for i,w in enumerate(weights):
                if w==0:
                    continue
                mapped,gaps=overlap_profile(columns[:,i],pressure[:,i],edges)
                candidate=retrieval_column(gas,mapped,kernel,**kw)
                modeled+=w*sum(mapped[trop])
                equivalent+=w*candidate
                g=float(sum(gaps[trop]))
                max_gap=max(max_gap,g); avg_gap+=w*g
            strict=max_gap<=.01
            out.update(scene_pressure_surface_pa=float(edges[-1]),maximum_pressure_gap_pa=max_gap,
                       pressure_gap_area_weighted_pa=avg_gap,model_pressure_surface_min_pa=float(sp[weights>0].min()),
                       model_pressure_surface_max_pa=float(sp[weights>0].max()),
                       geometric_mapped_column=float(modeled),observable_mol_m2=float(equivalent),
                       strict_complete_operator=strict,evidence_tier='FULL_SCENE_MOL_M2' if strict else 'COMMON_PRESSURE_ONLY')
    write_csv(OUT/'V85_NATIVE_OPERATOR_CASES.csv',cases)
    result={gas:{'native_pixels':sum(r['species']==gas for r in cases),
                 'qa_pass':sum(r['species']==gas and r['qa_eligible'] for r in cases),
                 'bracketed':sum(r['species']==gas and 0<=r['fraction']<=1 for r in cases),
                 'full_operator':sum(r['species']==gas and r['strict_complete_operator'] for r in cases),
                 'common_pressure_operator':sum(r['species']==gas and r['evidence_tier']=='COMMON_PRESSURE_ONLY' for r in cases)}
            for gas in ('NO2','CO','SO2')}
    receipt=dict(retrieval_target_reads=0,cams_historical_delivery_verified=False,
                 complete_96h_predictor_window=False,processed_scene_dates=1,outcomes_scored=0,by_species=result)
    atomically(OUT/'V85_NATIVE_OPERATOR_VERIFICATION.json',receipt)
    return receipt


if __name__=='__main__':
    print(json.dumps(run()))
