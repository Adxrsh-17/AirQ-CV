"""Apply the frozen native operators to multi-origin archived predictor slices."""

from contextlib import contextmanager
from datetime import datetime,timedelta
from zipfile import ZipFile

import numpy as np
from pyproj import Geod
from shapely.geometry import Polygon

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_profile import read_messages
from .v78_roster import write_csv
from .v80_qualify import clock,codec,field
from .v84_operator import MOLE,bracket,partial_moles,pressure_interfaces,retrieval_column
from .v85_operator import QA,dataclock,footprint,overlap_profile
from .v86_acquire import load
from .v86_operator import op_inputs
from .v88_scope import OUT,PROTO,SCOPE,private

PROFILE={'no2':('NO2',210121),'co':('CO',210123),'so2':('SO2',210122)}
SURFACE={'sp':('Pa',134),'tcno2':('kg m**-2',210125),'tcco':('kg m**-2',210127),'tcso2':('kg m**-2',210126)}
ARCHIVED_COLUMN={'NO2':'tcno2','CO':'tcco','SO2':'tcso2'}
GEOD=Geod(ellps='WGS84')


@contextmanager
def grib(path,kind):
    with path.open('rb') as stream:
        header=stream.read(4)
    if header==b'GRIB':
        yield path
        return
    with ZipFile(path) as zipped:
        members=[m for m in zipped.infolist() if not m.is_dir()]
        if len(members)!=1 or members[0].file_size>24000000:
            raise ValueError('Unexpected or oversized forecast container')
        payload=zipped.read(members[0])
    if not payload.startswith(b'GRIB'):
        raise ValueError('Forecast container did not hold GRIB')
    temp=private()/f'{kind}_decode.grib.part'
    with temp.open('xb') as out:
        out.write(payload)
    try:
        yield temp
    finally:
        temp.unlink()


def read_models(assets,scope):
    api=codec()
    tv=[datetime.fromisoformat(d) for d in scope['ads_cycles']]
    steps=set(scope['steps'])
    coeff,data = {},{}
    xy=None
    for kind,path in assets.items():
        with grib(path,kind) as source:
            for g in read_messages(api,source):
                cycle,lead,valid=clock(api,g)
                fieldname=field(api,g,'shortName')
                unit=field(api,g,'units')
                param=field(api,g,'paramId')
                level=field(api,g,'level')
                vertical=field(api,g,'typeOfLevel')
                if cycle not in tv or lead not in steps or valid!=cycle+timedelta(hours=lead):
                    raise ValueError('Forecast origin or valid-time header differs from the sealed origins')
                if kind=='profile':
                    if fieldname not in PROFILE or (unit,vertical,param)!=('kg kg**-1','hybrid',PROFILE[fieldname][1]) or not 1<=level<=137:
                        raise ValueError('Physical identity of a CAMS profile differs')
                    key=(cycle,lead,PROFILE[fieldname][0],level)
                    pv=api.codes_get_array(g,'pv')
                    stamp=(cycle,lead)
                    if len(pv)!=276 or (stamp in coeff and not np.array_equal(pv,coeff[stamp])):
                        raise ValueError('Invalid model half-level pressure coefficients')
                    coeff[stamp]=pv
                else:
                    if fieldname not in SURFACE or (unit,param)!=SURFACE[fieldname] or vertical!='surface':
                        raise ValueError('Physical identity of a CAMS surface field differs')
                    key=(cycle,lead,fieldname,0)
                grid=np.column_stack((api.codes_get_array(g,'latitudes'),api.codes_get_array(g,'longitudes')))
                vals=api.codes_get_values(g)
                if key in data or not np.isfinite(vals).all() or (xy is not None and not np.allclose(xy,grid,atol=1e-8,rtol=0)):
                    raise ValueError('Duplicate, non-finite or inconsistent CAMS grid fields')
                xy=grid
                data[key]=vals
    expected={(c,s,p,n) for c in tv for s in steps for p in MOLE for n in range(1,138)}
    expected.update((c,s,p,0) for c in tv for s in steps for p in SURFACE)
    if not data.keys()<=expected or xy is None:
        raise ValueError('ADS result lies outside the pinned request')
    missing=expected-data.keys()
    return data,coeff,xy,missing


def model_at(predictions,coefs,cycle,gas,lo,hi,fraction):
    if not np.array_equal(coefs[cycle,lo],coefs[cycle,hi]):
        raise ValueError('Model half-level definition differs between temporal brackets')
    a,b=coefs[cycle,lo].reshape(2,-1)
    pressure=pressure_interfaces(a,b,bracket(predictions[cycle,lo,'sp',0],predictions[cycle,hi,'sp',0],fraction))
    values=lambda h:np.stack([predictions[cycle,h,gas,k] for k in range(1,138)])
    return pressure,partial_moles(bracket(values(lo),values(hi),fraction),pressure,gas)


def model_closure(predictions,coeff):
    errors={gas:[] for gas in MOLE}
    for cycle,lead in coeff:
        border=coeff[cycle,lead].reshape(2,-1)
        sp=predictions.get((cycle,lead,'sp',0))
        if sp is None:
            continue
        pressure=pressure_interfaces(*border,sp)
        for gas in MOLE:
            try:
                profile=np.stack([predictions[cycle,lead,gas,i] for i in range(1,138)])
                total=predictions[cycle,lead,ARCHIVED_COLUMN[gas],0]/MOLE[gas]
            except KeyError:
                continue
            reconstructed=partial_moles(profile,pressure,gas).sum(axis=0)
            keep=np.isfinite(total) & (total>0)
            errors[gas].extend(np.abs(reconstructed[keep]/total[keep]-1).tolist())
    return {gas:dict(cases=len(v),p95_absolute_relative_fraction=float(np.quantile(v,.95)) if v else None)
            for gas,v in errors.items()}


def preferred_scene(gas,ident):
    for suffix in ('_RECOVERED',''):
        path=OUT/f'V88_NATIVE_{gas}_{ident}{suffix}.json'
        if path.exists():
            return load(path)
    return {}


def footprint_geometry(pixel):
    lat=pixel['latitude_bounds']
    lon=pixel['longitude_bounds']
    if len(lat)!=4 or len(lon)!=4 or not Polygon(zip(lon,lat,strict=True)).is_valid:
        raise ValueError('Native pixel corners do not form a valid footprint')
    signed_area,_=GEOD.polygon_area_perimeter(lon,lat)
    area=abs(signed_area)/1e6
    if not np.isfinite(area) or area<=0:
        raise ValueError('Native footprint has no finite area')
    return area


def native_kernel_summary(pixel,scene,reference,gas):
    record=dict(gas=gas,day=scene['day'],scanline=pixel['scanline'],ground_pixel=pixel['ground_pixel'],
                native_kernel_supported=False,bottom_pressure_pa=None,kernel_layers=None,lowest_layer_sensitivity=None,
                so2_1km_scale=None,reason=None)
    try:
        edges,kernel,_,required,kw=op_inputs(gas,pixel,scene,reference)
        if (len(kernel)!=len(edges)-1 or not np.isfinite(np.r_[edges,kernel]).all()
                or not np.all(np.diff(edges)>0) or len(required)!=len(kernel)):
            raise ValueError('Native retrieval pressure and kernel arrays do not align')
        sensitivity=float(kernel[-1])
        if gas=='NO2':
            sensitivity*=kw['amf_total']/kw['amf_trop']
        record.update(native_kernel_supported=True,bottom_pressure_pa=float(edges[-1]),kernel_layers=len(kernel),
                      lowest_layer_sensitivity=sensitivity,
                      so2_1km_scale=pixel.get('sulfurdioxide_averaging_kernel_scaling_box_1km'))
    except (ValueError,KeyError,TypeError) as exc:
        record['reason']=str(exc)[:150]
    return record


def native_scan_time(scene,pixel):
    delta=pixel['delta_time']
    if isinstance(delta,list):
        shape=scene['metadata']['delta_time']['shape']
        if shape!=scene['native_axes'] or len(delta)!=shape[-1]:
            raise ValueError('Native two-dimensional timing axis differs from the selected pixel')
        pixel=dict(pixel,delta_time=delta[pixel['ground_pixel']])
    return dataclock(scene,pixel)


def evaluate(pixel,scene,reference,gas,cycle,lo,hi,preds,coeff,xy):
    result=dict(gas=gas,origin=cycle.isoformat(),date=scene['day'],orbit=scene['asset_key'].rsplit('_',4)[1],
                scanline=pixel['scanline'],ground_pixel=pixel['ground_pixel'],latitude=pixel['latitude'],longitude=pixel['longitude'],
                qa=pixel['qa_value'],target_scan_utc=None,forecast_lead_hours=None,status='QA_EXCLUDED',
                cloud_fraction_crb=pixel.get('cloud_fraction_crb'),footprint_km2=None,model_cells=None,
                pressure_gap_pa=None,raw_common_mol_m2=None,weighted_common_mol_m2=None,
                full_raw_mol_m2=None,full_weighted_mol_m2=None)
    stamp=native_scan_time(scene,pixel)
    result.update(target_scan_utc=stamp.isoformat(),forecast_lead_hours=(stamp-cycle).total_seconds()/3600)
    if result['qa'] is None or result['qa']<=QA[gas]:
        return result
    fraction=(result['forecast_lead_hours']-lo)/(hi-lo)
    if not 0<=fraction<=1:
        result['status']='NATIVE_SCAN_OUTSIDE_MODEL_BRACKET'
        return result
    try:
        dy=min(np.diff(sorted(set(xy[:,0])))); dx=min(np.diff(sorted(set(xy[:,1]))))
        weights,area=footprint(pixel,xy,dy,dx)
        result.update(footprint_km2=area,model_cells=int(np.count_nonzero(weights)))
        edges,kernel,trop,required,kw=op_inputs(gas,pixel,scene,reference)
        p,x=model_at(preds,coeff,cycle,gas,lo,hi,fraction)
        max_gap=0.
        raw,weighted=0.,0.
        for i,w in enumerate(weights):
            if not w:
                continue
            mapped,gaps=overlap_profile(x[:,i],p[:,i],edges)
            max_gap=max(max_gap,float(gaps[required].sum()))
            raw+=w*float(mapped[trop].sum())
            weighted+=w*retrieval_column(gas,mapped,kernel,**kw)
        complete=max_gap<=.01
        result.update(pressure_gap_pa=max_gap,status='COMPLETE_NATIVE_PRESSURE' if complete else 'COMMON_PRESSURE_ONLY',
                      full_raw_mol_m2=raw if complete else None,full_weighted_mol_m2=weighted if complete else None,
                      raw_common_mol_m2=None if complete else raw,weighted_common_mol_m2=None if complete else weighted)
    except (ValueError,TypeError,KeyError) as exc:
        result.update(status='OPERATOR_INPUT_OR_SUPPORT_INCOMPLETE',reason=str(exc)[:160])
    return result


def run():
    scope,pin=sealed_scope(SCOPE)
    protocol,rule=sealed_scope(PROTO)
    if rule!=scope['protocol_sha256'] or scope['target_arrays_authorized']:
        raise ValueError('Qualification stage must exclude concentration arrays')
    model={}
    for kind in ('profile','surface'):
        p=OUT/f'V88_ADS_{kind.upper()}_RECEIPT.json'
        if p.exists():
            receipt=load(p)
            if receipt['scope_sha256']==pin and receipt['state']=='DOWNLOADED':
                model[kind]=checked_asset(private(),receipt)
    model_ready=len(model)==2
    missing=None
    if model_ready:
        vals,pv,xy,missing=read_models(model,scope)
        closure=model_closure(vals,pv)
    else:
        closure={}
    pixels=[]
    descriptors=[]
    kernels=[]
    by_scene=[]
    by_date={}
    qa_by_date={}
    for row in scope['initial']:
        gas=row['gas']
        ident=row['asset']['orbit']
        scene=preferred_scene(gas,ident)
        if scene and (scene['scope_sha256']!=pin or scene['target_variables_read']):
            raise ValueError('Native scene evidence outside the allowed inputs')
        rows=[]
        reference=preferred_scene('NO2',ident).get('metadata',{}) if gas=='SO2' else {}
        if all(k in scene.get('metadata',{}) for k in ('time','delta_time','qa_value')):
            cycle=datetime.fromisoformat(row['cycle'])
            for p in scene['pixels']:
                stamp=native_scan_time(scene,p)
                area=footprint_geometry(p)
                descriptors.append(dict(gas=gas,day=row['day'],orbit=ident,native_utc=stamp.isoformat(),
                    initialization_relative_hours=(stamp-cycle).total_seconds()/3600,scanline=p['scanline'],
                    ground_pixel=p['ground_pixel'],latitude=p['latitude'],longitude=p['longitude'],
                    geodesic_area_km2=area,qa_value=p['qa_value'],qa_pass=p['qa_value'] is not None and p['qa_value']>QA[gas],
                    cloud_fraction_crb=p.get('cloud_fraction_crb'),retrieval_values_accessed=False))
                if descriptors[-1]['qa_pass']:
                    kernels.append(native_kernel_summary(p,scene,reference,gas))
        if model_ready and all(k in scene.get('metadata',{}) for k in ('time','delta_time','qa_value')):
            rows=[evaluate(p,scene,reference,gas,datetime.fromisoformat(row['cycle']),*scope['steps'],vals,pv,xy)
                  for p in scene['pixels']]
            pixels.extend(rows)
        strict=sum(r['status']=='COMPLETE_NATIVE_PRESSURE' for r in rows)
        qualifies=strict>=protocol['quality']['minimum_supported_pixels_per_origin']
        if gas=='NO2':
            by_date[row['day']]=qualifies
            qa_by_date[row['day']]=scene.get('qa_pass',0)>=protocol['quality']['minimum_supported_pixels_per_origin']
        by_scene.append(dict(gas=gas,day=row['day'],orbit=ident,native_pixels=len(scene.get('pixels',[])),
                            qa_admitted=scene.get('qa_pass',0),pressure_complete=strict,
                            common_pressure=sum(r['status']=='COMMON_PRESSURE_ONLY' for r in rows),
                            operator_incomplete=sum(r['status']=='OPERATOR_INPUT_OR_SUPPORT_INCOMPLETE' for r in rows),
                            archived_history_candidate=row.get('archived_history_candidate'),
                            origin_qualified=qualifies,source_status=scene.get('status','NO_SCENE_RECEIPT')))
    if pixels:
        cols=dict.fromkeys(k for r in pixels for k in r)
        write_csv(OUT/'V88_NATIVE_OVERPASS_OPERATOR.csv',[{k:r.get(k) for k in cols} for r in pixels])
    if descriptors:
        write_csv(OUT/'V88_NATIVE_COVERAGE.csv',descriptors)
    if kernels:
        write_csv(OUT/'V88_NATIVE_KERNEL_SUPPORT.csv',kernels)
    write_csv(OUT/'V88_NATIVE_ORIGIN_SUPPORT.csv',by_scene)
    successes=sum(by_date.values())
    halves=len({int(day[5:7])>6 for day,good in by_date.items() if good})
    recorded=dict(actual_model_assets=len(model),absent_grib_fields=len(missing) if missing is not None else None,
                  actual_model_origins=len({k[0] for k in vals}) if model_ready else 0,
                  model_internal_column_closure=closure,
                  qa_only_no2_origins=sum(qa_by_date.values()),
                  qa_only_no2_half_years=len({int(day[5:7])>6 for day,good in qa_by_date.items() if good}),
                  minimum_additional_qa_origins=max(0,protocol['quality']['initial_gate_minimum_qualified_origins']-sum(qa_by_date.values())),
                  native_geometry_cases=len(descriptors),native_operator_cases=len(pixels),
                  valid_native_kernel_cases_by_gas={gas:sum(r['native_kernel_supported'] for r in kernels if r['gas']==gas) for gas in MOLE},
                  qualified_no2_origins=successes,qualified_no2_half_years=halves,
                  continuation_gate_passed=successes>=protocol['quality']['initial_gate_minimum_qualified_origins']
                     and halves>=protocol['quality']['initial_gate_minimum_qualified_half_years'],
                  usable_scoring_folds=0,independent_validation_targets_opened=0,native_concentrations_decoded=0,
                  fit_count=0,forecast_scores=0)
    atomically(OUT/'V88_OVERPASS_QUALIFICATION.json',recorded)
    return recorded


if __name__=='__main__':
    print(run())
