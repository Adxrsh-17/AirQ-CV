"""Compare modeled columns on original native footprints without opening retrieval targets."""

from datetime import datetime,timedelta

import numpy as np

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v80_qualify import codec
from .v84_acquire import OUT as V84,SCOPE as CAMS,private as cams_private
from .v84_operator import bracket,partial_moles,pressure_interfaces,read_fields,retrieval_column
from .v85_operator import QA,cached_scene,dataclock,footprint,overlap_profile,tm5_layers
from .v86_acquire import OUT,load


def so2_reference_edges(metadata, no2):
    """Verify version-matched SO2 midpoint coefficients against known TM5 interfaces."""
    values = {}
    for key, tolerance in (('tm5_constant_a',.003),('tm5_constant_b',1e-7)):
        so2 = metadata[key]
        ref = no2[key]
        c = np.asarray(so2['constant']).reshape(-1)
        b = np.asarray(ref['constant'])
        if (b.shape!=(34,2) or c.shape!=(34,) or so2['units']!=ref['units'] or
                not np.allclose(c,b.mean(axis=1),atol=tolerance,rtol=0)):
            raise ValueError('SO2 layer definition does not match the native TM5 interfaces')
        values[key] = b
    return values['tm5_constant_a'],values['tm5_constant_b']


def op_inputs(gas, row, scene, ref):
    metadata = scene['metadata']
    if gas == 'SO2':
        if metadata['averaging_kernel']['units'] != '1':
            raise ValueError('Unexpected SO2 kernel units')
        a,b = so2_reference_edges(metadata,ref)
        edges,order,trop = tm5_layers(a,b,row['surface_pressure'],row['tm5_tropopause_layer_index'])
        kernel = np.asarray(row['averaging_kernel'])[order]
        return edges,kernel,trop,np.ones(len(kernel),bool),{'so2_mode':'operational_prior'}
    if gas == 'NO2':
        edges,order,trop = tm5_layers(metadata['tm5_constant_a']['constant'],metadata['tm5_constant_b']['constant'],
                                     row['surface_pressure'],row['tm5_tropopause_layer_index'])
        return edges,np.asarray(row['averaging_kernel'])[order],trop,trop,dict(tropopause=trop,
                amf_total=row['air_mass_factor_total'],amf_trop=row['air_mass_factor_troposphere'])
    if metadata['pressure_levels']['units'] != 'Pa':
        raise ValueError('Unexpected CO native pressure units')
    kernel = np.asarray(row['column_averaging_kernel'])
    p = np.asarray(row['carbonmonoxide_profile_apriori'])
    return np.r_[.001,row['pressure_levels']],kernel,np.ones(len(kernel),bool),np.ones(len(kernel),bool),dict(prior=p,prior_column=float(kernel@p))


def evaluate(scene,reference,gas,orbit,prior,values,coeff,xy):
    first = orbit == '30346'
    lo,hi = prior['bracket_steps'][:2] if first else prior['bracket_steps'][-2:]
    if not np.array_equal(coeff[lo],coeff[hi]):
        raise ValueError('Model interfaces change within the exact forecast bracket')
    a,b = coeff[lo].reshape(2,-1)
    cycle = datetime.fromisoformat(prior['cycle'])
    begin = cycle+timedelta(hours=lo)
    width = timedelta(hours=hi-lo)
    dy=min(np.diff(sorted(set(xy[:,0])))); dx=min(np.diff(sorted(set(xy[:,1]))))
    rows=[]
    profile = lambda k: np.stack([values[k,gas,z] for z in range(1,prior['profile_levels']+1)])
    for pixel in scene['pixels']:
        stamp = dataclock(scene,pixel)
        part = (stamp-begin)/width
        weights,area = footprint(pixel,xy,dy,dx)
        qa = pixel['qa_value']
        case=dict(species=gas,orbit=orbit,scanline=pixel['scanline'],ground_pixel=pixel['ground_pixel'],
                overpass_utc=stamp.isoformat(),forecast_lead_hours=(stamp-cycle).total_seconds()/3600,
                qa=qa,cloud_fraction_crb=pixel.get('cloud_fraction_crb'),area_km2=area,cells=int(np.count_nonzero(weights)),
                bracket_fraction=part,support='QA_EXCLUDED',native_shape_complete=False,
                maximum_gap_pa=None,minimum_support_fraction=None,raw_relevant_column_mol_m2=None,
                full_kernel_mol_m2=None,common_pressure_kernel_mol_m2=None,within_tropopause_kernel_mol_m2=None,
                endpoint_mass_max_absolute_difference_mol_m2=None,box_1km_mol_m2=None,
                box_7km_mol_m2=None,box_15km_mol_m2=None,error=None)
        rows.append(case)
        if not 0<=part<=1:
            case['support']='OUTSIDE_BRACKET'
            continue
        if qa is None or qa <= QA[gas]:
            continue
        try:
            edges,kernel,trop,required,kw = op_inputs(gas,pixel,scene,reference)
            ps=bracket(values[lo,'sp',0],values[hi,'sp',0],part)
            interfaces=pressure_interfaces(a,b,ps)
            columns=partial_moles(bracket(profile(lo),profile(hi),part),interfaces,gas)
            source_low=partial_moles(profile(lo),pressure_interfaces(a,b,values[lo,'sp',0]),gas)
            source_high=partial_moles(profile(hi),pressure_interfaces(a,b,values[hi,'sp',0]),gas)
            mass_interpolated=bracket(source_low,source_high,part)
            gap=[]; equiv=0.; raw=0.; tropospheric=0.; delta=0.
            for i,w in enumerate(weights):
                if w<=0:
                    continue
                mapped, missing = overlap_profile(columns[:,i],interfaces[:,i],edges)
                mapped_mass,_ = overlap_profile(mass_interpolated[:,i],interfaces[:,i],edges)
                response = retrieval_column(gas,mapped,kernel,**kw)
                equiv += w*response
                raw += w*sum(mapped[trop])
                gap.append(float(sum(missing[required])))
                tropospheric += w*float(kernel[trop]@mapped[trop])
                delta=max(delta,abs(retrieval_column(gas,mapped_mass,kernel,**kw)-response))
            max_gap = max(gap)
            strict = max_gap <= .01
            case.update(support='COMPLETE_NATIVE_PRESSURE' if strict else 'COMMON_PRESSURE_ONLY',
                        native_shape_complete=True,maximum_gap_pa=max_gap,
                        minimum_support_fraction=1-max_gap/float(np.diff(edges)[required].sum()),
                        raw_relevant_column_mol_m2=raw,full_kernel_mol_m2=equiv if strict else None,
                        common_pressure_kernel_mol_m2=None if strict else equiv,
                        within_tropopause_kernel_mol_m2=tropospheric if gas=='SO2' else None,
                        endpoint_mass_max_absolute_difference_mol_m2=delta)
            if gas=='SO2':
                for plume in (1,7,15):
                    scale = pixel.get(f'sulfurdioxide_averaging_kernel_scaling_box_{plume}km')
                    if scale is not None and np.isfinite(scale) and scale>0:
                        case[f'box_{plume}km_mol_m2']=equiv*scale
        except (ValueError,KeyError,TypeError) as exc:
            case.update(support='NATIVE_BOUNDS_OR_OPERATOR_INCOMPLETE',error=str(exc))
    return rows


def run():
    prior,_=sealed_scope(CAMS)
    assets={name:checked_asset(cams_private(),load(V84/f'V84_ADS_{name.upper()}_RECEIPT.json'))
            for name in ('profile','surface')}
    values,coeff,xy,_=read_fields(codec(),prior,assets)
    out=[]
    for gas,orbit in (('SO2','30346'),('SO2','30388'),('NO2','30388'),('CO','30388')):
        name=f'{gas}_{orbit}'
        scene=load(next(p for p in (OUT/f'V86_CHUNK_RECOVERY_{name}.json',OUT/f'V86_RANGE_RECOVERY_{name}.json',
                                   OUT/f'V86_SPARSE_{name}.json') if p.exists()))
        reference=cached_scene('NO2',12,True)['metadata'] if orbit=='30346' else load(OUT/'V86_NATIVE_NO2_30388.json')['metadata']
        if scene['target_variables_read']:
            raise ValueError('Unexpected retrieval access')
        out.extend(evaluate(scene,reference,gas,orbit,prior,values,coeff,xy))
    write_csv(OUT/'V86_NATIVE_OPERATOR_SUPPORT.csv',out)
    receipt=dict(cases=len(out),orbit_count=len({r['orbit'] for r in out}),outcomes_scored=0,retrieval_values_read=0,
                 predictor_vintage_verified=False,complete_96h_window=False,by_species={})
    for gas in ('NO2','CO','SO2'):
        cols=[r for r in out if r['species']==gas]
        receipt['by_species'][gas]=dict(pixels=len(cols),qa_pass=sum(r['qa']>QA[gas] for r in cols),
            strict_complete=sum(r['support']=='COMPLETE_NATIVE_PRESSURE' for r in cols),
            pressure_partial=sum(r['support']=='COMMON_PRESSURE_ONLY' for r in cols),
            missing_or_outside=sum(r['support'] in ('NATIVE_BOUNDS_OR_OPERATOR_INCOMPLETE','OUTSIDE_BRACKET') for r in cols))
    atomically(OUT/'V86_NATIVE_OPERATOR_VERIFICATION.json',receipt)
    return receipt


if __name__ == '__main__':
    print(run())
