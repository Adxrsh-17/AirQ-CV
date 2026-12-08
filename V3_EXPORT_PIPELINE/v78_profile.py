"""Verify the CAMS profile and calculate descriptive two-level contrasts."""

from collections import defaultdict
import csv
import json
import sys

import numpy as np

from .v76_ads import OUT as V76, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v77_cams import OUT as V77, private as prior_private
from .v78_acquisition import OUT, private

PARAMETERS={
    210011:('sulphate_aerosol','kg kg**-1'),210009:('hydrophilic_black_carbon','kg kg**-1'),
    210121:('nitrogen_dioxide','kg kg**-1'),130:('temperature','K'),
    131:('wind_u','m s**-1'),132:('wind_v','m s**-1'),
}


def level_pressure(coefficients,ps,level):
    halves=np.asarray(coefficients).reshape(2,-1)
    if halves.shape!=(2,138) or not 1<=level<=137 or np.any(np.asarray(ps)<=0):
        raise ValueError('Invalid IFS hybrid coordinate data')
    return (halves[0,level-1:level+1,None]+halves[1,level-1:level+1,None]*ps).mean(axis=0)


def attributes(api,handle):
    keys=('paramId','shortName','units','typeOfLevel','level','stepType','dataType','dataDate','dataTime',
          'validityDate','validityTime','step','Ni','Nj','iDirectionIncrementInDegrees','jDirectionIncrementInDegrees',
          'NV','packingType')
    return {k:api.codes_get(handle,k) for k in keys}


def read_messages(api,path):
    with path.open('rb') as stream:
        while (message:=api.codes_grib_new_from_file(stream)) is not None:
            try:
                yield message
            finally:
                api.codes_release(message)


def qualification(api,profile,surface):
    records={}
    matrix={}
    flags={}
    pv=None
    coords=None
    for m in read_messages(api,profile):
        tags=attributes(api,m)
        key=tags['paramId'],tags['level']
        species,unit=PARAMETERS[key[0]]
        if (key in records or tags['units']!=unit or key[1] not in (130,137) or tags['typeOfLevel']!='hybrid'
                or tags['stepType']!='instant' or tags['dataType']!='fc' or tags['step']!=12
                or (tags['dataDate'],tags['dataTime'],tags['validityDate'],tags['validityTime'])!=(20250401,0,20250401,1200)):
            raise ValueError('Profile identity, cycle, valid time, level or unit differs')
        locations=np.column_stack([api.codes_get_array(m,'latitudes'),api.codes_get_array(m,'longitudes')])
        data=api.codes_get_values(m)
        coefficients=api.codes_get_array(m,'pv')
        if len(data)!=len(locations) or tags['NV']!=276 or (pv is not None and not np.array_equal(pv,coefficients)):
            raise ValueError('Profile cells or hybrid coefficients differ')
        if coords is not None and not np.allclose(coords,locations,rtol=0,atol=1e-8):
            raise ValueError('Profile field coordinates differ')
        if api.codes_get(m,'numberOfMissing') or not np.isfinite(data).all():
            raise ValueError('Unexpected missing profile cells')
        pv,coords=coefficients,locations
        records[key]=dict(tags,variable=species,minimum=float(data.min()),maximum=float(data.max()),values=len(data))
        matrix[key]=data
    if set(records)!={(key,level) for key in PARAMETERS for level in (130,137)}:
        raise ValueError('Downloaded profile inventory differs')
    for m in read_messages(api,surface):
        if api.codes_get(m,'shortName')=='sp' and api.codes_get(m,'step')==12:
            coord=np.column_stack([api.codes_get_array(m,'latitudes'),api.codes_get_array(m,'longitudes')])
            if (not np.allclose(coords,coord,rtol=0,atol=1e-8) or api.codes_get(m,'units')!='Pa'
                    or api.codes_get(m,'dataDate')!=20250401 or api.codes_get(m,'dataTime')!=0):
                raise ValueError('Surface pressure is not compatible with the profile')
            flags['surface_pressure']=api.codes_get_values(m)
    ps=flags['surface_pressure']
    pressures={lev:level_pressure(pv,ps,lev) for lev in (130,137)}
    if not np.all(pressures[130]<pressures[137]):
        raise ValueError('Profile vertical ordering invalid')
    rows=[]
    for key,data in matrix.items():
        variable=records[key]['variable']
        for (lat,lon),value,p in zip(coords,data,pressures[key[1]],strict=True):
            rows.append(dict(lat=lat,lon=lon,hybrid_model_level=key[1],pressure_pa=p,variable=variable,
                             nominal_valid_time='2025-04-01T12:00:00Z',unit=PARAMETERS[key[0]][1],value=value))
    contrasts={}
    for key in (210011,210009,210121):
        difference=matrix[key,137]-matrix[key,130]
        ratio=matrix[key,137]/matrix[key,130]
        contrasts[PARAMETERS[key][0]]=dict(median_ratio_137_to_130=float(np.median(ratio)),
                                          cells_greater_at_137=int(np.count_nonzero(difference>0)))
    return dict(fields=list(records.values()),grid_centres=coords.tolist(),model_levels=[130,137],
                pressure_range_pa={str(lev):[float(p.min()),float(p.max())] for lev,p in pressures.items()},
                diagnostic=contrasts,profile_numeric_cells=len(rows),inferred_geometric_heights=False,
                humidity_mixing_depth_verified=False,historical_delivery_verified=False),rows


def run():
    sys.path.insert(0,str(private()/'codec'))
    import eccodes

    scope,pin=sealed_scope(V76/'V76_GLOBAL_PROFILE_SCOPE.json')
    receipt=json.loads((OUT/'V78_CHENNAI_PROFILE_RECEIPT.json').read_bytes())
    if receipt['scope_sha256']!=pin:
        raise ValueError('Saved profile receipt differs')
    surface=json.loads((V77/'V77_GLOBAL_SURFACE_ACQUISITION.json').read_bytes())
    checks,rows=qualification(eccodes,checked_asset(prior_private(),receipt),checked_asset(prior_private(),surface))
    if set(scope['request']['model_level'])!={str(lev) for lev in checks['model_levels']}:
        raise ValueError('Scope differs from decoded levels')
    checks.update(codec_version=eccodes.codes_get_api_version(),profile_bytes=receipt['bytes'],
                  source_scope_sha256=pin)
    with (OUT/'V78_CHENNAI_PROFILE_FIELDS.csv').open('w',encoding='utf-8',newline='') as stream:
        output=csv.DictWriter(stream,fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    atomically(OUT/'V78_CHENNAI_PROFILE_QUALIFICATION.json',checks)
    print(json.dumps({k:v for k,v in checks.items() if k in ('pressure_range_pa','diagnostic','profile_numeric_cells','codec_version')}))


if __name__=='__main__':
    run()
