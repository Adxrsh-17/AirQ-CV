"""Qualify downloaded Chennai CAMS field metadata and compare grid representativeness."""

import csv
from datetime import UTC, datetime, timedelta
import json
from math import cos, hypot, pi

import numpy as np
import rasterio

from .contract import ROOT
from .v76_ads import OUT as PREVIOUS, atomically, sealed_scope
from .v76_qualification import checked_asset
from .v77_cams import OUT, private

SURFACE={
    'PM2P5':('particulate_matter_2.5um','[kg/m3]'), '10U':('10m_u_component_of_wind','[m/s]'),
    '10V':('10m_v_component_of_wind','[m/s]'), '2T':('2m_temperature','[C]'),
    'SP':('surface_pressure','[Pa]'), 'SUAOD550':('sulphate_aerosol_optical_depth_550nm','[-]'),
}


def grib1_headers(body):
    offset=0
    headers=[]
    while offset<len(body):
        length=int.from_bytes(body[offset+4:offset+7],'big')
        if (body[offset:offset+4]!=b'GRIB' or length<40 or offset+length>len(body)
                or body[offset+7]!=1 or body[offset+length-4:offset+length]!=b'7777'):
            raise ValueError('Invalid or non-GRIB1 surface message')
        pds=body[offset+8:offset+36]
        if pds[4]!=98 or pds[17]!=1 or pds[18]<=0 or pds[20]!=0:
            raise ValueError('Expected ECMWF instantaneous forecasts at positive hour leads')
        headers.append((pds[3],pds[8],pds[18]))
        offset+=length
    return headers


def surface(path,scope):
    requested=scope['request']
    cycle=datetime.fromisoformat(requested['date'][0].split('/')[0]+'T'+requested['time'][0]).replace(tzinfo=UTC)
    expected={(v,int(h)) for v in requested['variable'] for h in requested['leadtime_hour']}
    headers=grib1_headers(path.read_bytes())
    seen=set()
    fields=[]
    with rasterio.open(path) as grid:
        if (grid.count!=len(headers) or not grid.crs.is_geographic
                or grid.transform.a<=0 or grid.transform.e>=0):
            raise ValueError('Unexpected CAMS grid or field inventory')
        for index in grid.indexes:
            tags=grid.tags(index)
            name,unit=SURFACE[tags['GRIB_ELEMENT']]
            table,parameter,lead=headers[index-1]
            init=datetime.fromtimestamp(int(tags['GRIB_REF_TIME']),UTC)
            valid=datetime.fromtimestamp(int(tags['GRIB_VALID_TIME']),UTC)
            k=(name,lead)
            if (k in seen or k not in expected or init!=cycle or valid!=init+timedelta(hours=lead)
                    or int(tags['GRIB_FORECAST_SECONDS'])!=3600*lead or tags['GRIB_UNIT']!=unit):
                raise ValueError('CAMS surface identity, valid clock, unit or lead differs')
            seen.add(k)
            field=grid.read(index,masked=True).compressed()
            data=field[np.isfinite(field)]
            if not data.size:
                raise ValueError('No finite values in a requested field')
            factor=1_000_000_000 if name=='particulate_matter_2.5um' else 1
            fields.append(dict(variable=name,grib1_parameter_table=table,parameter_number=parameter,
                               lead_hours=lead,valid_utc=valid.isoformat(),decoded_unit=unit,
                               reported_scale=factor,reported_unit='µg/m³' if factor!=1 else unit,
                               valid_cells=int(data.size),missing_cells=grid.width*grid.height-int(data.size),
                               minimum=float(data.min())*factor,maximum=float(data.max())*factor))
        if seen!=expected:
            raise ValueError('Missing requested surface field')
        source=ROOT/'experiments/AIRQ_ASTRA_V6_SURFACE_PILOT_20261201/AIRQ_ASTRA_V6_STATION_QUALITY_AUDIT.csv'
        stations=[]
        with source.open(encoding='utf-8-sig',newline='') as handle:
            for site in csv.DictReader(handle):
                lat,lon=float(site['lat']),float(site['lon'])
                row,col=grid.index(lon,lat)
                inside=0<=row<grid.height and 0<=col<grid.width
                point=dict(site=site['authority_site_id'],name=site['name'],inside_crop=inside)
                if inside:
                    x,y=grid.xy(row,col)
                    point.update(row=int(row),col=int(col),latitude_center=y,longitude_center=x,
                                 station_to_center_km=hypot(111.195*(lat-y),111.195*cos(lat*pi/180)*(lon-x)))
                stations.append(point)
        return dict(cycle_utc=cycle.isoformat(),grid_shape=[grid.height,grid.width],
                    resolution_degrees=list(grid.res),bounds_wsen_degrees=list(grid.bounds),
                    station_geometry=stations,distinct_cells_for_covered_stations=len({(s['row'],s['col'])
                         for s in stations if s['inside_crop']}),fields=fields,
                    temporal_support='Instantaneous at forecast valid nodes. No hour-integrated coverage implied.',
                    historical_delivery_verified=False)


def run():
    scope,pin=sealed_scope(PREVIOUS/'V76_GLOBAL_SURFACE_SCOPE.json')
    receipt=json.loads((OUT/'V77_GLOBAL_SURFACE_ACQUISITION.json').read_bytes())
    if receipt['scope_sha256']!=pin:
        raise ValueError('Surface scope differs')
    report=surface(checked_asset(private(),receipt),scope)
    atomically(OUT/'V77_CHENNAI_SURFACE_QUALIFICATION.json',report)
    print(json.dumps({k:report[k] for k in ('grid_shape','distinct_cells_for_covered_stations')}))


if __name__=='__main__':
    run()
