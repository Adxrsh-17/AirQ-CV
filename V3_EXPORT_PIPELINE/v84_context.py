"""Window-read a single HRRR example and independent ambient reference candidates."""

from datetime import datetime
from email.utils import parsedate_to_datetime
import json
from math import atan2, cos, degrees, hypot, radians, sin

import requests
from pyproj import Geod, Proj

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_profile import read_messages
from .v78_roster import write_csv
from .v80_acquire import Budget, field_bounds
from .v80_qualify import clock, codec, field
from .v84_acquire import OUT, private
from .v84_qualify import qualify_ambient
from .v84_us import transfer


def earth_wind(u,v,lon,lat,projection):
    """Rotate the native Lambert grid basis into true east/north at a point."""
    x,y=projection(lon,lat)
    north_lon,north_lat=projection(x,y+100,inverse=True)
    north=Geod(ellps='WGS84').inv(lon,lat,north_lon,north_lat)[0]
    theta=radians(north)
    return u*cos(theta)+v*sin(theta),-u*sin(theta)+v*cos(theta),north


def run():
    scope,pin=sealed_scope(OUT/'V84_CONTEXT_SCOPE.json')
    budget=Budget(private()/'context_attempts.sqlite3',scope,pin)
    ambient=[]; fields={}
    try:
        with requests.Session() as session:
            session.auth=lambda req: req
            notes={k:transfer(session,budget,scope,k,v) for k,v in scope['assets'].items()}
            for key,region in [('aqs_henderson',dict(state_fips='21',counties=['101'],coords=scope['context_sites']['gibson_source'])),
                               ('aqs_dunn',dict(state_fips='38',counties=['025'],coords=scope['context_sites']['mercer_source']))]:
                proof=notes[key]
                if proof['code']==200 and 'file' in proof:
                    ambient.extend(dict(context=key,**item) for item in
                                   qualify_ambient(checked_asset(private(),proof).read_bytes(),region,['2024-07-01','2024-07-02']))
            head=notes['hrrr_head']
            index=notes['hrrr_idx']
            if head['code']!=200 or index['code']!=200:
                raise ValueError('HRRR metadata unavailable')
            raw=checked_asset(private(),index).read_bytes()
            proposed=list(field_bounds(raw,scope['fields'],scope['lead'],int(head['length'])))
            disposition=OUT/'V84_HRRR_RANGE_PREFLIGHT.json'
            sizes={name:end-start+1 for name,_,start,end in proposed}
            past=sum((r['bytes'] or 0) for r in budget.records() if not r['purpose'] in
                     {'hrrr_'+name.lower() for name in sizes})
            chosen=scope['fields'] if sum(sizes.values())+past<scope['max_received_bytes'] else scope['fields'][:2]
            if chosen!=scope['fields'] and {name for name,_ in chosen}!={'UGRD','VGRD'}:
                raise ValueError('A complete wind pair takes precedence within the registered byte cap')
            atomically(disposition,dict(requested_message_bytes=sizes,chosen=chosen,background_and_metadata_bytes=past,
                                       max_received_bytes=scope['max_received_bytes']))
            for name,level,start,end in proposed:
                if [name,level] not in chosen:
                    continue
                cap=end-start+1
                headers={'Range':f'bytes={start}-{end}','If-Match':head['etag']}
                item=transfer(session,budget,scope,'hrrr_'+name.lower(),(scope['forecast_object'],cap),headers)
                if (item['code']!=206 or item['bytes']!=cap or item['etag']!=head['etag'] or
                        item['range']!=f'bytes {start}-{end}/{head["length"]}'):
                    raise ValueError('Unverified HRRR range')
                fields[name]=item
    finally:
        atomically(OUT/'V84_CONTEXT_LEDGER.json',budget.records())
    api=codec()
    regions={}
    release=parsedate_to_datetime(head['modified'])
    basis=None
    for name,proof in fields.items():
        for m in read_messages(api,checked_asset(private(),proof)):
            started,lead,valid=clock(api,m)
            unit=field(api,m,'units')
            grid=field(api,m,'gridType')
            if started!=datetime.fromisoformat(scope['cycle']) or lead!=scope['lead'] or grid!='lambert':
                raise ValueError('Unexpected HRRR cycle or grid')
            if name in ('UGRD','VGRD'):
                tags=tuple(field(api,m,k) for k in ('uvRelativeToGrid','LoVInDegrees','LaDInDegrees',
                                                   'Latin1InDegrees','Latin2InDegrees','radius'))
                expected='10u' if name=='UGRD' else '10v'
                if unit!='m s**-1' or field(api,m,'shortName')!=expected or (basis is not None and tags!=basis):
                    raise ValueError('Wind component or grid-relative basis differs')
                basis=tags
            for site,(lat,lon) in scope['context_sites'].items():
                coord=api.codes_grib_find_nearest(m,lat,lon)[0]
                lon=(coord['lon']+180)%360-180
                record=regions.setdefault(site,dict(grid_type=grid,valid_time=valid.isoformat(),
                                                   cell_lat=coord['lat'],cell_lon=lon,
                                                   distance_km=coord['distance'],grid_dx_m=field(api,m,'DxInMetres')))
                if record['cell_lon']!=lon or record['cell_lat']!=coord['lat']:
                    raise ValueError('Wind components differ in spatial support')
                record[name]=float(coord['value'])
                record[name+'_unit']=unit
    grid_relative,lon0,lat0,lat1,lat2,radius=basis
    proj=Proj(proj='lcc',lon_0=lon0,lat_0=lat0,lat_1=lat1,lat_2=lat2,R=radius)
    for item in regions.values():
        u,v=item['UGRD'],item['VGRD']
        east,north,angle=earth_wind(u,v,item['cell_lon'],item['cell_lat'],proj) if grid_relative else (u,v,0.0)
        item.update(grid_relative=bool(grid_relative),grid_north_true_bearing=angle,wind_east_m_s=east,wind_north_m_s=north,
                    speed_m_s=hypot(east,north),flow_to_degrees=(degrees(atan2(east,north))+360)%360)
    if ambient:
        write_csv(OUT/'V84_SO2_BACKGROUND_CANDIDATES.csv',ambient)
    write_csv(OUT/'V84_HRRR_POINT_CHECK.csv',[dict(site=s,**r) for s,r in regions.items()])
    result=dict(scope_sha256=pin,fields=len(fields),met_recovered=True,physical_fields=sorted(fields),
                mixing_height_recovered='HPBL' in fields,
                publication_object_last_modified=release.isoformat(),
                last_modified_before_nominal_issue=release<=datetime.fromisoformat(scope['nominal_issue']),
                exact_provider_delivery_proven=False,background_series=len(ambient),causal_background_qualified=False,
                target_access=False)
    atomically(OUT/'V84_CONTEXT_VERIFICATION.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(run()))
