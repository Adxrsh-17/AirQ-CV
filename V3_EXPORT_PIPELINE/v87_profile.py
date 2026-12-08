"""Recover physical wind and stability at representative stack heights."""

import argparse
from datetime import UTC,datetime
from math import atan2,degrees,hypot

from pyproj import Proj

from .v76_ads import atomically
from .v76_qualification import checked_asset
from .v78_profile import read_messages
from .v78_roster import write_csv
from .v80_acquire import field_bounds
from .v80_qualify import clock,codec,field
from .v84_context import earth_wind
from .v87_acquire import Fetch,HRRR,OUT,load,private


def message(receipt,cycle,lead,sites):
    api=codec()
    result={}
    path=checked_asset(private(),receipt)
    for m in read_messages(api,path):
        ini,step,valid=clock(api,m)
        if ini!=cycle or step!=lead or field(api,m,'gridType')!='lambert' or result:
            raise ValueError('HRRR message identity, forecast cycle or grid differs')
        for label,latlon in sites.items():
            p=api.codes_grib_find_nearest(m,*latlon)[0]
            result[label]=dict(value=float(p['value']),lat=p['lat'],lon=(p['lon']+180)%360-180,
                               distance_km=p['distance'],units=field(api,m,'units'),valid=valid.isoformat(),
                               short_name=field(api,m,'shortName'),level=field(api,m,'level'),
                               grid_dx_m=field(api,m,'DxInMetres'),
                               basis=tuple(field(api,m,k) for k in ('uvRelativeToGrid','LoVInDegrees','LaDInDegrees',
                                    'Latin1InDegrees','Latin2InDegrees','radius')))
    return result


def components(u,v):
    if u['basis']!=v['basis'] or (u['lat'],u['lon'])!=(v['lat'],v['lon']) or u['units']!=v['units'] or u['units']!='m s**-1':
        raise ValueError('HRRR wind components differ in units or spatial support')
    relative,lon0,lat0,p1,p2,r=u['basis']
    if not relative:
        return u['value'],v['value']
    return earth_wind(u['value'],v['value'],u['lon'],u['lat'],
                      Proj(proj='lcc',lon_0=lon0,lat_0=lat0,lat_1=p1,lat_2=p2,R=r))[:2]


def bracket_height(z,target):
    if any(b<=a for (_,a),(_,b) in zip(z,z[1:])):
        raise ValueError('HRRR layer heights do not increase')
    for (i,a),(j,b) in zip(z,z[1:]):
        if a<=target<=b:
            return i,j,(target-a)/(b-a)
    return None


def surface():
    from .v76_ads import sealed_scope
    from .v87_industrial import PLANTS
    scope,_=sealed_scope(OUT/'V87_SOURCES_SCOPE.json')
    points={k:tuple(v['point']) for k,v in PLANTS.items()}
    result=[]
    for case in load(OUT/'V87_HRRR_INDEX.json'):
        key=case['key']
        stamp=datetime.strptime(case['occurrence']+case['cycle_hour'],'%Y%m%d%H').replace(tzinfo=UTC)
        retrieved={}
        for item in case['messages']:
            if item['exact']:
                retrieved[tuple(item['field'])]=message(load(OUT/f'V87_{item["receipt"].upper()}_RECEIPT.json'),
                                                       stamp,case['lead'],points)
        for label in points:
            mapped={k:v[label] for k,v in retrieved.items()}
            pbl=mapped.get(('HPBL','surface'),{})
            heat=mapped.get(('SHTFL','surface'),{})
            record=dict(cluster=label,case=key,cycle_utc=stamp.isoformat(),lead_hours=case['lead'],
                        valid_utc=pbl.get('valid'),pbl_height_m=pbl.get('value'),pbl_unit=pbl.get('units'),
                        surface_heat_flux=heat.get('value'),heat_flux_unit=heat.get('units'),
                        temp_2m_k=mapped.get(('TMP','2 m above ground'),{}).get('value'))
            for h in (10,80):
                height=f'{h} m above ground'
                if ('UGRD',height) in mapped and ('VGRD',height) in mapped:
                    u,v=components(mapped['UGRD',height],mapped['VGRD',height])
                    record.update({f'flow_to_{h}m_deg':degrees(atan2(u,v))%360,f'speed_{h}m_m_s':hypot(u,v)})
            result.append(record)
    write_csv(OUT/'V87_HRRR_SURFACE_SCREEN.csv',result)
    return result


def run(lower=False):
    track='profile_lower' if lower else 'profile'
    name='PROFILE_LOWER' if lower else 'PROFILE'
    with Fetch(track,f'V87_{name}_SCOPE.json') as a:
        s=a.scope
        cycle=datetime.fromisoformat(s['cycle'])
        lead=s['lead_hours']
        key=cycle.strftime('%Y%m%d_%H')
        old=load(OUT/f'V87_NATIVE_INDEX_{key}_RECEIPT.json')
        index=checked_asset(a.store,old).read_bytes()
        url=HRRR+cycle.strftime('hrrr.%Y%m%d/conus/hrrr.t%Hz.')+f'wrfnatf{lead:02d}.grib2'
        if old['url']!=url+'.idx':
            raise ValueError('Native index is for a different cycle')
        head=load(OUT/'V87_PROFILE_HEAD_RECEIPT.json') if lower else a.get('profile_head',url,0,method='HEAD')[0]
        if head['code']!=200 or not head['etag'] or not head['length']:
            raise ValueError('Native GRIB immutable identity unavailable')
        points={k:tuple(v['point']) for k,v in s['sites'].items()}

        def column(variable,k):
            _,_,lo,hi=next(field_bounds(index,[[variable,f'{k} hybrid level']],lead,int(head['length'])))
            bytes_=hi-lo+1
            hdr={'Range':f'bytes={lo}-{hi}','If-Match':head['etag'],'Accept-Encoding':'identity'}
            original=f'profile_{variable.lower()}_{k}'
            receipt=(load(OUT/f'V87_{original.upper()}_RECEIPT.json') if lower and k==4
                     else a.get(f'{track}_{variable.lower()}_{k}',url,bytes_,headers=hdr)[0])
            if (receipt['url']!=url or receipt['code']!=206 or receipt.get('etag')!=head['etag'] or receipt['bytes']!=bytes_
                    or receipt.get('range')!=f'bytes {lo}-{hi}/{head["length"]}'):
                raise ValueError('Native GRIB immutable message unavailable')
            return message(receipt,cycle,lead,points)

        heights={k:column('HGT',k) for k in s['hybrid_levels']}
        brackets={}
        outputs=[]
        for label,site in s['sites'].items():
            elevation=[(k,v[label]['value']) for k,v in heights.items()]
            brackets[label]=bracket_height(elevation,site['reference_top_msl_m'])
        required={k for r in brackets.values() if r is not None for k in r[:2]}
        fields={(v,k):column(v,k) for k in sorted(required) for v in ('UGRD','VGRD','TMP','PRES')}
        for label,site in s['sites'].items():
            row=dict(cluster=label,reference_top_msl_m=site['reference_top_msl_m'],
                     physical_stack_height_m=site['physical_stack_height_m'],cycle=cycle.isoformat(),lead_hours=lead,
                     support='UNBRACKETED',released_plume_height_verified=False,historical_delivery_verified=False,
                     height_low_m=None,height_high_m=None,flow_to_stack_deg=None,speed_stack_m_s=None,
                     theta_gradient_k_per_km=None,cell_lat=None,cell_lon=None)
            outputs.append(row)
            if brackets[label] is None:
                continue
            i,j,w=brackets[label]
            z0,z1=heights[i][label],heights[j][label]
            if z0['units'] not in ('gpm','m') or z0['units']!=z1['units']:
                raise ValueError('Unexpected native height units')
            wind={}
            theta={}
            for k in (i,j):
                source={v:fields[v,k][label] for v in ('UGRD','VGRD','TMP','PRES')}
                if any(p['lat']!=z0['lat'] or p['lon']!=z0['lon'] for p in source.values()):
                    raise ValueError('Native profile support differs by variable')
                wind[k]=components(source['UGRD'],source['VGRD'])
                if source['TMP']['units']!='K' or source['PRES']['units']!='Pa':
                    raise ValueError('HRRR native temperature/pressure units differ')
                theta[k]=source['TMP']['value']*(100000/source['PRES']['value'])**(287.05/1004)
            u,v=(a*(1-w)+b*w for a,b in zip(wind[i],wind[j]))
            row.update(support='VERTICALLY_BRACKETED_REFERENCE_STACK_TOP',height_low_m=z0['value'],
                       height_high_m=z1['value'],flow_to_stack_deg=degrees(atan2(u,v))%360,
                       speed_stack_m_s=hypot(u,v),theta_gradient_k_per_km=1000*(theta[j]-theta[i])/(z1['value']-z0['value']),
                       cell_lat=z0['lat'],cell_lon=z0['lon'])
        write_csv(OUT/('V87_HRRR_STACK_HEIGHT_SCREEN_LOWER.csv' if lower else 'V87_HRRR_STACK_HEIGHT_SCREEN.csv'),outputs)
        atomically(OUT/f'V87_{name}_VERIFICATION.json',dict(
            paired_sources=len(outputs),vertically_bracketed=sum(x['support'].startswith('VERTICALLY') for x in outputs),
            variant='ORIGINAL_ARCHIVE_HRRR_F02',fit=0,source_hours=1,
            scopes_respected=True,effective_plume_rise_estimated=False,provider_delivery_verified=False))
    return outputs


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--lower',action='store_true')
    print(run(parser.parse_args().lower))
