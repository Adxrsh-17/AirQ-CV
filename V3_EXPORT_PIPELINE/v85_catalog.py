"""Qualify orbit metadata and probe standard authorized ancillary access routes."""

from datetime import datetime,timedelta
import json
from urllib.parse import quote,urlencode

import numpy as np
from shapely.geometry import box,shape
from shapely.ops import unary_union

from .v76_ads import atomically
from .v78_roster import write_csv
from .v84_acquire import OUT as V84
from .v85_acquire import OUT,call,http,state


def records(scope,day):
    start=datetime.fromisoformat(day)
    supported=f'{day}T00:00:00Z,{(start+timedelta(days=1)).date()}T00:00:00Z'
    box_string=','.join(map(str,scope['work_domain']))
    args={'short_name':'S5P_L2__SO2____HiR','bounding_box':box_string,'temporal':supported,
          'page_size':'12','version':'2'}
    return 'https://cmr.earthdata.nasa.gov/search/granules.umm_json?'+urlencode(args)


def run():
    scope,budget=state('satellite')
    original=json.loads((OUT/'V85_CATALOG_SCENES.json').read_bytes())
    proof={}
    access=[]
    with http() as session:
        try:
            for day in scope['dates']:
                k='cmr_so2_'+day[-2:]
                n,body=call(session,scope,budget,k,records(scope,day),cap=400000)
                if n['code']==200:
                    proof[k]=json.loads(body)
            for gas in ('NO2','CO','SO2'):
                folder=f'{scope["sites"]["ceda_list"]}/L2_{gas}/2023/08/22/'
                note,raw=call(session,scope,budget,f'ceda_list_{gas}',folder,cap=100000)
                access.append(dict(provider='CEDA',probe='date_folder',gas=gas,http=note['code'],
                                   bytes=note['bytes'],evidence=note.get('sha256')))
                if gas=='SO2':
                    continue
                p=original[f'catalog_{gas}_22'][0]
                token=p['Name']
                paths=[
                    ('CEDA','archive_head',scope['sites']['ceda_data']+f'/L2_{gas}/2023/08/22/{token}','HEAD'),
                    ('CEDA','dap_header','https://dap.ceda.ac.uk/thredds/dodsC/neodc/sentinel5p/data/'
                     f'L2_{gas}/2023/08/22/{token}.dds','GET'),
                    ('CDSE','product_head',f'https://download.dataspace.copernicus.eu/odata/v1/Products({p["Id"]})/$value','HEAD'),
                ]
                for provider,probe,url,method in paths:
                    n,_=call(session,scope,budget,f'{provider}_{probe}_{gas}',url,cap=100000,method=method)
                    access.append(dict(provider=provider,probe=probe,gas=gas,http=n['code'],bytes=n['bytes'],evidence=n.get('sha256')))
            args={'list-type':'2','max-keys':'4','prefix':'OFFL/L2__NO2___/2023/08/22/'}
            n,_=call(session,scope,budget,'meeo_list_no2',scope['sites']['meeo_list']+'?'+urlencode(args),cap=90000)
            access.append(dict(provider='MEEO',probe='public_index',gas='NO2',http=n['code'],bytes=n['bytes'],evidence=n.get('sha256')))
        finally:
            atomically(OUT/'V85_SATELLITE_ANCILLARY_LEDGER.json',budget.records())
    atomically(OUT/'V85_CMR_SO2_CATALOGUE.json',proof)
    write_csv(OUT/'V85_L2_ROUTE_EVIDENCE.csv',access)
    return access


def geometry():
    scope,_=state('satellite')
    original=json.loads((OUT/'V85_CATALOG_SCENES.json').read_bytes())
    bulk=json.loads((V84/'V84_CHENNAI_OPERATOR_VERIFICATION.json').read_bytes())
    lats,lons=bulk['grid_latitudes'],bulk['grid_longitudes']
    dy=float(np.min(np.diff(lats))); dx=float(np.min(np.diff(lons)))
    cells=[box(lon-dx/2,lat-dy/2,lon+dx/2,lat+dy/2) for lat in lats for lon in lons]
    domain=box(*scope['work_domain'])
    rows=[]
    for key,scenes in original.items():
        gas=key.split('_')[1]
        for p in scenes:
            polygon=shape(p['GeoFootprint'])
            if polygon.is_empty or not polygon.is_valid:
                raise ValueError('Invalid catalogue footprint')
            a,b=[datetime.fromisoformat(p['ContentDate'][label]) for label in ('Start','End')]
            start=a.replace(hour=6,minute=0,second=0,microsecond=0); end=start+timedelta(hours=3)
            rows.append(dict(gas=gas,name=p['Name'],start_utc=a.isoformat(),end_utc=b.isoformat(),
                             metadata_interval_minutes=(b-a).total_seconds()/60,
                             interval_inside_bracket=start<=a<b<=end,archive_bytes=p['ContentLength'],
                             domain_fraction_covered=polygon.intersection(domain).area/domain.area,
                             intersecting_cells=sum(polygon.intersection(cell).area>0 for cell in cells),
                             published_utc=p['PublicationDate'],observation_geometry='orbit_polygon_only',
                             footprint_timestamps_verified=False,kernel_values_verified=False))
    write_csv(OUT/'V85_ORBIT_GEOMETRY.csv',rows)
    return rows


if __name__=='__main__':
    print(json.dumps({'readiness':run(),'geometry_rows':len(geometry())}))
