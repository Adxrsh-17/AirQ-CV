"""Independently bounded inputs for explicitly non-deployable diagnostics."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import UTC, datetime, timedelta
import io
import json
from math import acos, cos, radians, sin
import re
from time import perf_counter
from urllib.parse import urlencode

import numpy as np

from .contract import utc
from .v6_surface_pilot import write_json
from .v6_surface_sources import BoundedCache, HOUR
from .v6_uk_acquire import config
from .v67_short import CACHE, OUT, scope

GEOS = 'https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/assim/aqc_tavg_1hr_g1440x721_v1'
GEOS_FIELD = 'pm25_rh35_gcc'
GEOS_START = datetime(2018,1,1,0,30,tzinfo=UTC)
ISD = 'https://www.ncei.noaa.gov/access/services/data/v1?'
QC = ('1','5')


def distance(lat,lon,other_lat,other_lon):
    lat,lon,other_lat,other_lon=map(radians,(lat,lon,other_lat,other_lon))
    angle=sin(lat)*sin(other_lat)+cos(lat)*cos(other_lat)*cos(lon-other_lon)
    return 6371*acos(min(1.,max(-1.,angle)))


def isd_query(station,first,last):
    return ISD+urlencode(dict(dataset='global-hourly',stations=station,startDate=first,endDate=last,format='csv',
                             dataTypes='WND,TMP,DEW',includeStationName='true',includeStationLocation='true'))


def isd_parse(body,station,year):
    hours={}; locations=set(); counts=0
    source=csv.DictReader(io.StringIO(body.decode('utf-8-sig')))
    if {'STATION','NAME','LATITUDE','LONGITUDE','DATE','WND','TMP','DEW'}-set(source.fieldnames or ()):
        raise ValueError('ISD payload missing declared observations or station coordinates')
    for r in source:
        t=utc(r['DATE']+'+00:00')
        if r['STATION']!=station or t.year!=year or not r['NAME']:
            raise ValueError('ISD response has unexpected station or year')
        locations.add((r['NAME'],float(r['LATITUDE']),float(r['LONGITUDE'])))
        w,tmp,dew=(r[k].split(',') for k in ('WND','TMP','DEW'))
        if len(w)!=5 or len(tmp)!=2 or len(dew)!=2 or not all(q in QC for q in (w[1],w[4],tmp[1],dew[1])):
            continue
        direction,speed,temp,point=(int(x) for x in (w[0],w[3],tmp[0],dew[0]))
        if not 0<=direction<=360 or not 0<=speed<9999 or abs(temp)>=999 or abs(point)>=999:
            continue
        boundary=t.replace(minute=0,second=0,microsecond=0)
        end=boundary+(HOUR if t!=boundary else timedelta())
        x=(-speed/10*sin(radians(direction)),-speed/10*cos(radians(direction)),temp/10,(temp-point)/10)
        if end not in hours or hours[end][0]<t:
            hours[end]=(t,x)
        counts+=1
    if len(locations)!=1 or not hours:
        raise ValueError('ISD location is not unique or valid hour series is empty')
    site,=locations
    return {t:values for t,(_,values) in hours.items()},site,counts


def geos_query(first,last,ilat,ilon,with_coords=False):
    fields=f'{GEOS_FIELD}[{first}:{last}][0][{ilat}][{ilon}]'
    if with_coords:
        fields+=f',time[{first}:{last}],lat[{ilat}],lon[{ilon}]'
    return GEOS+'.ascii?'+fields


def geos_parse(body,first,last,ilat,ilon):
    message=body.decode('ascii'); n=last-first+1
    head=f'{GEOS_FIELD}, [{n}][1][1][1]'
    if not message.startswith(head):
        raise ValueError('GEOS diagnostic array shape differs')
    samples=re.findall(r'^\[(\d+)\]\[0\]\[0\],\s*([-+\w.]+)',message,re.M)
    if len(samples)!=n or any(int(i)!=k for k,(i,_) in enumerate(samples)):
        raise ValueError('GEOS value index is incomplete')
    coords={label:re.search(rf'^{label}, \[(\d+)\]\r?\n([^\r\n]+)',message,re.M) for label in ('time','lat','lon','lev')}
    if any(item is None for item in coords.values()):
        raise ValueError('GEOS response omitted coordinates')
    times=np.fromstring(coords['time'][2],sep=',')
    origin=(GEOS_START.date().toordinal()+1)+1/48
    expected=origin+np.arange(first,last+1)/24
    if len(times)!=n or not np.allclose(times,expected,atol=2e-7,rtol=0):
        raise ValueError('GEOS time coordinates do not match documented 2018 origin and hourly spacing')
    for label,want in (('lat',ilat*.25-90),('lon',ilon*.25-180),('lev',72)):
        if not np.isclose(float(coords[label][2]),want):
            raise ValueError('GEOS point not on registered nearest cell and layer')
    values=[float(x) for _,x in samples]
    return {GEOS_START+(first+i)*HOUR+HOUR/2:value for i,value in enumerate(values) if 0<=value<1e5}


def acquire():
    scope('PRIVILEGED_DIAGNOSTIC'); start=perf_counter()
    sites=config()['sites']
    wx=BoundedCache(CACHE/'isd',9_000_000,timeout=30)
    cg=BoundedCache(CACHE/'geos',4_000_000,timeout=24)
    receipts=[]; weather={}; analysis={}

    def grab(cache,url,limit,decoder,receipt):
        try:
            body,r=cache.get(url,limit,request_class='retrospective_diagnostic')
            result=decoder(body)
            row=dict(receipt,status='VERIFIED',url=url,sha256=r['sha256'],bytes=len(body))
            return result,row
        except (ValueError,KeyError) as exc:
            return None,dict(receipt,status='FAILED',url=url,error=str(exc)[:200])

    probe,receipt=grab(wx,isd_query('03865099999','2022-01-03','2022-01-09'),150_000,
                       lambda b:isd_parse(b,'03865099999',2022),dict(product='ISD probe',year=2022))
    receipts.append(receipt)
    if probe:
        def load_wx(key):
            station,year=key
            return key,grab(wx,isd_query(station,f'{year}-01-01',f'{year}-12-31'),2_200_000,
                            lambda b:isd_parse(b,station,year),dict(product='ISD',station=station,year=year))
        with ThreadPoolExecutor(4) as pool:
            for (station,year),(data,r) in pool.map(load_wx,[(s,y) for s in sorted({s['diagnostic_isd'] for s in sites}) for y in (2022,2023)]):
                if data:
                    hours,loc,reports=data; weather.setdefault(station,{}).update(hours)
                    r.update(eligible_hours=len(hours),reports=reports,station_name=loc[0],lat=loc[1],lon=loc[2])
                receipts.append(r)

    def validate_das(body):
        text=body.decode('ascii')
        for token in ('pm25_rh35_gcc {','"00:30z01jan2018"','"60mn"','"1440"','"721"','Float32 resolution 0.25;'):
            if token not in text:
                raise ValueError(f'GEOS metadata mismatch: {token}')
        return True

    das,r=grab(cg,GEOS+'.das',48_000,validate_das,dict(product='GEOS-CF v1 metadata')); receipts.append(r)
    if das:
        i,j,k,l=35064,35065,564,714
        check,r=grab(cg,geos_query(i,j,k,l,True),10_000,lambda b:geos_parse(b,i,j,k,l),dict(product='GEOS-CF v1 probe',year=2022))
        receipts.append(r)
        if check and len(check)==2:
            def load_geos(key):
                ilat,ilon,year=key
                begin,end=(datetime(y,1,1,0,30,tzinfo=UTC) for y in (year,year+1))
                first=int((begin-GEOS_START)/HOUR); last=int((end-GEOS_START)/HOUR)-1
                return key,grab(cg,geos_query(first,last,ilat,ilon),650_000,lambda b:geos_parse(b,first,last,ilat,ilon),
                                dict(product='GEOS-CF v1 replay',year=year,lat=ilat*.25-90,lon=ilon*.25-180))
            coordinates={s['id']:(round((s['lat']+90)*4),round((s['lon']+180)*4)) for s in sites}
            tasks=[(*xy,y) for xy in sorted(set(coordinates.values())) for y in (2022,2023)]
            with ThreadPoolExecutor(2) as pool:
                for (ilat,ilon,year),(data,r) in pool.map(load_geos,tasks):
                    if data:
                        for s,xy in coordinates.items():
                            if xy==(ilat,ilon): analysis.setdefault(s,{}).update(data)
                        r.update(eligible_hours=len(data),unit='ug m-3',model_relative_humidity_pct=35)
                    receipts.append(r)
    report=dict(status='COMPLETED',wall_seconds=perf_counter()-start,response_body_bytes=wx.received+cg.received,
                isd_bytes=wx.received,geos_bytes=cg.received,source_receipts=receipts)
    write_json(OUT/'V67_DIAGNOSTIC_ACQUISITION.json',report)
    return weather,analysis,report


if __name__=='__main__':
    _,_,receipt=acquire()
    print(json.dumps({k:v for k,v in receipt.items() if k!='source_receipts'}),flush=True)
