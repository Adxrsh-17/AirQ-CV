"""Qualify source and receptor support without fitting on the screen windows."""

from collections import defaultdict
from datetime import date,datetime
from io import BytesIO
import json
from pathlib import PurePosixPath
import sys
from zipfile import ZipFile

import numpy as np
from shapely.geometry import Point,Polygon

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v84_acquire import OUT as V84,private as prior_private
from .v84_qualify import finite,get_daily,json_rows,onset_counts,qualify_ambient,qualify_emissions
from .v85_acquire import OUT,private


def payload(key,pin):
    note=json.loads((OUT/f'V85_{key.upper()}_RECEIPT.json').read_bytes())
    if note['scope_sha256']!=pin:
        raise ValueError('Source receipt differs from scope')
    if note['code']!=200 or 'file' not in note:
        return b'',note
    return checked_asset(private(),note).read_bytes(),note


def monitor_result(body,station,point,period):
    base=dict(state_fips=station[:2],counties=[station[2:5]],coords=point)
    days=(date.fromisoformat(period[1])-date.fromisoformat(period[0])).days+1
    rows=qualify_ambient(body,base,period) if body else []
    missing_mdl=defaultdict(int)
    given_mdl=defaultdict(set)
    if body:
        for r in json_rows(body,'Data'):
            if not finite(r['sample_measurement']) or r['method_type'] not in ('FRM','FEM'):
                continue
            key=(r['parameter_code'],r['poc'])
            if finite(r['detection_limit']):
                given_mdl[key].add(r['detection_limit'])
            else:
                missing_mdl[key]+=1
    if any(r['site']!=station for r in rows):
        raise ValueError('AQS delivered unregistered site')
    cols=('source_distance_km','source_to_receptor_bearing','returned_hours','finite_designated_method_hours',
          'exact_zeros','negative_values','unit','detected_below_reporting_limit','local_standard_offset',
          'low','high','method_codes','flags','last_change_dates')
    for item in rows:
        yield dict(site=station,start=period[0],end=period[1],parameter=item['parameter'],poc=item['poc'],
                   expected_hours=days*24,**{k:item[k] for k in cols},
                   reported_mdl_values=sorted(given_mdl[item['parameter'],item['poc']]),
                   finite_hours_missing_mdl=missing_mdl[item['parameter'],item['poc']])
    if not rows:
        yield dict(site=station,start=period[0],end=period[1],parameter='42401',poc=None,
                   expected_hours=days*24,**{k:0 if k in ('returned_hours','finite_designated_method_hours',
                                        'detected_below_reporting_limit','exact_zeros','negative_values') else None for k in cols},
                   reported_mdl_values=[],finite_hours_missing_mdl=0)


def available(stations):
    clusters=defaultdict(set)
    for rowset in stations.values():
        candidate=[r for r in rowset if r['parameter']=='42401' and r['role']!='conditional_reference']
        poss=defaultdict(list)
        for line in candidate:
            poss[line['poc'],line['method_codes']].append(line)
        for values in poss.values():
            if len(values)==2 and all(r['source_distance_km'] is not None and r['source_distance_km']<=25
                  and r['finite_designated_method_hours']>=.75*r['expected_hours'] for r in values):
                clusters[values[0]['cluster']].add(values[0]['site'])
    return {k:sorted(v) for k,v in clusters.items()}


def activity(body):
    """Full-hour source totals with idle unit-hours explicitly indicated by the record."""
    grouped=defaultdict(dict)
    units=set()
    for row in json_rows(body,'items'):
        t=datetime.fromisoformat(row['date']+f'T{row["hour"]:02d}:00')
        grouped[t][row['unitId']]=row
        units.add(row['unitId'])
    points={}
    for t,rows in grouped.items():
        if rows.keys()!=units:
            continue
        active=[row for row in rows.values() if row['opTime']!=0]
        if any(not (row['opTime']==1 and finite(row['grossLoad']) and finite(row['so2Mass']) and
                        row['so2MassMeasureFlg']=='Measured') for row in active):
            continue
        points[t]=(sum(r['so2Mass'] for r in active),sum(r['grossLoad'] for r in active))
    return points


def correlation(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 and a.std()>0 and b.std()>0 else None


def activity_diagnostics(rows):
    from datetime import timedelta
    load=np.array(list(rows.values()),dtype=float).reshape((-1,2))
    out=dict(complete_hours=len(rows),contemporaneous_load_so2_pearson=correlation(load[:,0],load[:,1]))
    for lag in (1,6,24):
        offset=timedelta(hours=lag)
        pairs=[(x[0],rows[t-offset][0]) for t,x in rows.items() if t-offset in rows]
        out[f'lag{lag}_pairs']=len(pairs)
        out[f'lag{lag}_emissions_pearson']=correlation(*zip(*pairs,strict=True)) if pairs else None
    return out


def smoke_summary(zipped,coords):
    sys.path.insert(0,str(private()/'reader'))
    import shapefile
    members={}
    with ZipFile(BytesIO(zipped)) as bundle:
        for i in bundle.infolist():
            ext=PurePosixPath(i.filename).suffix.lower()
            if ext in ('.prj','.shp','.shx','.dbf'):
                if ext in members or i.file_size>1_000_000:
                    raise ValueError('Unexpected HMS archive members')
                members[ext]=bundle.read(i)
    crs=members['.prj'].decode('ascii')
    if 'WGS_1984' not in crs and 'WGS 84' not in crs:
        raise ValueError('Unexpected HMS coordinates')
    reader=shapefile.Reader(shp=BytesIO(members['.shp']),shx=BytesIO(members['.shx']),dbf=BytesIO(members['.dbf']))
    monitor=Point(coords[1],coords[0])
    overlaps=[]
    invalid=0
    for record in reader.iterShapeRecords():
        raw=record.shape
        boundaries=[*raw.parts,len(raw.points)]
        poly=smoke_rings([raw.points[a:b] for a,b in zip(boundaries[:-1],boundaries[1:],strict=True)])
        if poly is None:
            invalid+=1
            continue
        if poly.covers(monitor):
            fields=record.record.as_dict()
            overlaps.append({k:v for k,v in fields.items() if k.lower() in ('start','end','density')})
    return dict(polygons=len(reader),invalid_geometry_skipped=invalid,intersecting_site=len(overlaps),matching_records=overlaps)


def smoke_rings(rings):
    """Interpret closed shapefile rings by nesting parity, independent of ring winding."""
    area=Polygon()
    for ring in rings:
        piece=Polygon(ring)
        if not piece.is_valid or piece.area<=0:
            return None
        area=area.symmetric_difference(piece)
    return area if area.is_valid and not area.is_empty else None


def stage():
    s,pin=sealed_scope(OUT/'V85_RECEPTOR_SCOPE.json')
    alt,altpin=sealed_scope(OUT/'V85_ALTERNATIVES_SCOPE.json')
    all_by_site={}
    role={}
    for name,station in s['stations'].items():
        point=s['plants'][station['cluster']]['coordinates']
        role[name]=station['role']
        all_by_site[name]=[]
        for lo,hi in s['predeclared_dates']:
            if role[name]=='conditional_reference' and lo.startswith('2024-02'):
                continue
            body,_=payload(f'aqs_{name}_{lo[5:7]}',pin)
            all_by_site[name].extend(dict(cluster=station['cluster'],role=role[name],**r)
                    for r in monitor_result(body,station['id'],point,(lo,hi)))
    for name,ident in alt['mill_creek']['sites'].items():
        all_by_site[name]=[]
        for lo,hi in alt['mill_creek']['dates']:
            body,_=payload(f'aqs_{name}_{lo[5:7]}',altpin)
            all_by_site[name].extend(dict(cluster='mill_creek',role='alternative_receptor',**r)
                    for r in monitor_result(body,ident,alt['mill_creek']['plant']['coordinates'],(lo,hi)))
    flattened=[r for v in all_by_site.values() for r in v]
    receptors=available(all_by_site)
    gas=sorted({r['cluster'] for r in flattened})
    count={k:len(receptors.get(k,[])) for k in gas}
    source=[]
    for name,key,num,place,ps,period in [
        ('martin_lake','epa_martin_emissions',6146,'TX',pin,s['predeclared_dates'][1]),
        ('mill_creek','mill_emissions',1364,'KY',altpin,alt['mill_creek']['dates'][1])]:
        body,_=payload(key,ps)
        if body:
            info=qualify_emissions(body,num,place,period)
            source.append(dict(cluster=name,tier='NONDEPLOYABLE_DESCRIPTIVE_SAME_HOUR',**activity_diagnostics(activity(body)),
                               unit_hours=info['unit_hours'],measured_full_unit_hours=info['so2_measured_full_unit_hours'],
                               so2_range_lb=[info['source_total_min_lb'],info['source_total_max_lb']]))
    for name,key in [('gibson','CEMS_GIBSON_6113'),('mercer','CEMS_MERCER')]:
        proof=json.loads((V84/f'V84_US_{key}_RECEIPT.json').read_bytes())
        data=checked_asset(prior_private(),proof).read_bytes()
        source.append(dict(cluster=name,tier='NONDEPLOYABLE_DESCRIPTIVE_SAME_HOUR',**activity_diagnostics(activity(data)),
                           unit_hours=len(json_rows(data,'items')),
                           measured_full_unit_hours=sum(r['opTime']==1 and r['so2MassMeasureFlg']=='Measured'
                                                       for r in json_rows(data,'items')),so2_range_lb=None))
    pm=[]
    station_xy={}
    supplemental,_=sealed_scope(OUT/'V85_EVENT_RECOVERY_SCOPE.json')
    for name,site in alt['event_sites'].items():
        for route,bounds in (('broad',site['period']),('window',supplemental['windows'][name])):
            raw,note=payload('pm_'+name+('_window' if route=='window' else ''),altpin)
            lo,hi=map(date.fromisoformat,bounds)
            if not raw:
                pm.append(dict(site=site['id'],region=site['region'],start=lo,end=hi,http=note['code'],route=route,
                               poc=None,method=None,valid_days=None,asof_risk_days=None,crossing_days=None,
                               episode_count=None,episode_dates=None,any_event_flag_days=None,calendar_coverage=None))
                continue
            rec=json_rows(raw,'Data')
            coord={(r['latitude'],r['longitude']) for r in rec}
            if len(coord)==1:
                station_xy[name]=coord.pop()
            series=get_daily(rec,site['id'],lo.year)
            for (poc,method,kind),day_rows in sorted(series.items()):
                counts=onset_counts(day_rows)
                counts['episode_dates']=';'.join(counts['episode_dates'])
                pm.append(dict(site=site['id'],region=site['region'],start=lo,end=hi,http=note['code'],route=route,poc=poc,
                               method=method,calendar_coverage=counts['valid_days']/((hi-lo).days+1),**counts))
    archive={}
    for k in ('hms_queens','hms_klamath','hrrr_smoke_idx'):
        raw,note=payload(k,altpin)
        item=dict(http=note['code'],bytes=note['bytes'],original_availability_verified=False)
        if k.startswith('hms') and raw.startswith(b'PK'):
            with ZipFile(BytesIO(raw)) as bundle:
                item['product_members']=sorted(x.filename.rsplit('.',1)[-1] for x in bundle.infolist())
            site=k.removeprefix('hms_')
            if site in station_xy:
                item.update(smoke_summary(raw,station_xy[site]))
        if k=='hrrr_smoke_idx' and raw:
            item['smoke_metadata_lines']=[line for line in raw.decode('ascii').splitlines()
                                          if ':MASSDEN:' in line or ':COLMD:' in line]
        archive[k]=item
    write_csv(OUT/'V85_RECEPTOR_MEASUREMENT_SUPPORT.csv',flattened)
    write_csv(OUT/'V85_SOURCE_ACTIVITY_DIAGNOSTICS.csv',source)
    write_csv(OUT/'V85_PM25_EVENT_SUPPORT.csv',pm)
    proof=dict(receptor_count_by_cluster=count,measurement_geometry_pass=[k for k,v in count.items() if v>=2],
               season_gate_days_required=60,causal_emissions_qualified=False,qualified_forecast_comparisons=0,
               fitted_models=0,archive=archive,rejected_values_imputed=0)
    atomically(OUT/'V85_US_SUPPORT_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(json.dumps(stage()))
