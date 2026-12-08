"""Bound independent Chennai window counts from catalogue and cached predictor metadata."""

from collections import Counter, defaultdict
from datetime import UTC,date,datetime,timedelta
import re
from xml.etree import ElementTree as ET

from shapely.geometry import Point,box,shape
from shapely.validation import make_valid

from .v3f_cams import advertised
from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v83_acquire import OUT as V83,private as private83
from .v83_sources import intersects_day
from .v87_acquire import OUT,PRODUCT,load,private

GASES={'NO2':'nitrogen_dioxide','CO':'carbon_monoxide','SO2':'sulphur_dioxide'}


def asset_id(name,gas):
    rule=rf'S5P_OFFL_{PRODUCT[gas]}_(\d{{8}})T\d{{6}}_\d{{8}}T\d{{6}}_(\d{{5}})_\d{{2}}_(\d{{6}})_\d{{8}}T\d{{6}}\.nc'
    m=re.fullmatch(rule,name.rsplit('/',1)[-1])
    if not m:
        raise ValueError('Original OFFL product name differs')
    day,orbit,version=m.groups()
    return datetime.strptime(day,'%Y%m%d').date(),orbit,version


def geometries(index,scope,source_bytes):
    roi=box(*scope['chennai_domain'])
    point=Point(*scope['chennai_center'])
    rows={}
    for key,section in index['cdse'].items():
        gas=key.split('_')[1]
        for p in section['rows']:
            d,orbit,version=asset_id(p['Name'],gas)
            geometry=shape(p['GeoFootprint'])
            repaired=not geometry.is_valid
            if repaired:
                geometry=make_valid(geometry)
            start,end=[datetime.fromisoformat(p['ContentDate'][k]) for k in ('Start','End')]
            if start.date()!=d or end<=start:
                raise ValueError('Catalog clock and product disagree')
            date_string=d.isoformat()
            item=dict(gas=gas,date=date_string,orbit=orbit,version=version,name=p['Name'],
                      geometry_evidence='CDSE_PRODUCT_POLYGON',coverage_fraction=geometry.intersection(roi).area/roi.area,
                      roi_center_contained=geometry.covers(point),footprint_repaired=repaired,
                      interval_start=start.isoformat(),interval_end=end.isoformat(),online=p['Online'],
                      publication=p['PublicationDate'],whole_asset_bytes=p['ContentLength'])
            if (gas,d,orbit) in rows:
                raise ValueError('Multiple original catalogue versions on the same orbit')
            rows[gas,d,orbit]=item
    originals = defaultdict(list)
    for name in index['meeo_so2_keys']:
        if not name.endswith('.nc'):
            continue
        d,o,v=asset_id(name,'SO2')
        originals[d,o].append((name,v))
    for (gas,d,o),p in list(rows.items()):
        if gas!='NO2' or ('SO2',d,o) in rows:
            continue
        hits=originals[d,o]
        if len(hits)!=1:
            continue
        asset,version=hits[0]
        rows['SO2',d,o]=dict(p,gas='SO2',name=asset,version=version,publication=None,online=None,
                            whole_asset_bytes=source_bytes.get(asset),geometry_evidence='SAME_ORBIT_NO2_FOOTPRINT_PROXY')
    return list(rows.values())


def catalogue_constraints():
    receipt=load(V83/'V83_CAMS_CONSTRAINTS_RECEIPT.json')
    body=load(checked_asset(private83(),receipt))
    if len(body)==1 and isinstance(body[0],list):
        body=body[0]
    return body,receipt['sha256']


def credential_free_advertisement(constraints,issue,variable,lead_hours):
    cycle=issue-timedelta(hours=12)
    clock=cycle.strftime('%H:%M')
    day=cycle.date()
    level_set={str(i) for i in range(1,138)}
    candidates=[r for r in constraints if intersects_day(r,day.isoformat()) and variable in r.get('variable',[])
                and clock in r.get('time',[]) and 'forecast' in r.get('type',[])
                and (variable=='surface_pressure' or level_set<=set(map(str,r.get('model_level',[]))))]
    leads=set(advertised(candidates,day,clock,variable,'forecast'))
    return lead_hours<=leads


def scan_inventory(rows,constraints,scope):
    by_date=defaultdict(list)
    for row in rows:
        if row['roi_center_contained'] and row['coverage_fraction']>=scope['coverage_fraction']:
            by_date[row['gas'],row['date']].append(row)
    first=date(scope['chennai_development_year'],1,1)
    end=date(first.year+1,1,1)
    windows=[]
    daily=[]
    days=(end-first).days
    for dayn in range(days):
        today=first+timedelta(days=dayn)
        issue=datetime.combine(today,datetime.min.time(),UTC)
        cycle=issue-timedelta(hours=12)
        cycle_model='48r1' if cycle>=datetime(2023,6,27,12,tzinfo=UTC) else '47r3'
        complete=dayn%scope['origin_stride_days']==0 and today+timedelta(days=4)<=end
        for gas,variable in GASES.items():
            periods=[[row for row in by_date[gas,(today+timedelta(days=k)).isoformat()]] for k in range(4 if complete else 1)]
            candidates=periods[0]
            overpass_envelopes=[]
            for x in candidates:
                t_start,t_end=[(datetime.fromisoformat(x[key])-cycle).total_seconds()/3600
                               for key in ('interval_start','interval_end')]
                overpass_envelopes.append(f'{t_start:.2f}/{t_end:.2f}')
            early_leads=set(range(12,37,3))
            advertised_early=all(credential_free_advertisement(constraints,issue,v,early_leads)
                                 for v in (variable,'surface_pressure'))
            daily.append(dict(day=today.isoformat(),gas=gas,nominal_cycle=cycle.isoformat(),model_epoch=cycle_model,
                              roi_candidate_tracks=len(candidates),candidate_original_orbits=';'.join(x['orbit'] for x in candidates),
                              catalogue_lead_envelopes_hours=';'.join(overpass_envelopes),
                              first_day_full_profile_and_ps_advertised=advertised_early,
                              first_day_possible=advertised_early and bool(candidates)))
            if complete:
                leads=set(range(12,109,3))
                offered=all(credential_free_advertisement(constraints,issue,v,leads) for v in (variable,'surface_pressure'))
                covered=sum(bool(p) for p in periods)
                windows.append(dict(issue=issue.isoformat(),end=(issue+timedelta(days=4)).isoformat(),
                                    nominal_cycle=cycle.isoformat(),model_epoch=cycle_model,gas=gas,
                                    geometric_days=covered,has_four_geometric_days=(covered==4),
                                    all_three_hour_profile_and_ps_advertised=offered,
                                    geometry_advertisement_ceiling=(offered and covered==4),
                                    native_qa_and_pressure_qualified=False,complete_actual_profile_window=False,
                                    verified_first_delivery=False,forecast_scored=False))
    return daily,windows


def run():
    scope,_=sealed_scope(OUT/'V87_SOURCES_SCOPE.json')
    sealed_scope(OUT/'V87_DIAGNOSTIC_PROTOCOL.json')
    catalogue=load(OUT/'V87_SATELLITE_INDEX.json')
    source_bytes={}
    for path in sorted(OUT.glob('V87_MEEO_SO2_*_RECEIPT.json')):
        receipt=load(path)
        if receipt['code']!=200:
            continue
        doc=ET.fromstring(checked_asset(private(),receipt).read_bytes())
        for item in doc.iter():
            if item.tag.rsplit('}',1)[-1]=='Contents':
                children={x.tag.rsplit('}',1)[-1]:x.text for x in item}
                source_bytes[children['Key']]=int(children['Size'])
    scene=geometries(catalogue,scope,source_bytes)
    constraints,pin=catalogue_constraints()
    days,windows=scan_inventory(scene,constraints,scope)
    write_csv(OUT/'V87_OVERPASS_INVENTORY.csv',scene)
    write_csv(OUT/'V87_CHENNAI_DAILY_ORIGINS.csv',days)
    write_csv(OUT/'V87_CHENNAI_96H_INVENTORY.csv',windows)
    gases={}
    for gas in PRODUCT:
        sub=[r for r in scene if r['gas']==gas]
        w=[r for r in windows if r['gas']==gas]
        d=[r for r in days if r['gas']==gas]
        bytes_=sum(r['whole_asset_bytes'] or 0 for r in sub)
        gases[gas]=dict(catalogue_scene_rows=len(sub),catalogue_whole_asset_bytes=bytes_,
                  asset_size_advertised=sum(r['whole_asset_bytes'] is not None for r in sub),
                  versions=dict(Counter(r['version'] for r in sub)),possible_days=sum(r['first_day_possible'] for r in d),
                  profile_96h_advertised=sum(r['all_three_hour_profile_and_ps_advertised'] for r in w),
                  disjoint_windows=len(w),four_geometry_days=sum(r['has_four_geometric_days'] for r in w),
                  metadata_ceiling=sum(r['geometry_advertisement_ceiling'] for r in w),
                  full_workflow_qualified=0,by_epoch={
                      k:sum(r['geometry_advertisement_ceiling'] and r['model_epoch']==k for r in w) for k in ('47r3','48r1')})
    proof=dict(catalogue_partitions_complete=sum(x['complete'] for x in catalogue['cdse'].values()),
               meeo_so2_index_complete=catalogue['meeo_complete'],meeo_so2_index_keys=len(catalogue['meeo_so2_keys']),
               cams_constraints_sha256=pin,model_origin_coverage=gases,retrieval_target_accesses=0,scoring_runs=0)
    atomically(OUT/'V87_CHENNAI_COVERAGE_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(run())
