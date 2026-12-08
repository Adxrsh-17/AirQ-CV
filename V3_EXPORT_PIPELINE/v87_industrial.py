"""Inventory candidate background geometry and test contrast identifiability."""

from collections import defaultdict
from datetime import datetime
from statistics import median

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v84_verify import table
from .v86_acquire import OUT as V86
from .v86_industrial import angle,geometry
from .v87_acquire import OUT,load,private

PLANTS={
    'martin':dict(point=(32.255,-94.572),receptors=('484011082','481830001'),
                  co_source_sites=('484011082','481830001','482031079')),
    'mill':dict(point=(38.046,-85.905),receptors=('211110051','211111041'),
                co_source_sites=('211110051',)),
}


def records(scope):
    items=[]
    for state in scope['monitor_states']:
        receipt=load(OUT/f'V87_MONITORS_{state}_RECEIPT.json')
        if receipt['code']!=200:
            raise ValueError('State metadata query failed')
        packet=load(checked_asset(private(),receipt))
        if len(packet['Data'])!=packet['Header'][0]['rows']:
            raise ValueError('Incomplete monitor response')
        items.extend(r for r in packet['Data'] if r['parameter_code']=='42401')
    return items


def inventory(scope):
    out=[]
    items=records(scope)
    for cluster,spec in PLANTS.items():
        directions={}
        for r in items:
            ident=r['state_code']+r['county_code']+r['site_number']
            if ident in spec['receptors']:
                directions[ident]=geometry(spec['point'],(r['latitude'],r['longitude']))[1]
        if set(directions)!=set(spec['receptors']):
            raise ValueError('Focal station was absent from monitor metadata')
        for r in items:
            ident=r['state_code']+r['county_code']+r['site_number']
            d,b=geometry(spec['point'],(r['latitude'],r['longitude']))
            if d>scope['monitor_radius_km']:
                continue
            eligible=[name for name,drop in directions.items() if abs(angle(drop,b)-180)<=90 and name!=ident]
            out.append(dict(cluster=cluster,site=ident,poc=r['poc'],site_name=r['local_site_name'],distance_km=d,
                 bearing_deg=b,objective=r['monitoring_objective'],monitor_type=r['monitor_type'],
                 dominant_source=r['dominant_source'],method=r['last_method_code'],open_date=r['open_date'],close_date=r['close_date'],
                 opposing_geometry_to=';'.join(eligible),sited_for_source_or_copolluter=ident in spec['co_source_sites'],
                 independently_measured_background_qualified=False))
    write_csv(OUT/'V87_BACKGROUND_MONITOR_INVENTORY.csv',out)
    return out


def pair(panel,first,second):
    lookup=defaultdict(dict)
    for r in panel:
        if r['station'] not in (first,second):
            continue
        if r['station'] in lookup[r['start_utc']]:
            raise ValueError('Duplicate receptor and hour')
        lookup[r['start_utc']][r['station']]=r
    out=[]
    for t,sides in sorted(lookup.items()):
        if set(sides)!={first,second}:
            continue
        l,r=sides[first],sides[second]
        if l['local_day']!=r['local_day'] or l['wind_from_deg']!=r['wind_from_deg']:
            raise ValueError('UTC, local day or common wind support differs')
        dl=l['downwind_surface_proxy']=='True'
        dr=r['downwind_surface_proxy']=='True'
        el=l['matched_observed_emissions']=='True'
        er=r['matched_observed_emissions']=='True'
        out.append(dict(cluster=l['cluster'],first=first,second=second,start_utc=t,local_day=l['local_day'],
                        difference_ppb=float(l['ppb'])-float(r['ppb']),
                        first_downwind=dl,second_downwind=dr,differential_downwind=dl!=dr,
                        differential_emissions_screen=el!=er,both_at_or_above_mdl=l['below_mdl']==r['below_mdl']=='False'))
    return out


def contrast():
    protocol,pin=sealed_scope(OUT/'V87_DIAGNOSTIC_PROTOCOL.json')
    gas=protocol['pair_contrast']
    data=table(V86/'V86_OBSERVED_TRANSPORT_SUPPORT.csv')
    results={}
    rows=[]
    for region,(first,second) in gas['orientation'].items():
        paired=pair([r for r in data if r['cluster']==region],first,second)
        rows.extend(paired)
        emissions=[r for r in paired if r['differential_emissions_screen']]
        dates={r['local_day'] for r in paired}
        qualified={r['local_day'] for r in emissions}
        results[region]=dict(matched_hours=len(paired),matched_days=len(dates),differential_emissions_hours=len(emissions),
           differential_emissions_days=len(qualified),both_downwind_hours=sum(r['first_downwind'] and r['second_downwind'] for r in paired),
           one_downwind_hours=sum(r['differential_downwind'] for r in paired),
           neither_downwind_hours=sum(not r['first_downwind'] and not r['second_downwind'] for r in paired),
           differential_emissions_hours_both_receptors_at_or_above_mdl=sum(r['both_at_or_above_mdl'] for r in emissions),
           all_pairs_median_difference_ppb=median(r['difference_ppb'] for r in paired) if paired else None,
           seasonal_days_gate_met=len(dates)>=gas['gate']['supported_days_per_cluster'],
           exposure_days_gate_met=len(qualified)>=gas['gate']['separate_exposure_days_per_cluster'],
           inferential_attribution_qualified=False)
    write_csv(OUT/'V87_SO2_CONTRAST_SUPPORT.csv',rows)
    return dict(protocol_sha256=pin,by_cluster=results,fits=0,forecast_scores=0)


def run():
    scope,_=sealed_scope(OUT/'V87_SOURCES_SCOPE.json')
    inventory_rows=inventory(scope)
    proof=contrast()
    proof['background_sites']={k:len({r['site'] for r in inventory_rows if r['cluster']==k}) for k in PLANTS}
    proof['opposing_geometry_sites']={k:len({r['site'] for r in inventory_rows if r['cluster']==k and r['opposing_geometry_to']}) for k in PLANTS}
    proof['independent_backgrounds_qualified']=0
    atomically(OUT/'V87_INDUSTRIAL_SUPPORT_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(run())
