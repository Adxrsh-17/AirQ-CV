"""Audit the EEA verified-hour targets on the registered support before fitting or scoring."""

from collections import Counter
import csv
from datetime import UTC, datetime, timedelta
import json
from math import cos, hypot, isfinite, pi
from statistics import median
from time import perf_counter

import pyarrow.parquet as pq

from .v76_ads import OUT as V76, atomically, private as prior_private, sealed_scope
from .v76_qualification import (
    HOUR, QH, active_position, checked_asset, hourly_mean, instant, scan_point, supported_quarters,
)
from .v77_cams import OUT, private
from .v77_france_acquire import PLAN, dates, vetted_receipt

PILOT = ('2025-04-01','2025-04-08')
EEA_OFFSET = timedelta(hours=1)


def verified_hour(row,site,offset=EEA_OFFSET):
    if row['Samplingpoint']!=f'FR/SPO-{site}_6001' or row['Pollutant']!=6001 or row['Unit']!='ug.m-3':
        raise ValueError('EEA sampling point, physical parameter or unit differs')
    lo, hi = row['Start'], row['End']
    if lo.tzinfo is None and hi.tzinfo is None:
        end = (hi-offset).replace(tzinfo=UTC)
    elif lo.tzinfo is not None and hi.tzinfo is not None:
        end = hi.astimezone(UTC)
    else:
        raise ValueError('Mixed stored temporal representations')
    if row['AggType']!='hour':
        return None
    if hi-lo!=HOUR or end.minute or end.second:
        raise ValueError('Retrospective target is not an exact one-hour interval')
    if row['Validity']!=1 or row['Verification']!=1 or row['Value'] is None:
        return None
    value=float(row['Value'])
    if not isfinite(value):
        return None
    return end, value


def load_hours(path,site,windows,offset=EEA_OFFSET):
    # Filter by plan dates first. The temporal halo admits only the preceding history
    # of the first date and the defined one-hour anchor diagnostic.
    filters=[]
    for lower,upper in windows:
        lo=datetime.fromisoformat(lower)-timedelta(days=1)
        hi=datetime.fromisoformat(upper)+timedelta(days=1,hours=2)
        filters.append([('End','>=',lo),('End','<',hi)])
    columns=['Samplingpoint','Pollutant','Unit','Start','End','AggType','Validity','Verification','Value']
    hours, totals = {}, Counter()
    for row in pq.read_table(path,columns=columns,filters=filters).to_pylist():
        totals['source_rows']+=1
        admitted=verified_hour(row,site,offset)
        if admitted is None:
            totals['unusable']+=1
            continue
        clock,value=admitted
        if clock in hours:
            raise ValueError('More than one verified value for a sampling point and interval')
        hours[clock]=value
        totals['admissible']+=1
        totals['negative']+=value<0
    return hours,dict(totals)


def audit_pilot(paths):
    _, _ = sealed_scope(V76/'V76_POINT_SCOPE.json')
    local = prior_private()
    old_proof = json.loads((V76/'V76_POINT_ACQUISITION.json').read_bytes())
    old_zip = checked_asset(local,dict(old_proof,file='POINT.zip'))
    _, positions, _ = scan_point(old_zip,PILOT)
    atmo, _=sealed_scope(V76/'V76_ATMOSUD_SUPPLEMENT_SCOPE.json')
    atmo_receipt=json.loads((V76/'V76_ATMOSUD_ACQUISITION.json').read_bytes())
    southern=set(atmo['stations'])
    summary={site:Counter() for site in southern}
    for day,window,item in zip(PILOT,atmo['periods'],atmo_receipt['items'][1:],strict=True):
        lo,hi=map(instant,window)
        path=checked_asset(local,item)
        with path.open(encoding='utf-8-sig',newline='') as stream:
            q,_=supported_quarters(csv.DictReader(stream,delimiter=';'),southern,lo,hi)
        for site in southern:
            eea,_=load_hours(paths[site],site,[(day,day)])
            origin=instant(day+'T00:00:00Z')
            for lead in range(24):
                end=origin+lead*HOUR
                y=hourly_mean(q[site],end)
                if y is None:
                    continue
                for shift in (-1,0,1):
                    other=eea.get(end+shift*HOUR)
                    if other is None:
                        continue
                    summary[site][f'pairs_shift_{shift}']+=1
                    summary[site][f'within_0_1ug_shift_{shift}']+=abs(y-other)<=0.100001
    wfs=json.loads((OUT/'V77_FRANCE_SOURCE_PROBE.json').read_bytes())['responses'][0]['metadata']
    north=[]
    for row in wfs:
        site=row['site']
        pos=active_position(positions[site],datetime.fromisoformat(PILOT[0]).date())
        # Metric separation of two official reports of the same regulatory site.
        dr=hypot(111_195*(row['latitude']-float(pos['lat'])),
                 111_195*cos(row['latitude']*pi/180)*(row['longitude']-float(pos['lon'])))
        north.append(dict(site=site,site_name=row['nom_station'],locational_class=row['localisation'],
                          coordinate_separation_m=dr,station_service_start=row['date_mise_service'],
                          service_end=row['date_fermeture']))
    return summary,north


def published_hourly_crosswalk():
    """Reproduce independent clock corroboration without opening model scores."""
    import numpy as np

    scope,pin=sealed_scope(OUT/'V77_ATMOSUD_HOURLY_SCOPE.json')
    record=json.loads((OUT/'V77_ATMOSUD_HOURLY_ACQUISITION.json').read_bytes())
    if record['scope_sha256']!=pin:
        raise ValueError('Published hourly scope differs')
    aligned={site:[] for site in scope['stations']}
    directory=private()
    for day,item in zip(scope['dates_utc'],record['items'],strict=True):
        begin=instant(day+'T00:00:00Z')
        readings={site:load_hours(directory/f'{site}_E1a_PM25.parquet',site,[(day,day)])[0] for site in aligned}
        path=checked_asset(directory,item)
        with path.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream,delimiter=';'):
                site=row['id_station']
                when=instant(row['date_debut'])
                if (site not in aligned or row['temporalite']!='horaire' or row['polluant_id']!='39'
                        or row['unite']!='µg-m3' or not begin<=when<=begin+24*HOUR):
                    raise ValueError('Unexpected AtmoSud published PM2.5 identity or clock')
                if when==begin+24*HOUR or row['validation']!='validée' or not row['valeur']:
                    continue
                value=float(row['valeur'])
                if isfinite(value):
                    aligned[site].append((value,*(readings[site].get(when+j*HOUR,np.nan) for j in (0,1,2))))
    result={}
    for site,pairs in aligned.items():
        array=np.asarray(pairs)
        stats={}
        for j in (1,2,3):
            present=array[np.isfinite(array[:,j])][:,(0,j)]
            errors=np.abs(present[:,0]-present[:,1])
            stats[str(j-1)]=dict(pairs=len(errors),within_0_1=int((errors<=0.100001).sum()),
                                 median_absolute_error=float(np.median(errors)),
                                 correlation=float(np.corrcoef(present.T)[0,1]))
        result[site]=stats
    return result


def quarter_label_reconciliation():
    """Compare two quarter-hour label assignments against the provider's hourly product."""
    scope,pin=sealed_scope(OUT/'V77_ATMOSUD_HOURLY_SCOPE.json')
    direct=json.loads((OUT/'V77_ATMOSUD_HOURLY_ACQUISITION.json').read_bytes())
    original=json.loads((V76/'V76_ATMOSUD_ACQUISITION.json').read_bytes())
    observed={site:[] for site in scope['stations']}
    if direct['scope_sha256']!=pin:
        raise ValueError('Published hourly scope differs')
    for day,item,old in zip(scope['dates_utc'],direct['items'],original['items'][1:],strict=True):
        day_start=instant(day+'T00:00:00Z')
        qpath=checked_asset(prior_private(),old)
        with qpath.open(encoding='utf-8-sig',newline='') as stream:
            values,_=supported_quarters(csv.DictReader(stream,delimiter=';'),set(observed),
                                        day_start-HOUR,day_start+48*HOUR)
        hpath=checked_asset(private(),item)
        with hpath.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream,delimiter=';'):
                when=instant(row['date_debut'])
                if when>=day_start+24*HOUR or row['validation']!='validée' or not row['valeur']:
                    continue
                site=row['id_station']
                earlier=hourly_mean(values[site],when)
                later=hourly_mean(values[site],when+QH)
                if earlier is not None and later is not None:
                    target=float(row['valeur'])
                    observed[site].append((abs(earlier-target),abs(later-target)))
    output={}
    for site,rows in observed.items():
        earlier,later=zip(*rows)
        output[site]=dict(pairs=len(earlier),previous_start_assumption_within_0_1=sum(v<=0.100001 for v in earlier),
                          alternative_interval_end_labels_within_0_1=sum(v<=0.100001 for v in later),
                          previous_start_assumption_median_absolute_difference=median(earlier),
                          alternative_interval_end_labels_median_absolute_difference=median(later))
    return output


def data_inventory(record=False):
    started=perf_counter()
    plan,pin=sealed_scope(PLAN)
    sites=plan['stations']['south']+plan['stations']['north']
    local=private()
    notes={site:vetted_receipt(OUT/f'V77_EEA_{site}.json',local,pin) for site in sites}
    paths={site:local/notes[site]['file'] for site in sites}
    clocks,north=audit_pilot(paths)
    expected_zero=sum(c['pairs_shift_0'] for c in clocks.values())
    matched_zero=sum(c['within_0_1ug_shift_0'] for c in clocks.values())
    other_max=max(sum(c[f'within_0_1ug_shift_{shift}'] for c in clocks.values())/
                  max(1,sum(c[f'pairs_shift_{shift}'] for c in clocks.values())) for shift in (-1,1))
    gate_clock=expected_zero>=100 and matched_zero/expected_zero>=0.75 and matched_zero/expected_zero-other_max>=0.3
    folds={}
    targets={}
    for fold,windows in plan['dates'].items():
        targets[fold]={}
        folds[fold]={}
        for site,path in paths.items():
            histories,n=load_hours(path,site,windows)
            targets[fold][site]=histories
            schedule=dates(windows)
            counts={str(lead):sum(instant(day+'T00:00:00Z')+(9+lead)*HOUR in histories for day in schedule)
                    for lead in plan['horizons_hours']}
            folds[fold][site]=dict(scheduled_days=len(schedule),eligible_targets=counts,**n)
    observe_gate=all(n>=plan['minimum_matched_days_per_station_and_lead_for_each_fold']
                     for fold in ('winter','summer') for r in folds[fold].values() for n in r['eligible_targets'].values())
    result=dict(protocol_sha256=pin,eea_bytes=sum(n['bytes'] for n in notes.values()),
                atmo_sud_crosswalk={site:dict(counts) for site,counts in clocks.items()},
                all_south_pairs=expected_zero,all_south_within_tolerance=matched_zero,
                strongest_shifted_fraction=other_max,north_stations=north,
                observation_rows=folds,clock_gate_pass=gate_clock,verified_observation_support_pass=observe_gate,
                qc_epoch_claim='Provider-verified E1a hourly targets only',qualification_seconds=perf_counter()-started)
    if record:
        atomically(OUT/'V77_FRENCH_OBSERVATION_QUALIFICATION.json',result)
    return result,targets


if __name__=='__main__':
    report,_=data_inventory(record=True)
    print(json.dumps({k:report[k] for k in ('eea_bytes','all_south_pairs','all_south_within_tolerance',
                                            'clock_gate_pass','verified_observation_support_pass')}))
