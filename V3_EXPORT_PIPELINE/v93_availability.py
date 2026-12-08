"""Audit saved receipts and document the existing source/authorization boundaries."""

from pathlib import Path
from zipfile import ZipFile
import os
import re

from .v71_collection import CADENCE,START
from .v76_ads import atomically,sealed_scope
from .v90_ads import load
from .v90_collector import at,freshness
from .v91_collector import horizon_context
from .v91_kernel import OUT as V91
from .v92_availability import window_audit
from .v92_forecast import OUT as V92,cache80,cache81
from .v93_forecast import OUT,RULES


def collector():
    stats=load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    integrity=load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    bad=load(OUT/'V89_SLOT12_CLOCK_INVESTIGATION.json')
    origin=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V71-Arumbakkam-20261207/receipts'
    raw=[load(origin/f"{r['slot']:03}.json") for r in stats['poll_receipts']]
    clock=freshness(raw)
    closed=stats['receipt_closed_slots']
    issued=min(336,max(0,int((at(stats['as_of_utc'])-START)//CADENCE)+1))
    missing=stats['closed_slots_without_receipt']
    actual=sum(r['http_attempted'] for r in raw)+int(stats['metadata_status']==200)
    if (actual!=stats['actual_logged_gets'] or stats['value_file_digest_mismatches'] or bad['http_attempted']
            or sum(r['slot']<closed for r in raw)+len(missing)!=closed
            or clock['first_observed_admissible_age']['n']!=integrity['unique_admitted_intervals']):
        raise ValueError('Read-only audit is inconsistent')
    data=dict(snapshot_utc=stats['as_of_utc'],closed_slots=closed,issued_slots=issued,
              successful_closed_slots=sum(r['slot']<closed and r.get('http_status')==200 for r in raw),
              valid_measurement_receipts=integrity['measurement_http_success'],
              open_receipt_slots=[r['slot'] for r in raw if r['slot']>=closed],failure_slots=integrity['failed_measurement_slots'],
              missing_slots=missing,logged_gets=actual,reservations=stats['claims'],
              remaining_reservations=337-stats['claims'],future_unissued_slots=336-issued,
              distinct_eligible=integrity['unique_admitted_intervals'],same_value=integrity['same_value_after_previous_admission'],
              repeat_looks=integrity['overlapping_interval_reappearances'],adjacent_equal=integrity['equal_value_adjacent_quarter_pairs'],
              adjacent_pairs=integrity['adjacent_first_admitted_quarter_pairs'],
              equal_complete_hours=integrity['complete_hours_with_all_equal_first_admitted_values'],
              complete_hours=integrity['complete_clock_hours'],store_bytes=stats['storage_bytes'],
              remaining_storage_bytes=80_000_000-stats['storage_bytes'],hash_mismatches=0,
              capture=clock,query_window=window_audit(raw),
              as_of=horizon_context(raw,[START+CADENCE*i for i in range(issued)]),additional_gets=0,scheduler_modifications=0)
    atomically(OUT/'V93_COLLECTOR.json',data)
    return data


def audit():
    protocol,pin=sealed_scope(RULES)
    proposal,proposal_seal=sealed_scope(OUT/'V93_DIRECT_DELIVERY_PROPOSAL.json')
    _,native=sealed_scope(V91/'V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json')
    chennai=load(V92/'V92_CHENNAI_AVAILABILITY.json')
    if chennai['proposal_sha256']!=native or chennai['compatible_vintage_history_recovered']!=0:
        raise ValueError('Preserved Chennai scope differs')
    results={}
    for root in (cache80(),cache81(),Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-3-Private'):
        for p in sorted(root.glob('*.zip')):
            with ZipFile(p) as arc:
                dates={m[1] for n in arc.namelist() if (m:=re.search(r'NO2_hourly_(\d{4}-\d\d-\d\d)_FR\.csv$',n))}
            if dates:
                results[root.name+'/'+p.name]=dict(dates=len(dates),fresh=sum(
                    any(a<=t<b for a,b in protocol['cohort']['folds'].values()) for t in dates))
    if not results or any(p['fresh'] for p in results.values()):
        raise ValueError('Chemistry matching declaration is incorrect')
    state=dict(protocol_sha256=pin,checked_chemistry_archives=results,same_panel_chemistry_dates=0,
               historical_cams_metrics_reference='V92_HISTORICAL_CHEMISTRY_CONTEXT.csv',
               chennai_native_sha256=native,chennai_bytes_deferred=36_819_761,chennai_gets_deferred=4,
               industrial_so2='SUSPENDED_EXISTING_EXTERNAL_VALIDATION_AND_BACKGROUND_GATE',
               direct_proposal_sha256=proposal_seal,direct_proposal_state=proposal['status'],
               data_requests=0,protected_reads=0,zero_delivery_delay_ideal=True)
    atomically(OUT/'V93_AVAILABILITY_VERIFICATION.json',state)
    return state


if __name__=='__main__':
    audit()
    collector()
