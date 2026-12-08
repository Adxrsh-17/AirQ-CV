"""Price the historical visibility gate and audit the unchanged collector."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path

import numpy as np

from .contract import ROOT
from .v71_collection import CADENCE,START
from .v76_ads import atomically,sealed_scope
from .v84_verify import REGISTRY,table
from .v90_ads import load
from .v90_collector import at,describe,freshness
from .v91_collector import horizon_context
from .v91_kernel import OUT as V91
from .v91_verify import PHASE
from .v92_forecast import OUT


def eligible_cutoff(end):
    floor = end.replace(minute=0,second=0,microsecond=0)
    return floor if end==floor else floor+timedelta(hours=1)


def window_audit(rows):
    first, earliest, eligibility = {},{},{}
    for row in sorted(rows,key=lambda r:r['slot']):
        if row['status']!='ok':
            continue
        received = at(row['received_utc'])
        for q in row['quarters']:
            end = at(q['end_utc'])
            earliest.setdefault(end,received)
            eligibility.setdefault(end,'not_returned')
            if q['status']=='eligible':
                first.setdefault(end,received)
                eligibility[end]='returned'
    quant = lambda data:describe([(x-y).total_seconds() for x,y in data])
    return dict(queried_unique_intervals=len(earliest),first_admitted=len(first),
      by_structural_wait_minutes=Counter(int((eligible_cutoff(t)-t).total_seconds()/60) for t in first),
      structural_wait=quant((eligible_cutoff(t),t) for t in first),
      first_in_window_success_but_no_return=sum(earliest[t]<got for t,got in first.items()),
      first_in_window_success_returned=sum(earliest[t]==got for t,got in first.items()),
      first_success_after_window_opens=quant((earliest[t],eligible_cutoff(t)) for t in first),
      first_admitted_after_first_success=quant((got,earliest[t]) for t,got in first.items()),
      right_censored_current_lookup=sum(v=='not_returned' for v in eligibility.values()))


def collector():
    summary = load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    integrity = load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    slot12 = load(OUT/'V89_SLOT12_CLOCK_INVESTIGATION.json')
    source = Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V71-Arumbakkam-20261207/receipts'
    raw = [load(source/f"{r['slot']:03}.json") for r in summary['poll_receipts']]
    prepared = freshness(raw)
    window = window_audit(raw)
    n = summary['receipt_closed_slots']
    issued = min(336,max(0,int((at(summary['as_of_utc'])-START)//CADENCE)+1))
    already = [r for r in raw if r['slot']<n]
    missing = summary['closed_slots_without_receipt']
    if (len(already)+len(missing)!=n or summary['value_file_digest_mismatches'] or slot12['http_attempted']
            or summary['actual_logged_gets']!=sum(r['http_attempted'] for r in raw)+int(summary['metadata_status']==200)
            or prepared['first_observed_admissible_age']['n']!=integrity['unique_admitted_intervals']
            or any(r['slot']>=issued for r in raw)):
        raise ValueError('Collector snapshot does not reconcile')
    result = dict(as_of_utc=summary['as_of_utc'],closed_slots=n,issued_slots=issued,
                  closed_success=sum(r.get('http_status')==200 for r in already),
                  successful_measurement_receipts=integrity['measurement_http_success'],
                  open_receipts=[r['slot'] for r in raw if r['slot']>=n],missing_slots=missing,failed_slots=integrity['failed_measurement_slots'],
                  get_attempts=summary['actual_logged_gets'],reservations=summary['claims'],
                  remaining_reservations=337-summary['claims'],future_unissued_slots=336-issued,
                  storage_bytes=summary['storage_bytes'],remaining_storage_bytes=80_000_000-summary['storage_bytes'],
                  distinct_eligible=integrity['unique_admitted_intervals'],repeated_lookups=integrity['overlapping_interval_reappearances'],
                  equal_repeat_lookups=integrity['same_value_after_previous_admission'],
                  adjacent_equal=integrity['equal_value_adjacent_quarter_pairs'],adjacent_pairs=integrity['adjacent_first_admitted_quarter_pairs'],
                  equal_complete_hours=integrity['complete_hours_with_all_equal_first_admitted_values'],
                  complete_hours=integrity['complete_clock_hours'],hash_mismatches=0,
                  observed_capture=prepared,query_window=window,
                  as_of_support=horizon_context(raw,[START+slot*CADENCE for slot in range(issued)]),
                  extra_gets=0,restricted_values_exported=0,scheduler_changes=0)
    atomically(OUT/'V92_COLLECTOR.json',result)
    return result


def gap_histogram(inventory, excluded, start, stop):
    known = [(at(r['interval_end']),at(r['publication'])) for r in inventory if r['publication']]
    eligible_days = sorted({r['date'] for r in inventory if start<=r['date']<stop and r['date'] not in excluded})
    gaps = []
    for d in eligible_days:
        issue = datetime.fromisoformat(d).replace(tzinfo=timezone.utc)-timedelta(hours=12)
        eligible = [end for end,pub in known if end<=issue and pub<=issue]
        gaps.append((issue-max(eligible)).total_seconds()/3600 if eligible else None)
    lag = [x for x in gaps if x is not None]
    return dict(geometry_dates=len(eligible_days),any_prior_catalogue=len(lag),
                lag_hours={'minimum':float(min(lag)),'median':float(np.median(lag)),'maximum':float(max(lag))},
                lag_at_most_hours={str(h):sum(x<=h for x in lag) for h in (24,36,48,72,168,240,336,480)})


def chennai():
    base = ROOT/'experiments/AIRQ_ASTRA_V8_7_COVERAGE_20261207/V87_OVERPASS_INVENTORY.csv'
    rows = [r for r in table(base) if r['gas']=='NO2' and r['roi_center_contained']=='True'
            and r['online']=='True' and r['geometry_evidence']=='CDSE_PRODUCT_POLYGON']
    proof,proposal = sealed_scope(V91/'V91_NATIVE_KERNEL_SUPPLEMENT_PROPOSAL.json')
    if proposal!=load(REGISTRY)[PHASE]['supplement_proposal_sha256']:
        raise ValueError('Supplement proposal seal differs')
    recon = load(ROOT/'experiments/AIRQ_ASTRA_V9_0_PREDICTIVE_EVIDENCE_20261207/V90_COLUMN_COHORT_FEASIBILITY.json')
    excluded = recon['excluded_pilot_dates']
    out = dict(status='DEFER_OPERATOR_ONLY_ACQUISITION',proposal_sha256=proposal,proposed_gets=proof['max_additional_gets'],
       proposed_bytes=proof['exact_additional_body_bytes'],minimum_qualification_only=4,measured_complete_origins=2,
       pressure_supported_pilot_origins=recon['native_dates_with_pressure_support'],
       compatible_vintage_history_recovered=0,original_candidate_assumptions='Current online polygons and recorded publication fields only',
       full_evaluation_minimum_origins=recon['phase_minimum'],double_counted_pilot_dates=0,
       history_current_catalogue={h:gap_histogram(rows,excluded,a,b) for h,a,b in
                                  [('H1','2023-01-01','2023-07-01'),('H2','2023-07-01','2024-01-01')]},
       illustrative_72_profile_bytes=recon['ads_projected_profile_payload_if_72_cycles_bytes'],
       illustrative_72_kernel_bytes=[72*18_145_669,72*18_674_092],
       candidate_yield_from_pilot=dict(geometry_screened=6,pressure_supported=4,complete_operators=2,full_history=0),
       cost_boundary='Additional geometry/QA, ancillary and native target/history reads, delivery verification, failure retries and blocks for dependence are not priced; sampled byte layouts are illustrative not forecasts of cost/yield.',
       acquisition_attempts=0,protected_reads=0)
    atomically(OUT/'V92_CHENNAI_AVAILABILITY.json',out)
    return out


if __name__=='__main__':
    collector()
    chennai()
