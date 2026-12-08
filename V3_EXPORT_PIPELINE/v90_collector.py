"""Explain predictor receipt clocks without changing the scheduled collector."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
import os
from pathlib import Path

import numpy as np

from .v76_ads import atomically
from .v90_ads import OUT, load


def at(value):
    return datetime.fromisoformat(value)


def elapsed(a, b):
    return (a-b).total_seconds()


def describe(values):
    if not values:
        return dict(n=0, min_seconds=None, median_seconds=None, max_seconds=None)
    return dict(n=len(values),min_seconds=float(min(values)),median_seconds=float(np.median(values)),
                max_seconds=float(max(values)))


def freshness(receipts):
    samples = defaultdict(list)
    clocks = defaultdict(list)
    revisions = Counter()
    previous = {}
    for row in sorted(receipts,key=lambda r:r['slot']):
        if row['status']!='ok':
            continue
        slot = row['slot']
        issue, cut, request, receipt = (at(row[k]) for k in ('issue_utc','stop_utc','requested_utc','received_utc'))
        if not cut<=issue<=request<=receipt or cut!=issue.replace(minute=0,second=0,microsecond=0):
            raise ValueError('Receipt clocks violate the registered query')
        eligible = []
        for r in row['quarters']:
            end = at(r['end_utc'])
            if not at(row['start_utc'])<end<=cut:
                raise ValueError('Receipt interval lies outside the registered lookup')
            status = r['status']
            if end in previous and previous[end]!=(status,r['revision_sha256']):
                revisions[previous[end][0]+'->'+status] += 1
            previous[end] = (status,r['revision_sha256'])
            samples[end].append((slot,request,receipt,status))
            if status=='eligible':
                eligible.append(end)
        if eligible:
            ends = max(eligible)
            clocks['latest_end_to_query_cutoff'].append(elapsed(cut,ends))
            clocks['query_cutoff_to_scheduled_poll'].append(elapsed(issue,cut))
            clocks['scheduled_poll_to_request'].append(elapsed(request,issue))
            clocks['request_to_receipt'].append(elapsed(receipt,request))
            clocks['newest_interval_end_to_receipt'].append(elapsed(receipt,ends))
    first, lower, right = [], [], 0
    for end, group in samples.items():
        found = next((r for r in group if r[3]=='eligible'),None)
        if found is None:
            right += 1
            continue
        idx = group.index(found)
        first.append(elapsed(found[2],end))
        # A matched prior successful query documents nonreturn before the
        # first capture. It bounds the observed transition under stable return,
        # without establishing the provider's original publication time.
        if idx and group[idx-1][0]==found[0]-1 and group[idx-1][3]!='eligible':
            lower.append(max(0,elapsed(group[idx-1][1],end)))
    return dict(latency_components={key:describe(v) for key,v in clocks.items()},
                first_observed_admissible_age=describe(first),adjacent_nonreturn_brackets=len(lower),
                no_adjacent_nonreturn_bracket=len(first)-len(lower),previous_query_request_age=describe(lower),
                queried_never_admitted_intervals=right,first_captured_by_15min=sum(x<=900 for x in first),
                first_captured_by_30min=sum(x<=1800 for x in first),first_captured_by_60min=sum(x<=3600 for x in first),
                first_captured_by_120min=sum(x<=7200 for x in first),status_or_record_hash_transitions=revisions)


def run():
    snapshot = load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    integrity = load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    slot12 = load(OUT/'V89_SLOT12_CLOCK_INVESTIGATION.json')
    root = Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V71-Arumbakkam-20261207/receipts'
    receipts = [load(root/f"{row['slot']:03}.json") for row in snapshot['poll_receipts']]
    proof = freshness(receipts)
    if (proof['first_observed_admissible_age']['n']!=integrity['unique_admitted_intervals']
            or snapshot['value_file_digest_mismatches']!=0 or slot12['http_attempted']
            or set(snapshot['closed_slots_without_receipt'])!={0,1}):
        raise ValueError('Collector clocks and read-only receipts do not reconcile')
    proof.update(as_of_utc=snapshot['as_of_utc'], closed_slots=snapshot['receipt_closed_slots'],
                 successful_measurements=integrity['measurement_http_success'],
                 distinct_intervals=integrity['unique_admitted_intervals'],same_value_repeats=integrity['same_value_after_previous_admission'],
                 repeated_interval_looks=integrity['overlapping_interval_reappearances'],
                 reservations=snapshot['claims'],logged_GETs=snapshot['actual_logged_gets'],
                 reservations_remaining=slot12['request_budget_remaining'],
                 future_measurement_slots=slot12['expected_future_scheduled_measurement_slots'],
                 missing_slots=[0,1],failed_slots=integrity['failed_measurement_slots'],
                 storage_bytes=snapshot['storage_bytes'],response_bytes=snapshot['logged_response_bytes'],
                 verified_hash_mismatches=0,extra_requests=0,scheduler_changes=0,
                 interpretation='Delay and coverage under the fixed lookup and receipt schedule. No provider-side release timestamps. No scoring authorization.')
    atomically(OUT/'V90_COLLECTOR_FRESHNESS.json',proof)
    return proof


if __name__ == '__main__':
    print(run())
