"""Report as-of freshness throughout the existing predictor-only schedule."""

import os
from pathlib import Path

from .v71_collection import CADENCE, START
from .v76_ads import atomically
from .v90_ads import load
from .v90_collector import at, describe, freshness
from .v91_kernel import OUT


def horizon_context(rows, issues):
    receipts = sorted((at(r['received_utc']),max(at(q['end_utc']) for q in r['quarters'] if q['status']=='eligible'))
                      for r in rows if r['status']=='ok' and any(q['status']=='eligible' for q in r['quarters']))
    ages = []
    for issue in issues:
        possible = [end for received,end in receipts if received<=issue and end<=issue]
        if possible:
            ages.append((issue-max(possible)).total_seconds())
    return dict(scheduled_issues=len(issues),issues_with_any_history=len(ages),age_at_issue_seconds=describe(ages),
                horizons={str(h):dict(history_age_at_most_lead=sum(x<=h*3600 for x in ages),
                                      time_from_latest_measurement_to_target_seconds=describe([x+3600*h for x in ages]))
                           for h in (1,3,6)})


def run():
    snapshot = load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    repeats = load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    clock = load(OUT/'V89_SLOT12_CLOCK_INVESTIGATION.json')
    store = Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V71-Arumbakkam-20261207/receipts'
    rows = [load(store/f'{r["slot"]:03}.json') for r in snapshot['poll_receipts']]
    result = freshness(rows)
    if (result['first_observed_admissible_age']['n']!=repeats['unique_admitted_intervals']
            or snapshot['value_file_digest_mismatches'] or clock['http_attempted']
            or not {0,1}<=set(snapshot['closed_slots_without_receipt'])
            or snapshot['actual_logged_gets']!=sum(r['http_attempted'] for r in rows)+int(snapshot['metadata_status']==200)):
        raise ValueError('Read-only receipt and reservation counts differ')
    closed = snapshot['receipt_closed_slots']
    issued = min(336, max(0,int((at(snapshot['as_of_utc'])-START)//CADENCE)+1))
    closed_rows = [r for r in rows if r['slot']<closed]
    closed_missing = snapshot['closed_slots_without_receipt']
    if len(closed_rows)+len(closed_missing)!=closed:
        raise ValueError('Closed slots and receipt membership differ')
    closed_success = sum(r.get('http_status')==200 for r in closed_rows)
    actual = snapshot['actual_logged_gets']
    reservations = snapshot['claims']
    result.update(as_of_utc=snapshot['as_of_utc'], scheduled_closed=closed, scheduled_issued=issued,
                  successful_closed=closed_success,successful_receipts=repeats['measurement_http_success'],
                  issued_open_with_receipt=[r['slot'] for r in rows if r['slot']>=closed],
                  timeout_or_failure_slots=repeats['failed_measurement_slots'],
                  no_receipt_slots=closed_missing,actual_gets=actual,reservations=reservations,
                  remaining_reservations=337-reservations,future_unissued_slots=336-issued, max_storage_bytes=80_000_000,
                  storage_bytes=snapshot['storage_bytes'],response_bytes=snapshot['logged_response_bytes'],
                  file_digest_mismatches=0,same_value_repeats=repeats['same_value_after_previous_admission'],
                  repeats=repeats['overlapping_interval_reappearances'],
                  equal_adjacent_quarters=repeats['equal_value_adjacent_quarter_pairs'],
                  adjacent_quarter_pairs=repeats['adjacent_first_admitted_quarter_pairs'],
                  complete_equal_hours=repeats['complete_hours_with_all_equal_first_admitted_values'],
                  complete_hours=repeats['complete_clock_hours'],
                  issue_time_support=horizon_context(rows,[START+slot*CADENCE for slot in range(issued)]),
                  added_gets=0,restricted_values_exported=0,scheduler_changes=0)
    atomically(OUT/'V91_COLLECTOR.json',result)
    return result


if __name__=='__main__':
    run()
