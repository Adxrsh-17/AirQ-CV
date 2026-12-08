"""Read-only collector replay and quantitative direct-delivery budget review."""

from dataclasses import dataclass
from datetime import UTC,datetime
from pathlib import Path
import os
from time import process_time

from .contract import ROOT
from .v71_collection import CADENCE,START
from .v76_ads import atomically,sealed_scope
from .v90_ads import load
from .v90_collector import at,describe,freshness
from .v91_collector import horizon_context
from .v92_availability import window_audit
from .v93_forecast import OUT as V93

OUT=ROOT/'experiments/AIRQ_ASTRA_V9_4_INFORMATION_AND_DELIVERY_20261207'
SCOPE=OUT/'V94_SCOPE.json'
PROPOSAL=OUT/'V94_DIRECT_DELIVERY_TRIAGE_PROPOSAL.json'


@dataclass(frozen=True)
class Schedule:
    name: str
    days: int
    period: int
    cap: int
    body_bytes: int=32768

    def budget(self):
        count=self.days*1440//self.period
        gets=count+1
        # End points start after T0 and the 60-minute follow-up must occur
        # at a scheduled probe strictly before T1.
        possible=self.days*96
        full=max(0,(self.days*1440-self.period-60)//15)
        hourly=max(0,(self.days*1440-self.period-60)//60)
        return dict(plan=self.name,days=self.days,poll_minutes=self.period,scheduled_polls=count,max_gets=gets,
                    body_ceiling_bytes=gets*self.body_bytes,storage_cap_bytes=self.cap,
                    max_native_15min_intervals_per_channel=possible,
                    nominal_60min_followed_quarters_per_channel=full,
                    complete_deadline_slots_two_pm25_channels=2*full,
                    complete_deadline_slots_four_channels=4*full,
                    complete_hourly_deadline_slots_four_channels=4*hourly,
                    zero_bad_day_upper95_under_independent_days=1-.05**(1/self.days))


def first_hits(receipts):
    result={}
    for r in sorted(receipts,key=lambda x:x['slot']):
        if r['status']!='ok':
            continue
        received=at(r['received_utc'])
        for q in r['quarters']:
            if q['status']=='eligible':
                end=at(q['end_utc'])
                result.setdefault(end,received)
    return result


def offline_thinning(raw):
    full=first_hits(raw)
    evidence=[]
    for phase in (0,1):
        reduced=first_hits([r for r in raw if r['slot']%2==phase])
        shared=full.keys()&reduced.keys()
        delay=[(reduced[k]-full[k]).total_seconds() for k in shared]
        if any(x<0 for x in delay):
            raise ValueError('Thinning appears to reveal an earlier observation')
        evidence.append(dict(half_hour_slot_parity=phase,baseline_intervals=len(full),captured=len(reduced),
                             not_reobserved_at_snapshot=len(full)-len(shared),shared_intervals=len(shared),
                             extra_delay=describe(delay),later_captures=sum(x>0 for x in delay),
                             by60=sum((got-k).total_seconds()<=3600 for k,got in reduced.items())))
    return evidence


def collector():
    stats=load(OUT/'V87_COLLECTOR_SNAPSHOT.json')
    repeat=load(OUT/'V87_COLLECTOR_INTEGRITY.json')
    prior12=load(OUT/'V89_SLOT12_CLOCK_INVESTIGATION.json')
    store=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V71-Arumbakkam-20261207/receipts'
    raw=[load(store/f"{x['slot']:03}.json") for x in stats['poll_receipts']]
    asof=at(stats['as_of_utc'])
    issued=min(336,max(0,int((asof-START)//CADENCE)+1))
    complete=stats['receipt_closed_slots']
    asked=stats['actual_logged_gets']
    closed=[r for r in raw if r['slot']<complete]
    if (any(r['slot']>=issued for r in raw) or len(closed)+len(stats['closed_slots_without_receipt'])!=complete
            or asked!=sum(r['http_attempted'] for r in raw)+int(stats['metadata_status']==200)
            or stats['value_file_digest_mismatches'] or prior12['http_attempted']):
        raise ValueError('Read-only collector state and receipt membership differ')
    first=first_hits(raw)
    latency=freshness(raw)
    if len(first)!=repeat['unique_admitted_intervals'] or repeat['restricted_values_exported']:
        raise ValueError('Admitted interval count or privacy scope differs')
    follow=[(got-end).total_seconds() for end,got in first.items()]
    out=dict(as_of_utc=stats['as_of_utc'],closed_slots=complete,issued_slots=issued,
             successful_closed=sum(r.get('http_status')==200 for r in closed),
             successful_total=repeat['measurement_http_success'],successful_open=[r['slot'] for r in raw if r['slot']>=complete and r.get('http_status')==200],
             missing_slots=stats['closed_slots_without_receipt'],failed_slots=repeat['failed_measurement_slots'],
             logged_gets=asked,reservations=stats['claims'],remaining_reservations=337-stats['claims'],unissued_slots=336-issued,
             distinct_intervals=len(first),same_value_repeats=repeat['same_value_after_previous_admission'],
             repeats=repeat['overlapping_interval_reappearances'],equal_adjacent=repeat['equal_value_adjacent_quarter_pairs'],
             adjacent_pairs=repeat['adjacent_first_admitted_quarter_pairs'],
             equal_complete_hours=repeat['complete_hours_with_all_equal_first_admitted_values'],
             complete_hours=repeat['complete_clock_hours'],storage_bytes=stats['storage_bytes'],
             remaining_storage_bytes=80_000_000-stats['storage_bytes'],hash_mismatches=0,
             delay=latency,deadline_minutes={str(m):sum(s<=m*60 for s in follow) for m in (15,30,60,120,180)},
             query_window=window_audit(raw),thinning_saved_receipts=offline_thinning(raw),
             schedule_history=horizon_context(raw,[START+k*CADENCE for k in range(issued)]),
             additional_gets=0,collector_changes=0,restricted_values_exported=0)
    atomically(OUT/'V94_COLLECTOR.json',out)
    return out


def evaluate_proposals():
    start=process_time()
    config,pin=sealed_scope(SCOPE)
    original,older=sealed_scope(V93/'V93_DIRECT_DELIVERY_PROPOSAL.json')
    proposed,newer=sealed_scope(PROPOSAL)
    if proposed['original_v93_proposal_sha256']!=older:
        raise ValueError('Original V9.3 proposal differs')
    budgets=[
        Schedule('sealed 14-day, 5-min',14,5,160_000_000).budget(),
        Schedule('3-day, 5-min sensitivity',3,5,40_000_000).budget(),
        Schedule('3-day, 15-min proposed triage',3,15,16_000_000).budget(),
        Schedule('7-day, 15-min optional follow-up',7,15,32_000_000).budget()]
    if budgets[0]['max_gets']!=original['budget']['max_gets_total'] or budgets[2]['max_gets']!=proposed['triage']['max_gets']:
        raise ValueError('Proposal request maths differs')
    for b in budgets:
        b['request_reduction_vs_original']=1-b['max_gets']/budgets[0]['max_gets']
        b['storage_reduction_vs_original']=1-b['storage_cap_bytes']/budgets[0]['storage_cap_bytes']
        if b['body_ceiling_bytes']>=b['storage_cap_bytes']:
            raise ValueError('Proposal leaves no room for receipts')
    dates=[datetime.fromisoformat(proposed['triage'][k].replace('Z','+00:00')) for k in ('conditional_start_utc','conditional_end_utc')]
    if (dates[1]-dates[0]).days!=3 or any(x.tzinfo!=UTC for x in dates):
        raise ValueError('Triage dates differ from proposal')
    status=dict(scope_sha256=pin,original_proposal_sha256=older,triage_proposal_sha256=newer,
                endpoint_verified=None,confirmed_channel_bindings=[],verification='Custodian URI, timestamp schema, IDs, access and rate limits required',
                original_dates=None,triage_dates_utc=[x.isoformat() for x in dates],state='UNSCHEDULED_PENDING_BOTH_APPROVALS',
                options=budgets,signed_log_preference=dict(proposed_gets=2,body_total_bytes=2_000_000,currently_available=False),
                expected_native_yield_observed=None,research_acquisition_gets=0)
    if process_time()-start>config['budgets']['offline_cpu_seconds_per_stage']:
        raise ValueError('Delivery-budget processing cap exceeded')
    atomically(OUT/'V94_DELIVERY_DECISION.json',status)
    return status


if __name__=='__main__':
    evaluate_proposals()
    collector()
