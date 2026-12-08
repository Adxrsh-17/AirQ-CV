"""Offline analysis of a fixed-cadence direct-feed receipt ledger."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta


STEP = timedelta(minutes=15)
DEADLINES = (15, 30, 60)
BODY_CAP = 32_768
RECEIPT_CAP = 8_192
STORAGE_CAP = 16_000_000
LOOKBACK = timedelta(hours=2)


@dataclass(frozen=True)
class Plan:
    start: datetime
    end: datetime
    channels: tuple[str, ...]

    def slots(self):
        if (
            self.start.utcoffset() != timedelta(0)
            or self.end - self.start != timedelta(days=3)
            or self.end.utcoffset() != timedelta(0)
            or self.start != self.start.replace(hour=0, minute=0, second=0, microsecond=0)
            or len(self.channels) not in (2, 3, 4)
            or len(set(self.channels)) != len(self.channels)
            or any(not c for c in self.channels)
        ):
            raise ValueError("Pilot requires a three-day UTC window and distinct qualified channels")
        return tuple(self.start + i * STEP for i in range((self.end - self.start) // STEP))

    def budget(self):
        slots = self.slots()
        # The start probe is included; no new request begins at the stop boundary.
        gets = len(slots) + 1
        return {
            "measurement_gets": len(slots),
            "binding_gets": 1,
            "maximum_gets": gets,
            "body_ceiling_bytes": gets * BODY_CAP,
            "body_and_receipt_ceiling_bytes": gets * (BODY_CAP + RECEIPT_CAP),
            "storage_headroom_for_claims_and_housekeeping_bytes": STORAGE_CAP - gets * (BODY_CAP + RECEIPT_CAP),
            "minimum_complete_probes": (95 * len(slots) + 99) // 100,
            "eligible_completed_quarters_per_channel": len(slots) - 1,
            "quarters_with_planned_deadline_probe_per_channel": {
                str(m): len(slots) - 1 - m // 15 for m in DEADLINES
            },
        }


@dataclass(frozen=True)
class Probe:
    slot: int
    status: str
    requested: datetime | None
    received: datetime | None
    wire_bytes: int
    versions: dict[tuple[str, datetime], str]


def verify_probes(plan, probes):
    slots = plan.slots()
    by_slot = {}
    for p in probes:
        if not 0 <= p.slot < len(slots) or p.slot in by_slot:
            raise ValueError("Out-of-scope or duplicate reservation")
        if p.status not in {"complete", "failed", "reserved_no_http"}:
            raise ValueError("Unrecognized probe status")
        if not 0 <= p.wire_bytes <= BODY_CAP:
            raise ValueError("Attempt body exceeds the byte ceiling")
        nominal = slots[p.slot]
        if p.status == "reserved_no_http":
            if p.requested is not None or p.received is not None or p.wire_bytes:
                raise ValueError("A reservation without HTTP has response evidence")
        elif (
            p.requested is None
            or p.requested.utcoffset() != timedelta(0)
            or not nominal <= p.requested < nominal + STEP
            or (p.received is not None and
                (p.received.utcoffset() != timedelta(0) or p.received < p.requested))
        ):
            raise ValueError("Invalid actual request or receipt clock")
        if p.status == "complete" and p.received is None:
            raise ValueError("A complete reply needs its actual receipt clock")
        if p.status != "complete" and p.versions:
            raise ValueError("Incomplete replies cannot prove eligibility or absence")
        for (channel, end), version in p.versions.items():
            if (
                channel not in plan.channels or end.utcoffset() != timedelta(0)
                or not nominal - LOOKBACK < end <= nominal
                or (end - plan.start) % STEP or not version
            ):
                raise ValueError("Invalid channel, interval end or version")
        by_slot[p.slot] = p
    return slots, by_slot


def summarize(plan, probes):
    """Analyze a closed synthetic ledger; series completeness is certified upstream.

    A complete reply covers (nominal minus lookback, nominal] for every
    authorized binding. A negative query provides a lower *query* clock for
    a return transition under sustained visibility, not a publication time.
    """
    slots, by_slot = verify_probes(plan, probes)
    results = []
    for channel in plan.channels:
        for index, end in enumerate(slots[1:], start=1):
            windows = range(index, min(len(slots), index + LOOKBACK // STEP))
            complete = [
                by_slot[i] for i in windows if i in by_slot and by_slot[i].status == "complete"
            ]
            key = channel, end
            positive = sorted((p for p in complete if key in p.versions), key=lambda p: p.received)
            first = positive[0] if positive else None
            negatives = [
                p.requested for p in complete
                if key not in p.versions and (first is None or p.requested < first.requested)
            ]
            lower = max(negatives, default=None)
            upper = first.received if first else None
            censor = ("interval" if lower else "left") if upper else ("right" if lower else "unobserved")
            statuses = {}
            for minutes in DEADLINES:
                cut = end + timedelta(minutes=minutes)
                if cut >= plan.end:
                    category = "administrative_censor"
                elif upper is not None and upper <= cut:
                    category = "observed_by_deadline"
                elif lower is not None and lower >= cut:
                    category = "negative_at_or_after_deadline"
                else:
                    category = "unresolved"
                statuses[str(minutes)] = {
                    "classification": category,
                    "deadline_probe_incomplete": cut < plan.end and all(p.slot != index + minutes // 15 for p in complete),
                }
            results.append({
                "channel": channel,
                "end_utc": end.isoformat(),
                "last_negative_request_before_first_positive_utc": lower.isoformat() if lower else None,
                "first_positive_receipt_utc": upper.isoformat() if upper else None,
                "first_version": first.versions[key] if first else None,
                "distinct_versions_seen": len({p.versions[key] for p in positive}),
                "censor": censor,
                "deadlines": statuses,
            })
    return {
        "missing_probes": len(slots) - len(by_slot),
        "measurement_gets_recorded": sum(p.requested is not None for p in by_slot.values()),
        "probe_status_counts": dict(Counter(p.status for p in by_slot.values())),
        "probe_support_gate_passed": sum(p.status == "complete" for p in by_slot.values()) >= plan.budget()["minimum_complete_probes"],
        "deadline_counts": {
            str(m): dict(Counter(row["deadlines"][str(m)]["classification"] for row in results))
            for m in DEADLINES
        },
        "incomplete_deadline_probe_counts": {
            str(m): sum(row["deadlines"][str(m)]["deadline_probe_incomplete"] for row in results)
            for m in DEADLINES
        },
        "intervals": results,
    }
