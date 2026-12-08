"""Summarize the one read-only V9.5 snapshot without another scheduler scan."""

import os
from pathlib import Path

from .v71_collection import CADENCE, START, START_GRACE
from .v76_ads import atomically
from .v90_ads import load
from .v90_collector import at, freshness
from .v95_portable import OUT


def run():
    basic = load(OUT / "V87_COLLECTOR_SNAPSHOT.json")
    integrity = load(OUT / "V87_COLLECTOR_INTEGRITY.json")
    directory = Path(os.environ["LOCALAPPDATA"]) / "AirQAstra/V71-Arumbakkam-20261207/receipts"
    receipts = [load(directory / f"{x['slot']:03}.json") for x in basic["poll_receipts"]]
    closed = basic["receipt_closed_slots"]
    observed = at(basic["as_of_utc"])
    closed_receipts = [p for p in receipts if START + p["slot"] * CADENCE + START_GRACE <= observed]
    successful = sum(p["status"] == "ok" for p in closed_receipts)
    failed = [p["slot"] for p in closed_receipts if p["status"] != "ok"]
    attempts = sum(p["http_attempted"] for p in receipts) + int(basic["metadata_status"] is not None)
    issued = min(336, max(0, (observed - START) // CADENCE + 1))
    ages = freshness(receipts)
    if (
        closed != successful + len(failed) + len(basic["closed_slots_without_receipt"])
        or basic["as_of_utc"] != integrity["as_of_utc"]
        or basic["value_file_digest_mismatches"]
        or ages["first_observed_admissible_age"]["n"] != integrity["unique_admitted_intervals"]
        or attempts != basic["actual_logged_gets"]
        or not attempts <= basic["claims"] <= 337
        or basic["storage_bytes"] > basic["storage_cap_bytes"]
        or not basic["storage_non_reparse"] or not basic["storage_acl_protected"]
    ):
        raise ValueError("Registered receipts, capture clocks or limits did not reconcile")
    summary = {
        "as_of_utc": basic["as_of_utc"], "closed_slots": closed, "successful_closed_slots": successful,
        "failed_closed_slots": failed, "missing_closed_slots": basic["closed_slots_without_receipt"],
        "issued_slots": issued, "unissued_slots": 336 - issued, "logged_gets": attempts,
        "reservations": basic["claims"], "remaining_get_reservations": 337 - basic["claims"],
        "booked_http_response_bytes": basic["logged_response_bytes"], "storage_used_bytes": basic["storage_bytes"],
        "storage_remaining_bytes": basic["storage_cap_bytes"] - basic["storage_bytes"],
        "distinct_intervals": integrity["unique_admitted_intervals"],
        "overlapping_looks": integrity["overlapping_interval_reappearances"],
        "same_value_overlapping_looks": integrity["same_value_after_previous_admission"],
        "adjacent_equal_quarters": integrity["equal_value_adjacent_quarter_pairs"],
        "adjacent_quarter_pairs": integrity["adjacent_first_admitted_quarter_pairs"],
        "complete_hours_with_all_equal_values": integrity["complete_hours_with_all_equal_first_admitted_values"],
        "complete_hours": integrity["complete_clock_hours"],
        "capture_clocks": ages, "value_hash_mismatches": 0, "registered_hashes_and_task_settings_verified": True,
        "additional_live_requests": 0, "scheduler_changes": 0, "restricted_values_exported": 0,
    }
    atomically(OUT / "V95_COLLECTOR_READONLY.json", summary)
    return summary


if __name__ == "__main__":
    run()
