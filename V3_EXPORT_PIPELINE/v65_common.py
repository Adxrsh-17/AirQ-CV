"""Sealed V6.5 development scopes and resumable input helpers."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import json
from time import perf_counter

from .contract import ROOT, digest
from .v6_recovery_sources import CACHE as V64_CACHE, chemistry_issue
from .v6_surface_pilot import write_json
from .v6_surface_sources import BoundedCache
from .v6_uk_acquire import config

OUT = ROOT / "experiments/AIRQ_ASTRA_V6_5_INFORMATION_20261202"
CACHE = V64_CACHE.parent / "V6-5-Information-20261202"
PROTOCOL = OUT / "V65_RESEARCH_PROTOCOL.json"


def scope():
    if digest(PROTOCOL) != PROTOCOL.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError("V6.5 protocol was changed")
    return json.loads(PROTOCOL.read_bytes())


def chemistry_panel():
    start = perf_counter()
    spec = scope()["uk"]
    stations = config()["sites"]
    issues = [datetime(y, m, d, tzinfo=UTC) for y in (2024, 2025)
              for m in range(1, 13) for d in spec["chemistry_days_in_each_month"]]
    cache = BoundedCache(CACHE / "uk_gefs", spec["chemistry_max_bytes"], timeout=15)

    def collect(issue):
        try:
            return chemistry_issue(cache, cache, issue, range(6, 79, 6), stations,
                                   digest(PROTOCOL), CACHE / "uk_issues")
        except (OSError, ValueError, KeyError) as exc:
            return dict(issue_utc=issue.isoformat(), error=str(exc)[:300])

    with ThreadPoolExecutor(12) as pool:
        receipts = list(pool.map(collect, issues))
    write_json(OUT / "UK_CHEMISTRY_RECEIPTS.json", receipts)
    status = dict(scheduled=len(receipts), verified=sum("error" not in r for r in receipts),
                  logged_body_bytes=cache.received, wall_seconds=perf_counter()-start)
    write_json(OUT / "UK_CHEMISTRY_ACQUISITION.json", status)
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    chemistry_panel()
