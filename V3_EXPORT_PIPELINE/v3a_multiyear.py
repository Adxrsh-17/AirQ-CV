"""Seal and resume the approved V3A 2019–2024 reconstruction with the existing V3 exporter."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import shutil
from statistics import mean
import time
import warnings

import numpy as np

from .contract import HERE, ROOT, PRODUCTS, digest, load_boundary, read_json, target_grid, utc, write_json, z
from .covariates import windows as predictor_windows
from .execution_manifest import windows
from .v3a import BASE, PROJECT, GAS_LAG_DAYS, export_row, failed_type
from .v3a_dataset import atomic, csv_write, gas_availability, read_archive, weather_lookup
from .verify import verify_product


PILOT = ROOT / "experiments/V3A_CONTIGUOUS_2023_20261124"
RUN = ROOT / "experiments/V3A_MULTIYEAR_20261125"
TAG = "airq-v3a-2019-2024"
SCHEMA = "airq-v3a-multiyear-1"
START = "2019-01-01"
END = "2025-01-01"
KERNELS = ("contract.py", "remote.py", "covariates.py", "verify.py", "pilot.py")


def schedule(config):
    for start, end in windows(config):
        for product in PRODUCTS:
            yield dict(kind="s5p", product=product, start=z(start), end=z(end), issue="",
                       directory=f"s5p/{start.date()}/{product}")
        lo, hi = predictor_windows(start, config)[1]
        yield dict(kind="weather", product="weather", start=z(lo), end=z(hi), issue=z(start),
                   directory=f"weather/{start.date()}")


def slot(row):
    return tuple(row[k] for k in ("kind", "product", "start", "end", "issue"))


def verify_scope(config, grid, domain, pilot_plan):
    if (config["historical_start_utc"] != START or config["historical_end_exclusive_utc"] != END
            or config["cadence_days"] != 5 or grid.metadata() != pilot_plan["grid"]
            or not np.array_equal(domain, np.load(PILOT/"domain.npy", allow_pickle=False))):
        raise ValueError("Reconstruction scope or analysis grid differs from the approved V3 recipe")


def scan_retained(destinations, cfg, grid, domain):
    wanted = {slot(row): row for row in destinations}
    reused, audit = {}, []
    for candidate in (PILOT, BASE, *sorted((ROOT/"experiments").glob("V3_PILOT_*"))):
        if candidate in (RUN,) or any(a["run"] == candidate.name for a in audit):
            continue
        book = candidate/"plan.json"
        config = candidate/"source_snapshot/pilot.json"
        if not book.is_file() or not config.is_file():
            continue
        original = read_json(book)
        if (original.get("final_access") is not False or original.get("grid") != grid.metadata()
                or digest(config) != digest(PILOT/"source_snapshot/pilot.json")
                or not (candidate/"domain.npy").is_file()
                or not np.array_equal(domain, np.load(candidate/"domain.npy", allow_pickle=False))):
            audit.append(dict(run=candidate.name, status="INCOMPATIBLE"))
            continue
        count, issues = 0, []
        for row in original["planned"]:
            dest = wanted.get(slot(row))
            if dest is None or dest["directory"] in reused:
                continue
            receipt = candidate/row["directory"]/"record.json"
            if not receipt.is_file():
                continue
            try:
                result = verify_product(candidate, row, cfg, grid, domain)
                if row["kind"] == "weather":
                    native = read_json(BASE/"weather/2022-11-11/record.json")["grid"]
                    if read_json(receipt)["grid"] != native:
                        raise ValueError("Retained ERA5 grid differs from the verified native crop")
            except (OSError, KeyError, ValueError, AssertionError) as exc:
                if candidate in (PILOT, BASE):
                    raise
                issues.append(dict(row=row["directory"], error=str(exc).splitlines()[0]))
                continue
            reused[dest["directory"]] = dict(source=str(candidate.relative_to(ROOT)), row=row,
                                             plan_sha256=digest(book), record_sha256=digest(receipt),
                                             arrays_sha256=result["arrays_sha256"])
            count += 1
        audit.append(dict(run=candidate.name, status="SCANNED", adopted=count, invalid=issues))
    return reused, audit


def prepare():
    if (RUN/"plan.json").is_file():
        return preflight()
    data = read_archive(PILOT)
    plan = data["plan"]
    if any(row["status"] != "MEASURED" for row in data["rows"]):
        raise ValueError("The retained 2023 pilot did not pass independent row verification")
    source = PILOT/"source_snapshot"
    cfg = read_json(source/"pilot.json")
    boundary = load_boundary(source/"tamil_nadu.geojson")
    grid, domain = target_grid(cfg, boundary)
    verify_scope(cfg, grid, domain, plan)
    native = read_json(BASE/"weather/2022-11-11/record.json")["grid"]
    weather_lookup(grid, native, domain)
    all_rows = list(schedule(cfg))
    reused, scanned = scan_retained(all_rows, cfg, grid, domain)
    pending = Counter(row["product"] for row in all_rows if row["directory"] not in reused)
    rates = defaultdict(list)
    for row in data["rows"]:
        rates[row["product"]].append((row["wall_seconds"], row["saved_bytes"]))
    estimate = {name: dict(pending=n, serial_seconds=n*mean(x[0] for x in rates[name]),
                           stored_bytes=round(n*mean(x[1] for x in rates[name]))) for name, n in pending.items()}
    snap = RUN/"source_snapshot"
    snap.mkdir(parents=True, exist_ok=True)
    sources = [source/"pilot.json", source/"tamil_nadu.geojson",
               *(HERE/name for name in (*KERNELS, "v3a.py", "v3a_multiyear.py", "execution_manifest.py"))]
    for path in sources:
        if path.name in KERNELS and digest(path) != plan["source_sha256"][path.name]:
            raise ValueError(f"Validated scientific kernel changed: {path.name}")
        shutil.copyfile(path, snap/path.name)
    shutil.copyfile(PILOT/"domain.npy", RUN/"domain.npy")
    dates = [(a,b) for a,b in windows(cfg)]
    store = dict(schema=SCHEMA, version=plan["version"], project=PROJECT, since=START, until_exclusive=END,
                 grid=grid.metadata(), weather_grid=native, n_domain=int(domain.sum()),
                 domain_sha256=digest(RUN/"domain.npy"), source_sha256={p.name:digest(snap/p.name) for p in sources},
                 pilot_2023_plan_sha256=digest(PILOT/"plan.json"), final_access=False, optical=False,
                 development_2024_access=True, gas_lag_days=GAS_LAG_DAYS, planned=all_rows, retained=reused,
                 trailing_partial=dict(start=z(dates[-1][1]), end=f"{END}T00:00:00Z", policy="outside complete five-day lattice"),
                 preflight=dict(pilot_rows=len(data["rows"]), scans=scanned, expected_rows=len(all_rows),
                                reused_rows=len(reused), pending_rows=sum(pending.values()), estimate=estimate))
    atomic(RUN/"plan.json", json.dumps(store, indent=2, allow_nan=False))
    planned = [dict(**row, status="REUSED_PENDING_RECHECK" if row["directory"] in reused else "PLANNED")
               for row in all_rows]
    csv_write(RUN/"pre_export_ledger.csv", planned, list(planned[0]))
    return preflight()


def preflight():
    snap = RUN/"source_snapshot"
    plan = read_json(RUN/"plan.json")
    if (plan["schema"], plan["project"], plan["since"], plan["until_exclusive"],
            plan["optical"], plan["final_access"], plan["development_2024_access"]) != (
            SCHEMA, PROJECT, START, END, False, False, True):
        raise ValueError("Reconstruction authorization or scope drift")
    if digest(PILOT/"plan.json") != plan["pilot_2023_plan_sha256"]:
        raise ValueError("2023 plan changed")
    for name, checksum in plan["source_sha256"].items():
        if digest(snap/name) != checksum or (name in (*KERNELS, "v3a.py", "v3a_multiyear.py", "execution_manifest.py")
                                              and digest(HERE/name) != checksum):
            raise ValueError(f"Multiyear recipe seal failed: {name}")
    cfg = read_json(snap/"pilot.json")
    boundary = load_boundary(snap/"tamil_nadu.geojson")
    grid, domain = target_grid(cfg, boundary)
    verify_scope(cfg, grid, domain, read_json(PILOT/"plan.json"))
    if (plan["planned"] != list(schedule(cfg)) or len({slot(row) for row in plan["planned"]}) != len(plan["planned"])
            or digest(RUN/"domain.npy") != plan["domain_sha256"]):
        raise ValueError("Reconstruction ledger or domain seal differs from original")
    return plan, cfg, boundary, grid, domain


def location(plan, row):
    retained = plan["retained"].get(row["directory"])
    if retained is None:
        return RUN, row
    source = (ROOT/retained["source"]).resolve(strict=True)
    if source.parent != ROOT/"experiments" or not source.name.startswith(("V3_PILOT_", "V3A_CONTIGUOUS_")):
        raise ValueError("Retained row points outside the verified source archive")
    earlier = retained["row"]
    receipt = source/earlier["directory"]/"record.json"
    if (slot(earlier) != slot(row) or digest(source/"plan.json") != retained["plan_sha256"]
            or digest(receipt) != retained["record_sha256"]
            or read_json(receipt)["arrays_sha256"] != retained["arrays_sha256"]):
        raise ValueError(f"Retained receipt changed: {row['directory']}")
    return source, earlier


def additional_checks(run, row, result, plan):
    receipt = read_json(run/row["directory"]/"record.json")
    if row["kind"] == "weather" and receipt["grid"] != plan["weather_grid"]:
        raise ValueError("ERA5 native grid differs from the verified 2023 alignment")
    if row["kind"] == "s5p":
        gas_availability(receipt, plan["gas_lag_days"])
    if result["n_valid_cells"] == 0:
        raise ValueError("The entire state has zero valid cells. Inspect coverage before resuming.")


@contextmanager
def execution_lock():
    import msvcrt

    with (RUN/"export.lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def execute(batch_size, batches):
    from .remote import initialize

    plan, cfg, boundary, grid, domain = preflight()
    pending = []
    with execution_lock():
        for row in plan["planned"]:
            archive, original = location(plan, row)
            if (archive/original["directory"]/"record.json").is_file():
                verify_product(archive, original, cfg, grid, domain)
            else:
                pending.append(row)
        if not pending:
            print("All archive rows already verified.", flush=True)
            return 0
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter("always")
            ee = initialize(PROJECT)
            ee.data.setMaxRetries(0)
            ee.data.setDeadline(120_000)
            ee.data.setWorkloadTag(TAG)
        restricted = any("restricted mode" in str(w.message).lower() for w in notices)
        for notice in notices:
            if "quota" in str(notice.message).lower():
                print(str(notice.message), flush=True)
        print(f"Confirmed {len(plan['planned'])-len(pending)} existing rows. {len(pending)} pending. Serial export.", flush=True)
        check = lambda path, item, result: additional_checks(path, item, result, plan)
        for offset in range(0, min(len(pending), batch_size*batches), batch_size):
            selected = pending[offset:offset+batch_size]
            clock = datetime.now(UTC)
            started = time.perf_counter()
            outcomes = []
            blocked = None
            try:
                for row in selected:
                    status = export_row(ee, RUN, cfg, boundary, grid, domain, row, workload=TAG, check_extra=check)
                    outcomes.append(dict(directory=row["directory"], status=status))
                    if status not in {"MEASURED", "REUSED"}:
                        blocked = f"{status} at {row['directory']}"
                        break
                    check(RUN, row, verify_product(RUN, row, cfg, grid, domain))
            finally:
                receipt = dict(start_utc=z(clock), end_utc=z(datetime.now(UTC)), workers=1,
                               wall_seconds=time.perf_counter()-started, restricted_mode=restricted,
                               workload_tag=TAG, planned_rows=len(selected), outcomes=outcomes, blocked=blocked)
                write_json(RUN/f"execution_{clock:%Y%m%dT%H%M%S%f}.json", receipt)
            print(f"BATCH {offset//batch_size+1}: verified {len(outcomes)-(blocked is not None)} of {len(selected)}", flush=True)
            if blocked:
                print(f"STOPPED {blocked}", flush=True)
                return 2
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "export"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--batches", type=int, default=1)
    args = parser.parse_args()
    if not (1 <= args.batch_size <= 32 and args.batches > 0):
        parser.error("Use a batch of 1–32 rows and a positive batch count.")
    if args.action == "prepare":
        print(json.dumps(prepare()[0]["preflight"], indent=2))
    else:
        raise SystemExit(execute(args.batch_size, args.batches))
