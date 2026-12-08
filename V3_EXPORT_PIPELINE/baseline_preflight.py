"""Audit the verified pilot's statistical-baseline support without loading target arrays or fitting."""

import argparse
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path

from .contract import ROOT, digest, read_json, utc, write_json


def audit(run):
    config_path = Path(__file__).with_name("forecast_baselines.json")
    config = read_json(config_path)
    plan = read_json(run/"plan.json")
    schema_path = ROOT/config["feature_schema"]
    if config["permit_fit"] or config["permit_final_access"] or plan["final_access"] or config["uses_sentinel2"]:
        raise ValueError("Expected the locked S5P and optional ERA5 readiness configuration")
    if read_json(schema_path)["grid"] != plan["grid"] or config["target_dataset"] != plan["version"]:
        raise ValueError("Baseline references a different grid or target recipe")
    occupied = {}
    weather = []
    for row in plan["planned"]:
        directory = run/row["directory"]
        if row["kind"]=="s2" or not (directory/"record.json").is_file():
            continue
        info = read_json(directory/"record.json")
        if (info["arrays_sha256"] != digest(directory/"arrays.npz") or
                info["plan_sha256"] != digest(run/"plan.json")):
            raise ValueError("Failed pilot artifact seal")
        if row["kind"]=="s5p":
            occupied.setdefault((utc(row["start"]),utc(row["end"])),set()).add(row["product"])
        else:
            assert utc(row["end"]) + timedelta(days=120) == utc(row["issue"])
            weather.append({k:row[k] for k in ("issue","start","end")})
    full = {start for (start,end),products in occupied.items()
            if products==set(config["target_products"]) and end-start==timedelta(days=5)}
    ordered = sorted(full)
    # A history ending immediately at issue before any availability lag is already
    # the optimistic limit for contiguous supervised examples.
    candidate_origins = [start+timedelta(days=5) for start in ordered]
    support = {lead:sum(issue+timedelta(days=lead-5) in full for issue in candidate_origins)
               for lead in config["horizon_days"]}
    return dict(state="PREPARED_BLOCKED_ON_COVERAGE_AND_AVAILABILITY", feature_schema_sha256=digest(schema_path),
                configuration_sha256=digest(config_path), verified_target_windows=[s.date().isoformat() for s in ordered],
                verified_gas_rows=sum(map(len,occupied.values())), verified_era5_rows=weather,
                consecutive_five_day_pairs=sum(s+timedelta(days=5) in full for s in full),
                optimistic_history_to_target_pairs=support, verified_publication_join=False,
                packages={name:find_spec(name) is not None for name in ("sklearn","lightgbm")},
                methods={name:"PREPARED_NO_FIT" for name in config["methods"]}, final_access=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write_json(args.out,audit(args.pilot))
