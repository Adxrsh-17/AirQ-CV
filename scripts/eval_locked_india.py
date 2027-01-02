"""
CLI for the ONE-SHOT Final Evaluation on Locked India (`IND` & Tamil Nadu).
ONLY run after dev modeling is completely frozen AND all India shards pass provenance checks.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
from pathlib import Path
import sys

import pandas as pd

from worldnet.cv import (
    DEFAULT_INDIA_COORDS_FILE,
    audit_tile_inventory_and_provenance,
    build_fixed_dev_tile_kfolds,
    build_nested_matched_scaling_kfolds,
)
from worldnet.dataset import apply_dev_label_cutoff, load_worldnet_dataset_from_tiles
from worldnet.final_locked_eval import evaluate_locked_india


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Final One-Shot Evaluation on Locked India & Tamil Nadu.")
    p.add_argument("--tile-dirs", nargs="+", default=None)
    p.add_argument("--checkpoint-dirs", nargs="+", default=None)
    p.add_argument("--out-dir", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "runs/final_locked_india")
    p.add_argument("--variant", default="narrow_no_land", help="Frozen Stage 3 WorldNet variant name.")
    p.add_argument("--wn-weight", type=float, default=0.5, help="WorldNet weight in Model 1 Mix.")
    p.add_argument("--coral-weight", type=float, default=0.5)
    p.add_argument("--expected-commit", default="a1242bb", help="Required provenance commit prefix.")
    p.add_argument("--max-lgbm-rows", type=int, default=300_000)
    p.add_argument("--lgbm-estimators", type=int, default=250)
    p.add_argument("--max-cqr-rows", type=int, default=120_000)
    p.add_argument("--cqr-epochs", type=int, default=25)
    p.add_argument("--skip-cqr", action="store_true")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--india-coords-file", default=str(DEFAULT_INDIA_COORDS_FILE))
    p.add_argument("--use-matched-scaling-kfolds", action="store_true", help="Use nested matched scaling kfolds (`scale_all`) so checkpoint signatures match 500p runs.")
    p.add_argument("--scale-name", default="scale_all")
    p.add_argument("--verify-checkpoints", action="store_true")
    p.add_argument("--verify-commit-hash", default="")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dirs = args.tile_dirs or (sorted(glob.glob("/kaggle/input/*")) if os.path.isdir("/kaggle/input") else ["data/pilot_shards"])
    dirs = [d for d in dirs if os.path.isdir(d)]
    if not dirs:
        raise RuntimeError("No valid shard directories found.")

    prov = audit_tile_inventory_and_provenance(dirs)
    if args.expected_commit and prov.get("provenance_commits"):
        bad = {c for c in prov["provenance_commits"] if not str(c).startswith(args.expected_commit)}
        if bad:
            raise RuntimeError(f"Shard commit mismatch! Expected {args.expected_commit}, got {sorted(bad)}")
    if prov.get("duplicate_date_tiles"):
        raise RuntimeError(f"Duplicate dates detected in tiles: {prov['duplicate_date_tiles']}")
    if len(prov.get("band_signatures", [])) > 1:
        raise RuntimeError(f"Inconsistent band signatures across shards: {prov['band_signatures']}")

    ds_dev = load_worldnet_dataset_from_tiles(tile_dirs=dirs, exclude_countries=("IND",))
    ds_india = load_worldnet_dataset_from_tiles(tile_dirs=dirs, exclude_countries=(), include_countries=("IND",))

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # Enforce real-calendar dev cutoff & metadata-only 250 km India buffer on dev folds
    cutoff_audit = apply_dev_label_cutoff(ds_dev, cutoff_date=dt.date(2024, 12, 31))
    (out_path / "masked_label_counts_dev.json").write_text(json.dumps(cutoff_audit, indent=2), encoding="utf-8")

    # Write actual India metadata coordinates from ds_india (never targets) or verify file
    ind_meta_path = out_path / "india_tile_coords.csv"
    pd.DataFrame([
        {"tile_id": m["tile"], "country": m["country"], "kind": m.get("kind", ""), "lat": m["lat"], "lon": m["lon"]}
        for m in ds_india["tile_meta"]
    ]).to_csv(ind_meta_path, index=False)

    if args.use_matched_scaling_kfolds:
        nested = build_nested_matched_scaling_kfolds(
            ds_dev,
            n_folds=5,
            buffer_km=250.0,
            india_coords_file=ind_meta_path,
            label_cutoff_date=dt.date(2024, 12, 31),
            seed=2026,
        )
        kfolds = nested["scale_kfolds"][args.scale_name]
    else:
        kfolds = build_fixed_dev_tile_kfolds(
            ds_dev,
            n_folds=5,
            buffer_km=250.0,
            india_coords_file=ind_meta_path,
            label_cutoff_date=dt.date(2024, 12, 31),
            seed=2026,
        )

    res = evaluate_locked_india(
        ds_dev=ds_dev,
        ds_india=ds_india,
        kfolds=kfolds,
        variant_name=args.variant,
        wn_weight_in_mix=args.wn_weight,
        coral_weight=args.coral_weight,
        checkpoint_dirs=args.checkpoint_dirs,
        max_lgbm_rows=args.max_lgbm_rows,
        lgbm_estimators=args.lgbm_estimators,
        run_split_cqr=(not args.skip_cqr),
        max_cqr_rows=args.max_cqr_rows,
        cqr_epochs=args.cqr_epochs,
        n_boot=args.n_boot,
        seed=2026,
        cpu_only=args.cpu_only,
        verify_checkpoints=args.verify_checkpoints,
        verify_commit_hash=(args.verify_commit_hash or None),
        scale_name=args.scale_name,
        out_dir=out_path,
    )
    res["provenance"] = prov
    res["dev_cutoff_audit"] = cutoff_audit
    res["dev_india_buffer_removed"] = kfolds.get("india_buffer_removed", [])

    (out_path / "locked_india_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(res["summary_table"]).to_csv(out_path / "locked_india_summary.csv", index=False)
    pd.DataFrame(res["per_lead_table"]).to_csv(out_path / "locked_india_per_lead.csv", index=False)
    pd.DataFrame(res["cqr_coverage_table"]).to_csv(out_path / "locked_india_cqr_coverage.csv", index=False)
    pd.DataFrame(res["shortcut_probes"]).to_csv(out_path / "locked_india_probes.csv", index=False)
    pd.DataFrame(res["within_vs_cross_india"]).to_csv(out_path / "locked_india_within_cross.csv", index=False)
    print(
        f"[Locked India Eval] Done in {res['elapsed_s']}s | dev_tiles={res['n_dev_tiles']} "
        f"| IND={res['n_india_tiles']} (TN={res['n_tn_tiles']}) | min_dist_km={res['min_dev_to_india_km']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
