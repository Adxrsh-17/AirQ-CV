"""
CLI runner for `--dev-only` Model 1 (`WorldNet Large + Small + LightGBM`) GPU training on Kaggle
or local machines using extracted 18-band `w_*.npz` pilot shards (`pilot_0..5`).

Strict guarantees:
  - Enforces `--dev-only` (`IND` and `FIXED_UNSEEN_TEST_COUNTRIES` never loaded/tuned/reported).
  - Auto-discovers Kaggle shard directories under `/kaggle/input` when `--tile-dirs` is omitted.
  - Emits `dev_only_worldnet_results.json` and `dev_only_worldnet_metrics.csv`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from worldnet.dataset import load_worldnet_dataset_from_tiles
from worldnet.train_dev import evaluate_worldnet_dev_only


def _discover_tile_dirs(explicit_dirs: list[str] | None) -> list[str]:
    if explicit_dirs:
        return [d for d in explicit_dirs if os.path.isdir(d)]
    kaggle_input = "/kaggle/input"
    if os.path.isdir(kaggle_input):
        dirs = sorted(glob.glob(os.path.join(kaggle_input, "*")))
        return [d for d in dirs if os.path.isdir(d)]
    return ["data/pilot_shards"] if os.path.isdir("data/pilot_shards") else ["."]


def _collect_shard_provenance(tile_dirs: list[str]) -> list[dict[str, Any]]:
    prov: list[dict[str, Any]] = []
    for root in tile_dirs:
        for fp in sorted(glob.glob(os.path.join(root, "**", "*_summary.json"), recursive=True)):
            try:
                with open(fp, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                prov.append(
                    {
                        "summary_file": fp,
                        "shard_name": meta.get("shard_name"),
                        "git_commit": meta.get("git_commit"),
                        "n_tiles_kept": meta.get("n_tiles_kept"),
                        "paused_for_budget": meta.get("paused_for_budget"),
                    }
                )
            except Exception:
                pass
    return prov


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate Model 1 WorldNet (S2-only) in --dev-only mode.")
    p.add_argument("--tile-dirs", nargs="+", default=None, help="Root directories containing w_*.npz tiles.")
    p.add_argument("--out-dir", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "runs/worldnet_dev")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-lgbm-rows", type=int, default=300_000)
    p.add_argument("--lgbm-estimators", type=int, default=250)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--curve-dates", type=int, default=None, help="Optional date cap (10, 30, or 60).")
    p.add_argument("--run-curve", action="store_true", help="Also run nested 10/30/60 LightGBM learning curve.")
    p.add_argument("--dev-only", action="store_true", default=True, help="Mandatory dev-only guard (excludes IND & unseen countries).")
    p.add_argument("--cpu-only", action="store_true", help="Force CPU execution.")
    p.add_argument("--expected-commit", default="", help="Optional commit hash check across mounted shard summaries.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dev_only:
        raise RuntimeError("This runner is strictly restricted to --dev-only evaluation.")

    tile_dirs = _discover_tile_dirs(args.tile_dirs)
    if not tile_dirs:
        raise RuntimeError("No valid tile directories found.")

    provenance = _collect_shard_provenance(tile_dirs)
    if args.expected_commit and provenance:
        commits = {str(p.get("git_commit") or "") for p in provenance if p.get("git_commit")}
        bad = {c for c in commits if not c.startswith(args.expected_commit)}
        if bad:
            raise RuntimeError(f"Shard commit mismatch! Expected {args.expected_commit}, found {sorted(bad)}")

    print(f"[WorldNet Dev] Loading tiles from {len(tile_dirs)} root(s): {tile_dirs}")
    ds = load_worldnet_dataset_from_tiles(
        tile_dirs=tile_dirs,
        exclude_countries=("IND",),
        curve_dates=args.curve_dates,
    )
    print(f"[WorldNet Dev] Loaded {len(ds['X'])} scenes across {len(ds['tile_meta'])} dev tiles.")

    result = evaluate_worldnet_dev_only(
        ds=ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_lgbm_rows=args.max_lgbm_rows,
        lgbm_estimators=args.lgbm_estimators,
        n_boot=args.n_boot,
        seed=args.seed,
        cpu_only=args.cpu_only,
        run_curve=args.run_curve,
    )
    result["shard_provenance"] = provenance

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "dev_only_worldnet_results.json"
    csv_path = out_dir / "dev_only_worldnet_metrics.csv"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    pd.DataFrame(result["metrics_table"]).to_csv(csv_path, index=False)

    print(f"[WorldNet Dev] Wrote {json_path} and {csv_path}")
    print("[WorldNet Dev] Lead-0 Model 1 Mix Gate Checks:")
    for row in result["gate_checks_lead0"]:
        print(
            f"  {row['gas']}: R2={row['R2']:.3f} (inside={row['R2_inside']:.3f}), "
            f"skill={row['skill_vs_season']:.3f} [{row['skill_lo']:.3f}, {row['skill_hi']:.3f}], "
            f"passed={row['passed_gate']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
