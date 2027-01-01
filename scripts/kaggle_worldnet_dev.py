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

from worldnet.ablation_step2 import STEP2_VARIANTS, run_step2_ablations
from worldnet.cv import (
    DEFAULT_INDIA_COORDS_FILE,
    audit_missing_labels_by_gas_and_lead,
    audit_tile_inventory_and_provenance,
    build_fixed_dev_tile_kfolds,
    fit_eval_lightgbm_cv,
)
from worldnet.dataset import load_worldnet_dataset_from_tiles
from worldnet.stage3_eval import run_matched_scaling_frozen_suite, run_stage3_dev_suite
from worldnet.train_dev import evaluate_worldnet_dev_only


def _discover_tile_dirs(explicit_dirs: list[str] | None) -> list[str]:
    if explicit_dirs:
        return [d for d in explicit_dirs if os.path.isdir(d)]
    kaggle_input = "/kaggle/input"
    if os.path.isdir(kaggle_input):
        dirs = sorted(glob.glob(os.path.join(kaggle_input, "*")))
        return [d for d in dirs if os.path.isdir(d)]
    return ["data/pilot_shards"] if os.path.isdir("data/pilot_shards") else ["."]


def _collect_shard_provenance(tile_dirs: list[str]) -> dict[str, Any]:
    return audit_tile_inventory_and_provenance(tile_dirs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate Model 1 WorldNet (S2-only) in --dev-only mode.")
    p.add_argument("--tile-dirs", nargs="+", default=None, help="Root directories containing w_*.npz tiles.")
    p.add_argument("--out-dir", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "runs/worldnet_dev")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--step2-epochs", type=int, default=30)
    p.add_argument("--step2-patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-lgbm-rows", type=int, default=300_000)
    p.add_argument("--lgbm-estimators", type=int, default=250)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--curve-dates", type=int, default=None, help="Optional date cap (10, 30, or 60).")
    p.add_argument("--run-curve", action="store_true", help="Also run nested 10/30/60 LightGBM learning curve.")
    p.add_argument("--step1-cpu", action="store_true", help="Run Step 1 CPU audit, 5-fold tile CV splits, and to_scale LightGBM only.")
    p.add_argument("--step2-gpu", action="store_true", help="Run Step 2 WorldNet Small 5-fold GPU ablations with checkpoints.")
    p.add_argument("--stage3-gpu", action="store_true", help="Run Stage 3 (combined winner, Mix, CORAL, Split CQR, probes & curve).")
    p.add_argument("--scaled-gpu", action="store_true", help="Run lean 300-place scaled GPU evaluation (narrow_no_land + small_no_land + Mix + SplitCQR).")
    p.add_argument("--matched-scaling-gpu", action="store_true", help="Run clean nested 85/250/all scaling with fixed eval set, India 250 km buffer, calendar cutoff, Solar+Date LGBM, and full OOF exports.")
    p.add_argument("--dry-run-audit", action="store_true", help="Run Gate C CPU dry run on real inputs checking leaks, RAM, disk, and runtime.")
    p.add_argument("--india-coords-file", default=str(DEFAULT_INDIA_COORDS_FILE), help="Metadata-only CSV with India tile lat/lon for 250 km buffer exclusion.")
    p.add_argument("--coral-weight", type=float, default=0.5, help="Deep CORAL weight for `narrow_no_land_coral` vs 0.0.")
    p.add_argument("--max-cqr-rows", type=int, default=120_000)
    p.add_argument("--cqr-epochs", type=int, default=25)
    p.add_argument("--skip-cqr", action="store_true", help="Skip SplitCQRCalibrator neural fit inside Stage 3.")
    p.add_argument("--skip-scale-curve", action="store_true", help="Skip 25/50/75/100% tile scaling curve inside Stage 3.")
    p.add_argument("--skip-audit-export", action="store_true", help="Skip writing tiles.csv, sample_metadata.csv.gz, and predictions_sample.csv.gz.")
    p.add_argument("--max-export-rows", type=int, default=250_000, help="Max OOF cell rows written to predictions_sample.csv.gz.")
    p.add_argument("--variants", nargs="+", default=None, help="Subset of Step 2 variant names (e.g., baseline).")
    p.add_argument("--skip-lgbm", action="store_true", help="Skip LightGBM inside Step 2 (e.g., during Stage 2a baseline check).")
    p.add_argument("--dev-only", action="store_true", default=True, help="Mandatory dev-only guard (excludes IND & unseen countries).")
    p.add_argument("--cpu-only", action="store_true", help="Force CPU execution.")
    p.add_argument("--expected-commit", default="", help="Optional commit hash check across mounted shard provenance.")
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
    if args.expected_commit and provenance.get("provenance_commits"):
        bad = {c for c in provenance["provenance_commits"] if not str(c).startswith(args.expected_commit)}
        if bad:
            raise RuntimeError(f"Shard commit mismatch! Expected {args.expected_commit}, found {sorted(bad)}")

    print(
        f"[WorldNet Dev] Inventory: {provenance['n_raw_npz_paths']} w_*.npz paths -> "
        f"{provenance['n_unique_tile_files']} unique tiles (dropped {provenance['n_duplicate_paths_dropped']})"
    )
    ds = load_worldnet_dataset_from_tiles(
        tile_dirs=tile_dirs,
        exclude_countries=("IND",),
        curve_dates=args.curve_dates,
    )
    print(f"[WorldNet Dev] Loaded {len(ds['X'])} scenes across {len(ds['tile_meta'])} dev tiles.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.step1_cpu:
        kfolds = build_fixed_dev_tile_kfolds(ds, n_folds=5, buffer_km=250.0, seed=2026)
        missing_rows = audit_missing_labels_by_gas_and_lead(ds)
        lgb_res = fit_eval_lightgbm_cv(
            ds=ds,
            kfolds=kfolds,
            max_train_rows=args.max_lgbm_rows,
            n_estimators=args.lgbm_estimators,
            n_boot=args.n_boot,
            seed=2026,
        )
        fold_summary = [
            {
                "fold": f["fold"],
                "n_train_tiles": len(f["train_tiles"]),
                "n_early_tiles": len(f["early_tiles"]),
                "n_val_tiles": len(f["val_tiles"]),
                "n_buffer_tiles": len(f["buffer_tiles"]),
                "min_train_to_val_km": f["min_train_to_val_km"],
                "min_early_to_val_km": f["min_early_to_val_km"],
            }
            for f in kfolds["folds"]
        ]
        step1_out = {
            "mode": "step1_cpu_dev_validation",
            "ind_excluded": True,
            "unseen_countries_unchanged": True,
            "provenance_and_collisions": provenance,
            "missing_labels_dev_pool": missing_rows,
            "kfold_summary": {
                "n_folds": kfolds["n_folds"],
                "buffer_km": kfolds["buffer_km"],
                "n_eligible_tiles": kfolds["n_eligible_tiles"],
                "excluded_unseen_or_buffer_tiles": kfolds["excluded_unseen_or_buffer_tiles"],
                "folds": fold_summary,
            },
            "lightgbm_cv": lgb_res,
        }
        (out_dir / "step1_cpu_results.json").write_text(json.dumps(step1_out, indent=2), encoding="utf-8")
        pd.DataFrame(lgb_res["metrics_both_spaces"]).to_csv(out_dir / "step1_lightgbm_metrics.csv", index=False)
        print("[Step 1 CPU] Lead-0 to_scale vs physical R2 (OOF 5-fold):")
        for row in lgb_res["metrics_both_spaces"]:
            if int(row["lead_days"]) == 0 and row["model"] == "lightgbm_toscale_reg":
                print(
                    f"  [{row['space']:8s}] {row['gas']}: R2={row['R2']:.3f} "
                    f"(delta_vs_season={row['delta_R2_vs_season']:+.3f} [{row['delta_R2_lo']:+.3f}, {row['delta_R2_hi']:+.3f}])"
                )
        return 0

    if args.step2_gpu:
        kfolds = build_fixed_dev_tile_kfolds(ds, n_folds=5, buffer_km=250.0, seed=2026)
        selected_variants = STEP2_VARIANTS
        if args.variants:
            wanted = set(args.variants)
            selected_variants = [v for v in STEP2_VARIANTS if v["name"] in wanted]
            if not selected_variants:
                raise ValueError(f"No matching Step 2 variants for {args.variants}")
        step2_res = run_step2_ablations(
            ds=ds,
            kfolds=kfolds,
            out_dir=out_dir,
            variants=selected_variants,
            epochs=args.step2_epochs,
            patience=args.step2_patience,
            max_lgbm_rows=args.max_lgbm_rows,
            lgbm_estimators=args.lgbm_estimators,
            n_boot=args.n_boot,
            seed=2026,
            cpu_only=args.cpu_only,
            include_lightgbm=(not args.skip_lgbm),
        )
        (out_dir / "step2_gpu_results.json").write_text(json.dumps(step2_res, indent=2), encoding="utf-8")
        pd.DataFrame(step2_res["summary_table"]).to_csv(out_dir / "step2_gpu_ablations.csv", index=False)
        pd.DataFrame(step2_res["per_lead_table"]).to_csv(out_dir / "step2_gpu_per_lead.csv", index=False)
        print(f"[Step 2 GPU] Passed: {step2_res['passed_settings']} | Recommended: {step2_res['recommended_setup']}")
        return 0

    if args.matched_scaling_gpu or args.dry_run_audit:
        res_ms = run_matched_scaling_frozen_suite(
            ds=ds,
            out_dir=out_dir,
            india_coords_file=args.india_coords_file,
            epochs=args.step2_epochs,
            patience=args.step2_patience,
            max_lgbm_rows=args.max_lgbm_rows,
            lgbm_estimators=args.lgbm_estimators,
            n_boot=args.n_boot,
            seed=2026,
            cpu_only=args.cpu_only,
            dry_run=bool(args.dry_run_audit and not args.matched_scaling_gpu),
            provenance=provenance,
        )
        if res_ms.get("mode") == "gate_c_cpu_dry_run":
            return 0
        (out_dir / "matched_scaling_results.json").write_text(json.dumps(res_ms, indent=2), encoding="utf-8")
        print(
            f"[MATCHED_SCALING] eval_tiles={res_ms['n_fixed_eval_tiles']} | pools={res_ms['pool_sizes']} | "
            f"GPU-h={res_ms['actual_device_gpu_hours']} | min_ind_km={res_ms['min_eligible_to_india_km']} | "
            f"masked_cells={res_ms['masked_label_counts']['total_masked_cell_gas_entries']}"
        )
        return 0

    if args.stage3_gpu or args.scaled_gpu:
        kfolds = build_fixed_dev_tile_kfolds(ds, n_folds=5, buffer_km=250.0, seed=2026)
        s3 = run_stage3_dev_suite(
            ds=ds,
            kfolds=kfolds,
            out_dir=out_dir,
            epochs=args.step2_epochs,
            patience=args.step2_patience,
            coral_weight=args.coral_weight,
            max_lgbm_rows=args.max_lgbm_rows,
            lgbm_estimators=args.lgbm_estimators,
            max_cqr_rows=args.max_cqr_rows,
            cqr_epochs=args.cqr_epochs,
            n_boot=args.n_boot,
            seed=2026,
            cpu_only=args.cpu_only,
            run_split_cqr=(not args.skip_cqr),
            run_scale_curve=(False if args.scaled_gpu else (not args.skip_scale_curve)),
            scaled_mode=bool(args.scaled_gpu),
            export_audit=(not args.skip_audit_export),
            max_export_rows=args.max_export_rows,
        )
        prefix = "scaled300" if args.scaled_gpu else "stage3"
        (out_dir / f"{prefix}_dev_results.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")
        pd.DataFrame(s3["summary_table"]).to_csv(out_dir / f"{prefix}_summary.csv", index=False)
        pd.DataFrame(s3["per_lead_table"]).to_csv(out_dir / f"{prefix}_per_lead.csv", index=False)
        pd.DataFrame(s3["cqr_coverage_table"]).to_csv(out_dir / f"{prefix}_cqr_coverage.csv", index=False)
        pd.DataFrame(s3["coral_region_rows"]).to_csv(out_dir / f"{prefix}_coral_regions.csv", index=False)
        pd.DataFrame(s3["shortcut_probes"]).to_csv(out_dir / f"{prefix}_shortcut_probes.csv", index=False)
        pd.DataFrame(s3["within_vs_cross_place"]).to_csv(out_dir / f"{prefix}_within_vs_cross.csv", index=False)
        pd.DataFrame(s3["train_tile_scaling_curve"]).to_csv(out_dir / f"{prefix}_scale_curve.csv", index=False)
        if s3.get("training_loss_curves"):
            pd.DataFrame(s3["training_loss_curves"]).to_csv(out_dir / f"{prefix}_loss_curves.csv", index=False)
        print(
            f"[{prefix.upper()}] tiles={s3['n_eligible_tiles']} | GPU-h={s3['actual_device_gpu_hours']} | "
            f"adopt_coral={s3['coral_evaluation']['overall_adopt_coral']} | "
            f"rows: summary={len(s3['summary_table'])}, cqr={len(s3['cqr_coverage_table'])}"
        )
        return 0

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
