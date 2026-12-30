"""
CLI runner for Roadmap Priority 1: Frozen `Prithvi-EO-2.0` (`6` L2A bands, causal `T=4`
frames, zero coordinates) -> fold-internal PCA (`32` components) + regularized `to_scale`
`LightGBM` on the fixed 5 dev tile folds (`250 km` buffer, `--dev-only`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from worldnet.cv import audit_tile_inventory_and_provenance, build_fixed_dev_tile_kfolds
from worldnet.dataset import load_worldnet_dataset_from_tiles
from worldnet.prithvi_priority1 import (
    DEFAULT_PRITHVI_REPO,
    evaluate_prithvi_priority1_cv,
    extract_prithvi_grid_embeddings,
    load_prithvi_backbone_hf,
)


def _discover_tile_dirs(explicit: list[str] | None) -> list[str]:
    if explicit:
        return [d for d in explicit if os.path.isdir(d)]
    if os.path.isdir("/kaggle/input"):
        return sorted(d for d in glob.glob("/kaggle/input/*") if os.path.isdir(d))
    return ["data/pilot_shards"] if os.path.isdir("data/pilot_shards") else ["."]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Priority 1: Frozen Prithvi-EO-2.0 + LightGBM on fixed 5 dev folds.")
    p.add_argument("--tile-dirs", nargs="+", default=None)
    p.add_argument("--out-dir", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "runs/prithvi_priority1")
    p.add_argument("--repo-id", default=DEFAULT_PRITHVI_REPO)
    p.add_argument("--num-frames", type=int, default=4)
    p.add_argument("--pca-components", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-lgbm-rows", type=int, default=300_000)
    p.add_argument("--lgbm-estimators", type=int, default=250)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--save-emb", action="store_true", help="Save extracted Prithvi embeddings for Priority 2/3 reuse.")
    p.add_argument("--dev-only", action="store_true", default=True)
    p.add_argument("--cpu-only", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dev_only:
        raise RuntimeError("Priority 1 runner is restricted to --dev-only.")

    tile_dirs = _discover_tile_dirs(args.tile_dirs)
    prov = audit_tile_inventory_and_provenance(tile_dirs)
    ds = load_worldnet_dataset_from_tiles(tile_dirs=tile_dirs, exclude_countries=("IND",))
    kfolds = build_fixed_dev_tile_kfolds(ds, n_folds=5, buffer_km=250.0, seed=2026)

    dev = "cpu" if (args.cpu_only or not torch.cuda.is_available()) else "cuda:0"
    print(f"[Priority 1] Loading {args.repo_id} on {dev} (T={args.num_frames}, coords disabled)")
    backbone, meta = load_prithvi_backbone_hf(repo_id=args.repo_id, num_frames=args.num_frames, device=dev)
    emb_grid = extract_prithvi_grid_embeddings(
        ds=ds,
        backbone=backbone,
        meta=meta,
        num_frames=args.num_frames,
        batch_size=args.batch_size,
        device=dev,
        use_amp=(dev != "cpu"),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_emb:
        np.savez_compressed(out_dir / "prithvi_eo2_emb_20x20.npz", emb=emb_grid, tile_ids=ds["tile_ids"], days=ds["days"])

    res = evaluate_prithvi_priority1_cv(
        ds=ds,
        kfolds=kfolds,
        emb_grid=emb_grid,
        pca_components=args.pca_components,
        max_train_rows=args.max_lgbm_rows,
        n_estimators=args.lgbm_estimators,
        n_boot=args.n_boot,
        seed=2026,
    )
    res["provenance"] = prov
    res["prithvi_meta"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in meta.items()}

    (out_dir / "priority1_prithvi_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(res["mean6_summary"]).to_csv(out_dir / "priority1_mean6_summary.csv", index=False)
    pd.DataFrame(res["per_lead_table"]).to_csv(out_dir / "priority1_per_lead.csv", index=False)

    print("[Priority 1] Mean 6-Lead Summary (S2 LGBM vs S2 + Prithvi PCA):")
    print(pd.DataFrame(res["mean6_summary"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
