"""CLI runner for Priority 2 + Priority 3 (`DualBranchPrithviWorldNet` + DANN/CORAL) on cached Prithvi embeddings."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from worldnet.cv import build_fixed_dev_tile_kfolds
from worldnet.dataset import load_worldnet_dataset_from_tiles
from worldnet.prithvi_dual_branch import evaluate_priority2_3_cv


def _find_emb_npz(explicit: str | None) -> str:
    if explicit and os.path.isfile(explicit):
        return explicit
    cands = sorted(glob.glob("/kaggle/input/**/prithvi_eo2_emb_20x20.npz", recursive=True))
    if cands:
        return cands[0]
    raise FileNotFoundError("Could not locate prithvi_eo2_emb_20x20.npz; run Priority 1 with --save-emb first.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tile-dirs", nargs="+", default=None)
    p.add_argument("--emb-npz", default=None)
    p.add_argument("--out-dir", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "runs/prithvi_p2_p3")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--grl-weight", type=float, default=0.05)
    p.add_argument("--coral-weight", type=float, default=0.02)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args(argv)

    tdirs = [d for d in args.tile_dirs if os.path.isdir(d)] if args.tile_dirs else sorted(glob.glob("/kaggle/input/*"))
    ds = load_worldnet_dataset_from_tiles(tile_dirs=tdirs, exclude_countries=("IND",))
    kfolds = build_fixed_dev_tile_kfolds(ds, n_folds=5, buffer_km=250.0, seed=2026)

    emb_z = np.load(_find_emb_npz(args.emb_npz), allow_pickle=False)
    emb_grid = emb_z["emb"]
    if len(emb_grid) != len(ds["X"]):
        # Align by (tile_id, day) lookup
        lookup = {(str(t), int(d)): i for i, (t, d) in enumerate(zip(emb_z["tile_ids"], emb_z["days"]))}
        order = [lookup[(str(t), int(d))] for t, d in zip(ds["tile_ids"], ds["days"])]
        emb_grid = emb_grid[order]

    res = evaluate_priority2_3_cv(
        ds=ds, kfolds=kfolds, emb_grid=emb_grid, epochs=args.epochs, patience=args.patience,
        grl_weight=args.grl_weight, coral_weight=args.coral_weight, n_boot=args.n_boot, cpu_only=args.cpu_only,
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "priority2_3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pd.DataFrame(res["mean6_summary"]).to_csv(out / "priority2_3_mean6.csv", index=False)
    pd.DataFrame(res["per_lead_table"]).to_csv(out / "priority2_3_per_lead.csv", index=False)
    print(pd.DataFrame(res["mean6_summary"]).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
