#!/usr/bin/env python3
"""Run Phase 2 shortcut detection & Group DRO mitigation benchmark (Steinmann et al., 2024)."""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from shortcuts.benchmark import load_world_npz_means, run_shortcut_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description="AirQ-CV Shortcut Detection & Group DRO Benchmark")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional folder containing w_*.npz tiles")
    parser.add_argument("--gas_index", type=int, default=0, help="0=NO2, 1=SO2, 2=CO when reading w_*.npz")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset = load_world_npz_means(args.data_dir, gas_index=args.gas_index) if args.data_dir else None
    res = run_shortcut_experiment(dataset=dataset, seed=args.seed, epochs=args.epochs)

    payload = {
        "data_source": args.data_dir if dataset is not None else "synthetic_spurious_airq_benchmark",
        "split_counts": res["split_counts"],
        "n_env_groups": res["n_env_groups"],
        "locked_ind_r2": res["locked_ind_r2"],
        "simplicity_before_erm": res["simplicity_before_erm"],
        "simplicity_after_group_dro": res["simplicity_after_group_dro"],
        "brightness_jitter_before": res["brightness_jitter_before"],
        "brightness_jitter_after": res["brightness_jitter_after"],
        "metrics_table": res["metrics_table"].to_dict(orient="records"),
        "perturb_before_erm": res["perturb_before_erm"].to_dict(orient="records"),
        "perturb_after_group_dro": res["perturb_after_group_dro"].to_dict(orient="records"),
    }
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
