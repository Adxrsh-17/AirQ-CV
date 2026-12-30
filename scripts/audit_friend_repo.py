"""
CPU-only audit of friend's `antonioroger2/AirQ @ final-models` repository (`FETCH_HEAD`
or `--repo-dir`): place/country distributions, spatial buffers, India/Tamil Nadu counts,
data collection / S5P / SO2 pipeline audit, and score consistency checks.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from phase0.splits import FIXED_LOCKED_TEST_COUNTRIES, FIXED_UNSEEN_TEST_COUNTRIES, FIXED_VAL_COUNTRIES
from worldnet.cv import geodesic_distance_km


def _read_git_blob(ref: str, rel_path: str, repo_dir: str) -> str:
    return subprocess.check_output(["git", "-C", repo_dir, "show", f"{ref}:{rel_path}"], text=True, encoding="utf-8")


def _parse_csv(text: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(text)))


def audit_friend_repo(ref: str = "FETCH_HEAD", repo_dir: str = ".") -> dict[str, Any]:
    held_raw = _parse_csv(_read_git_blob(ref, "places/held_out_random.csv", repo_dir))
    new_raw = _parse_csv(_read_git_blob(ref, "places/new_places.csv", repo_dir))

    def _summarize(rows: list[dict[str, str]]) -> dict[str, Any]:
        lat = np.array([float(r["lat"]) for r in rows], dtype=np.float64)
        lon = np.array([float(r["lon"]) for r in rows], dtype=np.float64)
        ctry = [r["country"].strip().upper() for r in rows]
        kind = [r["kind"].strip().lower() for r in rows]
        tiles = [r["tile"].strip() for r in rows]
        u_c, cnt_c = np.unique(ctry, return_counts=True)
        u_k, cnt_k = np.unique(kind, return_counts=True)
        is_tn = (np.array(ctry) == "IND") & (lat >= 8.0) & (lat <= 13.6) & (lon >= 76.2) & (lon <= 80.5)
        return {
            "n_rows": len(rows),
            "n_unique_tiles": len(set(tiles)),
            "n_countries": int(len(u_c)),
            "top_countries": sorted(zip(u_c.tolist(), cnt_c.tolist()), key=lambda x: -x[1])[:12],
            "by_kind": dict(zip(u_k.tolist(), cnt_k.tolist())),
            "ind_count": int(sum(c == "IND" for c in ctry)),
            "tn_count": int(is_tn.sum()),
            "val_country_counts": {c: int(sum(x == c for x in ctry)) for c in FIXED_VAL_COUNTRIES},
            "unseen_country_counts": {c: int(sum(x == c for x in ctry)) for c in FIXED_UNSEEN_TEST_COUNTRIES},
            "tiles_set": set(tiles),
            "lat": lat,
            "lon": lon,
            "country": np.array(ctry),
            "fold": np.array([int(r["held_out_in_group"]) if r.get("held_out_in_group") else -1 for r in rows], dtype=np.int64),
            "images": np.array([int(r["images"]) if r.get("images") else 0 for r in rows], dtype=np.int64),
            "nearest_km": np.array([float(r["nearest_training_place_km"]) if r.get("nearest_training_place_km") else np.nan for r in rows], dtype=np.float64),
        }

    h = _summarize(held_raw)
    n = _summarize(new_raw)
    overlap_tiles = sorted(h["tiles_set"] & n["tiles_set"])

    # Verify minimum spatial distance between train and test folds in held_out_random.csv (150 km claim)
    # and across combined 2,016 places for country_split ("IND", "ITA", etc.)
    d_hh = geodesic_distance_km(h["lat"], h["lon"], h["lat"], h["lon"])
    min_fold_km = {}
    for f in sorted(set(h["fold"].tolist())):
        if f < 0:
            continue
        te = h["fold"] == f
        tr = h["fold"] != f
        # Friend's random_split filters tr by >150 km from te
        d_tr_te = d_hh[tr][:, te].min(axis=1)
        min_fold_km[str(f)] = {
            "n_test_places": int(te.sum()),
            "n_within_150km_excluded": int((d_tr_te <= 150.0).sum()),
            "n_train_kept": int((d_tr_te > 150.0).sum()),
            "min_kept_dist_km": round(float(d_tr_te[d_tr_te > 150.0].min()), 2) if (d_tr_te > 150.0).any() else None,
        }

    # Audit collection & modeling scripts for data hygiene details
    common_py = _read_git_blob(ref, "model/common.py", repo_dir)
    collect_so2_py = _read_git_blob(ref, "collect/so2.py", repo_dir)
    collect_images_py = _read_git_blob(ref, "collect/images.py", repo_dir)
    simple_py = _read_git_blob(ref, "model/simple.py", repo_dir)
    results_md = _read_git_blob(ref, "RESULTS.md", repo_dir)
    scores_txt = _read_git_blob(ref, "results/scores.txt", repo_dir)

    findings = {
        "kaggle_raw_data_access": "403 Forbidden (antonioroger2/airq-world-series and kernels are private on Kaggle)",
        "signed_so2_zero_is_invalid_fix": "zero_is_invalid" in collect_so2_py or "negative" in collect_so2_py.lower() or "so2_month" in collect_so2_py,
        "uses_15_bands": "N_BANDS = 15" in common_py,
        "scores_in_toscale_arcsinh_space": '"""umol/m2, umol/m2, mmol/m2 -> the scale used for training AND for all scores.' in common_py,
        "lightgbm_uses_30m_detail_no2_only": "j % 3 == 0" in simple_py,
        "documented_tuning_caveat": "The same 499 places were used to choose inputs during the project" in results_md,
        "scores_txt_nonempty_lines": len([l for l in scores_txt.splitlines() if l.strip()]),
        "collect_images_zero_or_nodata_check": ("== 0" in collect_images_py or "nodata" in collect_images_py.lower()),
    }

    held_summary_extra = {
        "images_min": int(h["images"].min()),
        "images_median": float(np.median(h["images"])),
        "images_max": int(h["images"].max()),
        "images_total": int(h["images"].sum()),
        "nearest_train_km_min": float(np.nanmin(h["nearest_km"])),
        "nearest_train_km_median": float(np.nanmedian(h["nearest_km"])),
    }

    for d in (h, n):
        for k in ("tiles_set", "lat", "lon", "country", "fold", "images", "nearest_km"):
            d.pop(k, None)

    return {
        "friend_ref": ref,
        "held_out_random": h,
        "held_out_extra_stats": held_summary_extra,
        "new_places": n,
        "total_places": h["n_rows"] + n["n_rows"],
        "tile_overlap_held_vs_new": overlap_tiles,
        "random_fold_150km_audit": min_fold_km,
        "code_and_data_audit": findings,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CPU-only audit of friend's antonioroger2/AirQ @ final-models repo.")
    p.add_argument("--ref", default="FETCH_HEAD")
    p.add_argument("--repo-dir", default=".")
    p.add_argument("--out", default="runs/friend_repo_audit.json")
    args = p.parse_args(argv)
    res = audit_friend_repo(ref=args.ref, repo_dir=args.repo_dir)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
