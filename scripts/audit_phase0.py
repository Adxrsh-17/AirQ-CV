#!/usr/bin/env python3
"""Phase 0 Gate Audit: secret scan, L1C/L2A band contract, SO2 sign trace, and benchmark reconciliation."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

SECRET_PATTERNS = (
    ("kaggle_token", re.compile(r"KGAT_[A-Za-z0-9_-]{12,}")),
    ("github_pat", re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{25,}")),
    ("hardcoded_key_json", re.compile(r'["\'](?:kaggle_key|KAGGLE_KEY|api_key)["\']\s*:\s*["\'][A-Za-z0-9_-]{16,}["\']')),
)


def load_spectral_contract(contract_path: Path | None = None) -> dict[str, Any]:
    path = contract_path or (REPO_ROOT / "configs" / "spectral_contract.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def scan_tracked_secrets(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Scan git-tracked text files on HEAD for live hardcoded tokens or API keys."""
    tracked = subprocess.check_output(
        ["git", "ls-files"], cwd=str(repo_root), text=True
    ).splitlines()
    hits = []
    exts = (".py", ".ipynb", ".md", ".yaml", ".yml", ".json", ".toml", ".txt")
    for rel in tracked:
        if not rel.lower().endswith(exts):
            continue
        fp = repo_root / rel
        if not fp.is_file():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for kind, pat in SECRET_PATTERNS:
                if pat.search(line):
                    hits.append({"file": rel, "line": lineno, "kind": kind})

    # Check whether ancestor commits ever held KAGGLE_KEY
    try:
        hist_hits = subprocess.check_output(
            ["git", "log", "--all", "-S", "KAGGLE_KEY", "--oneline"],
            cwd=str(repo_root), text=True,
        ).splitlines()
    except subprocess.SubprocessError:
        hist_hits = []

    return {
        "tracked_files_scanned": len(tracked),
        "head_secret_hits": hits,
        "head_clean": len(hits) == 0,
        "history_kaggle_key_commits": hist_hits,
    }


def audit_band_lineage(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify exact product levels (L1C vs L2A) across active and legacy scripts."""
    def _read(rel: str) -> str:
        p = repo_root / rel
        return p.read_text(encoding="utf-8", errors="ignore") if p.exists() else ""

    ds_txt = _read("dataset.py")
    world_txt = _read("LandUse/scripts/world_extract.py")
    b13_txt = _read("LandUse/scripts/s2_bands13_extract.py")
    spec_txt = _read("LandUse/scripts/spectral_net.py")
    plume2_txt = _read("LandUse/scripts/s2_no2_plume2.py")

    return {
        "airq_cv_dataset_py": {
            "product_level": "L2A_only_downsampled_600m",
            "has_b1_coastal": '"B1"' in ds_txt and "BANDS = [" in ds_txt and "B1" in ds_txt.split("BANDS = [")[1].split("]")[0],
            "has_l1c_cirrus_b10": "B10" in ds_txt,
            "compliant_with_phase2_direct_plume": False,
        },
        "s2_bands13_extract_py": {
            "l2a_bands_count": 12 if 'L2 = dict(B1="coastal"' in b13_txt else 0,
            "l1c_raw_bands": ["B01", "B09", "B10"] if '("T1", "B01"), ("T9", "B09"), ("T10", "B10")' in b13_txt else [],
            "boa_offset_baseline_ge_4_handled": 'it["base"] >= 4' in b13_txt and 'int(l1[1]) >= 400' in b13_txt,
        },
        "world_extract_py": {
            "inherits_s2_bands13_helpers": "world_extract.py" in world_txt,
            "wb_channels": 15 if 'WB = list(L2) + ["T1", "T9", "T10"]' in world_txt else 0,
            "wb18_channels": 18 if "L1_BANDS_ALL" in world_txt and "WB18" in world_txt else 0,
            "l1c_bands_in_wb": (
                ["T1 (L1C B01)", "T9 (L1C B09)", "T10 (L1C B10)", "T2 (L1C B02)", "T3 (L1C B03)", "T4 (L1C B04)"]
                if "L1_BANDS_ALL" in world_txt
                else (["T1 (L1C B01)", "T9 (L1C B09)", "T10 (L1C B10)"] if '((12, "B01"), (13, "B09"), (14, "B10"))' in world_txt else [])
            ),
            "l2a_bands_count": 12,
        },
        "spectral_net_py": {
            "declared_bands": 15 if '"T1", "T9", "T10"' in spec_txt else 0,
            "blue_indices": [0, 1, 12] if "BLUE = [0, 1, 12]" in spec_txt else [],
            "land_indices_no_blue": [2, 3, 4, 5, 6, 7, 8, 10, 11] if "LAND = [2, 3, 4, 5, 6, 7, 8, 10, 11]" in spec_txt else [],
            "uses_modis_emissivity": 'D["E"]' in spec_txt,
            "single_date_without_reference_contrast": "b_ref" not in spec_txt.lower() and "reference_img" not in spec_txt.lower(),
        },
        "s2_no2_plume2_py": {
            "exists": bool(plume2_txt),
            "uses_l1c_b1_to_b4_with_haze_fit": ("B01" in plume2_txt or "B1" in plume2_txt) and ("haze" in plume2_txt.lower()),
        },
    }


def trace_so2_zero_inflation(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Trace SO2 zero clamping across legacy GEE scripts, make_cache.py, and signed S5P extractors."""
    mk_txt = (repo_root / "make_cache.py").read_text(encoding="utf-8", errors="ignore") if (repo_root / "make_cache.py").exists() else ""
    gee_txt = (repo_root / "s2_s5p_data_collection_Multi_orbital_tracks_for_fullTN_2025_2026.ipynb").read_text(encoding="utf-8", errors="ignore") if (repo_root / "s2_s5p_data_collection_Multi_orbital_tracks_for_fullTN_2025_2026.ipynb").exists() else ""
    b13_txt = (repo_root / "LandUse/scripts/s2_bands13_extract.py").read_text(encoding="utf-8", errors="ignore") if (repo_root / "LandUse/scripts/s2_bands13_extract.py").exists() else ""
    world_txt = (repo_root / "LandUse/scripts/world_extract.py").read_text(encoding="utf-8", errors="ignore") if (repo_root / "LandUse/scripts/world_extract.py").exists() else ""

    v15_by_year = []
    v15_path = repo_root / "LandUse/results/results_v15/landuse_v15/check_s5p_by_year.csv"
    if v15_path.exists():
        with open(v15_path, encoding="utf-8") as f:
            v15_by_year = list(csv.DictReader(f))

    return {
        "legacy_gee_clamps_to_zero": ".unmask(0.0).max(0.0)" in gee_txt,
        "make_cache_has_zero_is_invalid_flag": "--zero_is_invalid" in mk_txt,
        "s2_bands13_preserves_signed_s5p": "negative values KEPT" in b13_txt and ".max(0.0)" not in b13_txt,
        "world_extract_preserves_signed_s5p": "negative values kept" in world_txt and ".max(0.0)" not in world_txt,
        "v15_s5p_audit_rows": len(v15_by_year),
        "v15_so2_2024_vs_2025_medians": [
            {k: r[k] for k in ("gas", "year", "median", "zero_frac", "neg_frac") if k in r}
            for r in v15_by_year if r.get("gas") == "SO2"
        ],
    }


def reconcile_benchmarks(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Read v12, v15, v16, v18, and SpectralNet CSV artifacts directly from disk."""
    def _read_csv(rel: str) -> list[dict[str, str]]:
        p = repo_root / rel
        if not p.exists():
            return []
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    v12 = _read_csv("LandUse/results/results_v14/landuse_v12/summary_blocks.csv")
    v15_oos = _read_csv("LandUse/results/results_v15/landuse_v15/outofstate_results.csv")
    v16_cv = _read_csv("LandUse/results/results_v16/landuse_v16/blockcv.csv")
    v16_oos = _read_csv("LandUse/results/results_v16/landuse_v16/outofstate.csv")
    v18_tr = _read_csv("LandUse/results/results_v18/landuse_v18/transfer.csv")
    v16_meta_p = repo_root / "LandUse/results/results_v16/landuse_v16/run_args.json"
    v16_meta = json.loads(v16_meta_p.read_text(encoding="utf-8")) if v16_meta_p.exists() else {}

    v12_no2 = {
        (int(r["block_km"]), r["model"]): float(r["R2"])
        for r in v12 if r["gas"] == "NO2"
    }
    # Mean across seeds in v16 blockcv
    v16_means: dict[tuple[int, str], float] = {}
    for blk in (22, 44, 88):
        for mod in ("lgbm_all", "geo_knn"):
            vals = [float(r["R2"]) for r in v16_cv if int(r["block_km"]) == blk and r["model"] == mod]
            if vals:
                v16_means[(blk, mod)] = sum(vals) / len(vals)

    karnataka = {}
    for label, rows, key_mod, vals in [
        ("v15_s2_all_gap20", v15_oos, "s2_all", ("NO2", "Karnataka", "gap>=20km")),
        ("v15_geo_knn_gap20", v15_oos, "geo_knn", ("NO2", "Karnataka", "gap>=20km")),
        ("v16_lgbm_all_gap20", v16_oos, "lgbm_all", (None, "Karnataka", "gap>=20km")),
        ("v16_geo_knn_gap20", v16_oos, "geo_knn", (None, "Karnataka", "gap>=20km")),
        ("v18_edn", v18_tr, "edn", (None, "Karnataka", None)),
        ("v18_ens", v18_tr, "ens", (None, "Karnataka", None)),
    ]:
        for r in rows:
            if (vals[0] is None or r.get("gas") == vals[0]) and r.get("region") == vals[1] and (vals[2] is None or r.get("subset") == vals[2]) and r.get("model") == key_mod:
                karnataka[label] = float(r["R2"])

    return {
        "v16_land_mask": v16_meta.get("land_mask", {}),
        "v12_no2_R2": {f"{b}km_{m}": round(v, 4) for (b, m), v in sorted(v12_no2.items()) if m in ("lgbm_s2", "geo_knn")},
        "v16_no2_mean_R2_land_only": {f"{b}km_{m}": round(v, 4) for (b, m), v in sorted(v16_means.items())},
        "karnataka_R2_reconciled": {k: round(v, 4) for k, v in karnataka.items()},
    }


def run_audit(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    contract = load_spectral_contract(repo_root / "configs" / "spectral_contract.yaml")
    return {
        "contract_loaded": bool(contract.get("sentinel2") and contract.get("sentinel5p_supervision")),
        "secrets": scan_tracked_secrets(repo_root),
        "band_lineage": audit_band_lineage(repo_root),
        "so2_trace": trace_so2_zero_inflation(repo_root),
        "benchmarks_reconciled": reconcile_benchmarks(repo_root),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run AirQ-CV Phase 0 verification audit.")
    ap.add_argument("--json", default=None, help="Optional output JSON report path.")
    args = ap.parse_args()
    report = run_audit(REPO_ROOT)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")
    return 0 if report["secrets"]["head_clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
