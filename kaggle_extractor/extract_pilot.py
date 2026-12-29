#!/usr/bin/env python3
"""
CPU-Only Non-IND Pilot Data Extractor (`adarshpradeep17/airq-world-pilot-100`).

Sharded 100-tile non-test extraction (`IND` strictly excluded), 18 bands
(12 L2A + 6 L1C: B01, B02, B03, B04, B09, B10), up to 60 dates/tile with
deterministic nested 10/30/60 curve tiers (`WITH_MODIS=False` for speed).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO_URL = "https://github.com/Adxrsh-17/AirQ-CV.git"
BRANCH = os.environ.get("AIRQ_BRANCH", "fix/scientific-contracts-and-extraction-plan")
WORKDIR = "/tmp/AirQ-CV"
SHARD = int(os.environ.get("AIRQ_SHARD", "0"))
SHARDS = int(os.environ.get("AIRQ_SHARDS", "4"))
MAX_PILOT_TILES = int(os.environ.get("AIRQ_PILOT_TILES", "100"))
NSCENES = int(os.environ.get("AIRQ_PILOT_SCENES", "60"))
MAX_HOURS = float(os.environ.get("AIRQ_PILOT_HOURS", "8.5"))

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "rasterio", "pyproj"])
if os.path.isdir(WORKDIR):
    subprocess.check_call(["git", "-C", WORKDIR, "fetch", "origin", "--prune"])
else:
    subprocess.check_call(["git", "clone", REPO_URL, WORKDIR])
subprocess.check_call(["git", "-C", WORKDIR, "checkout", BRANCH])
subprocess.check_call(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"])
if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

import numpy as np
from scripts.extract_subcell_cache import build_cache_bundle

out_root = (
    f"/kaggle/working/pilot_shard_{SHARD}"
    if os.path.isdir("/kaggle/working")
    else os.path.join(WORKDIR, "runs", f"pilot_shard_{SHARD}")
)
raw_dir = os.path.join(out_root, "world_tiles")
os.makedirs(raw_dir, exist_ok=True)

s2_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "s2_bands13_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
world_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "world_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
ns: dict = {"USE_18_BANDS": True, "WITH_MODIS": False}
exec(compile(s2_src + "\n" + world_src, "world_extract_combined.py", "exec"), ns)

pl, th = ns["places"](seed=0)
perm = np.random.default_rng(1).permutation(np.arange(16, len(pl)))
non_test_pool = [int(k) for k in perm if str(pl[int(k)][1]).upper() != "IND"]
shard_indices = non_test_pool[:MAX_PILOT_TILES][SHARD::SHARDS]
print(f"[Pilot Shard {SHARD}/{SHARDS}] target={len(shard_indices)} non-IND tiles, <= {NSCENES} dates, 18 bands", flush=True)

t0 = time.time()
stop_ts = t0 + MAX_HOURS * 3600.0
rows = []
with ProcessPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(ns["world_tile"], (n, *pl[n], NSCENES, raw_dir, th, stop_ts, ())) for n in shard_indices]
    for k, fut in enumerate(as_completed(futs), 1):
        idx_p, res = fut.result()
        print(f"[{k}/{len(shard_indices)}] {pl[idx_p][:2]} -> {res}", flush=True)
        if isinstance(res, dict):
            rows.append(dict(place=idx_p, **res))

manifest = build_cache_bundle(tile_dir=raw_dir, out_dir=out_root, exclude_countries=("IND",), min_valid_frac=0.30)
manifest["extractor_runtime_sec"] = round(time.time() - t0, 1)
manifest["n_extraction_successes"] = len(rows)
manifest["shard"] = SHARD
with open(os.path.join(out_root, "cache_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print("[Pilot Done]", json.dumps(manifest, indent=2), flush=True)
