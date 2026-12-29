#!/usr/bin/env python3
"""
CPU-Only Kaggle Pilot Data Extractor (`adarshpradeep17/airq-world-pilot-100`).

Decouples COG downloads & S5P label matching from GPU training:
  - Runs `LandUse/scripts/s2_bands13_extract.py` + `world_extract.py` across a ~100-tile
    non-test (non-IND) multi-country pilot shard (6 clear scenes per tile, L2A + L1C + signed S5P).
  - Packages `20x20` (5.5 km) sub-cell features (`subcells_5500m.npz/.parquet`), `343 m`
    multi-date plant patches (`plant_patches_343m.npz`), and `plume_tiles_343m.npz`
    directly under `/kaggle/working/pilot_cache/` so any GPU kernel can mount this
    kernel output via `kernel_sources` or as a published Kaggle Dataset.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO_URL = "https://github.com/Adxrsh-17/AirQ-CV.git"
BRANCH = os.environ.get("AIRQ_BRANCH", "feat/kaggle-decoupled-t4x2-pipeline")
WORKDIR = "/tmp/AirQ-CV"
MAX_PILOT_TILES = int(os.environ.get("AIRQ_PILOT_TILES", "100"))
NSCENES = int(os.environ.get("AIRQ_PILOT_SCENES", "6"))
MAX_HOURS = float(os.environ.get("AIRQ_PILOT_HOURS", "6.0"))

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "rasterio", "pyproj", "pandas", "pyarrow"])

if os.path.isdir(WORKDIR):
    subprocess.check_call(["git", "-C", WORKDIR, "fetch", "origin", "--prune"])
else:
    subprocess.check_call(["git", "clone", REPO_URL, WORKDIR])

try:
    subprocess.check_call(["git", "-C", WORKDIR, "checkout", BRANCH])
    subprocess.check_call(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"])
except subprocess.CalledProcessError:
    subprocess.check_call(["git", "-C", WORKDIR, "checkout", "main"])
    subprocess.check_call(["git", "-C", WORKDIR, "reset", "--hard", "origin/main"])

if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

from scripts.extract_subcell_cache import build_pilot_cache_bundle

out_root = "/kaggle/working/pilot_cache" if os.path.isdir("/kaggle/working") else os.path.join(WORKDIR, "runs", "pilot_cache")
raw_dir = os.path.join(out_root, "world_tiles")
os.makedirs(raw_dir, exist_ok=True)

# Reuse any previously mounted `w_*.npz` files from `/kaggle/input` first
if os.path.isdir("/kaggle/input"):
    for npz in glob.glob("/kaggle/input/**/w_*.npz", recursive=True):
        dst = os.path.join(raw_dir, os.path.basename(npz))
        if not os.path.exists(dst):
            shutil.copy2(npz, dst)

# Assemble `LandUse` extractor cleanly
s2_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "s2_bands13_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
world_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "world_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
ns: dict = {}
exec(compile(s2_src + "\n" + world_src, "world_extract_combined.py", "exec"), ns)

import numpy as np

pl, th = ns["places"](seed=0)
# Strictly non-test pilot: exclude IND / Tamil Nadu from training cache!
perm = np.random.default_rng(1).permutation(np.arange(16, len(pl)))
non_test_pool = [int(k) for k in perm if str(pl[int(k)][1]).upper() != "IND"]
pilot_indices = non_test_pool[:MAX_PILOT_TILES]

# Skip tiles already present from `/kaggle/input` reuse
done_tiles = {os.path.basename(f)[2:-4] for f in glob.glob(os.path.join(raw_dir, "w_*.npz"))}
print(f"[Extractor] Target={len(pilot_indices)} non-test tiles, scenes/tile={NSCENES}, pre-cached={len(done_tiles)}", flush=True)

t0 = time.time()
stop_ts = t0 + MAX_HOURS * 3600.0
rows = []
with ProcessPoolExecutor(max_workers=4) as ex:
    futs = [
        ex.submit(ns["world_tile"], (n, *pl[n], NSCENES, raw_dir, th, stop_ts, tuple(done_tiles)))
        for n in pilot_indices
    ]
    for k, fut in enumerate(as_completed(futs), 1):
        idx_p, res = fut.result()
        print(f"[{k}/{len(pilot_indices)}] {pl[idx_p][:2]} -> {res}", flush=True)
        if isinstance(res, dict):
            rows.append(dict(place=idx_p, **res))

manifest = build_pilot_cache_bundle(
    tile_dir=raw_dir,
    out_dir=out_root,
    exclude_countries=("IND",),
    min_valid_frac=0.30,
)
manifest["extractor_runtime_sec"] = round(time.time() - t0, 1)
manifest["n_extraction_successes"] = len(rows)
with open(os.path.join(out_root, "cache_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

print("[Extractor Done]", json.dumps(manifest, indent=2), flush=True)
