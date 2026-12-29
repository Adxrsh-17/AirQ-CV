#!/usr/bin/env python3
"""
Locked India & Tamil Nadu Evaluation Dataset Extractor (`adarshpradeep17/airq-locked-ind-60d`).

Extracts `IND` / TN tiles strictly separately across 2 CPU shards (29 places/shard = 58 total),
with 18 bands (12 L2A + 6 L1C: B01, B02, B03, B04, B09, B10), up to 60 dates/tile in nested
10/30/60 curve tiers, serial execution (<9h/shard), per-tile save/resume, and fixed 343m plume list.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

REPO_URL = "https://github.com/Adxrsh-17/AirQ-CV.git"
BRANCH = os.environ.get("AIRQ_BRANCH", "fix/scientific-contracts-and-extraction-plan")
WORKDIR = "/tmp/AirQ-CV"
SHARD = int(os.environ.get("AIRQ_SHARD", "0"))
SHARDS = int(os.environ.get("AIRQ_SHARDS", "2"))
NSCENES = int(os.environ.get("AIRQ_SCENES", "60"))
MAX_HOURS = float(os.environ.get("AIRQ_HOURS", "8.25"))
MAX_WORKERS = int(os.environ.get("AIRQ_WORKERS", "1"))

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "rasterio", "pyproj"])
if os.path.isdir(WORKDIR):
    subprocess.check_call(["git", "-C", WORKDIR, "fetch", "origin", "--prune"])
else:
    subprocess.check_call(["git", "clone", REPO_URL, WORKDIR])
subprocess.check_call(["git", "-C", WORKDIR, "checkout", BRANCH])
subprocess.check_call(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{BRANCH}"])
if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

from scripts.shard_extractor import run_shard_extraction

out_root = (
    f"/kaggle/working/locked_ind_shard_{SHARD}"
    if os.path.isdir("/kaggle/working")
    else os.path.join(WORKDIR, "runs", f"locked_ind_shard_{SHARD}")
)
resume_dirs = ["/kaggle/input"] if os.path.isdir("/kaggle/input") else []

s2_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "s2_bands13_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
world_src = open(os.path.join(WORKDIR, "LandUse", "scripts", "world_extract.py"), encoding="utf-8").read().split('if __name__ == "__main__"')[0]
ns: dict = {"USE_18_BANDS": True, "WITH_MODIS": False}
exec(compile(s2_src + "\n" + world_src, "world_extract_combined.py", "exec"), ns)

pl, th = ns["places"](seed=0)
manifest = run_shard_extraction(
    mode="locked_ind",
    shard=SHARD,
    shards=SHARDS,
    pl=pl,
    th=th,
    world_tile_fn=ns["world_tile"],
    out_root=out_root,
    n_scenes=NSCENES,
    max_hours=MAX_HOURS,
    max_workers=MAX_WORKERS,
    resume_dirs=resume_dirs,
)
print("[Locked IND Done]", json.dumps(manifest, indent=2), flush=True)
