#!/usr/bin/env python3
"""Prepared Kaggle CPU shard runner: locked_ind_2 (serial max_workers=1, <9h, NOT auto-pushed)."""
import os
import runpy
import subprocess

os.environ.setdefault("AIRQ_SHARD", "2")
os.environ.setdefault("AIRQ_SHARDS", "4")
os.environ.setdefault("AIRQ_WORKERS", "1")
os.environ.setdefault("AIRQ_BRANCH", "fix/scientific-contracts-and-extraction-plan")

REPO_URL = "https://github.com/Adxrsh-17/AirQ-CV.git"
WORKDIR = "/tmp/AirQ-CV"
if os.path.isdir(WORKDIR):
    subprocess.check_call(["git", "-C", WORKDIR, "fetch", "origin", "--prune"])
else:
    subprocess.check_call(["git", "clone", REPO_URL, WORKDIR])
subprocess.check_call(["git", "-C", WORKDIR, "checkout", os.environ["AIRQ_BRANCH"]])
subprocess.check_call(["git", "-C", WORKDIR, "reset", "--hard", f"origin/{os.environ['AIRQ_BRANCH']}"])
runpy.run_path(os.path.join(WORKDIR, "kaggle_extractor", "extract_locked_ind.py"), run_name="__main__")
