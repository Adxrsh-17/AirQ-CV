#!/usr/bin/env python3
"""Kaggle GPU entrypoint for AirQ-CV Phases 0-6 verification & real-satellite training."""
import os
import subprocess
import sys

BRANCH = os.environ.get("AIRQ_BRANCH", "feat/kaggle-decoupled-t4x2-pipeline")
REPO_URL = "https://github.com/Adxrsh-17/AirQ-CV.git"
WORKDIR = "/tmp/AirQ-CV"

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "rasterio", "pyproj", "lightgbm", "scikit-learn"])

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

os.chdir(WORKDIR)
env = os.environ.copy()
env["PYTHONPATH"] = f"{WORKDIR}:{WORKDIR}/src:" + env.get("PYTHONPATH", "")

print("=== 1. PHASE 0 AUDIT ===", flush=True)
subprocess.check_call([sys.executable, "scripts/audit_phase0.py"], env=env)

print("=== 2. PYTEST SUITE ON KAGGLE ===", flush=True)
subprocess.check_call([sys.executable, "-m", "pytest", "-q"], env=env)

print("=== 3. COMPILE SUITE ===", flush=True)
subprocess.check_call([sys.executable, "test_compile_suite.py"], env=env)

print("=== 4. REAL SATELLITE GPU TRAINING & EVALUATION (PHASES 2-6) ===", flush=True)
subprocess.check_call([sys.executable, "scripts/kaggle_train_eval.py"], env=env)
