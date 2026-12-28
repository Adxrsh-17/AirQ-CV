# AirQ-CV: Satellite-Driven Spectral Learning & Multi-Pollutant Forecasting

Unified repository combining `Adxrsh-17/AirQ-CV` with upstream `antonioroger2/AirQ` (`main` @ `9fde5af`) and implementing the full **Phase 0–5 Research & Engineering Scaffold** anchored to five peer-reviewed methods.

---

## Scientific Contract (Locked Defaults)

* **Sentinel-2 first:** Deliverable predictors use Sentinel-2 bands (`L2A B1..B12` and `L1C B01, B09, B10`), solar zenith/elevation, and seasonal harmonics.
* **Sentinel-5P = supervision label only:** Never fed as a model input; signed retrievals are preserved (`zero_is_invalid: false`).
* **Zero memory crutches:** No lat/lon coordinates, place names, per-pixel climatology, or ERA5 reanalysis (`assert_no_crutch_features`).
* **Locked test splits:** Whole-country 5-fold CV keeping `IND` / Tamil Nadu strictly locked (`test_fold = 0`), `250 km` exclusion border buffer, and forward `2025–26` temporal holdout.
* **Restricted auxiliaries:** MODIS thermal emissivity (`8.6 / 11 / 12 µm`) is isolated to standalone SO₂ ablation; WRI plant masks and wind vectors are evaluation/negative-control only.

---

## Repository Layout & Method Mapping

```text
AirQ-CV/
├── configs/
│   └── spectral_contract.yaml   # L1C vs L2A, baseline >= 4.0 (-1000 DN), signed S5P contract
├── phase0/                      # Locked country/buffer/temporal splits, baselines, 95% tile bootstrap
├── shortcuts/                   # Steinmann et al. (2024): perturbation probes, simplicity bias, Group DRO
├── plumes/                      # Funk et al. (2001): extreme-init k-means + clustered CMF_sat (no wind)
├── plants/                      # Jin et al. (2018): temporal-flicker hard-negative/positive mining
├── domain_adapt/                # Kshirsagar et al. (2026): regional bias audit + unsupervised Deep CORAL
├── calibration/                 # Romano et al. (2019): multi-horizon Split CQR (80% & 95% coverage)
├── scripts/
│   ├── audit_phase0.py          # Credential scan, band-level trace, SO2 audit, benchmark reconciliation
│   ├── run_shortcut_benchmark.py# Perturbation & Group DRO diagnostic benchmark
│   └── kaggle_train_eval.py     # Unified GPU training & verification script for real w_*.npz tiles
├── kaggle_runner/               # Kaggle CLI kernel bundle (`adarshpradeep17/airq-cv-unified-gpu`, T4 GPU)
├── LandUse/                     # Upstream SpectralNet, world_extract.py, s2_bands13_*.py, s2_no2_plume*.py
├── Forecasting/, Data Analysis/, src/aqf/, app.py
├── docs/PHASE0_AUDIT_REPORT.md  # Verified audit of secrets, L1C/L2A, SO2 zero-inflation & v12–v18 numbers
└── tests/                       # Automated pytest suite
```

---

## Quick Setup & Reproduction Commands

```bash
pip install -r requirements.txt

# 1. Run Phase 0 automated audit (secrets, L1C/L2A contract, SO2 trace, benchmark reconciliation)
python scripts/audit_phase0.py

# 2. Run unit & integration tests (all phases)
pytest -q

# 3. Verify Stage B architecture & Gradio dashboard compilation
python test_compile_suite.py

# 4. Run full real-satellite GPU training & evaluation on Kaggle CLI
kaggle kernels push -p kaggle_runner
```

Launch interactive dashboard (defaults explicitly to `[SIMULATED DEMO]` unless `--ckpt` / `--cache` are provided):

```bash
python app.py --ckpt <path/to/best.pt> --cache <path/to/cache>
```
