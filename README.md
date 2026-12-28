# AirQ-CV: Satellite-Driven Spectral Learning & Multi-Pollutant Forecasting

Unified repository combining the `Adxrsh-17/AirQ-CV` dashboard/DC-Net archive with the upstream `antonioroger2/AirQ` spectral learning & forecasting workspace (`LandUse/`, `Forecasting/`, `Data Analysis/`, `src/aqf/`).

---

## Repository Layout

```text
AirQ-CV/
├── LandUse/                  # Sentinel-2 13-band spectral learning, L1C downwind plume tests, SpectralNet (v12-v41)
│   ├── RULE.md               # Non-negotiable physical/evaluation rules & evidence log
│   ├── REPORT.md             # Full empirical history & ablations (v2-v41)
│   └── scripts/              # spectral_net.py, world_extract.py, s2_bands13_*.py, s2_no2_plume*.py, landuse_v*.py
├── Forecasting/              # F0-F5 Chennai forecasting benchmarks & 2025 outlook
├── Data Analysis/            # S5P/S2 inventory, zeros-as-missing audit, STL trends, spatial hotspots
├── src/aqf/                  # Core configuration, S5P cube, climatology & S2 static helpers
├── legacy/                   # Archived Phase 1 panel scripts (pre-Stage B)
├── app.py                    # Gradio spatial visualization & inference dashboard (supports LIVE or labeled SIMULATED DEMO)
├── dataset.py, dcnet.py, train.py, evaluate.py, attribution_test.py
├── requirements.txt, pyproject.toml
├── tests/                    # Automated pytest unit & integration tests
└── .github/workflows/ci.yml  # GitHub Actions CI
```

## Quick Setup & Verification

```bash
pip install -r requirements.txt
pytest -q
python test_compile_suite.py
```

Launch interactive dashboard (defaults to explicit `[SIMULATED DEMO]` if `--ckpt`/`--cache` are not provided):

```bash
python app.py --ckpt <path/to/best.pt> --cache <path/to/cache>
```

## Upstream Sync & Scientific Scope

* Synced with `upstream/main` (`antonioroger2/AirQ` @ `9fde5af`).
* **Supervision contract:** Sentinel-5P serves strictly as the supervision target for deliverable Sentinel-2-only models; see `LandUse/RULE.md` and upcoming Phase 0 audit reports in `docs/`.
