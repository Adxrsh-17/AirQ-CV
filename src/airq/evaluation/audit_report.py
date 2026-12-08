"""Regenerate Phase 0 reports from retained evidence without reading raw pixels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _cell(value: Any) -> str:
    if value is None:
        return "Not established"
    if isinstance(value, float):
        return f"{value:.8g}"
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> str:
    if not rows:
        return "No retained evidence in this section. This is not a PASS.\n"
    return (
        "\n".join(
            [
                "| " + " | ".join(title for _, title in columns) + " |",
                "| " + " | ".join("---" for _ in columns) + " |",
                *["| " + " | ".join(_cell(row.get(key)) for key, _ in columns) + " |" for row in rows],
            ]
        )
        + "\n"
    )


def _details(value: Any) -> str:
    return "```json\n" + json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n```\n"


def _brief(value: Any) -> Any:
    """Keep reports readable while pointing complete record lists to the JSON."""
    if isinstance(value, dict):
        return {key: _brief(item) for key, item in value.items()}
    if isinstance(value, list) and len(value) > 20:
        return {
            "record_count": len(value),
            "first_five": value[:5],
            "last_five": value[-5:],
            "complete_evidence": "outputs/metrics/data_audit.json",
        }
    return value


def _sequence_table(temporal: dict[str, Any]) -> str:
    rows = temporal.get("sequence_counts", [])
    if isinstance(rows, dict):
        return _details(rows)
    # Retain additional pool/validity fields verbatim: date feasibility is not
    # interchangeable with training-approved sequence availability.
    preferred = [
        "pool",
        "policy",
        "t_in",
        "T_in",
        "history_length",
        "horizon_steps",
        "forecast_horizon",
        "cadence_days",
        "sequence_count",
        "count",
        "multimodal_sequences",
        "s5p_only_sequences",
    ]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    keys = [key for key in preferred if key in keys] + [key for key in keys if key not in preferred]
    return _table(rows, [(key, key.replace("_", " ")) for key in keys])


def _overall(audit: dict[str, Any]) -> str:
    gates = audit.get("gates", {})
    tests = audit.get("test_results", {})
    if (
        not isinstance(tests.get("passed"), int)
        or tests.get("passed", 0) <= 0
        or tests.get("failed") != 0
        or tests.get("exit_code") != 0
        or tests.get("skipped") != 0
    ):
        return "FAIL"
    if audit.get("immutability", {}).get("unchanged") is not True:
        return "FAIL"
    required = {
        "source_file_inventory",
        "manifest_integrity",
        "raster_integrity",
        "spatial_alignment",
        "temporal_integrity",
        "channel_structure",
        "missing_value_integrity",
        "valid_pixel_statistics",
        "s5p_support_provenance",
        "no_obvious_leakage_in_audit",
        "raw_immutability",
        "reproducible_tests",
    }
    if not required.issubset(gates):
        return "FAIL"
    statuses = [str(value.get("status", "UNRESOLVED")).upper() for value in gates.values()]
    if not statuses or any(status != "PASS" for status in statuses):
        return "FAIL"
    return "FAIL" if audit.get("phase0_status", "PASS") != "PASS" else "PASS"


def generate_reports(audit: dict[str, Any], output_root: Path) -> None:
    """Write both Markdown reports from JSON evidence, rejecting raw destinations.

    ``output_root`` is the output directory containing ``logs`` and ``metrics``.
    Missing scientific gate evidence fails closed. Re-running this function does
    not scan rasters or produce fitted normalization or a train/test split.
    """
    output_root = Path(output_root).resolve()
    config = audit.get("config", {})
    raw_value = (
        audit.get("provenance", {}).get("raw_root")
        or config.get("raw_root")
        or config.get("data", {}).get("raw_root")
        or "data/raw"
    )
    raw_root = Path(raw_value).resolve()
    logs = (output_root / "logs").resolve()
    destinations = [(logs / name).resolve() for name in ("data_audit.md", "PHASE0_DATA_AUDIT.md")]
    if any(path == raw_root or path.is_relative_to(raw_root) for path in [output_root, logs, *destinations]):
        raise ValueError("Audit reports cannot be written inside raw data")

    overall = _overall(audit)
    inventory = audit.get("inventory", {})
    inv = inventory.get("summary", inventory)
    manifest = audit.get("manifest", {})
    temporal = audit.get("temporal", {})
    geo = audit.get("geo", {})
    numeric = audit.get("numeric", {})
    tests = audit.get("test_results", {})
    gates = [{"gate": name, **value} for name, value in audit.get("gates", {}).items()]
    issues = audit.get("issues", [])
    lines = [
        "# AirQ-Astra Phase 0 dataset audit\n",
        f"**PHASE 0 = {overall}. Phase 1 is not authorized.**\n",
        (
            "This is a forensic dataset audit, not a model experiment. No model training, final temporal split, "
            "or fitted model scaling is produced. Measured evidence comes from the retained JSON/CSV artifacts; "
            "scientific source context is documented in [phase0_sources.md](../../docs/phase0_sources.md).\n"
        ),
        "## Gate decision\n",
        _table(
            gates, [("gate", "Gate"), ("status", "Status"), ("reason", "Evidence / unresolved condition")]
        ),
        "## 1. Filesystem inventory and manifest pairing\n",
    ]
    inventory_rows = [
        {"family": family, **inv[family]} for family in ("s2", "s5p") if isinstance(inv.get(family), dict)
    ]
    lines += [
        _table(
            inventory_rows,
            [
                ("family", "Family"),
                ("file_count", "Files"),
                ("unique_filenames", "Unique names"),
                ("unique_dates", "Unique dates"),
                ("earliest_date", "Earliest start"),
                ("latest_date", "Latest start"),
                ("malformed_filenames", "Malformed"),
                ("zero_byte_files", "Zero bytes"),
            ],
        ),
        "Inventory summary:\n",
        _details(_brief(inv)),
        "Manifest summary:\n",
        _details(_brief(manifest.get("summary", {}))),
        "Manifest issues:\n",
        _details(manifest.get("issues", [])),
        (
            "All manifest rows are classified in [pairing_report.csv](../metrics/pairing_report.csv); "
            "physical files, hashes, malformed names, duplicates, and disk-only references are tracked "
            "in [data_inventory.csv](../metrics/data_inventory.csv) and the full audit JSON. "
            "A manifest reference to an intentionally absent optical composite is distinguished from an unreadable physical file.\n"
        ),
        "Inventory anomalies:\n",
        _details(inventory.get("anomalies", [])),
        "### Explicit audit of noncanonical TIFFs\n",
        _table(
            audit.get("extra_files", []),
            [
                ("filename", "File"),
                ("classification", "Classification"),
                ("size_bytes", "Bytes"),
                ("sha256", "SHA256"),
                ("production_hash_matches", "Identical production files"),
                ("date_exists_in_manifest", "Date in manifest"),
                ("included_in_forecasting", "Forecast inclusion"),
            ],
        ),
        (
            "Both extra-file metadata and all-channel ranges are retained in `extra_file_audit.csv` and "
            "`data_audit.json`. Byte-identical duplicates need no near-identity approximation. Test naming "
            "suggests a development purpose but cannot prove manual creation or origin.\n"
        ),
        (
            "Noncanonical aliases or byte-identical copies, if discovered, remain in the physical "
            "inventory and raw fingerprints. They must be excluded through a derived inclusion list "
            "rather than deleting raw files or double-weighting their date in distributions. The "
            "statistics scope below identifies any exclusions from aggregate statistics.\n"
        ),
        "## 2. Actual temporal cadence and continuous blocks\n",
        (
            "Continuity is verified using calendar-day subtraction between successive composite starts, "
            "never manifest row adjacency. Gaps and blocks are retained in "
            "[temporal_gaps.csv](../metrics/temporal_gaps.csv) and "
            "[continuous_blocks.csv](../metrics/continuous_blocks.csv).\n"
        ),
        _details(
            {
                key: value
                for key, value in temporal.items()
                if key not in {"gaps", "blocks", "sequence_counts", "sequence_indices", "rows"}
            }
        ),
        "## 3. Forecast sequence availability\n",
        _sequence_table(temporal),
        (
            "The primary multimodal formulation requires past S2 and past S5P at every history step "
            "and future S5P as target. It does not use future S2. A separate all-paired-window count, "
            "when present, imposes the additional target-S2 availability condition. S5P-only temporal "
            "sequences retain dates lacking S2. All primary counts require the exact verified cadence "
            "and horizon of one step. Relaxed-gap diagnostics, when present, are not valid fixed-cadence "
            "forecasts. Counts measure candidate temporal feasibility, not independent patches or "
            "physically approved training samples.\n"
        ),
        (
            "Composite interval ends must be checked as well as filename starts. The source recipe must "
            "confirm non-overlapping interval boundaries and when each composite could have been available. "
            "A forecast of the next five-day composite is distinct from a point observation exactly five "
            "days after the previous filename date.\n"
        ),
        "Recommended temporal configuration (provisional feasibility recommendation):\n",
        _details(audit.get("recommendation", {"status": "Not yet recorded; no configuration is approved"})),
        (
            "Sample counts cannot establish the optimal atmospheric memory for three different pollutants. "
            "Prefer a short history that preserves the paired pool for the first later baseline; compare "
            "longer histories using training/validation only after the data gates pass.\n"
        ),
        "## 4. Every-raster structure, stored resolution, and support\n",
    ]
    families = geo.get("families", {})
    family_rows = [{"family": family, **summary} for family, summary in families.items()]
    lines += [
        _table(
            family_rows,
            [
                ("family", "Family"),
                ("file_count", "Files"),
                ("metadata_readable_count", "Readable headers"),
                ("metadata_valid_count", "Valid metadata"),
                ("geometry_variant_count", "Geometry variants"),
                ("exact_geometry_consistent", "Consistent geometry"),
            ],
        )
    ]
    for family, summary in families.items():
        lines += [f"### {family} metadata variants across all rasters\n", _details(summary)]
    representatives = []
    for family in families:
        sample = next(
            (
                row
                for row in geo.get("rasters", [])
                if row.get("family") == family and row.get("metadata_valid")
            ),
            None,
        )
        if sample:
            representatives.append(
                {
                    key: sample.get(key)
                    for key in (
                        "family",
                        "width",
                        "height",
                        "band_count",
                        "crs",
                        "transform",
                        "bounds",
                        "physical_pixel_size",
                        "nodata",
                        "orientation",
                    )
                }
            )
    lines += [
        "Stored-grid representatives (all-file consistency is assessed above):\n",
        _details(representatives),
        (
            "Physical spacing is estimated geodesically at the study latitude from the declared CRS and "
            "affine pixel vectors. It is not inferred from TIFF display-DPI tags. Native optical sampling "
            "is 10/20 m for the proposed bands; these exported rasters have their own measured grid. "
            "[Official S2 catalogue](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED).\n"
        ),
        (
            "A regular coarse S5P raster is not a recovered orbit-footprint product. Nominal native "
            "NO2/SO2 support and CO support differ; sampling also changed during 2019. "
            "[Official S5P product documentation](https://sentiwiki.copernicus.eu/web/s5p-products). "
            "The approximately kilometre-scale Earth Engine Level 3 catalogue grid is itself a spatially "
            "binned product; local provenance must establish whether and how another export resampled it. "
            "[Earth Engine NO2 processing](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_NO2).\n"
        ),
        (
            "Neighbor repetition, unique-value counts, and lag-one spatial correlation are retained under "
            "`numeric.spatial_structure` in the JSON. They cannot identify an interpolation kernel uniquely. "
            "No raw reprojection or resampling is performed. Later fine gas fields must remain labelled "
            "model-derived allocations; grid-cell aggregation must not be called exact native-footprint "
            "conservation without footprint provenance.\n"
        ),
        "## 5. S2/S5P spatial alignment\n",
        _details(audit.get("region_check", {})),
        "Explicit S5P stored-grid / native-support decision:\n",
        _details(audit.get("s5p_representation", {})),
    ]
    alignments = geo.get("alignments", [])
    if alignments:
        # Grid signatures establish repeated geometry; one alignment record is
        # illustrative, and all pair-level checks remain in JSON/CSV evidence.
        lines += [f"Paired alignment records: {len(alignments)}.\n", _details(alignments[0])]
    else:
        lines += ["No retained pair-level alignment evidence.\n"]
    lines += [
        (
            "CRS equality, extent intersection, origins, orientation, and transform compatibility are separate "
            "checks. Overlapping geographic extents do not imply pixel-index alignment. Coarse cells may "
            "extend beyond the optical coverage; any later overlap operator must represent partial coverage "
            "explicitly. An intended-region assertion requires comparison against the documented ROI rather "
            "than merely matching modalities.\n"
        ),
        "![Extent overlay](../plots/data_audit/s2_s5p_extent_overlay.png)\n",
        "## 6. Band identity and physical units\n",
    ]
    channels = numeric.get("channels", [])
    lines += [
        _table(
            channels,
            [
                ("family", "Family"),
                ("band", "Band index"),
                ("channel", "Retained label"),
                ("channel_provenance", "Label evidence"),
                ("unit_metadata", "TIFF units"),
            ],
        ),
        (
            "User/project candidates are S2 B2, B3, B4, B5, B6, B7, B8, B11, B12, NDVI, NDBI, NDMI "
            "and S5P NO2, CO, SO2 in that proposed order. These candidates are document-derived and "
            "provisional when file descriptions are absent. Band count and plausible ranges alone cannot "
            "verify exact channel order, NO2 column type, SO2 assumed-height product, processing level, "
            "units, scaling, or reducer. Identity TIFF scale/offset does not prove reflectance was or was "
            "not scaled upstream. Confirm the export schema before Phase 1.\n"
        ),
        "## 7. Nodata masks and all-channel distributions\n",
        f"Statistics scope: {_cell(numeric.get('statistics_scope'))}.\n",
        f"Numerical validity rule: {_cell(numeric.get('validity_policy'))}.\n",
        (
            "Fractions below use all raster cells as denominator unless explicitly labelled conditional "
            "on valid pixels. NaN, infinity, nodata, and finite categories may overlap; they are not a "
            "disjoint partition. The full CSV retains every count and fraction.\n"
        ),
        _table(
            channels,
            [
                ("family", "Family"),
                ("band", "Band"),
                ("total", "Cells"),
                ("valid", "Numerically valid"),
                ("nan_fraction", "NaN fraction"),
                ("positive_inf_fraction", "+Inf fraction"),
                ("negative_inf_fraction", "-Inf fraction"),
                ("zero_fraction", "Zero fraction"),
                ("negative_fraction", "Negative fraction"),
                ("nodata_fraction", "Nodata fraction"),
                ("finite_fraction", "Finite fraction"),
                ("valid_fraction", "Valid fraction"),
                ("valid_zero_fraction_of_valid", "Zero / valid"),
            ],
        ),
        (
            "Finite exact zeros remain in metadata-valid descriptive statistics unless export evidence "
            "proves them invalid. Missing retrievals must never become false zero labels. Nonfinite nodata "
            "can be excluded deterministically while source QA, ocean/off-swath masks, cloud masks, "
            "clipping and finite zero-fill semantics remain unresolved. No arbitrary threshold, replacement, "
            "or model normalization is fitted here.\n"
        ),
        (
            "Negative atmospheric retrievals can be measurement noise and must not be assumed nodata. "
            "An archive without negative values and with many exact zeros requires export provenance; "
            "it does not by itself prove clipping. "
            "[Official SO2 catalogue guidance](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S5P_OFFL_L3_SO2).\n"
        ),
        _table(
            channels,
            [
                ("family", "Family"),
                ("band", "Band"),
                ("min", "Min"),
                ("p01", "p01"),
                ("p05", "p05"),
                ("p25", "p25"),
                ("median", "Median"),
                ("mean", "Mean"),
                ("p75", "p75"),
                ("p95", "p95"),
                ("p99", "p99"),
                ("max", "Max"),
                ("std", "Std"),
                ("IQR", "IQR"),
                ("skewness", "Skewness"),
                ("kurtosis_excess", "Excess kurtosis"),
            ],
        ),
        (
            "SO2 sparsity must be separated into invalid pixels, finite zeros, and a positive heavy tail. "
            "The band mapped provisionally to SO2 must be interpreted under that identity limitation. "
            "Per-scene valid counts in the JSON expose scenes with no usable target channel. The "
            "statistics use finite metadata-valid pixels, including exact zeros, and cannot certify "
            "the source retrievals as physically valid.\n"
        ),
        (
            "For normalized indices, [-1,1] is a plausibility interval under nonnegative operands and a "
            "positive denominator. Range matches do not prove an index identity. Reflectance outside "
            "[0,1] requires review of units, scaling, and source processing rather than automatic clipping.\n"
        ),
        "Range / index diagnostics:\n",
        _details(_brief(numeric.get("range_diagnostics", audit.get("range_diagnostics", {})))),
        "Numeric coverage and outlier summary (all filenames retained in JSON):\n",
        _details(_brief(audit.get("numeric_summary", {}))),
        "Whole-zero pollutant scenes require particular caution:\n",
        _details(
            _brief({k: v for k, v in audit.get("all_zero_scene_diagnostic", {}).items() if k != "records"})
        ),
        (
            "The primary sequence counts include these numerically finite scenes. The quarantine table "
            "is a conservative sensitivity calculation, not a validated new mask. It does not redefine "
            "zero as nodata. Two all-zero gas maps may be identical in pixels despite different TIFF bytes.\n"
        ),
        "S5P tails and exact cross-date band-content duplicates:\n",
        _details(audit.get("s5p_tail_diagnostics", [])),
        "### Finite-zero investigation by pollutant\n",
        _table(
            audit.get("zero_semantics", {}).get("channels", []),
            [
                ("channel", "Provisional pollutant"),
                ("status", "Status"),
                ("interpretation", "Interpretation"),
                ("zero_fraction_of_valid", "Zero / valid"),
                ("border_zero_fraction_of_valid", "Border zero / valid"),
                ("interior_zero_fraction_of_valid", "Interior zero / valid"),
                ("cells_always_zero_when_valid", "Cells always zero when valid"),
                ("zero_to_positive_neighbor_pairs", "Zero-positive adjacent pairs"),
            ],
        ),
        _details(
            {
                key: value
                for key, value in audit.get("zero_semantics", {}).items()
                if key not in {"maps", "scene_rows"}
            }
        ),
        (
            "No ocean mask or independent cloud/retrieval QA exists locally. Border/interior and "
            "cloud-gap associations are diagnostics, not labels. Zero ambiguity can be represented "
            "conservatively as a separate flag in a future data contract; it does not currently justify "
            "unqualified physical supervision. Resolve provenance before losses or metrics.\n"
        ),
        "![S5P zero occurrence maps](../plots/data_audit/s5p_zero_occurrence.png)\n",
        "Full pixel-decode failures:\n",
        _details(numeric.get("read_failures", [])),
        "![Valid fractions](../plots/data_audit/pollutant_valid_fraction.png)\n",
        "![Pollutant distributions](../plots/data_audit/pollutant_distributions.png)\n",
        "![S2 channel distributions](../plots/data_audit/s2_channel_distributions.png)\n",
        "## 8. Missing S2, seasonality, and cloud evidence\n",
        (
            "The manifest status is evidence of the reported reason for a missing scene, not independent "
            "confirmation of cloud cover. The audit cross-checks each missing reference against status. "
            "Without source cloud percentages, source QA, or export logs, the physical cause cannot be "
            "proven from absence alone. Monthly/annual rates use the number of manifest opportunities "
            "in the same period as denominator.\n"
        ),
        _table(
            [
                row
                for row in manifest.get("missingness_summary", manifest.get("missingness", []))
                if row.get("period_type") in {"year", "calendar_month"}
            ],
            [
                ("period_type", "Grouping"),
                ("period", "Period"),
                ("manifest_rows", "Opportunities"),
                ("s2_missing", "S2 absent"),
                ("s2_missing_fraction", "Missing fraction"),
                ("s2_missing_cloud_gap_status", "Manifest cloud gaps"),
            ],
        ),
        (
            "Calendar monsoon grouping is June-September (southwest) and October-December (northeast); "
            "Tamil Nadu is covered by the latter regional definition. Seasonal association is not a causal "
            "cloud test. [IMD seasonal definitions](https://internal.imd.gov.in/press_release/20241001_pr_3308.pdf).\n"
        ),
        "![Timeline](../plots/data_audit/paired_vs_unpaired_timeline.png)\n",
        "![Gaps](../plots/data_audit/temporal_gap_distribution.png)\n",
        "![Monthly S2 missingness](../plots/data_audit/s2_missingness_by_month.png)\n",
        "## 9. Leakage audit and prior failure modes\n",
        _table(
            audit.get("failure_modes", []),
            [("issue", "Failure mode"), ("status", "Status"), ("reason", "Evidence / future obligation")],
        ),
        (
            "Temporal and target leakage: every input start precedes its target; composite ends and "
            "availability must also be compatible. No future S5P or future S2 enters a forecasting history. "
            "Strict gap rejection prevents discontinuous rows becoming fictitious regular time steps.\n"
        ),
        (
            "Scaling leakage: the full-archive statistics in this audit are descriptive only. Fit "
            "normalization, imputation, clipping thresholds, climatology, and hotspot thresholds on "
            "training-valid pixels within each future fold. No scaler is saved.\n"
        ),
        (
            "Patch leakage: retain the parent temporal-sequence identity for every future patch and group "
            "all its patches into one split. Overlapping windows also share contributing observations; "
            "purge by full history/target intervals. Patch count is not independent temporal sample size.\n"
        ),
        (
            "Spatial overlap: fixed geography recurring across time splits is intrinsic to out-of-time "
            "forecasting of this region. It does not establish transfer to a new region and must not be "
            "confused with future timestamp leakage. Random temporal splitting is prohibited.\n"
        ),
        (
            "There is no final train/validation/test split, model, loss, metric experiment, or patch "
            "generator in Phase 0. Future-only safeguards are NOT YET APPLICABLE rather than tested "
            "model-performance claims. The complete Phase 0 tests verify the implemented audit safeguards.\n"
        ),
        "## 10. Ranked issues and corrections before Phase 1\n",
        _table(issues, [("severity", "Severity"), ("title", "Issue"), ("correction", "Required correction")]),
        (
            "Critical unresolved assumptions block Phase 1 even when every software test passes. "
            "Recover source/export metadata, resolve mask and target semantics, record an approved "
            "data contract, then rerun this audit without modifying the preserved raw archive. "
            "Any scientific deviation later requires the project ADR and ablation process.\n"
        ),
        "## 11. Safe later opportunities\n",
        (
            "Keep S5P-only dates in the atmospheric catalogue. They can support a later temporal baseline "
            "or temporal pretraining restricted to the training chronology, and a separately authorized "
            "masked-modality experiment. Validation and locked-test dates must never enter training or "
            "self-supervised fitting. Missing S2 must remain an explicit absence, not invented optical "
            "zero data. Compare histories on the same held-out target protocol to avoid attributing "
            "different seasonal sampling to architecture. No opportunity is implemented in Phase 0.\n"
        ),
        "## 12. Reproduction and retained evidence\n",
        "Run from the workspace root in PowerShell after installing the recorded environment:\n",
        (
            "```powershell\n.venv/Scripts/python.exe scripts/01_audit_data.py\n"
            ".venv/Scripts/python.exe -m pytest -q\n"
            ".venv/Scripts/python.exe scripts/01_audit_data.py --report-only\n```\n"
        ),
        (
            "Audit completion can return a nonzero scientific gate result when unresolved data semantics "
            "block Phase 1; this is distinct from failed software tests. Report-only reads retained audit "
            "JSON and regenerates reports without rescanning or changing raw data.\n"
        ),
        (
            "Artifacts: [data_audit.json](../metrics/data_audit.json), "
            "[inventory](../metrics/data_inventory.csv), [pairing](../metrics/pairing_report.csv), "
            "[gaps](../metrics/temporal_gaps.csv), [blocks](../metrics/continuous_blocks.csv), "
            "[sequences](../metrics/sequence_counts.csv), [statistics](../metrics/channel_statistics.csv), "
            "[metadata](../metrics/raster_metadata_summary.csv), "
            "[missingness](../metrics/missingness_summary.csv).\n"
        ),
        "Raw immutability evidence:\n",
        _details(audit.get("immutability", {})),
        "Independent evidence cross-checks:\n",
        _details(audit.get("evidence_checks", {})),
        "Visual review:\n",
        _details(
            audit.get("visual_review", {"status": "Not recorded; figures alone do not establish review"})
        ),
        "Configuration:\n",
        _details(config),
        "Provenance:\n",
        _details(_brief(audit.get("provenance", {}))),
        "## 13. Automated test results\n",
        _table(
            [tests] if tests else [],
            [("passed", "Passed"), ("failed", "Failed"), ("skipped", "Skipped"), ("exit_code", "Exit code")],
        ),
        _details(tests),
        "Smoke suite:\n",
        _details(audit.get("smoke_test_results", {})),
        (
            "Unimplemented model/loss/training phases are outside this test run, not passed Phase 0 "
            "training gates. Any failed/skipped tests must be explained by the retained test result.\n"
        ),
        f"**Decision: PHASE 0 = {overall}. Stop after this audit; Phase 1 requires explicit user approval.**\n",
    ]
    full = "\n".join(lines)
    concise = "\n".join(
        [
            "# Phase 0 gate summary\n",
            f"**PHASE 0 = {overall}.**\n",
            "Read [the full audit](data_audit.md) and [retained JSON](../metrics/data_audit.json) for evidence.\n",
            _table(gates, [("gate", "Gate"), ("status", "Status"), ("reason", "Reason")]),
            "## Required corrections\n",
            _table(issues, [("severity", "Severity"), ("title", "Issue"), ("correction", "Correction")]),
            "## Tests\n",
            _details(tests),
            "Raw immutability:\n",
            _details(audit.get("immutability", {})),
            (
                "Phase 1 has not started. No model was trained or locked-test result generated. "
                "Resolve blocking assumptions and obtain explicit Phase 1 authorization before continuing.\n"
            ),
        ]
    )
    logs.mkdir(parents=True, exist_ok=True)
    destinations[0].write_text(full, encoding="utf-8")
    destinations[1].write_text(concise, encoding="utf-8")
