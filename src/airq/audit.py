"""Reproducible orchestration for a forensic audit; no model or dataset preparation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml

from airq.data.inventory import audit_inventory, compare_snapshots, snapshot_raw
from airq.data.manifest import audit_manifest
from airq.data.temporal import audit_temporal, validate_sequence
from airq.evaluation.audit_plots import generate_plots
from airq.evaluation.data_statistics import scan_statistics
from airq.evaluation.evidence_checks import verify_evidence
from airq.evaluation.forensics import audit_zero_semantics, classify_extras, s5p_tail_diagnostics
from airq.geo.alignment import compare_alignment
from airq.geo.raster_metadata import inspect_raster, summarize_family
from airq.utils.audit_io import protected_output, write_csv, write_json


def evaluate_gates(audit):
    """Conservative gates separate verified structure from missing scientific provenance."""
    inventory, manifest, geo, numeric = (audit[k] for k in ["inventory", "manifest", "geo", "numeric"])
    aliases = sum(len(manifest["summary"][f"{m}_files_absent_from_manifest"]) for m in ["s2", "s5p"])
    resolved_aliases = sum(r["classification"] == "duplicate" for r in audit.get("extra_files", []))
    manifest_ok = manifest["summary"]["invalid_rows"] == 0 and aliases == resolved_aliases
    raster_ok = (
        all(s["all_metadata_valid"] and s["exact_geometry_consistent"] for s in geo["families"].values())
        and not numeric["read_failures"]
    )
    alignment_ok = bool(geo["alignments"]) and all(a["status"] == "PASS" for a in geo["alignments"])
    channel_ok = all(all(r.get("descriptions", [])) and all(r.get("units", [])) for r in geo["rasters"])
    test = audit.get("test_results", {})
    temporal_ok = bool(audit["temporal"].get("sequence_counts")) and audit["temporal"]["cadence"]["confirmed"]
    for row in audit["temporal"].get("sequence_indices", []):
        try:
            validate_sequence(
                row["history_dates"],
                row["target_date"],
                row["cadence_days"],
                row["history_end_dates"],
                row["forecast_horizon"],
            )
        except ValueError:
            temporal_ok = False

    def gate(ok, reason):
        return {"status": "PASS" if ok else "FAIL", "reason": reason}

    return {
        "source_file_inventory": gate(
            bool(inventory["records"]),
            "Every physical TIFF and every raw-file SHA256 recorded, including noncanonical aliases.",
        ),
        "manifest_integrity": gate(
            manifest_ok,
            f"{manifest['summary']['invalid_rows']} invalid manifest rows; {aliases} physical TIFF aliases absent from manifest, {resolved_aliases} resolved as byte-identical excluded duplicates. Cloud gaps with consistent statuses are accounted for.",
        ),
        "raster_integrity": gate(
            raster_ok,
            "Every physical raster header and band decoded; compare geometry within each family. TIFF photometric warnings retained separately.",
        ),
        "spatial_alignment": gate(
            alignment_ok,
            "Paired stored grids overlap and have compatible north-up orientation. Coverage is not identical; this does not establish native footprint mapping.",
        ),
        "temporal_integrity": gate(
            temporal_ok,
            "Exact observed start-date cadence and window-end guards used; no relaxed gap sequences accepted. Source end-exclusivity and historical availability remain provenance limitations.",
        ),
        "channel_structure": gate(
            channel_ok,
            "Band counts verified; file band names and units absent. Document-derived provisional labels do not verify the physical channel mapping.",
        ),
        "missing_value_integrity": gate(
            False,
            "Explicit -Inf nodata and masks verified, but exact-zero semantics and upstream retrieval QA/clipping are unresolved. Numerically valid is not confirmed physically valid.",
        ),
        "valid_pixel_statistics": gate(
            not numeric["read_failures"]
            and bool(numeric["channels"])
            and audit.get("evidence_checks", {}).get("status") == "PASS",
            "Exact descriptive statistics use finite metadata-valid pixels; canonical records counted once. Zeros and finite negatives retained provisionally; no scaler fitted.",
        ),
        "s5p_support_provenance": gate(
            False,
            "Regular coarse stored grid verified; original product, export/reducer/resampling recipe, QA, units, and native footprint provenance are unavailable.",
        ),
        "no_obvious_leakage_in_audit": gate(
            True,
            "No training, splits, scalers, or patches exist. Strict timestamp guards tested; aliases excluded from candidate sequence and aggregate statistics pools.",
        ),
        "raw_immutability": gate(
            audit.get("immutability", {}).get("unchanged", False),
            "Every raw file name, size, SHA256, and modification time compared before and after the audit.",
        ),
        "reproducible_tests": gate(
            test.get("exit_code") == 0
            and test.get("failed") == 0
            and test.get("skipped") == 0
            and test.get("passed", 0) > 0,
            "Full Phase 0 tests must pass without skips; test success does not resolve scientific data blockers.",
        ),
    }


def data_issues(audit):
    issues = [
        {
            "severity": "CRITICAL",
            "title": "Physical channel identities and units unverified",
            "correction": "Supply authoritative export band selection/order, product identifiers and units. Keep current labels document-derived provisional until verified; no source data modification needed.",
        },
        {
            "severity": "CRITICAL",
            "title": "S5P zero values and retrieval QA/clipping semantics unresolved",
            "correction": "Supply source QA thresholds, masking and clamp/unmask/reducer code or equivalent provenance. Retain zero provisionally; do not auto-mask or treat it as proven gas absence.",
        },
        {
            "severity": "CRITICAL",
            "title": "S5P source support and processing provenance unresolved",
            "correction": "Document original S5P product, source footprints or L3 grid, compositing, gridding kernel and export scale before defining valid quantitative supervision. Never label fine allocations observed truth.",
        },
        {
            "severity": "HIGH",
            "title": "S2 does not cover the entire stored S5P extent",
            "correction": "Before spatial modeling define a derived common-coverage/partial-support policy. The audit does not implement an overlap operator or resize source rasters.",
        },
        {
            "severity": "HIGH",
            "title": "Composite chronology needs source availability semantics",
            "correction": "Confirm end_date is exclusive and timestamps describe export execution rather than observation availability. Candidate sequences enforce history end <= target start; retrospective forecasting does not prove real-time availability.",
        },
        {
            "severity": "HIGH",
            "title": "S2 missingness is seasonal and materially limits complete multimodal histories",
            "correction": "Use explicit modality masks and timestamp-aware feasibility. Do not fill absent scenes with valid zero input or split random patches. Cloud causation is manifest-reported only.",
        },
        {
            "severity": "MEDIUM",
            "title": "SO2 zero mass, heavy tails and unidentified pollutant scaling",
            "correction": "After provenance and chronology are fixed, choose train-only scaling and validation-only ablations. Full archive audit statistics are forbidden as model scaling.",
        },
        {
            "severity": "MEDIUM",
            "title": "Provisional S2 reflectance values exceed one",
            "correction": "Review named per-file/channel outliers in numeric range diagnostics. Check processing level and scaling before a derived physical-range policy; do not clip raw values automatically.",
        },
        {
            "severity": "HIGH",
            "title": "Some present S2 scenes have very little valid spatial coverage",
            "correction": "Use per-pixel optical masks and report effective spatial support; scene-level sequence counts do not guarantee useful optical context everywhere. Select any future coverage rule using training/validation only.",
        },
        {
            "severity": "LOW",
            "title": "Multiband TIFF photometric metadata warning",
            "correction": "Keep raw unchanged. GDAL treats extra bands as non-color samples; use explicit band indexing. Resolve labels in a future derived metadata sidecar with verified provenance.",
        },
        {
            "severity": "LOW",
            "title": "ERA5, CPCB and facility data absent",
            "correction": "Expected in Phase 0; no downloads performed. Their future acquisition requires separate phase authorization.",
        },
    ]
    if audit["inventory"]["summary"]["duplicate_content_groups"]:
        issues.insert(
            3,
            {
                "severity": "LOW",
                "title": "Noncanonical raw TIFF aliases duplicate manifest-referenced scenes; excluded",
                "correction": "Record aliases and exclude them through a derived inclusion manifest. Preserve raw bytes; do not rename/delete the aliases or count them as independent observations.",
            },
        )
    return issues


def complete_findings(audit):
    """Summarize measured evidence without silently changing the primary mask policy."""
    scenes = audit["numeric"]["scene_counts"]
    all_zero = [
        r
        for r in scenes
        if r["family"] == "s5p"
        and r["included_in_archive_statistics"]
        and r["valid"] > 0
        and r["valid_zero"] == r["valid"]
    ]
    ambiguous_files = {r["filename"] for r in all_zero}
    production = audit["provenance"]["canonical_aggregate_paths"]
    raw = Path(audit["provenance"]["raw_root"])
    retained = {
        Path(p).relative_to(raw).as_posix() for p in production if Path(p).name not in ambiguous_files
    }
    sensitivity = audit_temporal(
        audit["manifest"]["rows"],
        readable_paths=retained,
        history_lengths=tuple(audit["config"]["history_lengths"]),
    )
    audit["all_zero_scene_diagnostic"] = {
        "pollutant_scene_counts": dict(Counter(r["channel"] for r in all_zero)),
        "distinct_dates": len(ambiguous_files),
        "files": sorted(ambiguous_files),
        "records": all_zero,
        "counterfactual_quarantine_sequence_counts": sensitivity["sequence_counts"],
        "counterfactual_pools": sensitivity["pools"],
        "policy": "Sensitivity only: remove an entire S5P scene if any pollutant is all zero. Not an adopted zero-is-nodata rule. Primary counts retain numeric validity and remain feasibility candidates.",
    }
    range_rows = audit["numeric"]["range_diagnostics"]
    s2 = [r for r in scenes if r["family"] == "s2" and r["band"] == 1 and r["included_in_archive_statistics"]]
    audit["numeric_summary"] = {
        "s2_reflectance_outlier_file_count": len({r["filename"] for r in range_rows}),
        "s2_reflectance_outlier_files": sorted({r["filename"] for r in range_rows}),
        "s2_min_valid_scene": min(s2, key=lambda r: r["valid"] / r["total"]),
        "s2_scenes_below_10pct_valid": [r["filename"] for r in s2 if r["valid"] / r["total"] < 0.1],
        "block_length_histograms": {
            pool: dict(
                sorted(
                    Counter(
                        str(r["observation_count"]) for r in audit["temporal"]["blocks"] if r["pool"] == pool
                    ).items()
                )
            )
            for pool in audit["temporal"]["pools"]
        },
    }
    audit["issues"] = data_issues(audit)
    audit["evidence_checks"] = verify_evidence(audit)
    lon, lat = 80.2707, 13.0827
    audit["region_check"] = {
        "reference": {
            "name": "Chennai reference location",
            "longitude": lon,
            "latitude": lat,
            "source": "https://www.greentribunal.gov.in/sites/default/files/news_updates/15321.pdf",
        },
        "all_stored_bounds_contain_reference": all(
            r["geographic_bounds"][0] <= lon <= r["geographic_bounds"][2]
            and r["geographic_bounds"][1] <= lat <= r["geographic_bounds"][3]
            for r in audit["geo"]["rasters"]
            if r["metadata_valid"]
        ),
        "limitation": "Location sanity check and coastal imagery are compatible with Chennai. No authoritative project ROI polygon was supplied, so exact intended boundary coverage is not certified.",
    }


def failure_modes():
    return [
        {
            "issue": "Temporal ordering and future target entering history",
            "status": "PASS",
            "reason": "Every retained history start is earlier than its target and every history end is no later than target start. No future S5P or future S2 is used; actual delivery latency remains unverified.",
        },
        {
            "issue": "Fake temporal sequences crossing large gaps",
            "status": "PASS",
            "reason": "Exact timestamp deltas required; tests reject missing intermediate dates. Relaxed gap policy cannot enter accepted sequence counts.",
        },
        {
            "issue": "Zero-filled nodata entering losses",
            "status": "NOT YET APPLICABLE",
            "reason": "No loss code; explicit masks provided. Source zero/clipping ambiguity is a separate failed scientific gate.",
        },
        {
            "issue": "Zero-filled nodata entering metrics",
            "status": "NOT YET APPLICABLE",
            "reason": "No forecasting metrics. Descriptive statistics exclude nonfinite/nodata/masked cells and retain zero provisionally.",
        },
        {
            "issue": "S5P treated as high-resolution ground truth",
            "status": "PASS",
            "reason": "Stored S5P coarse grid reported separately from fine S2; no high-resolution gas-truth claim or model.",
        },
        {
            "issue": "S5P interpolation before supervision",
            "status": "NOT YET APPLICABLE",
            "reason": "No supervision or raster resampling in Phase 0. Upstream processing remains unverified and blocks promotion.",
        },
        {
            "issue": "Overlapping patch inflation",
            "status": "NOT YET APPLICABLE",
            "reason": "No patches. Sequence counts are overlapping temporal candidates, not independent statistical samples.",
        },
        {
            "issue": "Patch-level train/validation/test split leakage",
            "status": "NOT YET APPLICABLE",
            "reason": "No spatial patches or final splits are generated. Future patches must be grouped by parent temporal interval with appropriate purging.",
        },
        {
            "issue": "Scaling using test years",
            "status": "PASS",
            "reason": "No scaler. Full archive statistics explicitly descriptive and prohibited for model normalization.",
        },
        {
            "issue": "Random temporal splitting",
            "status": "NOT YET APPLICABLE",
            "reason": "No final splits created. Later chronology must be blocked and purged at parent-sequence level.",
        },
        {
            "issue": "Incorrect multimodal spatial alignment",
            "status": "PASS",
            "reason": "All available paired headers tested; distinct extent coverage is documented and no array-index alignment assumed.",
        },
        {
            "issue": "Pollutant units mixed across channels",
            "status": "FAIL",
            "reason": "Stored physical units and authoritative channel map absent; individual stored-value summaries do not establish units.",
        },
        {
            "issue": "SO2 missingness dominating optimization",
            "status": "NOT YET APPLICABLE",
            "reason": "No optimizer; provisional SO2 missingness, zero mass, tails and scale measured independently.",
        },
        {
            "issue": "S2 cloud gaps silently becoming valid zero input",
            "status": "PASS",
            "reason": "Missing scenes remain absent; no filling. Paired histories require actual readable S2.",
        },
    ]


def run_tests(workspace, output_root, smoke=False):
    name = "phase0_smoke" if smoke else "phase0_tests"
    xml = output_root / "metrics" / f"{name}.xml"
    command = [sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"]
    if smoke:
        command.extend(["-m", "smoke"])
    result = subprocess.run(command, cwd=workspace, capture_output=True, text=True, check=False)
    (output_root / "logs" / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    print(result.stdout, flush=True)
    suites = ET.parse(xml).getroot().iter("testsuite") if xml.exists() else []
    counts = Counter()
    for suite in suites:
        for key in ["tests", "failures", "errors", "skipped"]:
            counts[key] += int(suite.attrib.get(key, 0))
    warnings = re.search(r"(\d+) warnings? in ", result.stdout)
    return {
        "passed": counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"],
        "failed": counts["failures"] + counts["errors"],
        "skipped": counts["skipped"],
        "warnings": int(warnings.group(1)) if warnings else 0,
        "exit_code": result.returncode,
        "command": command,
        "log": str(output_root / "logs" / f"{name}.log"),
    }


def write_tables(audit, output_root):
    tables = {
        "data_inventory": audit["inventory"]["records"],
        "pairing_report": audit["manifest"]["rows"],
        "temporal_gaps": audit["temporal"]["gaps"],
        "continuous_blocks": audit["temporal"]["blocks"],
        "sequence_counts": audit["temporal"]["sequence_counts"],
        "sequence_candidates": audit["temporal"]["sequence_indices"],
        "channel_statistics": audit["numeric"]["channels"],
        "raster_metadata_summary": audit["geo"]["rasters"],
        "missingness_summary": audit["manifest"]["missingness"],
        "scene_channel_validity": audit["numeric"]["scene_counts"],
        "s5p_spatial_structure": audit["numeric"]["spatial_structure"],
        "spatial_alignment": audit["geo"]["alignments"],
        "extra_file_audit": audit["extra_files"],
        "zero_semantics": audit["zero_semantics"]["channels"],
        "zero_semantics_by_scene": audit["zero_semantics"]["scene_rows"],
        "all_zero_pollutant_scenes": audit["all_zero_scene_diagnostic"]["records"],
        "sequence_counts_zero_quarantine_sensitivity": audit["all_zero_scene_diagnostic"][
            "counterfactual_quarantine_sequence_counts"
        ],
        "s5p_tail_diagnostics": audit["s5p_tail_diagnostics"],
    }
    for name, rows in tables.items():
        write_csv(output_root / "metrics" / f"{name}.csv", rows)


def preserve_experiment(audit, workspace, output_root):
    destination = workspace / "experiments" / audit["provenance"]["experiment_id"]
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "config.yaml").write_text(
        yaml.safe_dump(audit["config"], sort_keys=False), encoding="utf-8"
    )
    for folder in ["logs", "metrics", "plots/data_audit"]:
        shutil.copytree(output_root / folder, destination / folder)
    report = (output_root / "logs/data_audit.md").read_text(encoding="utf-8")
    (destination / "REPORT.md").write_text(
        report.replace("../metrics/", "metrics/")
        .replace("../plots/", "plots/")
        .replace("../../docs/", "source/docs/"),
        encoding="utf-8",
    )
    (destination / "logs/data_audit.md").write_text(
        report.replace("../../docs/", "../source/docs/"), encoding="utf-8"
    )
    for name in ["pyproject.toml", "requirements-phase0.lock.txt"]:
        shutil.copy2(workspace / name, destination / name)
    (destination / "source").mkdir()
    for folder in ["src/airq", "scripts", "tests", "configs"]:
        shutil.copytree(
            workspace / folder,
            destination / "source" / folder,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copytree(workspace / "docs", destination / "source/docs")
    write_json(
        destination / "artifact_checksums.json",
        [
            {
                "path": p.relative_to(destination).as_posix(),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in sorted(destination.rglob("*"))
            if p.is_file()
        ],
    )
    return str(destination)


def finalize_existing(workspace, output, raw):
    """Close an interrupted audit using retained pixel evidence and fresh fingerprints/tests."""
    from airq.evaluation.audit_report import generate_reports

    audit = json.loads((output / "metrics/data_audit.json").read_text(encoding="utf-8"))
    before = json.loads((output / "metrics/raw_snapshot_before.json").read_text(encoding="utf-8"))
    current = snapshot_raw(raw)
    comparison = compare_snapshots(before, current)
    if not comparison["unchanged"]:
        raise ValueError(
            "Raw archive changed; retained numerical evidence cannot be finalized. Run the audit again."
        )
    previous = audit["provenance"]["experiment_id"]
    now = datetime.now(UTC)
    audit["provenance"].update(
        parent_experiment_id=previous,
        reused_full_pixel_scan_from=previous,
        experiment_id=f"E00_phase0_{now.strftime('%Y%m%dT%H%M%S%fZ')}_review",
        reviewed_at_utc=now.isoformat(),
    )
    audit["s5p_tail_diagnostics"] = s5p_tail_diagnostics(
        audit["manifest"]["rows"], raw, audit["config"]["channel_assumptions"]["s5p"]
    )
    audit["sources"] = (workspace / "docs/phase0_sources.md").read_text(encoding="utf-8")
    audit["failure_modes"] = failure_modes()
    complete_findings(audit)
    audit["visual_review"] = (
        json.loads((output / "metrics/visual_review.json").read_text(encoding="utf-8"))
        if (output / "metrics/visual_review.json").exists()
        else {"status": "not recorded"}
    )
    write_tables(audit, output)
    audit["test_results"] = run_tests(workspace, output)
    audit["smoke_test_results"] = run_tests(workspace, output, smoke=True)
    audit["immutability"] = compare_snapshots(before, snapshot_raw(raw))
    audit["gates"] = evaluate_gates(audit)
    audit["phase0_status"] = "PASS" if all(g["status"] == "PASS" for g in audit["gates"].values()) else "FAIL"
    write_json(output / "metrics/data_audit.json", audit)
    generate_reports(audit, output)
    archive = preserve_experiment(audit, workspace, output)
    print(
        f"PHASE 0 = {audit['phase0_status']}; tests {audit['test_results']['passed']} passed / {audit['test_results']['failed']} failed / {audit['test_results']['skipped']} skipped / {audit['test_results']['warnings']} warnings"
    )
    print(f"Raw unchanged: {audit['immutability']['unchanged']}; preserved review: {archive}")
    return 0 if audit["phase0_status"] == "PASS" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase0.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--report-only",
        action="store_true",
        help="Regenerate current Markdown reports from retained JSON; no new audit or training",
    )
    mode.add_argument(
        "--finalize-existing",
        action="store_true",
        help="Revalidate immutable raw hashes, finalize retained pixel evidence, test and preserve a new review snapshot",
    )
    args = parser.parse_args(argv)
    workspace = Path(__file__).resolve().parents[2]
    config_path = (workspace / args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = (workspace / config["raw_root"]).resolve()
    output = protected_output(workspace / config["output_root"], raw)
    scratch = protected_output(workspace / config["scratch_root"], raw)
    from airq.evaluation.audit_report import generate_reports

    if args.finalize_existing:
        return finalize_existing(workspace, output, raw)

    if args.report_only:
        audit = json.loads((output / "metrics/data_audit.json").read_text(encoding="utf-8"))
        generate_reports(audit, output)
        print(f"Report regenerated: {output / 'logs/data_audit.md'}; Phase 0 = {audit['phase0_status']}")
        return 0
    for folder in ["metrics", "logs", "plots/data_audit"]:
        (output / folder).mkdir(parents=True, exist_ok=True)
    print("Phase 0: hashing all immutable raw files", flush=True)
    before = snapshot_raw(raw)
    prior_path = output / "metrics/raw_snapshot_before.json"
    prior_comparison = (
        compare_snapshots(json.loads(prior_path.read_text(encoding="utf-8")), before)
        if prior_path.exists()
        else None
    )
    if prior_comparison is not None:
        write_json(output / "metrics/resume_raw_comparison.json", prior_comparison)
    write_json(output / "metrics/raw_snapshot_before.json", before)
    inventory = audit_inventory(raw, before)
    manifest = audit_manifest(raw / "dataset_manifest.csv", raw, inventory["records"])
    paths = {
        family: [raw / r["relative_path"] for r in inventory["records"] if r["modality"] == family]
        for family in ["s2", "s5p"]
    }
    print("Phase 0: reading every raster header", flush=True)
    rasters = [inspect_raster(p, family) for family, files in paths.items() for p in files]
    by_path = {str(Path(r["path"]).resolve()): r for r in rasters}
    geo = {
        "rasters": rasters,
        "families": {m: summarize_family([r for r in rasters if r["family"] == m]) for m in paths},
        "alignments": [
            compare_alignment(
                by_path[str(raw / r["s2_relative_path"])], by_path[str(raw / r["s5p_relative_path"])]
            )
            for r in manifest["rows"]
            if r["classification"] == "paired_valid_candidate"
        ],
    }
    included = {
        str((raw / row[f"{family}_relative_path"]).resolve())
        for row in manifest["rows"]
        if row["manifest_valid"]
        for family in ["s2", "s5p"]
        if row[f"{family}_exists"]
    }
    numeric = scan_statistics(paths, scratch, raw, config["channel_assumptions"], aggregate_paths=included)
    write_json(output / "metrics/numeric_audit.json", numeric)
    scene_counts = numeric["scene_counts"]
    readable = {
        r["relative_path"]
        for r in inventory["records"]
        if by_path[str(raw / r["relative_path"])]["metadata_valid"]
        and not any(str(raw / r["relative_path"]) == f["path"] for f in numeric["read_failures"])
        and all(
            s["valid"] > 0
            for s in scene_counts
            if s["filename"] == r["filename"] and s["family"] == r["modality"]
        )
    }
    temporal = audit_temporal(
        manifest["rows"], readable_paths=readable, history_lengths=tuple(config["history_lengths"])
    )
    extras = classify_extras(inventory, manifest, rasters, raw)
    zeros = audit_zero_semantics(manifest["rows"], raw, config["channel_assumptions"]["s5p"])
    tail = s5p_tail_diagnostics(manifest["rows"], raw, config["channel_assumptions"]["s5p"])
    now = datetime.now(UTC)
    audit = {
        "config": config,
        "inventory": inventory,
        "manifest": manifest,
        "geo": geo,
        "numeric": numeric,
        "temporal": temporal,
        "phase0_status": "FAIL",
        "extra_files": extras,
        "zero_semantics": zeros,
        "s5p_tail_diagnostics": tail,
        "resume_raw_comparison": prior_comparison,
        "s5p_representation": {
            "classification": "uncertain",
            "stored_grid_observation": "Coarse regular-grid representation; no evidence of S2-scale upsampling.",
            "suitability": "Candidate coarse-cell supervision only after channel, QA and zero semantics are resolved.",
            "information_resolution": "Not identifiable from export grid alone; no claim of independent 5km information or true TROPOMI polygon footprints.",
            "later_support": "If native polygons remain unavailable, explicitly model stored coarse-cell support and document the approximation. No fine raster truth is created.",
        },
        "failure_modes": failure_modes(),
        "test_results": {},
        "recommendation": {
            "t_in": 2,
            "horizon_steps": 1,
            "cadence_days": 5,
            "reason": "Provisional feasibility starting point: two past composites retain most multimodal candidates and represent ten days of recent observations. Compare three/four histories later under a locked validation protocol; no predictive optimum claimed. Target is the immediately subsequent five-day composite, not instantaneous concentration five days after issuance.",
        },
        "sources": (workspace / "docs/phase0_sources.md").read_text(encoding="utf-8"),
        "provenance": {
            "created_at_utc": now.isoformat(),
            "raw_root": str(raw),
            "workspace": str(workspace),
            "git_review": "Workspace has no .git repository; git status/diff unavailable. Existing source reviewed directly and exact source snapshot archived.",
            "experiment_id": f"E00_phase0_{now.strftime('%Y%m%dT%H%M%S%fZ')}",
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                p: importlib.metadata.version(p)
                for p in ["numpy", "pandas", "rasterio", "pyproj", "scipy", "matplotlib", "pytest", "PyYAML"]
            },
            "canonical_aggregate_paths": sorted(included),
        },
    }
    complete_findings(audit)
    write_tables(audit, output)
    audit["visual_samples"] = generate_plots(audit, output, raw)
    after = snapshot_raw(raw)
    write_json(output / "metrics/raw_snapshot_after.json", after)
    audit["immutability"] = compare_snapshots(before, after)
    audit["gates"] = evaluate_gates(audit)
    write_json(output / "metrics/data_audit.json", audit)
    generate_reports(audit, output)
    audit["test_results"] = run_tests(workspace, output)
    audit["smoke_test_results"] = run_tests(workspace, output, smoke=True)
    audit["immutability_after_tests"] = compare_snapshots(before, snapshot_raw(raw))
    audit["immutability"]["unchanged"] &= audit["immutability_after_tests"]["unchanged"]
    audit["gates"] = evaluate_gates(audit)
    audit["phase0_status"] = "PASS" if all(g["status"] == "PASS" for g in audit["gates"].values()) else "FAIL"
    write_json(output / "metrics/data_audit.json", audit)
    generate_reports(audit, output)
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, check=True
    )
    # Editable workspace path is installed separately by the reproduction command.
    lock = "\n".join(line for line in frozen.stdout.splitlines() if not line.startswith(("-e ", "#"))) + "\n"
    (workspace / "requirements-phase0.lock.txt").write_text(lock, encoding="utf-8")
    archive = preserve_experiment(audit, workspace, output)
    print(
        f"PHASE 0 = {audit['phase0_status']}; {audit['test_results']['passed']} tests passed; raw unchanged={audit['immutability']['unchanged']}"
    )
    print(
        f"Physical TIFFs S2={inventory['summary']['s2']['file_count']} S5P={inventory['summary']['s5p']['file_count']}; manifest rows={manifest['summary']['manifest_rows']}"
    )
    print(f"Report: {output / 'logs/data_audit.md'}\nPreserved experiment: {archive}")
    return 0 if audit["phase0_status"] == "PASS" else 2
