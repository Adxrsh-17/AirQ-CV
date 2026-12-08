"""Cross-check retained audit evidence independently of gate labels."""

from collections import Counter
from datetime import date, timedelta


def verify_evidence(audit):
    errors = []
    rasters = audit["geo"]["rasters"]
    numeric = audit["numeric"]
    scenes = numeric["scene_counts"]
    expected = sum(r.get("band_count", 0) for r in rasters if r.get("metadata_valid"))
    if not numeric["read_failures"] and len(scenes) != expected:
        errors.append("Numeric per-scene band records do not cover every raster band")
    for summary in numeric["channels"]:
        members = [
            r
            for r in scenes
            if r["family"] == summary["family"]
            and r["band"] == summary["band"]
            and r["included_in_archive_statistics"]
        ]
        for field in ["total", "valid", "invalid", "zero", "negative", "nodata"]:
            if sum(r[field] for r in members) != summary[field]:
                errors.append(f"{summary['family']} band {summary['band']}: {field} aggregate mismatch")
        hist = numeric["histograms"].get(f"{summary['family']}_{summary['band']}", {})
        if summary["valid"] and any(
            sum(hist[k]) != summary["valid"] for k in ["linear_counts", "signed_log_counts"]
        ):
            errors.append("Histogram count mismatch")
    # Independent timestamp-set enumeration, without calling the production builder.
    rows = [r for r in audit["manifest"]["rows"] if r["manifest_valid"]]
    paired = {date.fromisoformat(r["date"]) for r in rows if r["s2_exists"] and r["s5p_exists"]}
    s5p = {date.fromisoformat(r["date"]) for r in rows if r["s5p_exists"]}
    sequence_records = Counter((s["T_in"], s["pool"]) for s in audit["temporal"]["sequence_indices"])
    if not numeric["read_failures"] and all(s["valid"] > 0 for s in scenes):
        for count in audit["temporal"]["sequence_counts"]:
            length, step = count["T_in"], count["cadence_days"]
            for pool, history, targets in [
                ("multimodal", paired, s5p),
                ("s5p_only", s5p, s5p),
                ("all_paired_comparator", paired, paired),
            ]:
                independent = sum(
                    all(target - timedelta(days=step * i) in history for i in range(1, length + 1))
                    for target in targets
                )
                if independent != count[pool] or sequence_records[length, pool] != count[pool]:
                    errors.append(f"Temporal pool count mismatch: {pool} T={length}")
    if numeric["read_failures"]:
        errors.append("One or more raw rasters could not be fully decoded")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "checks": [
            "every decoded raster band represented",
            "aggregates exclude aliases and equal scene sums",
            "histogram totals equal valid counts",
            "independent date-set sequence enumeration",
        ],
    }
