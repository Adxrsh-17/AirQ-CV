"""Offline validation of generated Sentinel-2 pilot artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import rasterio
from .pipeline import OUTPUT_NAMES


def validate_export(folder: Path) -> dict:
    manifest = json.loads((folder / "s2_manifest.json").read_text(encoding="utf-8"))
    hashes = json.loads((folder / "checksums.sha256.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    for name, expected in hashes.items():
        p = folder / name
        if not p.is_file():
            errors.append(f"Missing output: {name}")
            continue
        observed = hashlib.sha256(p.read_bytes()).hexdigest()
        if observed != expected:
            errors.append(f"Checksum mismatch: {name}")
    datasets = {}
    for key, file in manifest.get("outputs", {}).items():
        if not (folder/file).exists():
            errors.append(f"Missing raster: {file}")
            continue
        with rasterio.open(folder/file) as src:
            datasets[key] = {"count": src.count, "shape": (src.height, src.width),
                             "transform": src.transform, "crs": str(src.crs),
                             "arr": src.read(), "descriptions": src.descriptions}
    if len(datasets) != 6:
        errors.append("Expected six raster outputs")
    else:
        ref = datasets["values"]
        g = manifest["grid"]
        if (ref["shape"] != (g["height"], g["width"]) or ref["crs"] != g["crs"]):
            errors.append("Raster CRS/dimensions do not match recorded grid")
        if any(abs(a-b) > 1e-7 for a,b in zip(list(ref["transform"])[:6], g["transform"])):
            errors.append("Raster affine differs from manifest")
        if ref["count"] != len(OUTPUT_NAMES) or ref["descriptions"] != OUTPUT_NAMES:
            errors.append("Wrong spectral band ordering/descriptions")
        for key, ds in datasets.items():
            if ds["shape"] != ref["shape"] or ds["crs"] != ref["crs"] or ds["transform"] != ref["transform"]:
                errors.append(f"Grid mismatch for {key}")
        val, cnt = ref["arr"], datasets["valid_samples"]["arr"]
        if np.any((cnt == 0) & np.isfinite(val)):
            errors.append("Missing pixels with finite reflectance/index values")
        if np.any((cnt > 0) & ~np.isfinite(val)):
            errors.append("Observed pixels with missing reflectance/index values")
        fraction = datasets["clear_fraction"]["arr"]
        if np.any(np.isfinite(fraction) & ((fraction < 0) | (fraction > 1))):
            errors.append("SCL clear fraction outside [0,1]")
        scenes = datasets["scene_count"]["arr"]
        if np.any(scenes > len(manifest["source_items"])):
            errors.append("scene_count exceeds input scene count")
        clear = datasets["clear_samples"]["arr"]
        covered = datasets["covered_samples"]["arr"]
        if np.any(clear > covered):
            errors.append("Clear pixel count exceeds SCL coverage")
        expected_fraction = np.full_like(fraction, np.nan)
        np.divide(clear, covered, out=expected_fraction, where=(covered > 0))
        if not np.allclose(fraction, expected_fraction, equal_nan=True, rtol=1e-5):
            errors.append("Clear fraction inconsistent with counts")
        for b, name in enumerate(OUTPUT_NAMES[9:], start=9):
            z = val[b]
            if np.any(np.isfinite(z) & (np.abs(z) > 1 + 1e-6)):
                errors.append(f"Spectral index {name} out of [-1,1]")
    return {"ok": not errors, "errors": errors,
            "status": manifest.get("status"),
            "processed_scenes": len(manifest.get("source_items", [])),
            "observed_pixels": manifest.get("summary", {}).get("spectrally_covered_target_pixels")}
