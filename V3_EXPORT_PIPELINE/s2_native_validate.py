"""Independently check a native optical tile and its saved granule results."""

import argparse
import json
from pathlib import Path

import numpy as np

from airq_s2_earthsearch.native import FIELDS, METHOD, NATIVE_BANDS

from .contract import ROOT, digest, read_json, utc
from .s2_native import preflight
from .verify import check_arrays


def validate_tile(pilot, tile):
    record = read_json(tile / "record.json")
    if "feature_schema_sha256" in record and record["feature_schema_sha256"] != digest(ROOT / "V3_FEATURE_SCHEMA.json"):
        raise ValueError("Optical feature schema checksum mismatch")
    row, col = record["parent_offset"]
    width, height = record["grid"]["width"], record["grid"]["height"]
    if record["method"] != METHOD:
        raise ValueError("Expected a bounded native-area tile")
    grid, domain, policy, start, end, _ = preflight(pilot,utc(record["issue"]),row,col,height,record["policy"],width=width)
    if (record["grid"] != grid.metadata() or record["fields"] != list(FIELDS) or
            set(record["units"]) != set(FIELDS) or set(record["units"].values()) != {"1"} or
            record["plan_sha256"] != digest(pilot/"plan.json") or
            record["arrays_sha256"] != digest(tile/"arrays.npz") or
            record["support_sha256"] != digest(tile/"support.npz") or
            start != utc(record["start"]) or end != utc(record["end"])):
        raise ValueError("Tile failed grid, provenance, timing or checksum checks")
    source_ids = [x["stac_id"] for x in record["sources"]]
    if len(set(source_ids)) != len(source_ids) or source_ids != record["selected"]:
        raise ValueError("Duplicate or inconsistent source ledger")
    means, supports = [], []
    for src in record["sources"]:
        acquired, made = utc(src["acquisition"]), utc(src["generation"])
        if not (start <= acquired < end and acquired <= made <= utc(record["issue"])):
            raise ValueError("A selected granule violates the issue-time policy")
        if set(src["assets"]) != {"SCL",*NATIVE_BANDS}:
            raise ValueError("Incomplete source asset lineage")
        file = tile / f"{src['stac_id']}.npz"
        if digest(file) != src["granule_sha256"]:
            raise ValueError("Granule output changed")
        with np.load(file,allow_pickle=False) as raw:
            a, support, clear, observed = (raw[k] for k in ("value","coverage","clear","observed"))
        assert np.all((support>=0)&(support<=1)) and np.all((clear>=0)&(clear<=observed)&(observed<=1))
        np.testing.assert_array_equal(np.isfinite(a[:6]), support[:6]>=policy["minimum_clear_cell_fraction"])
        for field, (x,y) in enumerate(((3,2),(4,3),(3,4)),6):
            denom = a[x] + a[y]
            independent = np.divide(a[x]-a[y],denom,out=np.full(domain.shape,np.nan,np.float32),
                                    where=np.isfinite(denom)&(np.abs(denom)>1e-8))
            np.testing.assert_array_equal(independent,a[field])
        means.append(a)
        supports.append(support)
    with np.load(tile / "arrays.npz",allow_pickle=False) as arrays, np.load(tile/"support.npz",allow_pickle=False) as support:
        candidate = int(bool(source_ids or record["excluded"]))
        values, valid, counts = check_arrays(arrays, domain.shape, domain, FIELDS, len(source_ids), candidate)
        np.testing.assert_array_equal(support["domain"],domain)
        np.testing.assert_array_equal(support["scene_ids"],np.asarray(source_ids,dtype=str))
        for idx in np.ndindex(values.shape):
            field_values = [a[idx] for a in means if np.isfinite(a[idx])]
            area_values = [s[idx] for a,s in zip(means,supports,strict=True) if np.isfinite(a[idx])]
            assert counts[idx] == len(field_values)
            if field_values:
                np.testing.assert_allclose(values[idx], np.mean(field_values,dtype=np.float64),rtol=1e-6)
                np.testing.assert_allclose(support["mean_accepted_area_fraction"][idx],np.mean(area_values,dtype=np.float64),rtol=1e-6)
            else:
                assert not valid[idx] and np.isnan(support["mean_accepted_area_fraction"][idx])
        return dict(ok=True, tile=str(tile), granules=len(source_ids),
                    fields=list(FIELDS), valid_cells=valid.sum(axis=(1,2)).tolist(),
                    min_contributors=int(counts[valid].min()) if valid.any() else 0,
                    max_contributors=int(counts.max()), statewide_complete=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(validate_tile(args.pilot,args.out),indent=2))
