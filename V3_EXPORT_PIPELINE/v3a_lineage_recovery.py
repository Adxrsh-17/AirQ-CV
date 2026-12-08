"""Resolve the measured noncontributing duplicates in one sealed V3A row."""

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import time

import numpy as np

from .contract import ROOT, digest, read_json, utc, write_json, z
from .remote import S5P_PROPERTIES, initialize, inventory, rectangle
from .v3a import PROJECT, export_row
from .v3a_dataset import atomic
from .v3a_multiyear import RUN, TAG, additional_checks, execution_lock, preflight
from .verify import verify_product


SLOT = "s5p/2019-12-12/SO2"
ORBIT = 11246
AUDIT = RUN/"orbit_11246_followup"
RULE = "exclude_both_only_with_measured_zero_accepted_domain_support"


def verify_zero_support(file, fields, grid, checksum):
    if digest(file) != checksum:
        raise ValueError("Single-orbit comparison checksum changed")
    shape = (len(fields), *grid.shape)
    with np.load(file, allow_pickle=False) as arrays:
        if any(arrays[key].shape != shape for key in ("values","valid","contributor_count")):
            raise ValueError("Unexpected comparison shape")
        if (arrays["valid"].any() or arrays["contributor_count"].any()
                or not np.isnan(arrays["values"]).all()):
            raise ValueError("The exclusion rule requires zero accepted contribution to all V3 fields")


def load_evidence(row, grid, config):
    comparison = read_json(AUDIT/"raster_comparison.json")
    inventory_file = AUDIT/"live_candidate_inventory.json"
    source = read_json(inventory_file)
    if (source["slot"] != row or comparison["slot"] != row or comparison["grid"] != grid.metadata()
            or not comparison["exact_domain_equivalence"] or comparison["candidate_inventory_sha256"] != digest(inventory_file)
            or source["source_plan_sha256"] != digest(RUN/"plan.json")):
        raise ValueError("The raster comparison does not belong to this sealed slot")
    candidates = source["candidates"]
    aliases = [x["properties"] for x in candidates if x["properties"].get("ORBIT")==ORBIT]
    proofs = comparison["source_receipts"]
    if len(aliases)!=2 or len(proofs)!=2 or [r["source"] for r in proofs] != aliases:
        raise ValueError("Comparison does not cover exactly the two duplicate assets")
    fields = ["column","accepted_area_fraction",*config["s5p"]["SO2"]["diagnostics"]]
    for source_row, proof in zip(aliases, proofs, strict=True):
        index = source_row["system:index"]
        expected_asset = f"{config['s5p']['SO2']['collection']}/{index}"
        if proof["fields"] != fields or proof["asset"] != expected_asset:
            raise ValueError("Comparison product or field order differs from the V3 recipe")
        verify_zero_support(AUDIT/f"{index}.npz", fields, grid, proof["arrays_sha256"])
    excluded = [r["system:index"] for r in aliases]
    effective = [r for r in candidates if r["properties"]["system:index"] not in excluded]
    proof = dict(rule=RULE, excluded_indices=excluded, full_inventory_sha256=digest(inventory_file),
                 comparison_sha256=digest(AUDIT/"raster_comparison.json"),
                 source_support_sha256={x["asset"]:x["arrays_sha256"] for x in proofs},
                 effective_candidate_count=len(effective), original_candidate_count=len(candidates))
    return candidates, effective, proof


class FilteredCollections:
    def __init__(self, ee, collection, exclude):
        self.ee, self.collection, self.exclude = ee, collection, exclude
        self.fromImages = ee.ImageCollection.fromImages

    def __call__(self, name):
        images = self.ee.ImageCollection(name)
        if name==self.collection:
            return images.filter(self.ee.Filter.inList("system:index",self.exclude).Not())
        return images


class EvidenceBoundEarth:
    def __init__(self, ee, collection, excluded):
        self.ee=ee
        self.ImageCollection=FilteredCollections(ee,collection,excluded)

    def __getattr__(self,name):
        return getattr(self.ee,name)


def verify_resolution(plan, cfg, grid, domain, row):
    _, effective, proof = load_evidence(row,grid,cfg)
    verified = verify_product(RUN,row,cfg,grid,domain)
    record = read_json(RUN/SLOT/"record.json")
    if record["raw_candidate_inventory"]!=effective or record.get("source_lineage_resolution")!=proof:
        raise ValueError("Published interval differs from the sealed noncontributing-orbit evidence")
    additional_checks(RUN,row,verified,plan)
    return verified


def repair():
    plan,cfg,boundary,grid,domain=preflight()
    row=next(r for r in plan["planned"] if r["directory"]==SLOT)
    with execution_lock():
        if (RUN/SLOT/"record.json").is_file():
            return verify_resolution(plan,cfg,grid,domain,row)
        full, effective, proof=load_evidence(row,grid,cfg)
        ee=initialize(PROJECT)
        ee.data.setMaxRetries(0)
        ee.data.setDeadline(120_000)
        ee.data.setWorkloadTag(TAG)
        collection=cfg["s5p"]["SO2"]["collection"]
        start,end=utc(row["start"]),utc(row["end"])
        live=inventory(ee,collection,rectangle(ee,grid),start,end,
                       cfg["max_s5p_sources_per_product_window"],S5P_PROPERTIES)
        if live!=full:
            raise ValueError("Live source inventory changed after the zero-support comparison")

        def record_evidence(stage, item, check):
            additional_checks(stage,item,check,plan)
            file=stage/item["directory"]/"record.json"
            receipt=read_json(file)
            if receipt["raw_candidate_inventory"]!=effective:
                raise ValueError("Rendered inventory differs from the audited candidate exclusion")
            receipt["source_lineage_resolution"]=proof
            atomic(file,json.dumps(receipt,indent=2,allow_nan=False)+"\n")

        clock=datetime.now(UTC)
        started=time.perf_counter()
        recovered=export_row(EvidenceBoundEarth(ee,collection,proof["excluded_indices"]),RUN,cfg,boundary,
                             grid,domain,row,workload=TAG,check_extra=record_evidence)
        write_json(RUN/f"execution_{clock:%Y%m%dT%H%M%S%f}.json",dict(start_utc=z(clock),
            end_utc=z(datetime.now(UTC)),wall_seconds=time.perf_counter()-started,workers=1,workload_tag=TAG,
            outcome=recovered,directory=SLOT,resolution_rule=RULE))
        if recovered!="MEASURED":
            raise ValueError(f"Bounded source recovery failed with {recovered}")
        result=verify_resolution(plan,cfg,grid,domain,row)
        atomic(AUDIT/"resolution.json",json.dumps(dict(status="MEASURED",directory=SLOT,
            source_plan_sha256=digest(RUN/"plan.json"),record_sha256=digest(RUN/SLOT/"record.json"),
            lineage=proof,verified=result),indent=2))
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    if args.verify_only:
        plan,cfg,_,grid,domain=preflight()
        row=next(r for r in plan["planned"] if r["directory"]==SLOT)
        result=verify_resolution(plan,cfg,grid,domain,row)
    else:
        result=repair()
    print(json.dumps(result,indent=2))
