"""Evidence-bound predictor recovery. The registered inventory and complete roster check stay sealed."""

import argparse
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from . import single_analyst_retrospective as study
from .contract import digest, ee_time, read_json, utc, validate_remote_records
from .final_forecast import write_arrays
from .independent_plan import ee_ingest
from .independent_workflow import PinnedProvider, mutex, source_inventory, verify_versions
from .prospective_confirmation import save_once
from .remote import (PROPERTIES, S5P_PROPERTIES, area_fraction, decode, download, finite, initialize, pack,
                     rectangle, reduce)
from .v3a import EarthView, export_row
from .v3a_lineage_recovery import verify_zero_support
from .verify import verify_product

MISMATCH = "Contributor roster or pinned version differs from the metadata freeze"
RASTER_MISMATCH = "Full pinned raster differs from the preserved raster for "
TAG = "airq-pinned-zero-support"


def roster(record):
    return {row["asset_id"]:row["properties"]["system:version"] for row in record["source_records"]}


def omitted_pins(expected,actual):
    if not actual or any(k not in expected or expected[k]!=v for k,v in actual.items()):
        raise ValueError("Roster is not an exact-version subset of the frozen predictor")
    omitted={k:v for k,v in expected.items() if k not in actual}
    if not omitted:
        raise ValueError("No missing pinned assets to recover")
    return omitted


def exact_arrays(first,second):
    with np.load(first,allow_pickle=False) as a, np.load(second,allow_pickle=False) as b:
        if set(a.files)!=set(b.files):
            raise ValueError("Restored composite schema differs")
        for key in a.files:
            x,y=a[key],b[key]
            if (x.dtype,x.shape)!=(y.dtype,y.shape) or x.tobytes()!=y.tobytes():
                raise ValueError(f"{RASTER_MISMATCH}{key}")


def source_fields(row,cfg):
    return ["column","accepted_area_fraction",*cfg["s5p"][row["product"]]["diagnostics"]]


def describe_source(ee,img,row,grid):
    group=ee.ImageCollection.fromImages([img])
    region=rectangle(ee,grid)
    return ee.Dictionary(dict(properties=img.toDictionary([*PROPERTIES,*S5P_PROPERTIES]),
        date_count=group.filterDate(row["start"],row["end"]).size(),
        in_bounds_count=group.filterBounds(region).size(),intersects=img.geometry(1).intersects(region,1)))


def solo_graph(ee,img,row,cfg,grid):
    policy=cfg["s5p"][row["product"]]
    projection=ee.Projection(grid.ee_crs,list(grid.transform))
    column=finite(img.select(policy["band"])).rename("column")
    coverage=area_fraction(ee,column,projection)
    accepted=coverage.gte(cfg["minimum_orbit_coverage"])
    parts=[reduce(ee,column,projection,ee.Reducer.mean()).updateMask(accepted),
           coverage.rename("accepted_area_fraction").updateMask(accepted)]
    for band in policy["diagnostics"]:
        value=finite(img.select(band)).updateMask(column.mask())
        parts.append(reduce(ee,value,projection,ee.Reducer.mean()).updateMask(accepted))
    return pack(ee,[ee.Image.cat(*parts)],source_fields(row,cfg),projection)


def publish_proof(folder,row,asset,version,entry,fields,grid,domain,values,meta,transport,elapsed,*,group=None):
    data=decode(values,fields,domain,1,1)
    arrays=folder/"solo.npz"
    write_arrays(arrays,data)
    extras=dict(group_transport=group) if group else {}
    save_once(folder/"receipt.json",dict(row=row,asset=asset,version=version,unchanged_release_cutoff=entry["ready_at_utc"],
         fields=fields,grid=grid.metadata(),domain_cells=int(domain.sum()),metadata=meta,
         arrays_sha256=digest(arrays),response_sha256=transport["sha256"],transport_bytes=transport["bytes"],
         elapsed_seconds=elapsed,valid_support_cells={f:int(v.sum()) for f,v in zip(fields,data["valid"],strict=True)},**extras))


def prove_source(ee,row,asset,version,entry,cfg,grid,domain,folder,*,disjoint=True):
    path=folder/"receipt.json"
    arrays=folder/"solo.npz"
    fields=source_fields(row,cfg)
    if not path.is_file():
        t=perf_counter()
        img=ee.Image(asset,version)
        meta=describe_source(ee,img,row,grid).getInfo()
        validate_probe(meta,row,asset,version,entry,cfg,disjoint=disjoint)
        view=EarthView(ee,TAG)
        values,sha=download(view,solo_graph(ee,img,row,cfg,grid),fields,grid)
        publish_proof(folder,row,asset,version,entry,fields,grid,domain,values,meta,
                      dict(sha256=sha,bytes=view.data.bytes),perf_counter()-t)
    proof=read_json(path)
    if (proof["row"],proof["asset"],proof["version"],proof["unchanged_release_cutoff"],proof["fields"],
            proof["grid"],proof["domain_cells"])!=(row,asset,version,entry["ready_at_utc"],fields,grid.metadata(),int(domain.sum())):
        raise ValueError("Solo evidence does not match the pinned predictor")
    validate_probe(proof["metadata"],row,asset,version,entry,cfg,disjoint=disjoint)
    verify_zero_support(arrays,fields,grid,proof["arrays_sha256"])
    if proof.get("group_transport"):
        grouped=folder.parent/proof["group_transport"]["file"]
        if digest(grouped)!=proof["group_transport"]["sha256"] or read_json(grouped)["assets"].get(asset)!=version:
            raise ValueError("Batched solo transport receipt changed")
    return path


def group_payload(values,count,fields,shape,index):
    return values.reshape(3,count,fields,*shape)[:,index].reshape(3*fields,*shape)


def prove_batch(ee,row,pins,entry,cfg,grid,domain,audit,*,disjoint=True):
    """One transport for independent per-pin reducer graphs. Never aggregate pins in this proof."""
    t=perf_counter()
    images=[ee.Image(asset,version) for asset,version in pins]
    metadata=ee.List([describe_source(ee,img,row,grid) for img in images]).getInfo()
    fields=source_fields(row,cfg)
    field_sets=[[f"p{i}_{f}" for f in fields] for i in range(len(pins))]
    frames=[]
    for (asset,version),meta,img,names in zip(pins,metadata,images,field_sets,strict=True):
        validate_probe(meta,row,asset,version,entry,cfg,disjoint=disjoint)
        frames.append(solo_graph(ee,img,row,cfg,grid).rename([*names,*[f"{n}_count" for n in names],
                                                                  *[f"{n}_valid" for n in names]]))
    view=EarthView(ee,TAG)
    values,sha=download(view,ee.Image.cat(*frames),[n for names in field_sets for n in names],grid)
    receipt=audit/f"solo_group_{uuid4().hex}.json"
    save_once(receipt,dict(assets=dict(pins),response_sha256=sha,transport_bytes=view.data.bytes,
                           elapsed_seconds=perf_counter()-t))
    group=dict(file=receipt.name,sha256=digest(receipt))
    for i,((asset,version),meta) in enumerate(zip(pins,metadata,strict=True)):
        publish_proof(audit/asset.rsplit("/",1)[1],row,asset,version,entry,fields,grid,domain,
                      group_payload(values,len(pins),len(fields),grid.shape,i),meta,
                      dict(sha256=sha,bytes=0),0,group=group)


def validate_probe(meta,row,asset,version,entry,cfg,*,disjoint=True):
    policy=cfg["s5p"][row["product"]]
    sources=validate_remote_records([{"properties":meta["properties"]}],policy["collection"],
        utc(row["start"]),utc(row["end"]),limit=1,key=lambda p:p.get("ORBIT"),time_rule="whole_orbit")
    intersects=meta["intersects"]
    if (len(sources)!=1 or sources[0]["asset_id"]!=asset or meta["properties"]["system:version"]!=version or
            meta["date_count"]!=1 or not isinstance(intersects,bool) or meta["in_bounds_count"]!=int(intersects) or
            (disjoint and intersects)):
        raise ValueError("Pinned identity, date or footprint proof failed")
    ingest=ee_ingest(version)
    processing=ee_time(meta["properties"]["L3_PROCESSING_TIME"])
    if not utc(sources[0]["sensing_end_utc"])<=processing<=ingest<=utc(entry["ready_at_utc"]):
        raise ValueError("Pinned source clock exceeds its unchanged release cutoff")


class IncludeProvenZero:
    """Restore separately verified zero-support pins after the original spatial selector."""

    def __init__(self,provider,omitted,*,preserve_active_prefix=False):
        self.provider=provider
        self.omitted=[provider.Image(asset) for asset in omitted]
        self.ImageCollection=self
        self.fromImages=provider.ImageCollection.fromImages
        self.preserve_active_prefix=preserve_active_prefix

    def __getattr__(self,name):
        return getattr(self.provider,name)

    def __call__(self,name):
        return RestoreAfterBounds(self.provider.ImageCollection(name),self.omitted,self.fromImages,
                                  len(self.provider.Image.versions),self.preserve_active_prefix)


class RestoreAfterBounds:
    def __init__(self,collection,omitted,from_images,limit,preserve_active_prefix):
        self.collection=collection
        self.omitted=omitted
        self.from_images=from_images
        self.limit=limit
        self.preserve_active_prefix=preserve_active_prefix

    def filterBounds(self,region):
        # List concatenation retains the original system:index on every pinned image.
        selected=self.collection.filterBounds(region)
        if self.preserve_active_prefix:
            return ActivePrefix(selected,self.from_images(self.omitted))
        selected=selected.toList(self.limit)
        return self.from_images(selected.cat(self.omitted))


class ActivePrefix:
    """Apply the original ordering to active images, followed by sorted proven zero images."""

    def __init__(self,active,zero):
        self.active=active
        self.zero=zero

    def filterDate(self,start,end):
        return ActivePrefix(self.active.filterDate(start,end),self.zero.filterDate(start,end))

    def sort(self,key):
        return ActivePrefix(self.active.sort(key),self.zero.sort(key))

    def toList(self,limit):
        return self.active.toList(limit).cat(self.zero.toList(limit)).slice(0,limit)


def failed_render(work,row,complete):
    key=row["directory"]
    attempts=sorted((work/"attempts"/key).glob("*.result.json"))
    if not attempts:
        return None
    errors=[read_json(file).get("error","") for file in attempts]
    repeat=errors[-1].startswith(RASTER_MISMATCH) and errors.count(MISMATCH)==1 and sum(
        error.startswith(RASTER_MISMATCH) for error in errors)==1
    if errors[-1]!=MISMATCH and not repeat:
        return None
    stages=sorted((work/"staging").glob(f"*/{key}/record.json"))
    if repeat:
        full=[path for path in stages if roster(read_json(path))==complete]
        partial=[path for path in stages if path not in full]
        if len(full)!=1 or len(partial)!=1:
            raise ValueError(f"Cannot identify the two withheld renders for {key}")
        stage=partial[0]
        rejected=dict(record=full[0],failure=attempts[-1])
    else:
        if len(stages)!=1:
            raise ValueError(f"Exactly one withheld roster render is required for {key}")
        stage=stages[0]
        rejected=None
    for _ in Path(key).parts:
        stage=stage.parent
    return stage.parent, attempts[errors.index(MISMATCH)], rejected


def recover(ee,work,row,entry,cfg,boundary,grid,domain,prior,config_hash,*,check_support=None):
    stage,failure,rejected=prior
    key=row["directory"]
    old=stage/key/"record.json"
    checked=verify_product(stage,row,cfg,grid,domain)
    if checked["n_valid_cells"]<=0 and check_support is None:
        raise ValueError("The withheld composite has no eligible observations")
    complete=entry["sources"]
    effective=roster(read_json(old))
    omitted=omitted_pins(complete,effective)
    audit=work.parent/"lineage_recovery"/key
    pending=[pair for pair in omitted.items() if not (audit/pair[0].rsplit("/",1)[1]/"receipt.json").is_file()]
    for offset in range(0,len(pending),8):
        batch=pending[offset:offset+8]
        if len(batch)>1:
            try:
                prove_batch(ee,row,batch,entry,cfg,grid,domain,audit)
            except ee.EEException as error:
                print(f"Solo transport grouping unavailable for {key}; reverting to independent reads: {type(error).__name__}",
                      flush=True)
    evidence={}
    for asset,version in omitted.items():
        proof=prove_source(ee,row,asset,version,entry,cfg,grid,domain,audit/asset.rsplit("/",1)[1])
        evidence[asset]=dict(receipt=proof.relative_to(work.parent).as_posix(),sha256=digest(proof))
    amendment=audit/"amendment.json"

    def check_extra(parent,item,result):
        output=parent/key/"record.json"
        restored=read_json(output)
        verify_versions(restored,complete)
        exact_arrays(stage/key/"arrays.npz",parent/key/"arrays.npz")
        if check_support is not None:
            check_support(parent,item,result)
        seal=dict(rule="restore_all_pinned_sources_only_after_independent_zero_support_and_byte_equivalence",
                  config_sha256=config_hash,row=item,unchanged_release_cutoff=entry["ready_at_utc"],
                  full_pinned_roster=complete,withheld_render_roster=effective,zero_support_evidence=evidence,
                  failure_receipt=failure.relative_to(work.parent).as_posix(),failure_receipt_sha256=digest(failure),
                  withheld_record=old.relative_to(work.parent).as_posix(),withheld_record_sha256=digest(old),
                  withheld_payload_sha256=digest(stage/key/"arrays.npz"),
                  restored_payload_sha256=restored["arrays_sha256"],exact_domain_equivalence=True)
        if rejected:
            seal["active_prefix_retry"]=dict(order="original_active_order_then_proven_zero_sources",
                rejected_render={kind:dict(path=path.relative_to(work.parent).as_posix(),sha256=digest(path))
                    for kind,path in {**rejected,"payload":rejected["record"].parent/"arrays.npz"}.items()})
        save_once(amendment,seal)
        from .v3e_source import save
        restored["source_lineage_amendment"]=dict(path=amendment.relative_to(work.parent).as_posix(),
                                                   sha256=digest(amendment))
        save(output,restored)

    provider=IncludeProvenZero(PinnedProvider(ee,complete),omitted,preserve_active_prefix=rejected is not None)
    return export_row(provider,work,cfg,boundary,grid,domain,row,workload=TAG,check_extra=check_extra)


def verify_recovery(work,row,entry,cfg,grid,domain,config_hash,*,allow_empty=False):
    record=read_json(work/row["directory"]/"record.json")
    result=verify_product(work,row,cfg,grid,domain)
    verify_versions(record,entry["sources"])
    if result["n_valid_cells"]<=0 and not allow_empty:
        raise ValueError("Recovered row has no eligible observations")
    if "source_lineage_amendment" not in record:
        return result
    ref=record["source_lineage_amendment"]
    amendment=work.parent/ref["path"]
    proof=read_json(amendment)
    subset=omitted_pins(entry["sources"],proof["withheld_render_roster"])
    if (digest(amendment)!=ref["sha256"] or proof["row"]!=row or proof["config_sha256"]!=config_hash or
            proof["full_pinned_roster"]!=entry["sources"] or proof["unchanged_release_cutoff"]!=entry["ready_at_utc"] or
            proof["exact_domain_equivalence"] is not True or set(proof["zero_support_evidence"])!=set(subset) or
            record["arrays_sha256"]!=proof["restored_payload_sha256"]):
        raise ValueError("Append-only lineage amendment drift")
    old=work.parent/proof["withheld_record"]
    if (digest(old)!=proof["withheld_record_sha256"] or
            digest(work.parent/proof["failure_receipt"])!=proof["failure_receipt_sha256"] or
            digest(old.parent/"arrays.npz")!=proof["withheld_payload_sha256"]):
        raise ValueError("Original failure evidence changed")
    exact_arrays(old.parent/"arrays.npz",work/row["directory"]/"arrays.npz")
    if retry:=proof.get("active_prefix_retry"):
        for rejected in retry["rejected_render"].values():
            if digest(work.parent/rejected["path"])!=rejected["sha256"]:
                raise ValueError("Original non-equivalent render evidence changed")
    for asset,details in proof["zero_support_evidence"].items():
        file=work.parent/details["receipt"]
        if digest(file)!=details["sha256"]:
            raise ValueError("Independent asset evidence changed")
        prove_source(None,row,asset,subset[asset],entry,cfg,grid,domain,file.parent)
    return result


def main(verify_only):
    spec,config,_,ledger,issues,rows,_=study.specification()
    study.require("predictor",config,spec["source_inventory_sha256"])
    run=study.frozen_runner.RUN
    if any((run/x).exists() for x in ("targets","evaluation","authorized_target.json")) or any(
            (study.ROOT/f"single_analyst_{x}.json").exists() for x in ("approved_target","target_access_started","result_seal")):
        raise PermissionError("Predictor recovery cannot run after target release")
    work=run/"predictor_inputs"
    _,_,_,base,cfg,boundary,grid,domain=study.baseline.frozen()
    with mutex(study.ROOT/"single_analyst_locks"),mutex(work):
        plan=study.read_json(work/"plan.json")
        if plan!={"independent_spec_sha256":config,"planned":rows}:
            raise ValueError("Predictor acquisition plan drift")
        count=0
        ee=None
        for row in rows:
            key=row["directory"]
            entry=source_inventory(ledger,row)
            if not study.frozen_runner.looks_released(row,entry,issues[-1]):
                raise ValueError(f"Predictor release clock differs for {key}")
            if not (work/key/"record.json").is_file():
                if verify_only:
                    raise ValueError(f"Predictor composite is missing: {key}")
                if ee is None:
                    ee=initialize(base["project"])
                    ee.data.setMaxRetries(0)
                prior=failed_render(work,row,entry["sources"])
                if prior is None:
                    def strict(parent,item,result):
                        verify_versions(read_json(parent/item["directory"]/"record.json"),entry["sources"])
                        if not result["n_valid_cells"]:
                            raise ValueError("A preregistered observation map has zero support")
                    status=export_row(PinnedProvider(ee,entry["sources"]),work,cfg,boundary,grid,domain,row,
                                      workload="airq-independent-sealed",check_extra=strict)
                    prior=failed_render(work,row,entry["sources"]) if status!="MEASURED" else None
                if prior is not None:
                    status=recover(ee,work,row,entry,cfg,boundary,grid,domain,prior,config)
                    if status!="MEASURED" and prior[2] is None:
                        retry=failed_render(work,row,entry["sources"])
                        if retry is not None and retry[2] is not None:
                            status=recover(ee,work,row,entry,cfg,boundary,grid,domain,retry,config)
                if status!="MEASURED":
                    raise RuntimeError(f"Predictor acquisition stopped on {key}: {status}")
            verify_recovery(work,row,entry,cfg,grid,domain,config)
            count+=1
            if count%15==0 or count==len(rows):
                print(f"Verified {count}/{len(rows)} predictor rows",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    main(parser.parse_args().verify_only)
