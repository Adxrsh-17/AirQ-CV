"""Offline integrity and reproducibility receipt for the authorized predictor replay."""

from collections import Counter
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import single_analyst_lineage_recovery as recovery
from . import single_analyst_retrospective as study
from .contract import PRODUCTS, digest, read_json, utc, z
from .independent_workflow import overlap_check, source_inventory
from .prospective_confirmation import save_once
from .v3a_residual import verify_seals


def check_arrays(path,expected):
    with np.load(path,allow_pickle=False) as archive:
        if set(archive.files)!=set(expected):
            raise ValueError(f"Stored forecast schema differs in {path.name}")
        for key,value in expected.items():
            stored=archive[key]
            if (stored.dtype,stored.shape)!=(value.dtype,value.shape) or stored.tobytes()!=value.tobytes():
                raise ValueError(f"Recomputed forecast differs in {path.name}/{key}")


def main():
    started=perf_counter()
    spec,checksum,_,ledger,issues,predictors,targets=study.specification()
    study.require("predictor",checksum,spec["source_inventory_sha256"])
    run=study.frozen_runner.RUN
    root=study.ROOT
    if any((run/p).exists() for p in ("targets","evaluation","authorized_target.json")) or any(
            (root/f"single_analyst_{x}.json").exists() for x in ("approved_target","target_access_started","result_seal")):
        raise PermissionError("The execution verifier is scoped to the predictor role before target release")
    model,bundle,protected,_,cfg,_,grid,domain=study.baseline.frozen()
    prior=read_json(root/"predictor_execution_verification.json")
    pred=run/"predictions"
    work=run/"predictor_inputs"
    seals=study.sealed_predictor_stage(checksum,issues)
    output=read_json(root/"single_analyst_forecast_seal.json")
    if output!=dict(config_sha256=checksum,**seals,independently_blinded=False):
        raise ValueError("Predictor stage receipt differs from the actual seal")
    overlap=overlap_check(issues,predictors,targets,ledger,seals["prediction_index_sha256"],run)
    if overlap!=seals["causal_overlap_sha256"]:
        raise ValueError("Causal overlap recomputation failed")
    index=read_json(pred/"prediction_index.json")
    items,source_hashes,amendments=[],{},{}
    verified_bytes=verified_storage=0
    by_product=Counter()
    projection_checks={p:Counter() for p in PRODUCTS}
    for row in predictors:
        key=row["directory"]
        pin=source_inventory(ledger,row)
        recovery.verify_recovery(work,row,pin,cfg,grid,domain,checksum)
        if not study.frozen_runner.looks_released(row,pin,issues[-1]):
            raise ValueError(f"Release cutoff differs for {key}")
        folder=work/key
        record=folder/"record.json"
        metadata=read_json(record)
        source_hashes[key]=digest(record)
        array_path=folder/"arrays.npz"
        if key in prior["record_hashes"] and prior["record_hashes"][key]!=dict(
                record_sha256=source_hashes[key],arrays_sha256=digest(array_path)):
            raise ValueError("A previously verified input changed during recovery")
        if "source_lineage_amendment" in metadata:
            amendments[key]=metadata["source_lineage_amendment"]
        by_product[row["product"]]+=1
        with np.load(array_path,allow_pickle=False) as arrays:
            val=arrays["values"][0]
        valid=val[domain]
        finite=np.isfinite(valid)
        projection_checks[row["product"]].update(valid=int(finite.sum()),missing=int((~finite).sum()),
            negative=int((valid<0).sum()),zero=int((valid==0).sum()))
        items.append((utc(pin["ready_at_utc"]),int(utc(row["start"]).timestamp())//86400,PRODUCTS.index(row["product"]),val))
        verified_bytes+=metadata["transport_bytes"]
        verified_storage+=array_path.stat().st_size
    if source_hashes!=index["receipts"]:
        raise ValueError("Forecast index does not bind every verified predictor")
    if not prior["record_hashes"].keys()<=source_hashes.keys():
        raise ValueError("The original verified predictor set was not preserved")
    replay=study.frozen_runner.RetrospectiveMaps(model)
    recomputed=0
    with threadpool_limits(limits=2):
        for item in study.frozen_runner.replay_states(issues,items,(len(PRODUCTS),*domain.shape)):
            path=pred/item.time.date().isoformat()
            check_arrays(path/"inputs.npz",dict(history=item.history,ages=item.ages,released=item.released))
            check_arrays(path/"maps.npz",replay.predict(item,True))
            recomputed+=1
    if recomputed!=len(issues):
        raise ValueError("Forecast reproduction did not cover the full cohort")
    verify_seals(protected)
    receipts=[read_json(p) for p in (work/"attempts").rglob("*.result.json")]
    withheld=[read_json(p) for p in (work/"staging").glob("*/s5p/*/*/record.json")]
    solo=[read_json(p) for p in (run/"lineage_recovery").glob("s5p/*/*/*/receipt.json")]
    grouped=[read_json(p) for p in (run/"lineage_recovery").rglob("solo_group_*.json")]
    first_diag=read_json(root/"predictor_noncontributing_orbit_diagnostic.json")
    diagnostic_bytes=sum(d["transport_bytes"] for d in [*solo,*grouped,first_diag])
    diagnostic_seconds=sum(d["elapsed_seconds"] for d in [*solo,*grouped,first_diag])
    report=dict(study="SINGLE_ANALYST_RETROSPECTIVE",status="PREDICTOR_REPLAY_COMPLETE_AWAITING_TARGET_AUTHORIZATION",
        independently_blinded=False,operational_confirmation=False,config_sha256=checksum,
        inventory_sha256=spec["source_inventory_sha256"],prospective_protocol_sha256=bundle["protocol_sha256"],
        **seals,verified_predictors=len(source_hashes),verified_by_product=dict(by_product),
        signed_predictor_cells={p:dict(v) for p,v in projection_checks.items()},recovered_predictors=len(amendments),
        independently_proven_missing_pins=sum(len(read_json(run/a["path"])["zero_support_evidence"])
                                             for a in amendments.values()),
        original_17_reused=len(prior["record_hashes"]),issues_sealed=len(issues),registered_cases=17,forecasts_reproduced=recomputed,
        overlap_label_payloads_accessed=spec["exposure"]["predictor_rows_also_labels"],target_only_payload_reads=0,target_scores=0,
        predecessor_seals=len(protected),amendment_receipts=amendments,verified_predictor_response_bytes=verified_bytes,
        withheld_response_bytes=sum(d["transport_bytes"] for d in withheld),diagnostic_response_bytes=diagnostic_bytes,
        accounted_geotiff_bytes=verified_bytes+sum(d["transport_bytes"] for d in withheld)+diagnostic_bytes,
        completed_predictor_array_bytes=verified_storage,forecast_array_bytes=sum(p.stat().st_size for p in pred.rglob("*.npz")),
        measured_renderer_seconds=round(sum(d["elapsed_seconds"] for d in receipts),2),measured_diagnostic_seconds=round(diagnostic_seconds,2),
        failed_or_withheld_attempts=sum(d["status"]=="FAILED" for d in receipts),verification_seconds=round(perf_counter()-started,3))
    packet=root/"predictor_replay_completion_verification.json"
    if packet.exists():
        previous=read_json(packet)
        report["verification_seconds"]=previous["verification_seconds"]
    save_once(packet,report)
    print({k:report[k] for k in ("status","verified_predictors","recovered_predictors","issues_sealed","forecasts_reproduced",
                                "accounted_geotiff_bytes","verification_seconds")})


if __name__=="__main__":
    main()
