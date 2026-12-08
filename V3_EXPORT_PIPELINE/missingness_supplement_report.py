"""Write the supplementary predictor audit and literal next-stage authorization."""

from collections import Counter
from pathlib import Path

from . import missingness_supplement as supplement
from .contract import digest, read_json, utc
from .independent_workflow import prediction_seal
from .prospective_confirmation import save_once
from .v3a_dataset import csv_write
from .v3a_residual import verify_seals


def resource_summary(run, work, before, original_empty):
    held = set(before) | {f"predictor_inputs/{original_empty}/record.json"}

    def new_only(files):
        return [read_json(p) for p in files if p.relative_to(run).as_posix() not in held]

    outputs = new_only(work.glob("s5p/*/*/record.json"))
    staged = new_only((work/"staging").glob("*/s5p/*/*/record.json"))
    results = new_only((work/"attempts").rglob("*.result.json"))
    proofs = [
        *new_only((run/"lineage_recovery").rglob("solo_group_*.json")),
        *new_only((run/"lineage_recovery").glob("s5p/*/*/*/receipt.json")),
        *new_only((run/"zero_support_diagnostic").rglob("solo_group_*.json")),
        *new_only((run/"zero_support_diagnostic").glob("s5p/*/*/*/receipt.json")),
    ]
    starts = new_only((work/"attempts").rglob("*.started.json"))
    return dict(new_published_composites=len(outputs),
        additional_recorded_raster_bytes=sum(r["transport_bytes"] for r in [*outputs,*staged,*proofs]),
        new_render_attempt_seconds=round(sum(r["elapsed_seconds"] for r in results),3),
        new_diagnostic_seconds=round(sum(r["elapsed_seconds"] for r in proofs),3),
        additional_withheld_attempts=sum(r["status"]=="FAILED" for r in results),
        first_new_render_started_utc=min(a["started_utc"] for a in starts),
        last_new_render_finished_utc=max(a["finished_utc"] for a in results),
        acquisition_wall_seconds=round((max(utc(a["finished_utc"]) for a in results)
                                 -min(utc(a["started_utc"]) for a in starts)).total_seconds(),3),
        observation_array_bytes=sum(p.stat().st_size for p in work.glob("s5p/*/*/arrays.npz")),
        predictor_proof_receipt_and_array_storage_bytes=sum(p.stat().st_size for d in
             (work,run/"lineage_recovery",run/"zero_support_diagnostic") for p in d.rglob("*") if p.is_file()),
        forecast_storage_bytes=sum(p.stat().st_size for p in (run/"predictions").rglob("*") if p.is_file()))


def write_text_once(path, content):
    if path.exists():
        if path.read_text(encoding="utf-8")!=content:
            raise ValueError(f"Write-once report drifted: {path}")
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(content,encoding="utf-8")


def main():
    replay=supplement.Replay()
    replay.gate()
    run=supplement.RUN
    seal=read_json(run/"forecast_seal.json")
    index=prediction_seal(run/"predictions",replay.issues,replay.checksum)
    overlap=run/"blinded_overlap.json"
    if (seal["prediction_index_sha256"]!=index or seal["causal_overlap_sha256"]!=digest(overlap) or
            seal["config_sha256"]!=replay.checksum or seal["bitwise_reproduced_issues"]!=len(replay.issues)):
        raise ValueError("Supplementary forecast seal differs")
    payload=read_json(run/"predictions/prediction_index.json")
    audit_path=run/"predictor_missingness_audit.json"
    if payload["predictor_missingness_audit_sha256"]!=digest(audit_path):
        raise ValueError("Forecast index does not bind the missingness evidence")
    audit=read_json(audit_path)
    cache=read_json(run/"predecessor_cache_index.json")
    verify_seals({run/name:sha for name,sha in cache.items()})
    known=replay.prior_report["blocker"]["row"]["directory"]
    stage=read_json(overlap)
    shared=set(stage["shared_source_windows"])
    if len(shared)!=replay.spec["exposure"]["predictor_rows_also_labels"] or stage["target_payloads_read"]!=0:
        raise PermissionError("Unexpected target-role overlap exposure")
    cases=[]
    for row in audit["target_overlap"]:
        item={k:v for k,v in row.items() if k!="empty_issues_utc"}
        item["empty_issues_utc"]=" ".join(row.get("empty_issues_utc",[]))
        item["maximum_scorable_before_target_audit"]=(
            None if row["excluded"] else row["scheduled"]-row["overlap_verified_empty"])
        cases.append(item)
    stats={p:Counter() for p in supplement.PRODUCTS}
    for key,entry in audit["predictors"].items():
        product=key.rsplit("/",1)[-1]
        tally=stats[product]
        tally.update(windows=1,empty_windows=int(entry["valid_cells"]==0),valid_cells=entry["valid_cells"],
                     missing_cells=int(replay.domain.sum())-entry["valid_cells"],
                     negative_cells=entry["negative_cells"],zero_cells=entry["zeros"])
    result=dict(**seal,source_inventory_sha256=replay.spec["source_inventory_sha256"],
        study="SINGLE_ANALYST_MISSINGNESS_SUPPLEMENT",original_positive_support_requirement="FAILED",
        originals_reused=replay.prior_report["predictors_verified"],verified_empty_original_render_reused=True,
        reused_cache_files_bitwise_verified=len(cache),
        original_amendments_reused=replay.prior_report["amendments"],
        total_provenance_amendments=sum(1 for _ in (run/"lineage_recovery").rglob("amendment.json")),
        overlap_predictor_role_composites=len(shared),target_only_composites_pending=replay.spec["exposure"]["target_only_rows"],
        predictor_product_support={p:dict(v) for p,v in stats.items()},target_case_support_before_target_release=cases,
        resource_use=resource_summary(run,replay.work,cache,known),
        scorer_fixture_kernel_sha256=digest(Path(__file__).with_name("missingness_metrics.py")))
    save_once(run/"outputs/metrics/data_audit.json",result)
    report=run/"outputs/logs/data_audit.md"
    format_bytes=lambda n:f"{n/1e6:.1f} MB"
    cost=result["resource_use"]
    authorization=(
        "I authorize target-only acquisition and one scoring run on all 356 pinned target composites "
        "for the 17 registered cases under the AirQ-Astra supplementary missingness protocol. "
        "I accept full exposure of the reserved cohort and that this evaluation cannot confirm the original protocol. "
        f"Supplementary config SHA-256 `{replay.checksum}`. Prediction-index SHA-256 `{index}`. "
        f"Causal-overlap SHA-256 `{digest(overlap)}`."
    )
    lines=[
        "# AirQ-Astra supplementary predictor verification", "",
        f"Verified {seal['predictors_verified']} predictor composites and sealed {seal['issues_sealed']} scheduled issues.",
        f"Bitwise replay reproduced all {seal['bitwise_reproduced_issues']} issue snapshots and forecasts.",
        f"Verified {seal['verified_predecessor_seals']} frozen predecessor seals and {seal['original_cache_files_verified']} original cache files.",
        f"The original positive-support requirement remains failed. The supplementary run verified {seal['verified_empty_predictors']} empty predictor windows.",
        f"Used {format_bytes(cost['additional_recorded_raster_bytes'])} of additional recorded raster traffic and "
        f"{cost['acquisition_wall_seconds']/60:.1f} minutes of acquisition elapsed time.",
        "Storage details and signed observation counts are in the machine-readable audit.",
        "Target-only access and scoring remain closed. Per-case counts describe observed predictor-role overlap and unknown label support.",
        "", "## Exact next authorization", "", f"> {authorization}", "",
    ]
    write_text_once(report,"\n".join(lines))
    file=run/"outputs/metrics/target_support_before_release.csv"
    if not file.exists():
        csv_write(file,cases,list(dict.fromkeys(k for row in cases for k in row)))
    print({k:result[k] for k in ("predictors_verified","issues_sealed","verified_empty_predictors",
                                  "total_provenance_amendments","resource_use")})
    print(authorization)


if __name__=="__main__":
    main()
