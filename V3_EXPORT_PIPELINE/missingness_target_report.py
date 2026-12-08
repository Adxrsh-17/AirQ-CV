"""Read and verify the completed score, then publish the retrospective research report."""

from collections import Counter
import csv
from datetime import timedelta
from math import isclose
from pathlib import Path

from . import missingness_supplement as s
from . import missingness_target_scoring as scoring
from .contract import PRODUCTS, digest, read_json, utc
from .missingness_supplement_report import write_text_once
from .missingness_target_stage import AUTH, EVALUATION, TargetStage
from .prospective_confirmation import save_once
from .v3a_residual import verify_seals

REPORT = "AIRQ_ASTRA_RETROSPECTIVE_FINAL_REPORT.md"
VERIFICATION = "AIRQ_ASTRA_RETROSPECTIVE_VERIFICATION.json"


def rows(path):
    with path.open(encoding="utf-8",newline="") as source:
        return list(csv.DictReader(source))


def duration(seconds):
    minutes,second=divmod(round(seconds),60)
    return f"{minutes} min {second} s" if minutes else f"{second} s"


def transport(stage, index):
    work=stage.work
    new={key for key,value in index.items() if not value["reused_predictor"]}
    records=[read_json(work/key/"record.json") for key in new]
    withheld=[read_json(p) for p in (work/"staging").glob("*/s5p/*/*/record.json")]
    requests=[]
    for tree in ("lineage_recovery","zero_support_diagnostic"):
        for key in new:
            root=s.RUN/tree/key
            requests.extend(read_json(p) for p in root.glob("solo_group_*.json"))
            requests.extend(read_json(p) for p in root.glob("*/receipt.json"))
    attempts=[read_json(p) for p in (work/"attempts").rglob("*.result.json")]
    starts=[read_json(p)["started_utc"] for p in (work/"attempts").rglob("*.started.json")]
    return dict(target_only_composites_acquired=len(new),overlap_composites_reused=len(index)-len(new),
         target_only_accepted_raster_response_bytes=sum(x["transport_bytes"] for x in records),
         withheld_response_bytes=sum(x["transport_bytes"] for x in withheld),
         per_pin_proof_response_bytes=sum(x["transport_bytes"] for x in requests),
         additional_recorded_target_response_bytes=sum(x["transport_bytes"] for x in [*records,*withheld,*requests]),
         target_render_elapsed_seconds=round((max(utc(x["finished_utc"]) for x in attempts)
                                             -min(map(utc,starts))).total_seconds(),3),
         recorded_render_attempt_seconds=round(sum(x["elapsed_seconds"] for x in attempts),3),
         failed_or_withheld_render_attempts=sum(x["status"]=="FAILED" for x in attempts),
         target_only_lineage_amendments=sum((s.RUN/"lineage_recovery"/k/"amendment.json").exists() for k in new),
         target_cache_storage_bytes=sum(p.stat().st_size for p in work.rglob("*") if p.is_file()))


def case_key(record):
    return record["product"],int(record["horizon_days"])


def projection_check(stage, completion, index, final, uncertainty, issued):
    runner=s.study.frozen_runner
    expected=[case_key(x) for x in stage.spec["cases"]]
    if [case_key(x) for x in final]!=expected or [case_key(x) for x in uncertainty]!=expected:
        raise ValueError("An exported table differs from the complete ordered case inventory")
    issue_cursor=0
    actual={}
    for x,u in zip(final,uncertainty,strict=True):
        p,lead=key=case_key(x)
        if key==runner.EXCLUDED:
            if x["primary_status"]!="OUT_OF_SCOPE_WEATHER_DEPENDENT" or any(x[k] for k in ("mae","rmse","r2")):
                raise ValueError("The registered weather-dependent exclusion changed")
            continue
        per_issue=issued[issue_cursor:issue_cursor+len(stage.issues)]
        issue_cursor+=len(per_issue)
        packet=read_json(EVALUATION/"cases"/f"{p}_{lead:03d}.json")
        if any(completion[k]!=v for k,v in packet["binding"].items()):
            raise ValueError("A case receipt no longer binds the completed score")
        cells=[]
        for record,t in zip(per_issue,stage.issues,strict=True):
            target=runner.gas_row(p,runner.target_window(t,lead)[0])
            count=index[target["directory"]]["valid_cells"]
            if case_key(record)!=key or record["issue_utc"]!=s.z(t) or int(record["valid_cells"])!=count:
                raise ValueError("Scheduled issue support differs from the sealed target index")
            cells.append(count)
        if (len(cells)!=len(stage.issues) or sum(cells)!=int(x["valid_observations"]) or
                sum(c>0 for c in cells)!=int(x["scorable_issues"]) or int(x["unresolved_issues"])!=0):
            raise ValueError("A scored case's denominators changed")
        den=float(x[f"{x['primary_reference']}_rmse"])
        if den>0 and not isclose(1-(float(x["rmse"])/den)**2,float(x["primary_skill"]),abs_tol=2e-12):
            raise ValueError("Reported primary skill differs from the matched RMSE ratio")
        primary=packet["detail"]["primary"]
        band=packet["detail"]["band"]
        if x["primary_status"]!=primary["status"] or u["interval_status"]!=band["status"]:
            raise ValueError("A reported acceptance status differs from the scored kernel")
        for key_name,source,field in (("paired_skill_lo",primary,"lo"),("paired_skill_hi",primary,"hi"),
                ("interval_coverage",band,"coverage"),("interval_coverage_lo",band,"coverage_lo"),
                ("interval_coverage_hi",band,"coverage_hi"),("interval_mean_width",band,"mean_width")):
            val=source.get(field)
            if (float(u[key_name]) if u[key_name] else None)!=val:
                raise ValueError("An uncertainty projection differs from its sealed case receipt")
        actual[f"{p}_{lead}"]=dict(scheduled=len(cells),scorable=sum(c>0 for c in cells),
            fully_missing=sum(c==0 for c in cells),valid_cells=sum(cells),unresolved=0)
    if issue_cursor!=len(issued):
        raise ValueError("Unexpected issue rows in the scoring output")
    return actual


def report(stage, verification, final, intervals, stratified):
    criteria=verification["acceptance"]
    cost=verification["resources"]
    valid=[r for r in final if r["primary_status"]!="OUT_OF_SCOPE_WEATHER_DEPENDENT"]
    joined=list(zip(final,intervals,strict=True))
    icount=criteria["interval_coverage_by_status"]
    status=criteria["primary_by_status"]
    title=[
        "# AirQ-Astra V4.10 supplementary retrospective evaluation", "",
        "The frozen V4 forecasts met the registered point non-inferiority criterion across the 17 included cases "
        f"({status.get('PASS',0)} distinct-method passes and {status.get('EQUALITY',0)} same-method equalities). "
        f"Interval criterion outcome was {criteria['uncertainty_outcome']} ({icount.get('PASS',0)} passes and "
        f"{icount.get('FAIL',0)} failures). Statistical superiority was established in "
        f"{criteria['verified_primary_improvements']} cases. The original study's positive-support criterion remains failed.", "",
        "## Design and support", "",
        "This is a single-analyst retrospective evaluation of pinned Sentinel-5P OFFL Level-3 editions over Tamil Nadu. "
        "All 96 scheduled issues from 5 March 2025 through 23 June 2026 UTC were retained. Each five-day signed column target "
        "uses the frozen 5 km grid and identical valid cells for the candidate and B0 climatology, B1 persistence, and B2 damped persistence. "
        "The 21–26 October 2025 NO₂ target was the sole verified empty label. Each NO₂ horizon retained its affected issue on the calendar "
        "with zero scorable cells. No date was substituted and no target was imputed. All other included cases had 96 scorable issues.", "",
        "## Case results", "",
        "MAE, RMSE and interval width use mol m⁻². Skill and its adjusted basic-bootstrap bounds use percentage units. "
        "The final two columns provide empirical interval coverage and the preregistered coverage decision.", "",
        "| Pollutant | Days | Scorable | Paired cells | MAE | RMSE | Pooled R² | Skill and adjusted bounds | Point result | Coverage | Interval result |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |",
    ]
    for x,u in joined:
        if x["primary_status"]=="OUT_OF_SCOPE_WEATHER_DEPENDENT":
            title.append(f"| {x['product']} | {x['horizon_days']} | — | — | — | — | — | — | Weather-dependent exclusion | — | — |")
            continue
        bounds=f"[{100*float(u['paired_skill_lo']):+.6f}, {100*float(u['paired_skill_hi']):+.6f}]" if u["paired_skill_lo"] else "undefined"
        title.append(f"| {x['product']} | {x['horizon_days']} | {x['scorable_issues']}/96 | "
          f"{int(x['valid_observations']):,} | {float(x['mae']):.5g} | {float(x['rmse']):.5g} | {float(x['r2']):.4f} | "
          f"{100*float(x['primary_skill']):+.6f}% {bounds} | {x['primary_status']} | "
          f"{100*float(u['interval_coverage']):.3f}% | {u['interval_status']} |")
    failures=[u for u in intervals if u["interval_status"]=="FAIL"]
    title.extend(["", "## Criteria and calibration", "",
       "Paired whole-map uncertainty used 9,999 moving-block draws over the full 96-slot chronology, with seed 2023 "
       "and block length max(3, horizon/5). All included comparisons met the four-supported-block floor. The point family "
       "retains the registered 18-slot adjustment, the −1% non-inferiority margin and the strictly positive lower-bound superiority rule. "
       "Equalities reflect deterministic same-method comparisons. They provide no evidence of incremental skill.", ""])
    lowest=min((u for u in intervals if u["paired_skill_lo"] and u["primary_status"]=="PASS"),
               key=lambda u:float(u["paired_skill_lo"]))
    title.append(f"The narrowest non-inferiority pass was {lowest['product']} {lowest['horizon_days']} days, "
      f"with an adjusted lower bound of {100*float(lowest['paired_skill_lo']):.6f}%. "
      "The NO₂ 30-day comparison showed a small negative skill interval while remaining within the registered margin.")
    title.append("")
    title.append("All scored cells had frozen interval bounds. The 85% empirical coverage floor failed for "
        +", and ".join(f"{u['product']} at {u['horizon_days']} days ({100*float(u['interval_coverage']):.3f}%)" for u in failures)
        +". The 90% calibration target is descriptive. NO₂ coverage was close to nominal across horizons, CO coverage was below "
         "nominal across horizons, and SO₂ coverage was above nominal across all five evaluated horizons.")
    title.extend(["", "## Seasonal and distribution diagnostics", "",
         "The attached strata retain all seasons, years, processor mixtures, regions, contributor support and realized method. "
         "Seasonal splits follow target-window midpoints. They are descriptive, and seasonal composition, sample sizes, retrieval "
         "mix and missingness can affect observed differences.", "",
         "| Pollutant | Earliest included lead | Seasonal R² range | 2025 target mean | 2026 target mean |",
         "| --- | ---: | ---: | ---: | ---: |"])
    for p in PRODUCTS:
        lead=min(int(x["horizon_days"]) for x in valid if x["product"]==p)
        matched=[r for r in stratified if case_key(r)==(p,lead)]
        seasonal=[float(r["r2"]) for r in matched if r["slice"].startswith("season_") and r["r2"]]
        years={r["slice"][-4:]:float(r["observed_target_mean"]) for r in matched
               if r["slice"].startswith("target_start_year_") and r["observed_target_mean"]}
        title.append(f"| {p} | {lead} | {min(seasonal):.4f} to {max(seasonal):.4f} | "
                     f"{years[stage.issues[0].strftime('%Y')]:.5g} | {years[stage.issues[-1].strftime('%Y')]:.5g} |")
    title.extend(["", "The signed means use mol m⁻² on observed cells. Issue-level counts identify the empty NO₂ label and "
          "partial retrieval gaps without assigning an upstream cause. Performance is conditional on observed archive support.", "",
        "## Verification and cost", "",
        f"Verified all {verification['target_composites_verified']} target SHA-256 receipts and payloads, "
        f"{verification['predecessor_seals_verified']} frozen predecessor seals and "
        f"{verification['original_cache_files_verified']} predecessor cache files. "
        "The one-time score independently cross-checked matched losses, skill, adjusted bounds and empirical interval coverage. "
        "Completed artifacts and their support denominators were verified from receipts after execution.", "",
        f"Reused {cost['overlap_composites_reused']} overlaps and acquired {cost['target_only_composites_acquired']} target-only composites. "
        f"Recorded target-phase raster traffic was {cost['additional_recorded_target_response_bytes']/1e6:.2f} MB, "
        f"including withheld renders and per-pin proof responses. Target acquisition took {duration(cost['target_render_elapsed_seconds'])} "
        f"between the first and last remote rendering attempt. Scoring and its arithmetic verification took "
        f"{cost['scoring_and_arithmetic_verification_seconds']:.2f} s. The local target cache used "
        f"{cost['target_cache_storage_bytes']/1e6:.2f} MB.", "",
        "## Scientific limits", "",
        "The supplementary protocol is conditional on pinned archived products and accepted column support. "
        "Shared predictor and label windows were accessed under explicit single-analyst consent. Independent blinding and "
        "historical operational delivery verification were unavailable. The original protocol remains failed on its positive-support rule. "
        "The separately frozen prospective confirmation protocol retains its original criteria. These windows cannot establish "
        "surface-concentration validity, performance under an operational input release process, or skill at the excluded SO₂ five-day horizon.", "",
        f"[Final results]({scoring.RESULTS}) · [Uncertainty]({scoring.UNCERTAINTY}) · "
        "[Per-issue support](issue_support.csv) · [Stratified diagnostics](stratified_diagnostics.csv) · "
        f"[Verification receipt]({VERIFICATION})", ""])
    return "\n".join(title)


def main():
    stage=TargetStage()
    completion=read_json(EVALUATION/"completed.json")
    if completion["scoring_runs"]!=1 or completion["original_confirmation"] is not False:
        raise ValueError("A completed one-time supplementary score is required")
    auth=read_json(AUTH)
    if any(auth[name]!=value or completion[name]!=value for name,value in stage.binding().items()):
        raise PermissionError("Existing target approval, recorded score and authorized forecasts disagree")
    if (not auth["full_exposure_accepted"] or digest(AUTH)!=completion["authorization_sha256"] or
            digest(EVALUATION/"target_index.json")!=completion["target_index_sha256"] or
            auth["source_inventory_sha256"]!=stage.spec["source_inventory_sha256"] or
            auth["source_target_rows"]!=len(stage.targets) or
            auth["stage_code_sha256"]!=digest(Path(__file__).with_name("missingness_target_stage.py")) or
            auth["score_code_sha256"]!=digest(Path(scoring.__file__))):
        raise ValueError("Sealed target access or scoring provenance changed")
    if any(completion[k]!=v for k,v in read_json(EVALUATION/"score_started.json").items()):
        raise ValueError("Scoring scope differs from the recorded one-time start")
    cache_count=stage.verify_predecessors()
    verify_seals({EVALUATION/name:sha for name,sha in completion["artifact_sha256"].items()})
    target_index=read_json(EVALUATION/"target_index.json")["composites"]
    if target_index.keys()!={row["directory"] for row in stage.targets}:
        raise ValueError("The final target index omits pinned windows")
    for key,item in target_index.items():
        verify_seals({stage.work/key/"record.json":item["receipt_sha256"],
                      stage.work/key/"arrays.npz":item["arrays_sha256"]})
        if item["zero_support_evidence_sha256"]:
            verify_seals({s.RUN/"verified_empty"/key/"evidence.json":item["zero_support_evidence_sha256"]})
    final=rows(EVALUATION/scoring.RESULTS)
    uncertainty=rows(EVALUATION/scoring.UNCERTAINTY)
    support=projection_check(stage,completion,target_index,final,uncertainty,rows(EVALUATION/"issue_support.csv"))
    points=Counter(x["primary_status"] for x in final if x["primary_status"]!="OUT_OF_SCOPE_WEATHER_DEPENDENT")
    bands=Counter(x["interval_status"] for x in uncertainty if x["interval_status"])
    profile=read_json(EVALUATION/"scoring_profile.json")
    if profile["arithmetic_checks_passed"]!=len(support):
        raise ValueError("Independent arithmetic receipt does not cover every scored case")
    costs=transport(stage,target_index)
    costs.update(profile,execution_seconds=completion["duration_validation_acquisition_and_score_seconds"])
    status=lambda counts:"FAIL" if counts["FAIL"] else "INCONCLUSIVE" if counts["INCONCLUSIVE"] else "PASS"
    verifies=dict(study="SINGLE_ANALYST_MISSINGNESS_SUPPLEMENT",scoring_runs=1,
        completed_score_sha256=digest(EVALUATION/"completed.json"),authorization_sha256=digest(AUTH),
        seals={k:completion[k] for k in ("config_sha256","prediction_index_sha256","causal_overlap_sha256","target_index_sha256")},
        artifacts=completion["artifact_sha256"],predecessor_seals_verified=len(stage.protected),
        original_cache_files_verified=cache_count,target_composites_verified=len(target_index),
        verified_empty_target_windows=[k for k,v in target_index.items() if v["valid_cells"]==0],
        scheduled_forecast_issues=len(stage.issues),case_support=support,resources=costs,
        acceptance=dict(point_noninferiority_outcome=status(points),primary_by_status=dict(points),
                        verified_primary_improvements=sum(row["primary_improvement_verified"]=="True" for row in final),
                        uncertainty_outcome=status(bands),interval_coverage_by_status=dict(bands),
                        original_positive_support_requirement="FAILED",original_confirmation=False),
        independent_arithmetic_cases_verified=profile["arithmetic_checks_passed"],
        forecast_and_target_hashes_reverified=True,saved_case_support_and_intervals_reconciled=True,
        independently_blinded=False,operational_confirmation=False)
    save_once(EVALUATION/VERIFICATION,verifies)
    write_text_once(EVALUATION/REPORT,report(stage,verifies,final,uncertainty,rows(EVALUATION/"stratified_diagnostics.csv")))
    print(verifies["acceptance"],flush=True)
    print(verifies["resources"],flush=True)


if __name__=="__main__":
    main()
