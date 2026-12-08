"""Separately registered, non-blinded retrospective replay using the frozen V4 kernels."""

import argparse
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import retrospective_custody as baseline
from . import retrospective_validation as frozen_runner
from .contract import PRODUCTS, digest, read_json, utc, z
from .independent_plan import FIVE, LEADS, scheduled, target_window
from .independent_workflow import acquire, mutex, prediction_seal, seal_role, source_inventory, verify_versions
from .prospective_confirmation import save_once
from .remote import initialize
from .verify import verify_product

ROOT = frozen_runner.ROOT
OUT = ROOT/"experiments/AIRQ_ASTRA_SINGLE_ANALYST_PREPARATION_20261130"
CONFIG = ROOT/"AIRQ_ASTRA_SINGLE_ANALYST_RUN_CONFIG.json"
PROTOCOL = ROOT/"AIRQ_ASTRA_SINGLE_ANALYST_PROTOCOL.md"
LOCAL = Path(os.environ.get("LOCALAPPDATA",ROOT))/"AirQAstra"
WORK = LOCAL/"SingleAnalystRetrospective-20261130"
AS_OF = utc("2026-11-30T00:00:00Z")
WORKER = Path(__file__)


def exposure(issues,predictors,targets):
    shared={r["directory"] for r in predictors}&{r["directory"] for r in targets}
    joins=overlap=0
    for issue in issues:
        for p in PRODUCTS:
            for lead in LEADS:
                if (p,lead)==frozen_runner.EXCLUDED:
                    continue
                key=frozen_runner.gas_row(p,target_window(issue,lead)[0])["directory"]
                joins+=1
                overlap+=key in shared
    return dict(predictor_rows=len(predictors),predictor_rows_also_labels=len(shared),
                target_only_rows=len(targets)-len(shared),target_rows=len(targets),
                issue_case_joins=joins,joins_with_a_predictor_role_label=overlap)


def disjoint_calendar(info,issues):
    first=issues[0]
    right=utc(info["target_end_exclusive"])
    history=utc(info["history_start"])
    spin=first-history
    duration=target_window(issues[-1],max(LEADS))[1]-first
    return dict(as_of=z(AS_OF),required_consecutive_issues=len(issues),full_calendar_days=duration.days,
                label_only_left_complete_5d_windows=(first-history)//FIVE,
                label_only_right_complete_5d_windows=(AS_OF-right)//FIVE,
                complete_disjoint_120d_issues_left=0 if first-history<timedelta(days=max(LEADS)) else None,
                complete_disjoint_120d_issues_right=0 if AS_OF-right<timedelta(days=max(LEADS)) else None,
                earliest_right_target_end_without_spinup=z(right+duration),
                post_holdout_spinup_first_issue=z(right+spin),
                post_holdout_spinup_target_end_exclusive=z(right+spin+duration))


def copy_once(source,destination):
    if destination.exists():
        if digest(source)!=digest(destination):
            raise ValueError(f"Staged file changed: {destination.name}")
    else:
        destination.parent.mkdir(parents=True,exist_ok=True)
        copyfile(source,destination)


def prepare():
    reference,checksum,_,issues,predictors,targets=baseline.scope()
    _,bundle,protected,*_=baseline.frozen()
    original=frozen_runner.RUN
    if any((original/name).exists() for name in ("predictor_inputs","predictions","targets","evaluation",
                                                 "authorized_predictor.json","authorized_target.json")):
        raise ValueError("Original role artifacts exist. Reassess cohort exposure before registering.")
    footprint=exposure(issues,predictors,targets)
    calendar=disjoint_calendar(reference,issues)
    kit_root=LOCAL/"CustodyHandoff-20261130"
    kit=kit_root/"sealed-predictor-kit.zip"
    previous=read_json(kit_root/"custody_verification.json")
    if digest(kit)!=previous["package_sha256"]:
        raise ValueError("Previously verified static kit changed")
    with ZipFile(kit) as archive:
        static_seal=sha256(archive.read("custody_manifest.json")).hexdigest()
    doc=dict(experiment=OUT.name,status="PREPARED_AWAITING_HOLDOUT_CONSUMPTION_APPROVAL",
             execution_workspace=str(WORK.resolve()),original_workspace=str(ROOT.resolve()),
             retrospective_only=True,independently_blinded=False,historical_operational_verification=False,
             five_day_issues=len(issues),first_issue=z(issues[0]),last_issue=z(issues[-1]),
             target_end_exclusive=reference["target_end_exclusive"],cases=reference["cases"],
             frozen_criteria=reference["primary_criteria"],frozen_model=reference["model"],
             reserved_protocol_sha256=reference["retrospective_protocol_sha256"],
             prospective_protocol_sha256=bundle["protocol_sha256"],reference_config_sha256=checksum,
             source_inventory_sha256=reference["source_inventory_sha256"],protocol_sha256=digest(PROTOCOL),
             wrapper_sha256=digest(WORKER),static_kit_sha256=digest(kit),static_manifest_sha256=static_seal,
             exposure=footprint,disjoint_calendar=calendar,
             unique_payload_requests=footprint["predictor_rows"]+footprint["target_only_rows"],
             target_reuse="After separate target approval only, reuse exact pinned overlapping predictor payload bytes",
             authorizations=dict(predictors=False,targets=False))
    save_once(CONFIG,doc)
    if not WORK.exists():
        with ZipFile(kit) as archive:
            archive.extractall(WORK)
    copy_once(CONFIG,WORK/CONFIG.name)
    copy_once(PROTOCOL,WORK/PROTOCOL.name)
    copy_once(WORKER,WORK/WORKER.relative_to(ROOT))
    copy_once(CONFIG,OUT/CONFIG.name)
    copy_once(PROTOCOL,OUT/PROTOCOL.name)
    copy_once(WORKER,OUT/WORKER.name)
    save_once(OUT/"outputs/metrics/data_audit.json",dict(exposure=footprint,calendar=calendar,
              original_payload_reads=0,target_payload_reads=0,overlap_payload_reads=0,predecessor_seals=len(protected)))
    print(f"Staged a separate archive-only checkout at {WORK}")


def specification():
    spec=read_json(CONFIG)
    if (ROOT.resolve()!=Path(spec["execution_workspace"]).resolve() or
        ROOT.resolve()==Path(spec["original_workspace"]).resolve() or
        ROOT.resolve()!=WORK.resolve()):
        raise PermissionError("Single-analyst execution requires the separate prepared checkout")
    manifest=ROOT/"custody_manifest.json"
    if digest(manifest)!=spec["static_manifest_sha256"]:
        raise ValueError("The sealed static manifest changed")
    for name,expected in read_json(manifest)["files"].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or digest(path)!=expected:
            raise ValueError(f"Frozen runtime input changed: {name}")
    reference,reference_hash,ledger,issues,predictors,targets=baseline.scope()
    if (spec["reference_config_sha256"]!=reference_hash or spec["source_inventory_sha256"]!=reference["source_inventory_sha256"] or
        spec["protocol_sha256"]!=digest(PROTOCOL) or spec["wrapper_sha256"]!=digest(WORKER) or
        spec["frozen_criteria"]!=reference["primary_criteria"] or spec["cases"]!=reference["cases"] or
        spec["frozen_model"]!=reference["model"] or spec["exposure"]!=exposure(issues,predictors,targets)):
        raise ValueError("Single-analyst preregistration differs from the sealed study")
    return spec,digest(CONFIG),reference,ledger,issues,predictors,targets


def authorize(role,config_hash,scope_hash,reference,accept,stage=None):
    if not accept or not reference:
        raise PermissionError("Explicit holdout-consumption approval is required")
    approval=dict(experiment=OUT.name,role=role,config_sha256=config_hash,inventory_sha256=scope_hash,
                  accept_holdout_consumption=True,authorization_reference=reference,independently_blinded=False)
    if stage:
        approval.update(stage)
    save_once(ROOT/f"single_analyst_approved_{role}.json",approval)


def require(role,config_hash,scope_hash):
    path=ROOT/f"single_analyst_approved_{role}.json"
    if not path.is_file():
        raise PermissionError(f"Separate single-analyst {role} approval is required")
    raw=read_json(path)
    if (raw.get("role"),raw.get("config_sha256"),raw.get("inventory_sha256"))!=(role,config_hash,scope_hash) or (
            raw.get("accept_holdout_consumption") is not True or raw.get("independently_blinded") is not False or
            not raw.get("authorization_reference")):
        raise PermissionError("Single-analyst approval does not bind the frozen scope")
    return raw


def record_access(role,config_hash,possible_labels):
    record=ROOT/f"single_analyst_{role}_access_started.json"
    status=dict(config_sha256=config_hash,role=role,labels_potentially_exposed=possible_labels,
                status="AUTHORIZED_ACCESS_STARTED_EXPOSURE_POSSIBLE")
    if record.exists():
        created=read_json(record)["started_at_utc"]
    else:
        created=z(datetime.now(UTC))
    save_once(record,dict(**status,started_at_utc=created))


def sealed_predictor_stage(config_hash,issues):
    run=frozen_runner.RUN
    pred_hash=prediction_seal(run/"predictions",issues,config_hash)
    overlap=run/"blinded_overlap.json"
    if read_json(overlap)["prediction_index_sha256"]!=pred_hash:
        raise ValueError("Prediction and causal overlap seals differ")
    return dict(prediction_index_sha256=pred_hash,causal_overlap_sha256=digest(overlap))


def prepare_target_cache(rows,predictors,ledger,cfg,grid,domain,checksum,forecast_index,*,copy_missing=True):
    run=frozen_runner.RUN
    source,targets=run/"predictor_inputs",run/"targets"
    seal_role(targets,checksum,rows)
    keys={r["directory"] for r in predictors}
    plan=digest(targets/"plan.json")
    index=read_json(forecast_index)
    for row in rows:
        key=row["directory"]
        if key not in keys:
            continue
        previous=source/key/"record.json"
        source_hash=digest(previous)
        if index["receipts"].get(key)!=source_hash:
            raise ValueError(f"Shared predictor receipt differs from the forecast seal: {key}")
        metadata=read_json(previous)
        target=targets/key/"record.json"
        if target.exists():
            copied=read_json(target)
            if (copied.get("single_analyst_reused_record_sha256")!=source_hash or
                    copied.get("arrays_sha256")!=metadata["arrays_sha256"]):
                raise ValueError(f"Shared target receipt differs from its sealed predictor: {key}")
            continue
        if not copy_missing:
            raise ValueError(f"Shared target receipt is missing: {key}")
        verify_product(source,row,cfg,grid,domain)
        verify_versions(metadata,source_inventory(ledger,row)["sources"])
        metadata.update(plan_sha256=plan,single_analyst_reused_record_sha256=source_hash,transport_bytes=0)
        (targets/key).parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=targets) as tmp:
            folder=Path(tmp)/"window"
            folder.mkdir()
            copyfile(source/key/"arrays.npz",folder/"arrays.npz")
            if digest(folder/"arrays.npz")!=metadata["arrays_sha256"]:
                raise ValueError("Shared target payload changed during the role copy")
            save_once(folder/"record.json",metadata)
            folder.rename(targets/key)


def run(action,batch,reference=None,accept=False,explicit_hash=None,target_seal=None):
    spec,config_hash,baseline_info,ledger,issues,predictors,targets=specification()
    scope_hash=spec["source_inventory_sha256"]
    work=frozen_runner.RUN
    if action=="status":
        baseline.verify_kit()
        print("Single-analyst retrospective study. Independent blinding and operational verification absent.")
        print({name:(ROOT/f"single_analyst_{name}.json").is_file() for name in
               ("approved_predictor","predictor_access_started","forecast_seal","approved_target","target_access_started","result_seal")})
        print(f"Config SHA-256 {config_hash}")
        return
    is_target=action in ("authorize-target","acquire-targets","score")
    role="target" if is_target else "predictor"
    if action.startswith("authorize-"):
        if explicit_hash!=config_hash or not accept or not reference:
            raise PermissionError("Approve the exact new config SHA-256 and the holdout consequence")
        if is_target:
            require("predictor",config_hash,scope_hash)
        stage=sealed_predictor_stage(config_hash,issues) if is_target else None
        if is_target and stage!=target_seal:
            raise PermissionError("Approve the literal forecast index and causal overlap SHA-256 values")
        authorize(role,config_hash,scope_hash,reference,accept,stage)
        return
    approval=require(role,config_hash,scope_hash)
    stage=None
    if is_target:
        require("predictor",config_hash,scope_hash)
        stage=sealed_predictor_stage(config_hash,issues)
        if any(approval.get(k)!=v for k,v in stage.items()):
            raise PermissionError("Target approval does not match the sealed forecasts and overlap")
        if (work/"evaluation/completed.json").exists():
            raise ValueError("The one-time retrospective result is already sealed")
    elif (ROOT/"single_analyst_target_access_started.json").exists():
        raise PermissionError("Forecast production closed when the target stage began")
    model,bundle,_,base,cfg,boundary,grid,domain=baseline.frozen()
    with mutex(ROOT/"single_analyst_locks"):
        if is_target and (work/"evaluation/completed.json").exists():
            raise ValueError("The one-time retrospective result is already sealed")
        if not is_target and (ROOT/"single_analyst_target_access_started.json").exists():
            raise PermissionError("Forecast production closed when the target stage began")
        if action in ("acquire-predictors","acquire-targets"):
            if is_target:
                record_access(role,config_hash,spec["exposure"]["target_rows"])
                prepare_target_cache(targets,predictors,ledger,cfg,grid,domain,config_hash,
                                     work/"predictions/prediction_index.json")
            else:
                record_access(role,config_hash,spec["exposure"]["predictor_rows_also_labels"])
            rows=targets if is_target else predictors
            path=work/("targets" if is_target else "predictor_inputs")
            seal_role(path,config_hash,rows)
            ee=initialize(base["project"])
            ee.data.setMaxRetries(0)
            print(acquire(ee,path,rows,ledger,cfg,boundary,grid,domain,bundle["weather_grid"],batch))
        elif action=="predict":
            frozen_runner.predict(model,baseline_info,config_hash,ledger,issues,predictors,targets,cfg,grid,domain)
            save_once(ROOT/"single_analyst_forecast_seal.json",
                      dict(config_sha256=config_hash,**sealed_predictor_stage(config_hash,issues),independently_blinded=False))
        elif action=="score":
            if not (ROOT/"single_analyst_target_access_started.json").exists():
                raise PermissionError("Target acquisition record is missing")
            prepare_target_cache(targets,predictors,ledger,cfg,grid,domain,config_hash,
                                 work/"predictions/prediction_index.json",copy_missing=False)
            frozen_runner.score(baseline_info,config_hash,ledger,issues,targets,cfg,grid,domain,stage["prediction_index_sha256"])
            save_once(ROOT/"single_analyst_result_seal.json",dict(config_sha256=config_hash,**stage,
                      result_sha256=digest(work/"evaluation/results.csv"),independently_blinded=False,
                      historical_operational_verification=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","status","authorize-predictor","acquire-predictors","predict",
                                        "authorize-target","acquire-targets","score"))
    parser.add_argument("--batch",type=int,choices=range(1,25),default=16)
    parser.add_argument("--approval-reference")
    parser.add_argument("--accept-holdout-consumption",action="store_true")
    parser.add_argument("--config-sha256")
    parser.add_argument("--prediction-index-sha256")
    parser.add_argument("--causal-overlap-sha256")
    args=parser.parse_args()
    if args.action=="prepare":
        prepare()
    else:
        seal=dict(prediction_index_sha256=args.prediction_index_sha256,causal_overlap_sha256=args.causal_overlap_sha256)
        run(args.action,args.batch,args.approval_reference,args.accept_holdout_consumption,args.config_sha256,seal)
