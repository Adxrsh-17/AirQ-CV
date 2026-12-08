"""Target-free prospective issue worker and delayed independent scoring gate."""

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path
import shutil
import subprocess

import numpy as np
from threadpoolctl import threadpool_limits

from .availability_audit import OUT
from .contract import PRODUCTS, digest, read_json, utc, z
from .covariates import windows as input_windows
from .final_forecast import open_issue
from .independent_plan import CONFIG, FIVE, HOUR, LEADS, ee_ingest, first_issue, frozen, schedule, target_window
from .independent_workflow import acquire, mutex, planned, prediction_seal, publish_prediction, score, seal_role
from .remote import initialize
from .v3e_source import save

DEFAULT_DRAFT = OUT/"prospective_draft.json"
TARGET_INVENTORY_HOLDOFF = timedelta(days=30)


def draft(start, trust_hash=None):
    if first_issue(start)!=start:
        raise ValueError("The first issue must be on the frozen UTC cadence")
    reference=read_json(CONFIG)
    dates,windows,_=schedule(start)
    return dict(schema="airq-prospective-confirmation-1",status="PENDING_DESIGNATION_AND_AUTHORIZATION",
                first_issue=z(start),last_issue=z(dates[-1]),issue_origins=[z(i) for i in dates],
                target_end_exclusive=z(windows[-1][1]),target_inventory_not_before=z(windows[-1][1]+TARGET_INVENTORY_HOLDOFF),
                predecessor_config_sha256=digest(CONFIG),model=reference["frozen_model"],
                protocol_sha256=reference["independent_protocol_sha256"],dataset=reference["dataset"],
                primary_references=reference["primary_references"],success=reference["success"],
                workflow_sha256={name:digest(Path(__file__).with_name(name)) for name in
                                 ("prospective_confirmation.py","independent_workflow.py","independent_plan.py")},
                trusted_timestamp_ca_sha256=trust_hash)


def save_once(path,body):
    if path.is_file():
        if read_json(path)!=body:
            raise ValueError(f"Immutable receipt differs: {path.name}")
    else:
        save(path,body)


def openssl(*args):
    exe=shutil.which("openssl") or Path("C:/Program Files/Git/usr/bin/openssl.exe")
    bundled=Path(exe).parents[1]/"ssl/openssl.cnf"
    if bundled.is_file():
        args=(*args,"-config",bundled)
    proc=subprocess.run([str(exe),"ts",*map(str,args)],capture_output=True,text=True,check=True,timeout=30)
    return proc.stdout


def timestamp_time(payload,token,ca):
    """Authenticate both the signed imprint and the signing chain before using genTime."""
    text=openssl("-reply","-in",token,"-text")
    times=[line.partition(":")[2].strip().removesuffix(" GMT") for line in text.splitlines()
           if line.startswith("Time stamp:")]
    if len(times)!=1:
        raise ValueError("Missing signed timestamp time")
    fmt="%b %d %H:%M:%S.%f %Y" if "." in times[0] else "%b %d %H:%M:%S %Y"
    stamp=datetime.strptime(times[0],fmt).replace(tzinfo=UTC)
    openssl("-verify","-in",token,"-data",payload,"-CAfile",ca,"-attime",int(stamp.timestamp()))
    return stamp


def scope(home,role):
    path=home/"plan.json"
    info=read_json(path)
    checksum=digest(path)
    if info!=draft(utc(info["first_issue"]),info.get("trusted_timestamp_ca_sha256")):
        raise ValueError("Prospective plan differs from the frozen system")
    receipt=home/f"authorized_{role}.json"
    if not receipt.is_file():
        raise PermissionError(f"Explicit {role} authorization is absent")
    auth=read_json(receipt)
    if (auth.get("role"),auth.get("plan_sha256"),auth.get("explicitly_authorized"))!=(role,checksum,True) or not auth.get(
            "authorization_reference"):
        raise PermissionError("Authorization must bind the exact prospective plan")
    ca=home/"trust.pem"
    if not ca.is_file() or digest(ca)!=info["trusted_timestamp_ca_sha256"]:
        raise PermissionError("The externally designated timestamp trust anchor is missing")
    if timestamp_time(path,home/"registration.tsr",ca)>=utc(info["first_issue"]):
        raise PermissionError("Prospective registration must predate the first issue")
    return info,checksum,auth,ca


def check_capture(issue,state,capture,roster,cfg,model):
    """Check supplied source lineage and all anchors actually used by the model."""
    recorded=utc(capture["captured_utc"])
    if state.time!=issue or recorded>issue:
        raise ValueError("Input snapshot escaped its issue cutoff")
    start,end=input_windows(issue,cfg)[1]
    collection=cfg["weather"]["collection"]
    expected={f"{collection}/{start+h*HOUR:%Y%m%dT%H}" for h in range(25)}
    weather=roster["era5"]
    if set(weather)!=expected or any(ee_ingest(version)>recorded for version in weather.values()):
        raise ValueError("All 25 exact ERA5 vintages must be available during capture")
    weather_latest=max(ee_ingest(v) for v in weather.values())
    if (state.weather_end!=end or state.weather_released is None or
            not weather_latest<=state.weather_released<=recorded or state.weather is None or not np.isfinite(state.weather).all()):
        raise ValueError("The captured ERA5 day lacks exact frozen weather support")
    if capture["older_pending_accounted"] is not True or capture["last_finite_lineage_attestation"] is not True:
        raise ValueError("Gas seed and pending-release lineage must be attested")
    for j,p in enumerate(PRODUCTS):
        anchors={}
        collection=cfg["s5p"][p]["collection"]
        for row in roster["gas"][p]:
            begin=utc(row["window_start"])
            sources=row["source_versions"]
            if not sources or any(not name.startswith(collection+"/") for name in sources):
                raise ValueError("Gas anchor has missing or unexpected source assets")
            release=max(begin+3*FIVE,utc(row["latest_l3_processing_utc"]),*(ee_ingest(v) for v in sources.values()))
            age=(issue-begin).days
            if ((issue-begin)%FIVE or age in anchors or release>recorded or age<15 or
                    utc(row["latest_l3_processing_utc"])<begin):
                raise ValueError("Gas anchor violates the frozen cadence or source-vintage cutoff")
            anchors[age]=int(np.ceil(release.timestamp()))
        for age in np.unique(state.ages[j][state.ages[j]>=0]):
            if age not in anchors or not (state.released[j][state.ages[j]==age]==anchors[age]).all():
                raise ValueError("Per-cell release times are missing sealed gas anchor lineage")
    if not np.isfinite(state.weather[:,model.arrays["lookup"][0],model.arrays["lookup"][1]][:,model.arrays["domain"]]).all():
        raise ValueError("Weather mapping must cover the frozen domain")
    return recorded


def issue_path(home,stamp):
    return home/"predictions"/stamp.date().isoformat()


def forecast(home,stamp,now):
    info,checksum,_,_ = scope(home,"predictor")
    if z(stamp) not in info["issue_origins"] or now>stamp:
        raise PermissionError("Missing the issue deadline precludes a retrospective fill")
    model,bundle,_,_,cfg,*_=frozen()
    with mutex(home/"predictions"),threadpool_limits(limits=2):
        inbox=home/"inbox"/stamp.date().isoformat()
        capture=read_json(inbox/"capture.json")
        roster=read_json(inbox/"roster.json")
        if (capture.get("issue"),capture.get("issue_sha256"),capture.get("roster_sha256"),capture.get("plan_sha256"))!=(
                z(stamp),digest(inbox/"issue.json"),digest(inbox/"roster.json"),checksum):
            raise ValueError("Capture receipt does not bind the staged predictor inputs")
        state,meta=open_issue(inbox,bundle)
        if meta["source_mode"]!="external_issue_receipt" or utc(capture["captured_utc"])>now:
            raise ValueError("Forecast requires a live custody receipt")
        recorded=check_capture(stamp,state,capture,roster,cfg,model)
        receipt=publish_prediction(home/"predictions",state,model,checksum)
        out=issue_path(home,stamp)
        save_once(out/"commitment.json",dict(issue=z(stamp),plan_sha256=checksum,captured_utc=z(recorded),
                  forecast_sha256=receipt,capture_sha256=digest(inbox/"capture.json"),roster_sha256=digest(inbox/"roster.json")))
        query=out/"commitment.tsq"
        if not query.exists():
            openssl("-query","-data",out/"commitment.json","-sha256","-cert","-out",query)
        return query


def verify_issue_archive(home,stamp,checksum,ca,now):
    out=issue_path(home,stamp)
    commit=out/"commitment.json"
    data=read_json(commit)
    if (data["issue"],data["plan_sha256"],data["forecast_sha256"])!=(z(stamp),checksum,digest(out/"forecast.json")):
        raise ValueError("Forecast commitment mismatch")
    inbox=home/"inbox"/stamp.date().isoformat()
    capture=read_json(inbox/"capture.json")
    meta=read_json(inbox/"issue.json")
    if (data["capture_sha256"]!=digest(inbox/"capture.json") or data["roster_sha256"]!=digest(inbox/"roster.json") or
            capture["issue_sha256"]!=digest(inbox/"issue.json") or meta["lineage_sha256"]!=digest(inbox/"lineage.json") or
            meta["arrays_sha256"]!=digest(inbox/"inputs.npz")):
        raise ValueError("Captured issue lineage changed before cohort sealing")
    token=out/"commitment.tsr"
    signed=timestamp_time(commit,token,ca)
    if not utc(data["captured_utc"])<=signed<=stamp:
        raise ValueError("Forecast or capture was not externally committed before cutoff")
    cutoff=read_json(out/"cutoff_check.json")
    if (cutoff.get("issue"),cutoff.get("roster_sha256"),cutoff.get("no_new_eligible_vintage"))!=(
            z(stamp),data["roster_sha256"],True) or not stamp<=utc(cutoff["checked_utc"])<=now:
        raise ValueError("Close-of-issue roster reconciliation failed")
    cutoff_token=out/"cutoff_check.tsr"
    if not utc(cutoff["checked_utc"])<=timestamp_time(out/"cutoff_check.json",cutoff_token,ca)<=now:
        raise ValueError("Close-of-issue reconciliation lacks a valid external time receipt")
    return dict(forecast_sha256=data["forecast_sha256"],commitment_sha256=digest(commit),token_sha256=digest(token),
                cutoff_receipt_sha256=digest(out/"cutoff_check.json"),cutoff_token_sha256=digest(cutoff_token))


def cohort_seal(home,now):
    info,checksum,_,ca=scope(home,"predictor")
    dates=list(map(utc,info["issue_origins"]))
    if now<dates[-1]:
        raise PermissionError("The prospective cohort is still issuing forecasts")
    with mutex(home/"predictions"):
        records={z(i):verify_issue_archive(home,i,checksum,ca,now) for i in dates}
        index=home/"predictions/prediction_index.json"
        save_once(index,dict(run_config_sha256=checksum,forecasts={date:r["forecast_sha256"] for date,r in records.items()},
                             issue_clock_receipts=records))
        prediction_seal(index.parent,dates,checksum)
        return index


def target_gate(home,now):
    info,checksum,auth,ca=scope(home,"target")
    if now<utc(info["target_inventory_not_before"]):
        raise PermissionError("The predeclared label maturity window is still open")
    index=cohort_seal(home,now)
    overlap=home/"blinded_overlap.json"
    attestation=read_json(overlap)
    if (attestation.get("prediction_index_sha256"),attestation.get("all_overlap_causal"),
            attestation.get("target_payloads_read"))!=(digest(index),True,0):
        raise PermissionError("The blinded source-role overlap was not cleared")
    registration=home/"final_registration.json"
    expected=dict(plan_sha256=checksum,prediction_index_sha256=digest(index),blinded_overlap_sha256=digest(overlap))
    if read_json(registration)!=expected or any(auth.get(k)!=v for k,v in expected.items()):
        raise PermissionError("Target authorization must bind the externally registered forecast and overlap seals")
    if not utc(info["last_issue"])<=timestamp_time(registration,home/"final_registration.tsr",ca)<=now:
        raise PermissionError("Final registration timestamp falls outside the permitted interval")
    save_once(home/"target_gate_receipt.json",dict(**expected,status="READY_FOR_SEPARATE_TARGET_CUSTODIAN",
              target_end_exclusive=info["target_end_exclusive"],target_payloads_read=0))
    return home/"target_gate_receipt.json"


def target_inventory(home,info,checksum,auth,ca,rows,now):
    """Verify a separately timestamped target source manifest before rendering any values."""
    path=home/"target_metadata_ledger.json"
    if not path.is_file() or digest(path)!=auth.get("target_metadata_ledger_sha256"):
        raise PermissionError("Explicit target authorization must also bind the metadata-only orbit roster")
    record=read_json(path)
    observed=utc(record["captured_utc"])
    if (record["plan_sha256"]!=checksum or
            not utc(info["target_inventory_not_before"])<=observed<=timestamp_time(path,home/"target_metadata_ledger.tsr",ca)<=now):
        raise ValueError("Target roster capture falls outside the registered schedule")
    expected={(r["product"],r["start"]) for r in rows}
    gas=record["gas"]
    found={(product,day) for product,dates in gas.items() for day in dates}
    if found!=expected:
        raise ValueError("The target roster must cover the exact 357 pollutant windows")
    for product,day in expected:
        row=gas[product][day]
        prefix=info["dataset"]["s5p"][product]["collection"]+"/"
        if (row.get("valid_metadata") is not True or not row.get("sources") or any(
                not key.startswith(prefix) or ee_ingest(version)>observed for key,version in row["sources"].items())):
            raise ValueError("Target source roster has unknown, late or out-of-scope contributors")
    return dict(gas=gas)


def run_targets(home,action,now,batch):
    gate=read_json(target_gate(home,now))
    info,checksum,auth,ca=scope(home,"target")
    model,bundle,_,base,cfg,boundary,grid,domain=frozen()
    issues,_,rows=planned(utc(info["first_issue"]),cfg)
    ledger=target_inventory(home,info,checksum,auth,ca,rows,now)
    if action=="acquire-targets":
        role=home/"targets"
        seal_role(role,checksum,rows)
        ee=initialize(base["project"])
        ee.data.setMaxRetries(0)
        return acquire(ee,role,rows,ledger,cfg,boundary,grid,domain,bundle["weather_grid"],batch)
    with mutex(home/"evaluation"):
        score(model,issues,rows,ledger,cfg,grid,domain,home,checksum,gate["prediction_index_sha256"])
    return home/"evaluation/completed.json"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("draft","forecast","seal","target-gate","acquire-targets","score"))
    parser.add_argument("--run",type=Path)
    parser.add_argument("--first")
    parser.add_argument("--issue")
    parser.add_argument("--trust-cert",type=Path)
    parser.add_argument("--batch",type=int,choices=range(1,25),default=16)
    args=parser.parse_args()
    now=datetime.now(UTC)
    if args.action=="draft":
        start=utc(args.first) if args.first else first_issue(now)
        if start<=now:
            parser.error("Choose a still-future cohort start")
        path=args.run/"plan.json" if args.run else DEFAULT_DRAFT
        if args.trust_cert and not args.run:
            parser.error("Timestamp trust requires a separate designated run directory")
        save_once(path,draft(start,digest(args.trust_cert) if args.trust_cert else None))
        if args.trust_cert:
            dest=args.run/"trust.pem"
            if not dest.exists():
                shutil.copyfile(args.trust_cert,dest)
            if digest(args.trust_cert)!=digest(dest):
                raise ValueError("Timestamp trust anchor differs from the designated certificate")
        print(path)
    elif args.run is None:
        parser.error("Supply the independently designated run directory")
    elif args.action=="forecast":
        if not args.issue:
            parser.error("Specify the scheduled UTC issue")
        print(forecast(args.run,utc(args.issue),now))
    elif args.action=="seal":
        print(cohort_seal(args.run,now))
    elif args.action=="target-gate":
        print(target_gate(args.run,now))
    else:
        print(run_targets(args.run,args.action,now,args.batch))


if __name__=="__main__":
    main()
