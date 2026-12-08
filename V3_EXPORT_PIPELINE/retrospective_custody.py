"""Prepare a payload-free custody kit and verify a sealed predictor-only handoff."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"s2_earthsearch"))  # Resolve the shipped, sealed local dependency.

from .contract import HERE, ROOT, digest, read_json
from .independent_plan import FINAL
from .independent_workflow import prediction_seal, source_inventory, verify_versions
from .prospective_confirmation import save_once
from .retrospective_validation import CONFIG, OPERATIONAL_CONFIG, RUN, frozen, load_spec, permission, run
from .v3a_multiyear import PILOT, RUN as MULTIYEAR

REQUIREMENTS = ("numpy", "rasterio", "pyproj", "shapely", "requests", "scipy", "threadpoolctl", "earthengine-api", "pytest")
CONFIG_SHA256 = "59d60132289002a24dbe79ffd41a212c2d3b14cec9599c1abe55d35a39f78078"
SOURCE_SHA256 = "fe49dcfecd4bf9516e5eef8e070ef6ed38c97764c7ffbddc0d10e6e765705095"


def scope():
    info,checksum,ledger,dates,predictors,targets=load_spec()
    if checksum!=CONFIG_SHA256 or info["source_inventory_sha256"]!=SOURCE_SHA256:
        raise ValueError("Scope differs from the already authorized config and inventory")
    return info,checksum,ledger,dates,predictors,targets


def package(path):
    info,*_=scope()
    _,_,protected,*_=frozen()
    files={*protected,CONFIG,OPERATIONAL_CONFIG,ROOT/"V3A_EXPERIMENT_REGISTRY.json",
           ROOT/"AIRQ_ASTRA_RETROSPECTIVE_VALIDATION_PROTOCOL.md",
           RUN/"source_inventory.json",RUN/"outputs/metrics/data_audit.json",
           FINAL/"input_seal.json",FINAL/"bundle/config.json",
           PILOT/"plan.json",PILOT/"domain.npy",MULTIYEAR/"domain.npy",
           *(MULTIYEAR/"source_snapshot"/name for name in read_json(MULTIYEAR/"plan.json")["source_sha256"]),
           *HERE.glob("*.py"),HERE/"retrospective_custody.ps1",
           *(ROOT/"s2_earthsearch/airq_s2_earthsearch").glob("*.py"),
           HERE/"tests/test_retrospective_validation.py",HERE/"tests/test_independent_preparation.py",
           FINAL/"synthetic_issue/issue.json",FINAL/"synthetic_issue/inputs.npz"}
    allowed_arrays={FINAL/"bundle/model.npz",FINAL/"synthetic_issue/inputs.npz",
                    PILOT/"domain.npy",MULTIYEAR/"domain.npy"}
    if {p for p in files if p.suffix in (".npy",".npz")}!=allowed_arrays:
        raise ValueError("Unexpected array in the custody handoff")
    manifest={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}
    path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(path,"x",compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for p in sorted(files):
            archive.write(p,p.relative_to(ROOT).as_posix())
        archive.writestr("custody_manifest.json",json.dumps(dict(files=manifest,config_sha256=CONFIG_SHA256,
                         inventory_sha256=SOURCE_SHA256,protocol_sha256=info["retrospective_protocol_sha256"]),indent=2))
        archive.writestr("custody_requirements.txt","".join(f"{name}=={version(name)}\n" for name in REQUIREMENTS))
    print(f"{len(files)} sealed inputs and static files, {path.stat().st_size} bytes")


def verify_kit():
    manifest=read_json(ROOT/"custody_manifest.json")
    for name,expected in manifest["files"].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or digest(path)!=expected:
            raise ValueError(f"Custody kit integrity failed for {name}")
    _,_,_,dates,predictors,targets=scope()
    _,_,protected,*_=frozen()
    print(f"{len(manifest['files'])} files, {len(protected)} frozen seals, {len(dates)} issues")
    print(f"{len(predictors)} predictors, {len(targets)} sealed target keys")


def require_custody(checksum):
    auth=permission(RUN/"authorized_predictor.json","predictor",checksum,
                    (("source_inventory_sha256",SOURCE_SHA256),("predictor_custodian_blinding_attested",True)))
    record_path=ROOT/"local_custody_record.json"
    if not record_path.is_file() or auth.get("custody_record_sha256")!=digest(record_path):
        raise PermissionError("Custody evidence is missing or differs from the role receipt")
    record=read_json(record_path)
    if (not record.get("custodian_sid") or not record.get("analyst_sid") or
            record["custodian_sid"]==record["analyst_sid"] or not record.get("custodian_reference")):
        raise PermissionError("Independent custody was not attested")
    if any((RUN/p).exists() for p in ("targets","evaluation","authorized_target.json")):
        raise ValueError("Target role present in the predictor checkout")
    return auth["custody_record_sha256"]


def verify_predictor_output():
    _,checksum,ledger,dates,predictors,targets=scope()
    custody_hash=require_custody(checksum)
    pred=RUN/"predictions"
    pred_hash=prediction_seal(pred,dates,checksum)
    index=read_json(pred/"prediction_index.json")
    receipts={}
    transport=elapsed=0
    for row in predictors:
        key=row["directory"]
        folder=RUN/"predictor_inputs"/key
        path=folder/"record.json"
        doc=read_json(path)
        verify_versions(doc,source_inventory(ledger,row)["sources"])
        if doc["units"]["column"]!="mol m-2" or digest(folder/"arrays.npz")!=doc["arrays_sha256"]:
            raise ValueError(f"Predictor receipt integrity failed for {key}")
        receipts[key]=digest(path)
        transport+=doc["transport_bytes"]
        elapsed+=doc["elapsed_seconds"]
    if receipts!=index["receipts"]:
        raise ValueError("Prediction index does not match the predictor receipts")
    overlap=RUN/"blinded_overlap.json"
    isolation=read_json(overlap)
    shared={r["directory"] for r in predictors}&{r["directory"] for r in targets}
    if isolation["prediction_index_sha256"]!=pred_hash or set(isolation["shared_source_windows"])!=shared:
        raise ValueError("The blinded overlap receipt does not bind the complete predictor plan")
    report=dict(predictors_verified=len(receipts),forecasts_sealed=len(dates),overlap_keys=len(shared),
                target_payloads_read=0,successful_transport_bytes=transport,active_export_seconds=round(elapsed,2),
                config_sha256=checksum,source_inventory_sha256=SOURCE_SHA256,
                prediction_index_sha256=pred_hash,blinded_overlap_sha256=digest(overlap),
                custody_record_sha256=custody_hash)
    save_once(ROOT/"predictor_integrity.json",report)
    print(f"{len(receipts)} predictor composites and {len(dates)} issues independently reverified")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("package","preflight","acquire-predictors","predict","verify"))
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    if args.action=="package":
        if args.archive is None:
            parser.error("Provide the local custody archive destination")
        package(args.archive)
    elif args.action=="preflight":
        verify_kit()
    elif args.action=="verify":
        verify_predictor_output()
    else:
        require_custody(scope()[1])
        run(args.action,16)
