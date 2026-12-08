"""Separately registered predictor-only continuation of the single-analyst replay."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from . import single_analyst_lineage_recovery as recovery
from . import single_analyst_retrospective as study
from .contract import PRODUCTS, digest, read_json, utc, z
from .independent_workflow import (PinnedProvider, mutex, overlap_check, prediction_seal,
                                   publish_prediction, source_inventory, verify_versions)
from .prospective_confirmation import save_once
from .remote import initialize
from .single_analyst_replay_verification import check_arrays
from .v3a import export_row
from .v3a_residual import verify_seals
from .verify import verify_product

RUN = study.ROOT/"experiments/AIRQ_ASTRA_MISSINGNESS_SUPPLEMENT_20261130"
PROTOCOL = study.ROOT/"AIRQ_ASTRA_MISSINGNESS_SUPPLEMENT_PROTOCOL.md"
PRIOR = study.frozen_runner.RUN
PRIOR_REPORT = study.ROOT/"predictor_replay_blocked_verification.json"
EXPOSURE = "SUPPLEMENTARY_PREDICTOR_ONLY_AUTHORIZED_NO_TARGET_ACCESS"


class Replay:
    def __init__(self):
        spec,self.parent_hash,self.reference,self.ledger,self.issues,self.rows,self.targets=study.specification()
        self.spec=spec
        study.require("predictor",self.parent_hash,spec["source_inventory_sha256"])
        if any((path/p).exists() for path in (RUN,PRIOR)
               for p in ("targets","evaluation","authorized_target.json")) or any(
               (study.ROOT/f"single_analyst_{p}.json").exists()
               for p in ("approved_target","target_access_started","result_seal")):
            raise PermissionError("The supplementary predictor role closes before target access")
        self.model,self.bundle,self.protected,self.base,self.cfg,self.boundary,self.grid,self.domain=study.baseline.frozen()
        self.prior_report=read_json(PRIOR_REPORT)
        self.work=RUN/"predictor_inputs"
        self.ee=None

    def register(self):
        paths={p.relative_to(PRIOR).as_posix():digest(p) for folder in
               ("predictor_inputs","lineage_recovery","zero_support_diagnostic")
               for p in (PRIOR/folder).rglob("*") if p.is_file() and p.name!="worker.lock"}
        actual=sum(name.startswith("predictor_inputs/s5p/") and name.endswith("/record.json") for name in paths)
        if actual!=self.prior_report["predictors_verified"]:
            raise ValueError("Original verified predictor count drifted")
        cache=RUN/"predecessor_cache_index.json"
        save_once(cache,paths)
        save_once(RUN/"supplement_config.json",dict(
            study="SINGLE_ANALYST_MISSINGNESS_SUPPLEMENT",parent_config_sha256=self.parent_hash,
            source_inventory_sha256=self.spec["source_inventory_sha256"],model=self.spec["frozen_model"],
            frozen_criteria=self.spec["frozen_criteria"],cases=self.spec["cases"],
            issues=[z(t) for t in self.issues],exposure=self.spec["exposure"],
            original_positive_support_status="FAILED",prior_blocker_sha256=digest(PRIOR_REPORT),
            supplementary_protocol_sha256=digest(PROTOCOL),cache_index_sha256=digest(cache),
            worker_sha256=digest(Path(__file__)),recovery_sha256=digest(Path(recovery.__file__)),
            allow_only_independently_verified_empty_windows=True,impute_targets=False,
            minimum_supported_temporal_blocks=4,retain_empty_issue_slots=True))
        cfg=RUN/"supplement_config.json"
        save_once(RUN/"approved_predictor.json",dict(config_sha256=digest(cfg),scope=EXPOSURE,
                  authorization_reference="2026-11-30 user authorization for supplementary missingness-aware predictor replay",
                  accepted_original_confirmation_failure=True))
        for name in paths:
            study.copy_once(PRIOR/name,RUN/name)
        print(f"Registered supplementary config {digest(cfg)} and copied {actual} verified predictors",flush=True)

    def gate(self):
        cfg=RUN/"supplement_config.json"
        self.checksum=digest(cfg)
        config=read_json(cfg)
        approval=read_json(RUN/"approved_predictor.json")
        checks={"parent_config_sha256":self.parent_hash,"source_inventory_sha256":self.spec["source_inventory_sha256"],
                "prior_blocker_sha256":digest(PRIOR_REPORT),"worker_sha256":digest(Path(__file__)),
                "recovery_sha256":digest(Path(recovery.__file__)),"supplementary_protocol_sha256":digest(PROTOCOL),
                "cache_index_sha256":digest(RUN/"predecessor_cache_index.json")}
        if (any(config[k]!=v for k,v in checks.items()) or approval["config_sha256"]!=self.checksum or
                approval["scope"]!=EXPOSURE or config["issues"]!=[z(t) for t in self.issues] or
                config["cases"]!=self.spec["cases"] or config["frozen_criteria"]!=self.spec["frozen_criteria"]):
            raise PermissionError("Supplementary gate differs from the fixed scientific scope")
        if read_json(self.work/"plan.json")!={"independent_spec_sha256":self.parent_hash,"planned":self.rows}:
            raise ValueError("Original predictor plan drifted")

    def empty_receipt(self,row):
        return RUN/"verified_empty"/row["directory"]/"evidence.json"

    def prove_empty(self,row,entry,arrays_sha,*,existing=None):
        proof_dir=RUN/"zero_support_diagnostic"/row["directory"]
        path=self.empty_receipt(row)
        pin_evidence={}
        if existing is not None:
            previous=read_json(existing)
            if (previous["row"]!=row or previous["withheld_array_sha256"]!=arrays_sha or
                    digest(existing)!=self.prior_report["blocker"]["diagnostic_sha256"]):
                raise ValueError("Original verified empty predictor drifted")
            pin_evidence=previous["verified_zero_support_by_asset"]
        elif path.is_file():
            pin_evidence=read_json(path)["pin_evidence"]
        else:
            pins=tuple(entry["sources"].items())
            for offset in range(0,len(pins),8):
                batch=[(asset,v) for asset,v in pins[offset:offset+8]
                       if not (proof_dir/asset.rsplit("/",1)[1]/"receipt.json").exists()]
                if len(batch)>1:
                    try:
                        recovery.prove_batch(self.ee,row,batch,entry,self.cfg,self.grid,self.domain,proof_dir,disjoint=False)
                    except self.ee.EEException:
                        print(f"Grouped empty-window check unavailable for {row['directory']}",flush=True)
                for asset,v in batch:
                    recovery.prove_source(self.ee,row,asset,v,entry,self.cfg,self.grid,self.domain,
                                          proof_dir/asset.rsplit("/",1)[1],disjoint=False)
            pin_evidence={asset:dict(path=pin.relative_to(RUN).as_posix(),sha256=digest(pin))
                          for asset in entry["sources"]
                          for pin in [proof_dir/asset.rsplit("/",1)[1]/"receipt.json"]}
        if set(pin_evidence)!=set(entry["sources"]):
            raise ValueError("Empty window evidence lacks exact pinned roster coverage")
        for asset,ref in pin_evidence.items():
            receipt=RUN/ref["path"]
            if digest(receipt)!=ref["sha256"]:
                raise ValueError("An empty-window evidence receipt changed")
            recovery.prove_source(None,row,asset,entry["sources"][asset],entry,self.cfg,self.grid,self.domain,
                                  receipt.parent,disjoint=False)
        save_once(path,dict(row=row,config_sha256=self.checksum,pin_evidence=pin_evidence,
                           ready_at_utc=entry["ready_at_utc"],arrays_sha256=arrays_sha,accepted_cells=0))

    def reuse_blocked(self,row,entry):
        key=row["directory"]
        diagnostic=RUN/self.prior_report["blocker"]["receipt"]
        audit=read_json(diagnostic)
        source,= (p for p in (self.work/"staging").glob(f"*/{key}/record.json")
                  if digest(p)==audit["withheld_record_sha256"])
        stage=source.parents[len(Path(key).parts)]
        result=verify_product(stage,row,self.cfg,self.grid,self.domain)
        verify_versions(read_json(source),entry["sources"])
        if result["n_valid_cells"]!=0:
            raise ValueError("Prior zero-support diagnosis differs from the staged arrays")
        self.prove_empty(row,entry,result["arrays_sha256"],existing=diagnostic)
        for name in ("arrays.npz","record.json"):
            study.copy_once(source.parent/name,self.work/key/name)
        print(f"REUSED independently verified empty window {key}",flush=True)

    def verified_row(self,row,entry):
        result=recovery.verify_recovery(self.work,row,entry,self.cfg,self.grid,self.domain,
                                        self.parent_hash,allow_empty=True)
        if result["n_valid_cells"]==0:
            if not self.empty_receipt(row).is_file():
                raise ValueError("A predictor with zero support lacks a sealed proof")
            self.prove_empty(row,entry,result["arrays_sha256"])
        return result

    def acquire(self):
        self.gate()
        with mutex(RUN/"locks"),mutex(self.work):
            for i,row in enumerate(self.rows,1):
                key=row["directory"]
                entry=source_inventory(self.ledger,row)
                if not study.frozen_runner.looks_released(row,entry,self.issues[-1]):
                    raise ValueError(f"Pinned predictor release drifted for {key}")
                if not (self.work/key/"record.json").exists():
                    if key==self.prior_report["blocker"]["row"]["directory"]:
                        self.reuse_blocked(row,entry)
                    else:
                        self.fetch(row,entry)
                self.verified_row(row,entry)
                if i%15==0 or i==len(self.rows):
                    print(f"Verified {i}/{len(self.rows)} supplementary predictors",flush=True)

    def fetch(self,row,entry):
        if self.ee is None:
            self.ee=initialize(self.base["project"])
            self.ee.data.setMaxRetries(0)
        key=row["directory"]

        def check(parent,item,result):
            verify_versions(read_json(parent/key/"record.json"),entry["sources"])
            if result["n_valid_cells"]==0:
                self.prove_empty(item,entry,result["arrays_sha256"])

        prior=recovery.failed_render(self.work,row,entry["sources"])
        if prior is None:
            status=export_row(PinnedProvider(self.ee,entry["sources"]),self.work,self.cfg,self.boundary,
                              self.grid,self.domain,row,workload="airq-missingness-supplement",check_extra=check)
            if status!="MEASURED":
                prior=recovery.failed_render(self.work,row,entry["sources"])
        while prior is not None:
            status=recovery.recover(self.ee,self.work,row,entry,self.cfg,self.boundary,self.grid,self.domain,
                                    prior,self.parent_hash,check_support=check)
            if status=="MEASURED" or prior[2] is not None:
                break
            prior=recovery.failed_render(self.work,row,entry["sources"])
            if prior is not None and prior[2] is None:
                raise RuntimeError(f"Recovery did not advance the withheld attempt for {key}")
        if status!="MEASURED":
            raise RuntimeError(f"Supplementary acquisition stopped on {key}: {status}")

    def predict(self):
        self.gate()
        t=perf_counter()
        items,receipts,support={}, {}, {}
        for row in self.rows:
            key=row["directory"]
            pin=source_inventory(self.ledger,row)
            check=self.verified_row(row,pin)
            payload=self.work/key/"arrays.npz"
            receipts[key]=digest(self.work/key/"record.json")
            support[key]=dict(valid_cells=check["n_valid_cells"],negative_cells=check["negative_cells"],
                              zeros=check["exact_zeros"])
            if check["n_valid_cells"]==0:
                support[key]["empty_evidence_sha256"]=digest(self.empty_receipt(row))
            with np.load(payload,allow_pickle=False) as saved:
                items[key]=(utc(pin["ready_at_utc"]),int(utc(row["start"]).timestamp())//86400,
                            PRODUCTS.index(row["product"]),saved["values"][0])
        path=RUN/"predictions"
        with mutex(RUN/"locks"),mutex(path),threadpool_limits(limits=2):
            forecasts,history={},{}
            replay=study.frozen_runner
            shape=(len(PRODUCTS),*self.domain.shape)
            for issue in replay.replay_states(self.issues,items.values(),shape):
                forecasts[z(issue.time)]=publish_prediction(path,issue,replay.RetrospectiveMaps(self.model),self.checksum)
                history[z(issue.time)]={p:int((issue.ages[j,self.domain]>=0).sum()) for j,p in enumerate(PRODUCTS)}
            support_path=RUN/"predictor_missingness_audit.json"
            save_once(support_path,dict(predictors=support,target_overlap=overlap_support(self.issues,self.targets,support)))
            save_once(path/"prediction_index.json",dict(run_config_sha256=self.checksum,forecasts=forecasts,
                predictor_metadata_sha256=self.spec["source_inventory_sha256"],receipts=receipts,
                history_cells=history,predictor_missingness_audit_sha256=digest(support_path)))
            index=prediction_seal(path,self.issues,self.checksum)
            overlap=overlap_check(self.issues,self.rows,self.targets,self.ledger,index,RUN)
            for issue in replay.replay_states(self.issues,items.values(),shape):
                if (issue.released>int(issue.time.timestamp())).any():
                    raise ValueError("Replayed issue includes future-released data")
                folder=path/issue.time.date().isoformat()
                check_arrays(folder/"inputs.npz",dict(history=issue.history,ages=issue.ages,released=issue.released))
                check_arrays(folder/"maps.npz",replay.RetrospectiveMaps(self.model).predict(issue,True))
            verify_seals(self.protected)
            before=read_json(RUN/"predecessor_cache_index.json")
            verify_seals({PRIOR/name:sha for name,sha in before.items()})
            save_once(RUN/"forecast_seal.json",dict(config_sha256=self.checksum,prediction_index_sha256=index,
                causal_overlap_sha256=overlap,verified_predecessor_seals=len(self.protected),
                original_cache_files_verified=len(before),issues_sealed=len(forecasts),
                bitwise_reproduced_issues=len(forecasts),predictors_verified=len(receipts),
                verified_empty_predictors=sum(item["valid_cells"]==0 for item in support.values()),
                independently_blinded=False,operational_confirmation=False,
                target_only_payload_reads=0,scoring_runs=0))
        print(f"Sealed and reproduced {len(forecasts)} issues in {perf_counter()-t:.2f}s",flush=True)


def overlap_support(issues,targets,support):
    runner=study.frozen_runner
    keys={row["directory"] for row in targets}
    result=[]
    for product in PRODUCTS:
        for lead in runner.LEADS:
            if (product,lead)==runner.EXCLUDED:
                result.append(dict(product=product,horizon_days=lead,scheduled=len(issues),excluded=True))
                continue
            tally=Counter()
            empty=[]
            for stamp in issues:
                key=runner.gas_row(product,runner.target_window(stamp,lead)[0])["directory"]
                if key not in keys:
                    raise ValueError("Forecast case differs from the sealed target inventory")
                if key not in support:
                    tally["target_only_unknown"]+=1
                elif support[key]["valid_cells"]==0:
                    tally["overlap_verified_empty"]+=1
                    empty.append(z(stamp))
                else:
                    tally["overlap_positive_support"]+=1
            result.append(dict(product=product,horizon_days=lead,scheduled=len(issues),excluded=False,
                **{k:tally[k] for k in ("overlap_positive_support","overlap_verified_empty","target_only_unknown")},
                empty_issues_utc=empty))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","acquire","predict"))
    args=parser.parse_args()
    getattr(Replay(),args.action)()
