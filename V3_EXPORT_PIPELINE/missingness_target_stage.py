"""Authorized target role and one-time evaluation for the sealed missingness supplement."""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

from . import missingness_metrics as metrics
from . import missingness_supplement as s
from . import missingness_target_scoring as scoring
from .contract import digest, read_json, z
from .independent_workflow import mutex, overlap_check, prediction_seal, seal_role, source_inventory
from .prospective_confirmation import save_once
from .v3a_residual import verify_seals

AUTH = s.RUN/"authorized_target.json"
EVALUATION = s.RUN/"evaluation"


class TargetStage(s.Replay):
    def __init__(self):
        self.spec,self.parent_hash,self.reference,self.ledger,self.issues,self.rows,self.targets=s.study.specification()
        s.study.require("predictor",self.parent_hash,self.spec["source_inventory_sha256"])
        if any((s.PRIOR/name).exists() for name in ("targets","evaluation","authorized_target.json")):
            raise PermissionError("The failed original protocol must remain untouched")
        self.model,self.bundle,self.protected,self.base,self.cfg,self.boundary,self.grid,self.domain=s.study.baseline.frozen()
        self.prior_report=read_json(s.PRIOR_REPORT)
        self.work=s.RUN/"predictor_inputs"
        self.ee=None
        self.gate()
        self.predictors=self.work
        self.work=s.RUN/"targets"
        self.path=s.RUN/"predictions"

    def binding(self):
        index=prediction_seal(self.path,self.issues,self.checksum)
        overlap=s.RUN/"blinded_overlap.json"
        seal=read_json(s.RUN/"forecast_seal.json")
        binding=dict(config_sha256=self.checksum,prediction_index_sha256=index,causal_overlap_sha256=digest(overlap))
        if (any(seal[k]!=v for k,v in binding.items()) or seal["bitwise_reproduced_issues"]!=len(self.issues)
                or seal["predictors_verified"]!=len(self.rows)):
            raise ValueError("Supplementary prediction seal changed")
        if overlap_check(self.issues,self.rows,self.targets,self.ledger,index,s.RUN)!=binding["causal_overlap_sha256"]:
            raise ValueError("Causal-overlap seal changed")
        return binding

    def verify_predecessors(self):
        verify_seals(self.protected)
        cache=read_json(s.RUN/"predecessor_cache_index.json")
        verify_seals({s.PRIOR/name:sha for name,sha in cache.items()})
        verify_seals({s.RUN/name:sha for name,sha in cache.items()})
        audit=read_json(s.RUN/"outputs/metrics/data_audit.json")
        if digest(Path(metrics.__file__))!=audit["scorer_fixture_kernel_sha256"]:
            raise ValueError("The previously tested scoring kernel changed")
        return len(cache)

    def authorize(self,binding,approval_hashes,ref,accepted):
        if not accepted or not ref or approval_hashes!=binding:
            raise PermissionError("Target approval must bind all three literal digests and exposure consent")
        body=dict(**binding,role="SUPPLEMENTARY_TARGET_ACQUISITION_AND_ONE_SCORE",
                  full_exposure_accepted=True,original_protocol_confirmation=False,
                  authorization_reference=ref,source_inventory_sha256=self.spec["source_inventory_sha256"],
                  source_target_rows=len(self.targets),scoring_slots=len(self.spec["cases"]),
                  stage_code_sha256=digest(Path(__file__)),score_code_sha256=digest(Path(scoring.__file__)))
        save_once(AUTH,body)
        return body

    def reuse(self,row,path,expected,plan):
        key=row["directory"]
        base=self.predictors/key
        source=base/"record.json"
        if digest(source)!=expected:
            raise ValueError(f"Shared source receipt changed for {key}")
        original=read_json(source)
        if digest(base/"arrays.npz")!=original["arrays_sha256"]:
            raise ValueError(f"Shared source payload changed for {key}")
        metadata=dict(original,plan_sha256=plan,transport_bytes=0,reused_predictor_receipt_sha256=expected)
        if (path/"record.json").exists():
            if read_json(path/"record.json")!=metadata:
                raise ValueError(f"The copied target receipt changed for {key}")
            return
        path.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=self.work) as tmp:
            stage=Path(tmp)/"window"
            stage.mkdir()
            copyfile(base/"arrays.npz",stage/"arrays.npz")
            if digest(stage/"arrays.npz")!=original["arrays_sha256"]:
                raise ValueError("Overlapping payload copy differs")
            save_once(stage/"record.json",metadata)
            stage.rename(path)

    def acquire(self,authorization):
        exposure=self.spec["exposure"]
        if not (s.RUN/"target_access_started.json").exists():
            save_once(s.RUN/"target_access_started.json",dict(
                authorization_sha256=digest(AUTH),started_at_utc=z(datetime.now(UTC)),
                eligible_unique_composites=exposure["target_rows"],full_cohort_exposure_accepted=True))
        if read_json(s.RUN/"target_access_started.json")["authorization_sha256"]!=digest(AUTH):
            raise PermissionError("Target stage does not match the authorization receipt")
        seal_role(self.work,self.checksum,self.targets)
        plan=digest(self.work/"plan.json")
        index=read_json(self.path/"prediction_index.json")
        receipts=index["receipts"]
        overlap=set(read_json(s.RUN/"blinded_overlap.json")["shared_source_windows"])
        keys={r["directory"] for r in self.targets}
        if (set(receipts)&keys!=overlap or len(overlap)!=exposure["predictor_rows_also_labels"]
                or len(keys-overlap)!=exposure["target_only_rows"]):
            raise ValueError("Target exposure and overlap inventories disagree")
        result={}
        for i,row in enumerate(self.targets,1):
            key=row["directory"]
            path=self.work/key
            entry=source_inventory(self.ledger,row)
            if key in overlap:
                self.reuse(row,path,receipts[key],plan)
            elif not (path/"record.json").exists():
                self.fetch(row,entry)
            verified=self.verified_row(row,entry)
            result[key]=dict(receipt_sha256=digest(path/"record.json"),arrays_sha256=verified["arrays_sha256"],
                valid_cells=verified["n_valid_cells"],negative_cells=verified["negative_cells"],
                exact_zeros=verified["exact_zeros"],reused_predictor=key in overlap,
                zero_support_evidence_sha256=digest(self.empty_receipt(row)) if verified["n_valid_cells"]==0 else None)
            if i%25==0 or i==len(self.targets):
                print(f"Verified {i}/{len(self.targets)} targets",flush=True)
        index_path=EVALUATION/"target_index.json"
        save_once(index_path,dict(config_sha256=self.checksum,prediction_index_sha256=authorization["prediction_index_sha256"],
                                  source_inventory_sha256=self.spec["source_inventory_sha256"],composites=result))
        return result,digest(index_path)

    def finish(self,approval_hashes,reference,accepted,verify_only):
        with mutex(s.RUN/"locks"):
            k=self.binding()
            verified_count=self.verify_predecessors()
            if verify_only:
                if approval_hashes!=k or not accepted:
                    raise PermissionError("Verify-only requires the exact authorized scope")
                print(f"Verified seals, {len(self.targets)} target slots, and {verified_count} original cache files",flush=True)
                return
            auth=self.authorize(k,approval_hashes,reference,accepted)
            done=EVALUATION/"completed.json"
            if done.exists():
                final=read_json(done)
                if any(final.get(name)!=v for name,v in k.items()):
                    raise ValueError("Completed score no longer binds the forecasts")
                verify_seals({EVALUATION/name:sha for name,sha in final["artifact_sha256"].items()})
                print("Verified the previously completed one-time score",flush=True)
                return
            start=perf_counter()
            with mutex(self.work):
                receipts,target_hash=self.acquire(auth)
                if self.binding()!=k:
                    raise ValueError("Frozen forecasts changed during target acquisition")
                scope=dict(**k,target_index_sha256=target_hash,authorization_sha256=digest(AUTH),
                           scoring_kernel_sha256=digest(Path(metrics.__file__)),
                           scoring_driver_sha256=digest(Path(scoring.__file__)))
                save_once(EVALUATION/"score_started.json",scope)
                print(f"Starting the sealed one-time score on {len(receipts)} verified targets",flush=True)
                artifacts=scoring.evaluate(self,receipts,scope)
                self.verify_predecessors()
                if self.binding()!=k:
                    raise ValueError("Frozen forecasts changed during scoring")
                verify_seals({EVALUATION/name:sha for name,sha in artifacts.items()})
                save_once(done,dict(**scope,artifact_sha256=artifacts,
                    duration_validation_acquisition_and_score_seconds=perf_counter()-start,
                    completed_at_utc=z(datetime.now(UTC)),scoring_runs=1,original_confirmation=False))
                print("Sealed the one-time supplementary score",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-sha256",required=True)
    parser.add_argument("--prediction-index-sha256",required=True)
    parser.add_argument("--causal-overlap-sha256",required=True)
    parser.add_argument("--approval-reference",required=True)
    parser.add_argument("--accept-full-exposure",action="store_true")
    parser.add_argument("--verify-only",action="store_true")
    args=parser.parse_args()
    TargetStage().finish(dict(config_sha256=args.config_sha256,prediction_index_sha256=args.prediction_index_sha256,
        causal_overlap_sha256=args.causal_overlap_sha256),args.approval_reference,args.accept_full_exposure,args.verify_only)


if __name__=="__main__":
    main()
