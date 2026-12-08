"""Blinded, archive-vintage retrospective replay of unchanged V4 methods."""

import argparse
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import HERE, PRODUCTS, ROOT, digest, read_json, utc, z
from .final_forecast import Issue, open_issue
from .independent_plan import CONFIG as OPERATIONAL_CONFIG, FIVE, LEADS, RUN as ORIGINAL, ee_ingest, frozen, listed_metadata, s5p_check, scheduled, target_window
from .independent_workflow import acquire, case, compare, load_role, mutex, overlap_check, prediction_seal, publish_prediction, seal_role
from .prospective_confirmation import check_capture, save_once
from .remote import initialize
from .v3a_dataset import csv_write
from .v3a_residual import verify_seals
from .v3e_source import save

RUN = ROOT/"experiments/AIRQ_ASTRA_RETROSPECTIVE_PREPARATION_20261126"
CONFIG = ROOT/"AIRQ_ASTRA_RETROSPECTIVE_RUN_CONFIG.json"
HISTORY_START = utc("2025-01-04T00:00:00Z")
FIRST = utc("2025-03-05T00:00:00Z")
EXCLUDED = ("SO2",5)
REHEARSAL = utc("2026-11-30T00:00:00Z")
REHEARSAL_DIR = RUN/"prospective_rehearsal"


def gas_row(p,day):
    return dict(kind="s5p",product=p,start=z(day),end=z(day+FIVE),issue="",directory=f"s5p/{day.date()}/{p}")


def target_rows(issues):
    return sorted({(p,target_window(i,h)[0]) for p in PRODUCTS for i in issues for h in LEADS
                   if (p,h)!=EXCLUDED},key=lambda x:(x[1],x[0]))


def looks_released(row,entry,cutoff):
    sources=entry.get("sources")
    if not (entry.get("valid_metadata") is True and sources and entry.get("ready_at_utc") and
            entry.get("unknown_release_records")==0):
        return False
    ready=max(utc(row["end"])+2*FIVE,*(ee_ingest(v) for v in sources.values()))
    return utc(entry["ready_at_utc"])==ready<=cutoff


def planning(gas):
    issues=scheduled(FIRST)
    days=scheduled(HISTORY_START,(issues[-1]-HISTORY_START)//FIVE)
    all_predictors=[gas_row(p,d) for d in days if d+3*FIVE<=issues[-1] for p in PRODUCTS]
    taken=[row for row in all_predictors if looks_released(row,gas[row["product"]].get(row["start"],{}),issues[-1])]
    targets=[gas_row(p,d) for p,d in target_rows(issues)]
    for row in targets:
        entry=gas[row["product"]].get(row["start"],{})
        if not entry.get("valid_metadata") or not entry.get("sources"):
            raise ValueError(f"Missing frozen target metadata for {row['directory']}")
    return issues,all_predictors,taken,targets


def extend_metadata(cfg,base,grid,old,start,stop):
    from pyproj import Transformer
    from warnings import catch_warnings, simplefilter
    days=scheduled(start,(stop-start)//FIVE)
    west,south,east,north=Transformer.from_crs(grid.crs,"EPSG:4326",always_xy=True).transform_bounds(*grid.bounds)
    region=dict(type="Polygon",coordinates=[[[west,south],[east,south],[east,north],[west,north],[west,south]]])
    paths={p:RUN/"metadata"/f"{p}_tail.json" for p in PRODUCTS}
    restricted=False
    if not all(path.is_file() for path in paths.values()):
        with catch_warnings(record=True) as warnings:
            simplefilter("always")
            ee=initialize(base["project"])
        ee.data.setMaxRetries(1)
        restricted=any("restricted mode" in str(w.message).lower() for w in warnings)
    receipts={}
    for p,path in paths.items():
        if not path.exists():
            records=listed_metadata(ee,cfg["s5p"][p]["collection"],start,stop,region)
            save_once(path,dict(observed_utc=z(datetime.now(UTC)),rows=records))
        additions=s5p_check(read_json(path)["rows"],days,p,cfg)
        old[p].update(additions)
        receipts[p]=digest(path)
    return receipts,restricted


def seal_preparation(probe):
    started=perf_counter()
    if CONFIG.exists():
        load_spec()
        print("Sealed retrospective preparation retained.")
        return
    _,bundle,protected,base,cfg,_,grid,domain=frozen()
    source=read_json(OPERATIONAL_CONFIG)
    orig=ORIGINAL/"metadata_inventory.json"
    if digest(orig)!=source["metadata_inventory_sha256"]:
        raise ValueError("Original catalogue receipt changed")
    gas=read_json(orig)["gas"]
    stop=target_window(scheduled(FIRST)[-1],max(LEADS))[1]
    tail=utc(source["target_end_exclusive"])
    if not probe:
        raise ValueError("Use the bounded --probe-metadata stage to fill the sealed target tail")
    new_receipts,restricted=extend_metadata(cfg,base,grid,gas,tail,stop)
    extra_probe=RUN/"metadata_probe_receipt.json"
    recorded=read_json(extra_probe) if extra_probe.exists() else {}
    issues,candidates,predictors,targets=planning(gas)
    keys={r["directory"] for r in targets}
    used={r["directory"] for r in predictors}
    # Retain only admitted post-2024 dates, plus a recorded unavailable predictor manifest.
    scope={p:{d:entry for d,entry in dates.items() if HISTORY_START<=utc(d)<stop} for p,dates in gas.items()}
    versions=dict(gas=scope)
    save_once(RUN/"source_inventory.json",versions)
    target_regimes={}
    for p in PRODUCTS:
        versions_p=Counter()
        for r in targets:
            if r["product"]==p:
                versions_p.update(scope[p][r["start"]]["processor_versions"])
        target_regimes[p]=dict(versions_p)
    at_first={p:sum(r["product"]==p and looks_released(r,scope[p][r["start"]],issues[0]) for r in predictors)
              for p in PRODUCTS}
    exact={p:sum(r["product"]==p and looks_released(r,scope[p][r["start"]],i)
                 for i in issues for r in [gas_row(p,i-3*FIVE)]) for p in PRODUCTS}
    datasets=source["dataset"]
    payloads=len(predictors)+len(targets)
    budget=source["resources"]
    summary=dict(issues=len(issues),all_cases=18,scoring_cases=17,
                 target_rows=len(targets),target_windows_with_metadata=len(targets),
                 predictor_candidate_rows=len(candidates),predictor_admitted_rows=len(predictors),
                 predictor_withheld_rows=len(candidates)-len(predictors),predictor_overlap_rows=len(keys&used),
                 first_issue_available_composites=at_first,nominal_newest_available_issues=exact,
                 target_processor_orbit_counts=target_regimes,metadata_extension_receipt_sha256=new_receipts,
                 metadata_elapsed_seconds=round(perf_counter()-started+recorded.get("seconds",0),2),
                 restricted_mode=restricted or recorded.get("restricted_mode",False),
                 predecessor_seals=len(protected),independent_payload_reads=0,
                 active_hours_estimate=budget["historical_active_hours"]*payloads/budget["historical_rows"],
                 transfer_mib_estimate=budget["historical_transport_mib"]*payloads/budget["historical_rows"],
                 retained_acquisition_mib_estimate=budget["historical_retained_mib"]*payloads/budget["historical_rows"])
    save_once(RUN/"outputs/metrics/data_audit.json",summary)
    cases=[dict(product=p,horizon_days=h,method=source["frozen_model"]["selection"][p][str(h)],
              primary_reference=source["primary_references"][p][str(h)],
              status="OUT_OF_SCOPE_WEATHER_DEPENDENT" if (p,h)==EXCLUDED else "AWAITING_AUTHORIZATION")
           for p in PRODUCTS for h in LEADS]
    plan=dict(experiment=RUN.name,status="METADATA_ELIGIBLE_EXECUTION_UNAUTHORIZED",operational_verification=False,
              retrospective_protocol_sha256=digest(ROOT/"AIRQ_ASTRA_RETROSPECTIVE_VALIDATION_PROTOCOL.md"),
              operational_spec_sha256=digest(OPERATIONAL_CONFIG),operational_protocol_sha256=bundle["protocol_sha256"],
              original_catalogue_sha256=digest(orig),source_inventory_sha256=digest(RUN/"source_inventory.json"),
              model=source["frozen_model"],cases=cases,primary_criteria=source["success"],calibration_refit=False,
              history_start=z(HISTORY_START),first_issue=z(issues[0]),last_issue=z(issues[-1]),
              target_end_exclusive=z(stop),issue_origins=list(map(z,issues)),
              target_interval=source["target_interval"],s5p=datasets["s5p"],grid=datasets["grid"],
              grid_identity=datasets["grid_identity"],domain_sha256=datasets["domain_sha256"],
              target_units=datasets["target_units"],retains_signed_values=True,
              predictor_rule="Latest finite whole-orbit composite in fixed archive span with exact pinned ingestion, L3 processing and end+10d <= issue",
              evaluation_mask="Finite verified target in frozen domain, identical for candidate and controls, independent of ERA5",
              state_at_history_start="Empty; preserve left censoring and all fixed issues",
              predictor_rows=predictors,target_rows=targets,metadata_audit_sha256=digest(RUN/"outputs/metrics/data_audit.json"),
              implementation_sha256={name:digest(HERE/name) for name in
                   ("retrospective_validation.py","independent_workflow.py","independent_plan.py","prospective_confirmation.py")},
              role_authorized=False)
    save_once(CONFIG,plan)
    verify_seals(protected)
    print("Prepared retrospective archive metadata",summary,flush=True)


def load_spec():
    info=read_json(CONFIG)
    for path,checksum in (
        (OPERATIONAL_CONFIG,info["operational_spec_sha256"]),
        (ROOT/"AIRQ_ASTRA_INDEPENDENT_EVALUATION_PROTOCOL.md",info["operational_protocol_sha256"]),
        (ROOT/"AIRQ_ASTRA_RETROSPECTIVE_VALIDATION_PROTOCOL.md",info["retrospective_protocol_sha256"]),
        (RUN/"source_inventory.json",info["source_inventory_sha256"]),
        (RUN/"outputs/metrics/data_audit.json",info["metadata_audit_sha256"]),
        *((HERE/n,h) for n,h in info["implementation_sha256"].items()),
    ):
        if digest(path)!=checksum:
            raise ValueError(f"Retrospective seal changed for {path.name}")
    ledger=read_json(RUN/"source_inventory.json")
    dates,_,predictors,targets=planning(ledger["gas"])
    if list(map(z,dates))!=info["issue_origins"] or predictors!=info["predictor_rows"] or targets!=info["target_rows"]:
        raise ValueError("Retrospective acquisition scope changed")
    return info,digest(CONFIG),ledger,dates,predictors,targets


def permission(path,role,checksum,required=()):
    if not path.is_file():
        raise PermissionError(f"Explicit {role} authorization receipt is required")
    auth=read_json(path)
    if (auth.get("role"),auth.get("config_sha256"),auth.get("explicitly_authorized"))!=(role,checksum,True) or not auth.get(
            "authorization_reference") or any(auth.get(key)!=value for key,value in required):
        raise PermissionError("Authorization does not match the exact frozen role and artifact digests")
    return auth


def replay_states(issues,items,shape):
    latest=np.full(shape,-1,np.int64)
    release=latest.copy()
    columns=np.full(shape,np.nan,np.float32)
    ordered=sorted(items,key=lambda x:(x[0],x[1],x[2]))
    pointer=0
    for stamp in issues:
        while pointer<len(ordered) and ordered[pointer][0]<=stamp:
            ready,day,j,values=ordered[pointer]
            where=(day>latest[j])&np.isfinite(values)
            latest[j][where]=day
            release[j][where]=int(np.ceil(ready.timestamp()))
            columns[j][where]=values[where]
            pointer+=1
        ages=np.where(latest>=0,int(stamp.timestamp())//86400-latest,-1).astype(np.int32)
        yield Issue(stamp,columns.copy(),ages,release.copy())


class RetrospectiveMaps:
    def __init__(self,model):
        self.model=model

    def predict(self,issue,controls):
        maps=self.model.predict(issue,controls=controls)
        j=PRODUCTS.index(EXCLUDED[0])
        k=LEADS.index(EXCLUDED[1])
        for name in ("prediction","lower","upper"):
            maps[name][j,k]=np.nan
        maps["method_code"][j,k]=-1
        if controls:
            maps["controls_b0_b1_b2"][:,j,k]=np.nan
        return maps


def predict(model,info,checksum,ledger,issues,predictors,targets,cfg,grid,domain):
    items,receipts=[],{}
    folder=RUN/"predictor_inputs"
    for row,_,arrays in load_role(predictors,ledger,folder,cfg,grid,domain):
        p=PRODUCTS.index(row["product"])
        ready=utc(ledger["gas"][row["product"]][row["start"]]["ready_at_utc"])
        day=int(utc(row["start"]).timestamp())//86400
        items.append((ready,day,p,arrays["values"][0]))
        receipts[row["directory"]]=digest(folder/row["directory"]/"record.json")
    path=RUN/"predictions"
    with mutex(path),threadpool_limits(limits=2):
        forecast,history={},{}
        for i in replay_states(issues,items,(len(PRODUCTS),*domain.shape)):
            forecast[z(i.time)]=publish_prediction(path,i,RetrospectiveMaps(model),checksum)
            history[z(i.time)]={p:int((i.ages[j,domain]>=0).sum()) for j,p in enumerate(PRODUCTS)}
        save_once(path/"prediction_index.json",dict(run_config_sha256=checksum,forecasts=forecast,
                  predictor_metadata_sha256=info["source_inventory_sha256"],receipts=receipts,history_cells=history))
        sealed=prediction_seal(path,issues,checksum)
        overlap_check(issues,predictors,targets,ledger,sealed,RUN)


def score(info,checksum,ledger,issues,rows,cfg,grid,domain,sealed):
    start=perf_counter()
    path=RUN/"evaluation"
    if (path/"completed.json").exists():
        raise ValueError("Retrospective evaluation is already sealed")
    target_receipts={r["directory"]:digest(RUN/"targets"/r["directory"]/"record.json") for r in rows}
    index=path/"target_index.json"
    save_once(index,dict(config_sha256=checksum,prediction_index_sha256=sealed,target_receipts=target_receipts))
    binding=dict(config_sha256=checksum,prediction_index_sha256=sealed,target_index_sha256=digest(index))
    columns={(r["product"],r["start"]):(data["values"][0],data["contributor_count"][0])
             for r,_,data in load_role(rows,ledger,RUN/"targets",cfg,grid,domain)}
    keys=("prediction","lower","upper","method_code","controls_b0_b1_b2")
    maps=[]
    for t in issues:
        with np.load(RUN/"predictions"/t.date().isoformat()/"maps.npz",allow_pickle=False) as payload:
            maps.append(tuple(payload[name] for name in keys))
    table=[]
    for spec in info["cases"]:
        p,h=spec["product"],spec["horizon_days"]
        row=dict(product=p,horizon_days=h,method=spec["method"],primary_reference=spec["primary_reference"])
        if (p,h)==EXCLUDED:
            table.append(dict(**row,primary_status="OUT_OF_SCOPE_WEATHER_DEPENDENT"))
            continue
        j,k=PRODUCTS.index(p),LEADS.index(h)
        y,n=map(np.stack,zip(*(columns[p,z(target_window(t,h)[0])] for t in issues)))
        value,lower,upper,method,controls=(np.stack([m[l][j,k] if l<4 else m[l][:,j,k] for m in maps]) for l in range(5))
        controls=np.moveaxis(controls,0,1)
        detail=case(y,n,(value,lower,upper,method,controls),spec["primary_reference"],spec["method"],issues,h,domain)
        if detail["primary"]["status"]=="EQUALITY" and spec["primary_reference"]!=spec["method"]:
            detail["primary"]["status"]="INCONCLUSIVE"
            detail["primary"]["reason"]="Distinct methods have identical realized maps on this support"
        regimes={}
        for t in issues:
            stamps=z(target_window(t,h)[0])
            processors=ledger["gas"][p][stamps]["processor_versions"]
            regimes.setdefault("+".join(sorted(processors)),[]).append(stamps)
        mask=np.isfinite(y)&domain
        comparators=tuple(controls)
        for key,stamps in regimes.items():
            use=mask&np.array([z(target_window(t,h)[0]) in stamps for t in issues])[:,None,None]
            if use.any():
                detail["strata"].append(dict(slice="processor_"+key,
                    **compare(y,value,comparators,comparators[("B0","B1","B2").index(spec["primary_reference"])],use)))
        save_once(path/"cases"/f"{p}_{h:03d}.json",dict(**row,**binding,**detail))
        table.append(dict(**row,**detail["metrics"],primary_status=detail["primary"]["status"],
                          lower=detail["primary"].get("lo"),upper=detail["primary"].get("hi"),
                          band_status=detail["band"]["status"],band_coverage=detail["band"]["coverage"]))
    csv_write(path/"results.csv",table,list(dict.fromkeys(k for row in table for k in row)))
    analyzed=[r for r in table if r["primary_status"]!="OUT_OF_SCOPE_WEATHER_DEPENDENT"]
    statuses={r["primary_status"] for r in analyzed}
    point="FAIL" if "FAIL" in statuses else "INCONCLUSIVE" if "INCONCLUSIVE" in statuses else "PASS"
    bands={r["band_status"] for r in analyzed}
    save_once(path/"completed.json",dict(**binding,point_status=point,
        uncertainty_status="FAIL" if "FAIL" in bands else "INCONCLUSIVE" if "INCONCLUSIVE" in bands else "PASS",
        results_sha256=digest(path/"results.csv"),seconds=perf_counter()-start,completed_at_utc=z(datetime.now(UTC))))


def run(action,batch):
    info,checksum,ledger,issues,predictors,targets=load_spec()
    if action=="status":
        _,_,protected,*_=frozen()
        verify_seals(protected)
        print(info["status"],"17 cases, 1 fixed exclusion, 96 issues")
        return
    role="target" if action in ("acquire-targets","score") else "predictor"
    auth=permission(RUN/f"authorized_{role}.json",role,checksum,
                    (("source_inventory_sha256",info["source_inventory_sha256"]),))
    if not auth.get("preregistration_reference") or (role=="predictor" and not auth.get("predictor_custodian_blinding_attested")):
        raise PermissionError("Authorization requires the preregistration and isolated predictor custody")
    if role=="target":
        sealed=prediction_seal(RUN/"predictions",issues,checksum)
        overlap=RUN/"blinded_overlap.json"
        if (auth.get("prediction_index_sha256")!=sealed or
            auth.get("blinded_overlap_sha256")!=digest(overlap) or not auth.get("preregistration_reference") or
            not auth.get("target_custodian_blinding_attested")):
            raise PermissionError("Target authorization must bind registered predictions, overlap and custody")
    model,bundle,_,base,cfg,boundary,grid,domain=frozen()
    if action in ("acquire-predictors","acquire-targets"):
        raws=predictors if role=="predictor" else targets
        folder=RUN/("predictor_inputs" if role=="predictor" else "targets")
        seal_role(folder,checksum,raws)
        ee=initialize(base["project"])
        ee.data.setMaxRetries(0)
        print(acquire(ee,folder,raws,ledger,cfg,boundary,grid,domain,bundle["weather_grid"],batch))
    elif action=="predict":
        predict(model,info,checksum,ledger,issues,predictors,targets,cfg,grid,domain)
    else:
        with mutex(RUN/"evaluation"):
            score(info,checksum,ledger,issues,targets,cfg,grid,domain,sealed)


def verify_rehearsal_inputs(state,capture,roster,cfg,model):
    # A composite can already be in custody before its deterministic end+10d clock
    # reaches the issue. Check real capture against delivery, then check lag at issue.
    captured=utc(capture["captured_utc"])
    anchors=[row for rows in roster["gas"].values() for row in rows]
    versions=[*roster["era5"].values(),*(v for row in anchors for v in row["source_versions"].values())]
    if (captured>state.time or any(ee_ingest(v)>captured for v in versions) or
            any(utc(row["latest_l3_processing_utc"])>captured for row in anchors) or
            state.weather_released is None or state.weather_released>captured):
        raise ValueError("A real source version or processing time postdates physical capture")
    check_capture(state.time,state,{**capture,"captured_utc":z(state.time)},roster,cfg,model)


def rehearsal(now):
    plan=REHEARSAL_DIR/"plan.json"
    info=read_json(plan)
    checksum=digest(plan)
    permission(REHEARSAL_DIR/"authorized_rehearsal.json","rehearsal",checksum)
    if (info["issue"]!=z(REHEARSAL) or info["operational_config_sha256"]!=digest(OPERATIONAL_CONFIG) or
            info["implementation_sha256"]!=digest(Path(__file__)) or now>REHEARSAL):
        raise PermissionError("Rehearsal timing or sealed specification failed")
    model,bundle,_,_,cfg,*_=frozen()
    staged=REHEARSAL_DIR/"inbox"
    capture=read_json(staged/"capture.json")
    if (capture.get("issue"),capture.get("plan_sha256"),capture.get("issue_sha256"),capture.get("roster_sha256"))!=(
            z(REHEARSAL),checksum,digest(staged/"issue.json"),digest(staged/"roster.json")):
        raise ValueError("Rehearsal capture digests differ")
    state,meta=open_issue(staged,bundle)
    if meta["source_mode"]!="external_issue_receipt" or utc(capture["captured_utc"])>now:
        raise ValueError("Rehearsal requires source-verified live capture")
    verify_rehearsal_inputs(state,capture,read_json(staged/"roster.json"),cfg,model)
    with mutex(REHEARSAL_DIR/"predictions"),threadpool_limits(limits=2):
        receipt=publish_prediction(REHEARSAL_DIR/"predictions",state,model,checksum)
        save_once(REHEARSAL_DIR/"rehearsal_commitment.json",dict(issue=z(REHEARSAL),plan_sha256=checksum,
                   forecast_sha256=receipt,staged_capture_sha256=digest(staged/"capture.json"),
                   excluded_from_confirmation=True))
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","status","acquire-predictors","predict","acquire-targets","score","rehearse"))
    parser.add_argument("--probe-metadata",action="store_true")
    parser.add_argument("--batch",type=int,choices=range(1,25),default=16)
    args=parser.parse_args()
    if args.action=="prepare":
        seal_preparation(args.probe_metadata)
    elif args.action=="rehearse":
        print(rehearsal(datetime.now(UTC)))
    else:
        run(args.action,args.batch)


if __name__=="__main__":
    main()
