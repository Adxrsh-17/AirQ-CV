"""Seal the metadata-only proposal and exercise the blocked workflow."""

from importlib.metadata import version
from time import perf_counter

from threadpoolctl import threadpool_limits

from .contract import HERE, ROOT, digest, read_json, utc, z
from .final_forecast import open_issue
from .independent_plan import CONFIG, FINAL, INDEPENDENT_DOC, LEADS, RUN, frozen, schedule, target_window
from .independent_workflow import main, planned, publish_prediction
from .v3a_residual import verify_seals
from .v3e_source import save

IMPLEMENTATION = (
    "independent_plan.py","independent_workflow.py","independent_handoff.py","tests/test_independent_preparation.py",
    "contract.py","covariates.py","remote.py","verify.py","v3a.py","v3a_multiyear.py","v3a_dataset.py","v3a_baselines.py",
    "final_forecast.py","final_confirmation.py","final_fit.py",
)


def finalize():
    model,bundle,protected,base,cfg,boundary,grid,domain=frozen()
    audit=read_json(RUN/"metadata_audit.json")
    if audit["status"]!="BLOCKED_HISTORICAL_ERA5_VINTAGE":
        raise ValueError("New source-vintage evidence requires a separately reviewed specification")
    first=utc(audit["first_issue"])
    issues,windows,_=schedule(first)
    _,predictors,targets=planned(first,cfg)
    shared=len({r["directory"] for r in predictors}&{r["directory"] for r in targets})
    rows=len(predictors)+len(targets)
    target_references=dict(NO2={str(h):"B2" for h in LEADS},
                           CO={str(h):"B0" if h<=15 else "B2" for h in LEADS},
                           SO2={str(h):"B2" if h==5 else "B0" for h in LEADS})
    resource=dict(historical_rows=1438,historical_active_hours=5.146,historical_transport_mib=181.31,
                  historical_retained_mib=215.32,gas_predictor_nominal_rows=288,era5_rows=96,target_rows=len(targets),
                  role_separated_rows=rows,shared_source_window_keys=shared,dedup_lower_bound_distinct_rows=rows-shared,
                  estimates={name:dict(serial_hours=5.146*count/1438,transport_mib=181.31*count/1438,
                                       retained_acquisition_mib=215.32*count/1438)
                             for name,count in (("separated",rows),("identical_source_dedup_lower_bound",rows-shared))},
                  persisted_forecast_mib=96*(FINAL/"forecast_example/forecast.npz").stat().st_size/2**20,
                  persisted_issue_snapshot_mib=96*(FINAL/"synthetic_issue/inputs.npz").stat().st_size/2**20,
                  cpu_inference_seconds_using_existing_p95=96*.01668,scoring_ram_planning_gib=1,
                  extra_required="Initial per-cell anchor lineage, older pending releases, staging, and retries",
                  eecu_and_billing="Unverified")
    data=dict(experiment=RUN.name,schema="airq-independent-confirmation-prepare-1",readiness=audit["status"],
              date_status="Frozen earliest calendar candidate; no scientifically eligible cohort verified",
              metadata_as_of_utc=audit["audited_utc"],first_issue=z(first),last_issue=z(issues[-1]),
              target_end_exclusive=z(windows[-1][1]),issue_origins=[z(d) for d in issues],
              horizon_bounds={str(h):dict(first_target_start=z(target_window(first,h)[0]),
                                          last_target_end_exclusive=z(target_window(issues[-1],h)[1])) for h in LEADS},
              minimum_consecutive_issues=96,target_interval="[issue+horizon-5d, issue+horizon)",
              metadata_inventory_sha256=digest(RUN/"metadata_inventory.json"),
              metadata_audit_sha256=digest(RUN/"metadata_audit.json"),
              frozen_model=dict(config_sha256=digest(ROOT/"AIRQ_ASTRA_FINAL_CONFIG.json"),
                                manifest_sha256=digest(FINAL/"bundle/bundle.json"),
                                arrays_sha256=bundle["arrays_sha256"],selection=model.config["selection"],
                                fit_cutoff=model.config["fit_cutoff_utc"],fallback=model.config["fallback"],
                                uncertainty=model.config["uncertainty"]),
              independent_protocol_sha256=digest(INDEPENDENT_DOC),
              development_protocol_sha256=digest(ROOT/"V3A_EVALUATION_PROTOCOL.json"),
              dataset=dict(provider_project=base["project"],grid=bundle["grid"],weather_grid=bundle["weather_grid"],
                           grid_identity=bundle["grid_identity"],domain_sha256=base["domain_sha256"],
                           domain_cells=int(domain.sum()),target_units=bundle["units"],s5p=cfg["s5p"],
                           orbit_accepted_area_threshold=cfg["minimum_orbit_coverage"],
                           signed_values=True,explicit_mask_and_counts=True,
                           era5=dict(**cfg["weather"],interval="[issue-121d, issue-120d)",
                                     sample_hours=25,instantaneous_daily="Mean of 24 hourly observations",
                                     precipitation_daily="Sum 24 one-hour accumulations ending at each timestamp")),
              support=dict(target="Finite signed target in frozen domain intersected with verified issue-day weather; same cells for all methods",
                           gas="Last finite per cell from whole-orbit composites, with at least ten days after end and latest attested L3 processing and ingestion",
                           seed="Attested initial as-of gas state, with complete older-history and pending-release accounting",
                           weather="All 25 expected pinned hours have issue-time delivery evidence and all fields cover the frozen domain",
                           frozen_original_final=True,frozen_2024=True),
              primary_references=target_references,descriptive=["B0","B1"],
              conditional_secondary=["B3","V3D"],
              success=dict(primary_cases=18,noninferiority_skill_threshold=-.01,adjusted_gain_threshold=0,
                           draws=9999,seed=2023,one_sided_family_alpha=.05,family="Bonferroni",
                           block_origin_length="max(3, lead_days / 5)",minimum_nominal_blocks=4,
                           deterministic_equality=True,cells_resampled_as_whole_issues=True,
                           uncertainty_minimum_empirical_coverage=.85,serving_nominal_band_coverage=.90),
              role_authorization=dict(predictor=False,target=False,external_registration=False,
                                      target_binding=["run_config_sha256","prediction_index_sha256","blinded_overlap_sha256"]),
              implementation_sha256={name:digest(HERE/name) for name in IMPLEMENTATION},
              package_versions={pkg:version(pkg) for pkg in ("earthengine-api","numpy","rasterio","pyproj","threadpoolctl")},
              resources=resource)
    if CONFIG.exists() and read_json(CONFIG)!=data:
        raise ValueError("An existing independent run specification must be preserved")
    if not CONFIG.exists():
        save(CONFIG,data)
    main("plan",16)
    checksum=digest(CONFIG)
    status={}
    for action in ("acquire_predictors","predict","acquire_targets","score"):
        try:
            main(action,1)
        except PermissionError as exc:
            status[action]=str(exc)
        else:
            raise AssertionError(f"Blocked action returned successfully: {action}")
    issue,_=open_issue(FINAL/"synthetic_issue",bundle)
    output=RUN/"permitted_fixture_forecast"
    t=perf_counter()
    with threadpool_limits(limits=2):
        result=publish_prediction(output,issue,model,checksum)
        if publish_prediction(output,issue,model,checksum)!=result:
            raise AssertionError("Fixture forecast changed on resumption")
    if any((RUN/folder).exists() for folder in ("predictor_inputs","targets","predictions","evaluation")):
        raise AssertionError("A protected execution role was created during preparation")
    verify_seals(protected)
    receipt=dict(run_config_sha256=checksum,plan_sha256=digest(RUN/"planned_roles.json"),
                 blocked_actions=status,permitted_fixture_receipt_sha256=result,
                 fixture_publish_and_resume_seconds=perf_counter()-t,verified_predecessor_seals=len(protected),
                 predictor_payload_reads=0,target_payload_reads=0,locked_2024_payload_reads=0,original_final_payload_reads=0)
    if not (RUN/"workflow_verification.json").exists():
        save(RUN/"workflow_verification.json",receipt)
    save(RUN/"outputs/metrics/data_audit.json",audit)
    print("Verified blocked role gates, fixture resume and",len(protected),"predecessor seals.")


if __name__=="__main__":
    finalize()
