"""Bounded Earth Engine export. All results and access attempts are immutable."""
from datetime import UTC, datetime
from importlib.metadata import version
import json
import re
import shutil
from time import perf_counter

import numpy as np

from .contract import HERE, ROOT, PRODUCTS, digest, load_boundary, read_json, target_grid
from .contract import validate_config, write_json, z
from .covariates import download_optical, optical_sources, weather_request, windows
from .remote import decode, download, initialize, rectangle, s5p_request


def attempt_path(run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",run_id):
        raise ValueError("Run ID must be a short alphanumeric slug")
    return ROOT/"experiments"/f"V3_PILOT_{run_id}"


def rows(config):
    for start,end in validate_config(config):
        for name in PRODUCTS:
            yield dict(kind="s5p",product=name,start=z(start),end=z(end),
                       issue="",directory=f"s5p/{start.date()}/{name}")
        if start.date().isoformat() in config["covariate_window_starts_utc"]:
            optical,weather = windows(start,config)
            for kind,(lo,hi) in (("s2",optical),("weather",weather)):
                yield dict(kind=kind,product=kind,start=z(lo),end=z(hi),
                           issue=z(start),directory=f"{kind}/{start.date()}")


def prepare(run):
    config = read_json(HERE/"pilot.json")
    boundary = load_boundary()
    grid,domain = target_grid(config,boundary)
    plan = list(rows(config))
    run.mkdir(parents=True,exist_ok=False)
    sources = sorted([*HERE.glob("*.py"),HERE/"pilot.json",HERE/"tamil_nadu.geojson",
                      HERE/"boundary_source.json"])
    snapshot = run/"source_snapshot"
    snapshot.mkdir()
    source_hashes = {}
    for path in sources:
        shutil.copyfile(path,snapshot/path.name)
        source_hashes[path.name] = digest(snapshot/path.name)
    with (run/"domain.npy").open("xb") as out:
        np.save(out,domain,allow_pickle=False)
    write_json(run/"plan.json",dict(schema="airq-v3-plan-1", version=config["dataset_version"],
              config_sha256=source_hashes["pilot.json"], source_sha256=source_hashes,
              boundary_sha256=source_hashes["tamil_nadu.geojson"], domain_sha256=digest(run/"domain.npy"),
              grid=grid.metadata(), n_domain=int(domain.sum()), planned=plan,
              official_products_verified_at_catalog_level=True,
              software={name:version(name) for name in ("earthengine-api","rasterio","numpy")},
              final_access=False))
    return config,boundary,grid,domain


def preflight(ee,config,grid):
    spec = config["s5p"]["SO2"]
    start,end = validate_config(config)[0]
    from .remote import inventory, S5P_PROPERTIES
    limit = config["max_s5p_sources_per_product_window"]
    records = inventory(ee,spec["collection"],rectangle(ee,grid),start,end,
                        limit,S5P_PROPERTIES)
    if len(records) > limit:
        raise ValueError("Preflight exceeded the configured S5P source inventory limit")
    return dict(collection=spec["collection"], interval=[z(start),z(end)],
                candidate_assets=len(records))


def arrays(ee, image, fields, grid, domain, expected_sources, candidates):
    raw,sha = download(ee,image,fields,grid)
    return decode(raw,fields,domain,expected_sources,candidates),sha


def save_product(run, row, grid, fields, units, data, metadata):
    folder = run / row["directory"]
    folder.mkdir(parents=True,exist_ok=False)
    with (folder/"arrays.npz").open("xb") as stream:
        np.savez_compressed(stream,**data)
    science_status = "L3_ACCEPTED_SUPPORT_ONLY" if row["kind"]=="s5p" else "RETROSPECTIVE_COVARIATE"
    write_json(folder/"record.json",dict(row,**metadata,grid=grid.metadata(),fields=fields,
               units=units,science_status=science_status,arrays_sha256=digest(folder/"arrays.npz"),
               plan_sha256=digest(run/"plan.json")))


def reuse_gas(run, source, config, grid, domain):
    """Verify completed gas rows before carrying them into the new attempt."""
    from .verify import verify_product

    old = read_json(source / "plan.json")
    new = read_json(run / "plan.json")
    config_path = source / "source_snapshot" / "pilot.json"
    old_config = read_json(config_path)
    gas_keys = ("s5p", "pilot_starts_utc", "cadence_days", "minimum_orbit_coverage",
                "max_s5p_sources_per_product_window", "dataset_version")
    if (digest(config_path) != old["config_sha256"]
            or any(old_config[key] != config[key] for key in gas_keys)
            or any(old[key] != new[key] for key in ("grid", "domain_sha256", "boundary_sha256"))
            or any(old["source_sha256"][p] != new["source_sha256"][p]
                   for p in ("remote.py", "contract.py"))):
        raise ValueError("Previous gas outputs use an incompatible recipe or grid")
    reused = []
    for row in rows(config):
        previous = source / row["directory"]
        if row["kind"] != "s5p" or not (previous / "record.json").is_file():
            continue
        verify_product(source, row, old_config, grid, domain)
        target = run / row["directory"]
        target.mkdir(parents=True)
        shutil.copyfile(previous / "arrays.npz", target / "arrays.npz")
        record = read_json(previous / "record.json")
        record["reused_from"] = dict(attempt=source.name,
                                     plan_sha256=record["plan_sha256"],
                                     record_sha256=digest(previous / "record.json"))
        record["plan_sha256"] = digest(run / "plan.json")
        write_json(target / "record.json", record)
        reused.append(row["directory"])
    write_json(run / "reuse.json", {"from": source.name, "rows": reused})


def export(ee,run,config,boundary,grid,domain):
    for start,end in validate_config(config):
        for pollutant in PRODUCTS:
            directory = f"s5p/{start.date()}/{pollutant}"
            if (run / directory / "record.json").is_file():
                print("reused", directory, flush=True)
                continue
            tick = perf_counter()
            policy = config["s5p"][pollutant]
            print("requesting", start.date(), pollutant, flush=True)
            image,fields,sources,candidates = s5p_request(ee,policy,grid,start,end,config)
            data,sha = arrays(ee,image,fields,grid,domain,len(sources),len(candidates))
            first_download_seconds = perf_counter() - tick
            replay_passed = None
            if start.date().isoformat()==config["pilot_starts_utc"][0]:
                # Recompute each product from the same archived expression and asset inventory.
                replay,replay_sha = arrays(ee,image,fields,grid,domain,len(sources),len(candidates))
                for field in data:
                    np.testing.assert_array_equal(data[field],replay[field],err_msg="Exact pilot replay failed")
                replay_passed = True
            else:
                replay_sha = None
            row = dict(kind="s5p",product=pollutant,start=z(start),end=z(end),issue="",
                       directory=directory)
            units = dict(column=policy["units"],accepted_area_fraction="1",**policy["diagnostics"])
            save_product(run,row,grid,fields,units,data,
                         dict(source_collection=policy["collection"], source_band=policy["band"],
                              source_records=sources, raw_candidate_inventory=candidates,
                              remote_tiff_sha256=sha,replay_tiff_sha256=replay_sha,
                              first_download_seconds=first_download_seconds,
                              elapsed_seconds=perf_counter() - tick,
                              replay_passed=replay_passed,publication_time_verified=False,
                              upstream_gap_attribution="UNAVAILABLE_IN_EE_L3"))
            print("wrote",row["directory"],flush=True)

    failures = []
    for start, _ in validate_config(config):
        if start.date().isoformat() in config["covariate_window_starts_utc"]:
            for kind, fetch in (("weather", export_weather), ("s2", export_optical)):
                location = f"{kind}/{start.date()}"
                try:
                    fetch(ee, run, config, boundary, grid, domain, start, location)
                except Exception as error:
                    failure = dict(directory=location, error_type=type(error).__name__,
                                   error=error_summary(error))
                    failures.append(failure)
                    print("failed", failure, flush=True)
    return failures


def export_optical(ee, run, config, boundary, grid, domain, start, location):
    (lo,hi),_ = windows(start,config)
    tick = perf_counter()
    print("requesting", start.date(), "s2", flush=True)
    sources,excluded = optical_sources(ee,config["s2"],grid,lo,hi,start)
    fields,data,tiles = download_optical(ee,config["s2"],grid,domain,sources,excluded)
    row = dict(kind="s2",product="s2",start=z(lo),end=z(hi),issue=z(start),
               directory=location)
    save_product(run,row,grid,fields,{field:"1" for field in fields},data,
                 dict(source_collection=config["s2"]["collection"], source_records=sources,
                      excluded_by_generation_time=excluded, transport_tiles=tiles,
                      elapsed_seconds=perf_counter() - tick,
                      assumed_lag_days=config["s2"]["latency_assumption_days"],
                      publication_time_verified=False))
    print("wrote", location, flush=True)


def export_weather(ee, run, config, boundary, grid, domain, start, location):
    _,(wx_lo,wx_hi) = windows(start,config)
    wx = config["weather"]
    tick = perf_counter()
    print("requesting", start.date(), "weather", flush=True)
    image,fields,sources,native = weather_request(ee,wx,grid,boundary,wx_lo,wx_hi,start)
    data,sha = arrays(ee,image,fields,native,np.ones(native.shape,bool),24,len(sources))
    if not np.all(data["contributor_count"]==24):
        raise ValueError("ERA5 pilot day is missing hourly support")
    row = dict(kind="weather",product="weather",start=z(wx_lo),end=z(wx_hi),
               issue=z(start),directory=location)
    save_product(run,row,native,fields,dict(**wx["instantaneous"],**wx["accumulation"]),data,
                 dict(source_collection=wx["collection"],source_records=sources,
                      weather_scenario="A_LAGGED_REANALYSIS_RETROSPECTIVE",
                      elapsed_seconds=perf_counter() - tick,
                      assumed_lag_days=wx["latency_assumption_days"],remote_tiff_sha256=sha,
                      publication_time_verified=False))
    print("wrote", location, flush=True)


def error_summary(error):
    return " ".join(str(error).split())[:300]


def execute(run, project, adc, access_only, reuse_source=None):
    config,boundary,grid,domain = prepare(run)
    phase = "authentication"
    try:
        ee = initialize(project,adc=adc)
        phase = "metadata_query"
        evidence = preflight(ee,config,grid)
        failures = []
        if not access_only:
            phase = "pilot_payload"
            if reuse_source is not None:
                reuse_gas(run, reuse_source, config, grid, domain)
            failures = export(ee,run,config,boundary,grid,domain)
        status = "ACCESS_OK" if access_only else ("PARTIAL_PAYLOAD" if failures else "PAYLOAD_WRITTEN")
        receipt = dict(status=status, phase=phase, checked_utc=z(datetime.now(UTC)),
                       evidence=evidence, failures=failures)
    except Exception as error:
        # First-line diagnostic avoids accidentally recording credentials, URLs or trace internals.
        summary = error_summary(error)
        auth_issue = any(x in summary.lower() for x in ("authoriz","invalid_grant","credential","permission",
                                                         "403","not registered","not signed up","unauthenticated"))
        receipt = dict(status="BLOCKED_ACCESS" if auth_issue or phase=="authentication" else "FAILED",
                       phase=phase, checked_utc=z(datetime.now(UTC)), error_type=type(error).__name__,
                       error=summary)
    write_json(run/"attempt.json",receipt)
    print(json.dumps(receipt,indent=2))
    return 0 if receipt["status"] in ("ACCESS_OK","PAYLOAD_WRITTEN") else 2
