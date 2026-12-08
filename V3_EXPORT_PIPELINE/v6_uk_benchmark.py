"""Assemble ratified UK targets and score three registered development benchmarks."""

from collections import defaultdict
import csv
from datetime import UTC, datetime, timedelta
import io
import json
import math
from pathlib import Path
from time import perf_counter, process_time
from urllib.parse import urlencode

import numpy as np

from .contract import ROOT, digest, utc
from .v6_observation_evidence import OUT as PREVIOUS, PM, cache_index, hour_sets, read_defra, replay_forecast_points
from .v6_surface_gefs import decode_sample
from .v6_surface_pilot import OUT as PILOT, write_csv, write_json
from .v6_surface_sources import BoundedCache, DAY, HOUR, native_cell
from .v6_uk_acquire import CACHE, OUT, PROTOCOL, config, daily_gefs, schedule, transient_get


METHODS = ("climatology", "raw_gefs", "calibrated_gefs")
SEASONS = ("DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA", "SON", "SON", "SON", "DJF")


def records(path):
    with path.open(encoding="utf-8",newline="") as file:
        return list(csv.DictReader(file))


def read_defra_pm25(body, station, expected):
    """Read the original clock declaration and separate AURN reporting annotations."""
    rows = list(csv.reader(io.StringIO(body.decode("utf-8-sig"))))
    if len(rows) < 5 or not rows[1]:
        raise ValueError("Incomplete Defra annual file header")
    clock_field = rows[1][0].strip()
    clock = "All Data GMT hour ending"
    pm10_note = "NB: Upto 20/08/2024 PM10 were measured with a BAM 1020 heated, from 21/08/2024 PM10 were measured with a FIDAS"
    # csv.reader splits the annotation at its unquoted comma. The clock itself is exact.
    documented_pm10_note = " ".join(",".join(rows[1]).split()) == f"{clock} {pm10_note}"
    if documented_pm10_note:
        rows[1] = [clock]
    header = rows[4]
    tagged = 0
    if header.count(PM) == 1:
        column = header.index(PM) + 2
        if column < len(header) and header[column] == "unit":
            for row in rows[5:]:
                if column < len(row) and row[column].strip() == "ugm-3 (BAM)":
                    row[column] = "ugm-3"
                    tagged += 1
    if tagged or documented_pm10_note:
        stream = io.StringIO(newline="")
        csv.writer(stream).writerows(rows)
        body = stream.getvalue().encode("utf-8")
    return read_defra(body, station, expected), tagged, clock_field


def monitor_bundle(cache, sites, issues):
    prior_index=cache_index(PREVIOUS/"cache")
    cached_body={value[1]["url"]: value for value in prior_index.values()}
    provenance, panel=[],{}
    for station in sites:
        for year in sorted({i.year for i in issues}):
            url=f"https://uk-air.defra.gov.uk/datastore/data_files/site_data/{station['id']}_{year}.csv?v=1"
            if url in cached_body:
                path, receipt=cached_body[url]
                if digest(path)!=receipt["sha256"]:
                    raise ValueError("Changed V6.2 Defra cached file")
                body, reuse=path.read_bytes(),True
            else:
                body,receipt=transient_get(cache,url,3_500_000,request_class="uk_aurn_ratified")
                reuse=False
            expected=hour_sets([i for i in issues if i.year==year])
            (observations,states,description),bam_tags,clock_text=read_defra_pm25(body,station,expected)
            panel[station["id"],year]={key:value.get(PM) for key,value in observations.items()}
            provenance.append(dict(site=station["id"],network_id=station["network_id"],year=year,
                asset_url=url,sha256=receipt["sha256"],body_bytes=len(body),prior_cache_hit=reuse,
                reporting_clock="GMT hour ending",unit="ug m-3",file_description=description,
                file_pm25_bam_unit_tags=bam_tags,file_clock_first_field=clock_text,
                expected_unique_hour_slots=len(expected),ratified_hour_slots=sum(PM in row for row in observations.values()),
                status_histogram=json.dumps(states[PM]),rights="UK-AIR OGL"))
    return panel,provenance


def wind_bin(data,begin,end):
    per_hour=defaultdict(list)
    for stamp,direction,speed in data:
        if begin<=stamp<end:
            angle=math.radians(direction)
            per_hour[stamp.replace(minute=0,second=0,microsecond=0)].append((math.sin(angle), math.cos(angle)))
    if len(per_hour)<12:
        return "unknown",len(per_hour),None
    vectors=np.array([np.mean(values,axis=0) for values in per_hour.values()])
    mean=vectors.mean(axis=0)
    if np.linalg.norm(mean)<.25:
        return "variable",len(per_hour),None
    direction=(math.degrees(math.atan2(*mean))+360)%360
    return ("south_sector" if 135<=direction<=225 else "other_sector"),len(per_hour),direction


def wind_sources(cache,scope):
    weather, receipts={},[]
    for station in sorted({s["diagnostic_isd"] for s in scope["sites"]}):
        for year in (2024,2025):
            query=urlencode(dict(dataset="global-hourly",stations=station,startDate=f"{year}-01-03",
                                 endDate=f"{year}-12-10",format="csv",dataTypes="WND"))
            url="https://www.ncei.noaa.gov/access/services/data/v1?"+query
            row=dict(station=station,year=year,url=url,status="UNAVAILABLE",sha256="",retained_reports=0,detail="")
            try:
                blob,proof=transient_get(cache,url,3_500_000,request_class="uk_isd_retrospective_diagnostic")
                data=csv.DictReader(io.StringIO(blob.decode("utf-8-sig")))
                if {"STATION","DATE","WND"}-set(data.fieldnames or []):
                    raise ValueError("Source did not return the Global Hourly CSV fields")
                out=[]
                for record in data:
                    if record["STATION"]!=station:
                        raise ValueError("Unexpected ISD site identification")
                    direction,q_angle,_,speed,q_speed=record["WND"].split(",")
                    if q_angle in ("1","5") and q_speed in ("1","5") and direction.isdigit() and speed.isdigit():
                        if 0<=int(direction)<=360 and 0<int(speed)<9999:
                            time=datetime.fromisoformat(record["DATE"])
                            out.append((time.replace(tzinfo=UTC) if time.tzinfo is None else time.astimezone(UTC),
                                        int(direction),int(speed)/10))
                weather[station,year]=out
                row.update(status="VERIFIED_SEPARATE_OBSERVED_DIAGNOSTIC",sha256=proof["sha256"],retained_reports=len(out))
            except (ValueError,OSError,KeyError) as exc:
                row["detail"]=str(exc)[:240]
            receipts.append(row)
    return weather,receipts


def assemble(scope,issues,chem,targets,weather):
    output=[]
    for issue in issues:
        source=chem[issue.isoformat()]
        for station in scope["sites"]:
            sid=station["id"]
            _,_,lat,lon=native_cell(station["lat"],station["lon"])
            for lead in (24,48,72):
                stop=issue+lead*HOUR
                begin=stop-DAY
                observed=targets[sid,issue.year]
                values=[observed.get(begin+j*HOUR) for j in range(1,25)]
                support=[v for v in values if v is not None]
                y=float(np.mean(support)) if len(support)>=18 else None
                x=source["points"].get(sid,{}).get(str(lead))
                diag=weather.get((station["diagnostic_isd"],issue.year),[])
                regime, nwd, direction=wind_bin(diag,begin,stop)
                output.append(dict(issue_utc=issue.isoformat(),year=issue.year,month=issue.month,season=SEASONS[issue.month-1],
                    site=sid,lead=lead,start_utc=begin.isoformat(),end_exclusive_utc=stop.isoformat(),
                    ratified_hours=len(support),pm25=y,raw_gefs=x,paired=int(x is not None and y is not None),
                    source_cycle_utc=source.get("cycle_utc",""),inventory_sha256=source.get("inventory_sha256",""),
                    forecast_valid=int(x is not None),operational_monitor_history_mask=0,
                    native_cell_lat=lat,native_cell_lon=lon,coastal_wind_regime=regime,
                    meteorology_hours=nwd,observed_mean_from_direction=direction))
    return output


def design(rows,sites):
    columns=[]
    for row in rows:
        issue=utc(row["issue_utc"])
        begin=datetime(issue.year,1,1,tzinfo=UTC)
        period=datetime(issue.year+1,1,1,tzinfo=UTC)-begin
        phase=2*math.pi*((issue-begin)/period)
        columns.append([*(float(row["site"]==site) for site in sites),math.sin(phase),math.cos(phase)])
    return np.asarray(columns)


def fit(train,sites):
    basis=design(train,sites)
    observed=np.array([r["pm25"] for r in train])
    gefs=np.array([r["raw_gefs"] for r in train])
    if np.linalg.matrix_rank(basis)!=basis.shape[1]:
        raise ValueError("Singular registered climatology basis")
    obs_beta=np.linalg.lstsq(basis, observed, rcond=None)[0]
    gefs_beta=np.linalg.lstsq(basis, gefs, rcond=None)[0]
    raw_anom=gefs-basis@gefs_beta
    denom=float(raw_anom@raw_anom)
    slope=float(np.clip(raw_anom@(observed-basis@obs_beta)/denom,0,3)) if denom>0 else 0.
    return obs_beta,gefs_beta,slope


def thresholds(train,sites):
    unique=defaultdict(dict)
    for row in train:
        old=unique[row["site"]].setdefault(row["start_utc"],row["pm25"])
        if old!=row["pm25"]:
            raise ValueError("The same target interval has different verifying values")
    return {site:tuple(np.quantile(list(unique[site].values()),[.5,.9]).tolist()) for site in sites}


def support_audit(scope,panel):
    paired=[r for r in panel if r["paired"]]
    counts,fit_counts,failures=[],[],[]
    tests=scope["support"]
    for year in scope["dates"]["all_years"]:
        group=[r for r in paired if r["year"]==year]
        n_dates=len({r["issue_utc"] for r in group})
        n_months=len({r["month"] for r in group})
        denominator=sum(r["year"]==year for r in panel)
        counts.append(dict(year=year,paired_rows=len(group),scheduled_rows=denominator,
                           paired_origins=n_dates,months=n_months))
        if (n_dates<tests["minimum_paired_origins_each_year"] or n_months<tests["minimum_paired_origin_months_each_year"] or
            not denominator or len(group)/denominator<tests["minimum_paired_row_fraction_each_year"]):
            failures.append(dict(gate="annual_paired_support",**counts[-1]))
    for fold in scope["folds"]:
        year=fold["validate"]
        training=[r for r in paired if r["year"] in fold["fit_years"]]
        cutoff=datetime(year,1,1,tzinfo=UTC)
        if any(utc(r["end_exclusive_utc"])>cutoff or utc(r["issue_utc"])>=cutoff for r in training):
            raise ValueError("Leakage at the training chronology boundary")
        for station in scope["sites"]:
            for lead in scope["dates"]["lead_hours"]:
                total=sum(r["site"]==station["id"] and r["lead"]==lead for r in training)
                row=dict(validation_year=year,site=station["id"],lead=lead,eligible_train_rows=total,
                         minimum=tests["minimum_fit_rows_per_site_lead"])
                fit_counts.append(row)
                if total<row["minimum"]:
                    failures.append(dict(gate="site_lead_training_support",**row))
    return dict(annual=counts,site_lead_fit_support=fit_counts,failures=failures,passed=not failures)


def out_of_fold(scope,panel):
    supports=support_audit(scope,panel)
    if not supports["passed"]:
        raise ValueError(f"Registered benchmark support gate failed: {supports['failures']}")
    paired=[r for r in panel if r["paired"]]
    sites=[s["id"] for s in scope["sites"]]
    output,coefficients=[],[]
    for fold in scope["folds"]:
        year=fold["validate"]
        training=[r for r in paired if r["year"] in fold["fit_years"]]
        t=thresholds(training,sites)
        validation=[r for r in paired if r["year"]==year]
        for lead in (24,48,72):
            train=[r for r in training if r["lead"]==lead]
            val=[r for r in validation if r["lead"]==lead]
            obs_coef,gefs_coef,slope=fit(train,sites)
            coefficients.append(dict(validation_year=year,lead=lead,n_training_rows=len(train),
                obs_coef=obs_coef.tolist(),gefs_coef=gefs_coef.tolist(),slope=slope,
                train_end=max(r["end_exclusive_utc"] for r in train),thresholds=t))
            for r, b in zip(val,design(val,sites),strict=True):
                centre=float(b@obs_coef)
                forecast_centre=float(b@gefs_coef)
                median,p90=t[r["site"]]
                output.append(dict(r,climatology=max(0,centre),calibrated_gefs=max(0,centre+slope*(r["raw_gefs"]-forecast_centre)),
                    station_train_p50=median,station_train_p90=p90,concentration_regime="high" if r["pm25"]>=p90 else
                    "mid" if r["pm25"]>=median else "low"))
    return sorted(output,key=lambda r:(r["issue_utc"],r["lead"],r["site"])), coefficients, supports["annual"]


def ratio(x,y):
    return x/y if y else None


def metric(rows,method):
    y=np.array([r["pm25"] for r in rows]); p=np.array([r[method] for r in rows])
    error=p-y
    mse=float(np.mean(error**2))
    tss=float(((y-y.mean())**2).sum())
    within_number=within_denom=0.
    labels=np.array([r["site"] for r in rows])
    for site in sorted(set(labels)):
        val=y[labels==site]; model=p[labels==site]
        within_denom+=float(((val-val.mean())**2).sum())
        within_number+=float(((model-model.mean()-val+val.mean())**2).sum())
    thresholds=np.array([r["station_train_p90"] for r in rows])
    truth=y>=thresholds; call=p>=thresholds
    hit=int(np.sum(truth&call)); fa=int(np.sum(~truth&call))
    misses=int(np.sum(truth&~call)); tn=int(np.sum(~truth&~call))
    def score(ref):
        normaliser=float(np.mean([(r[ref]-r["pm25"])**2 for r in rows]))
        return 1-mse/normaliser if normaliser>0 else None
    return dict(method=method,n_rows=len(rows),n_origins=len({r["issue_utc"] for r in rows}),
        pm25_mean=float(y.mean()),MAE=float(np.mean(abs(error))),RMSE=math.sqrt(mse),bias=float(error.mean()),
        pooled_R2=1-float((error**2).sum())/tss if tss>0 else None,
        within_site_R2=1-within_number/within_denom if within_denom>0 else None,
        mse_skill_vs_climatology=score("climatology"),mse_skill_vs_raw_gefs=score("raw_gefs"),
        events=hit+misses,hits=hit,false_alarms=fa,misses=misses,correct_negatives=tn,
        recall=ratio(hit,hit+misses),false_alarm_rate=ratio(fa,fa+tn),precision=ratio(hit,hit+fa))


def paired_uncertainty(rows,method,reference,seed=6301):
    blocks=defaultdict(list)
    for row in rows:
        blocks[row["year"],row["season"],row["month"]].append(row)
    strata=defaultdict(list)
    for (year,season,_), block in sorted(blocks.items()):
        strata[year,season].append([
            sum((r[method]-r["pm25"])**2 for r in block),
            sum((r[reference]-r["pm25"])**2 for r in block),
            len(block)])
    rng=np.random.default_rng(seed)
    sums=np.zeros((4000,3))
    for group in strata.values():
        data=np.array(group)
        sums+=data[rng.integers(0,len(group),size=(4000,len(group)))].sum(axis=1)
    candidate, ref, n=sums.T
    simulated=1-candidate/ref
    observed=1-sum((r[method]-r["pm25"])**2 for r in rows)/sum((r[reference]-r["pm25"])**2 for r in rows)
    lower,upper=np.quantile(simulated,[.025,.975])
    rmse_bounds=np.quantile(np.sqrt(candidate/n)-np.sqrt(ref/n),[.025,.975])
    return dict(model=method,reference=reference,n_month_year_blocks=len(blocks),n_rows=len(rows),
        mse_skill=observed,skill_lower=float(lower),skill_upper=float(upper),
        rmse_delta_lower=float(rmse_bounds[0]),rmse_delta_upper=float(rmse_bounds[1]))


def tables(outputs):
    metrics, intervals, diagnostics=[],[],[]
    for year in ("pooled",2024,2025):
        for lead in ("all",24,48,72):
            group=[row for row in outputs if (year=="pooled" or row["year"]==year) and
                   (lead=="all" or row["lead"]==lead)]
            metrics.extend(dict(year=year,lead=lead,**metric(group,m)) for m in METHODS)
            for pair in (("raw_gefs","climatology"),("calibrated_gefs","climatology"),("calibrated_gefs","raw_gefs")):
                intervals.append(dict(year=year,lead=lead,**paired_uncertainty(group,*pair)))
    for variable in ("season","site","concentration_regime","coastal_wind_regime"):
        for lead in (24,48,72):
            for group_label in sorted({r[variable] for r in outputs}):
                group=[r for r in outputs if r["lead"]==lead and r[variable]==group_label]
                if group:
                    diagnostics.extend(dict(stratum=variable,value=group_label,lead=lead,**metric(group,m)) for m in METHODS)
    return metrics,intervals,diagnostics


def cadence_sensitivity(scope):
    forecasts=records(PILOT/"AIRQ_ASTRA_V6_FORECAST_AVAILABILITY_AUDIT.csv")
    sites=[dict(s,code=s["id"]) for s in scope["sites"]]
    cache=cache_index(PILOT/"cache")
    full,_=replay_forecast_points(cache,[r for r in forecasts if r["source"]=="NOAA GEFS-Aerosols NODD"],sites)
    rows=[]
    for r in forecasts:
        if r["source"]!="NOAA GEFS-Aerosols NODD" or r["subset_status"]!="VERIFIED_ORIGINAL_3H":
            continue
        cycle=utc(r["cycle_utc"])
        maps={}
        for lead, info in json.loads(r["content_hashes"]).items():
            if int(lead)%6==0:
                blob=cache[info["grib_sha256"]][0]
                if digest(blob)!=info["grib_sha256"]:
                    raise ValueError("Earlier original GRIB changed")
                maps[int(lead)],_=decode_sample(blob.read_bytes(),sites,cycle,int(lead))
        for sid in [s["id"] for s in sites]:
            for h in (24,48,72):
                alternate=daily_gefs([maps[k][sid] for k in range(h-18,h+7,6)])
                base=full[r["issue_utc"],sid,h]
                rows.append(dict(issue_utc=r["issue_utc"],site=sid,lead=h,three_h=base,six_h=alternate,delta=alternate-base))
    return rows


def run():
    started,cpu=perf_counter(),process_time()
    scope=config()
    origins=schedule(scope)
    inventory=OUT/"uk_full_issue_receipts.json"
    forecast={r["issue_utc"]:r for r in json.loads(inventory.read_text(encoding="utf-8"))}
    if set(forecast)!={i.isoformat() for i in origins}:
        raise ValueError("Forecast extraction is incomplete")
    budget=scope["budgets"]["max_new_body_bytes"]-json.loads((OUT/"uk_chemistry_full.json").read_text())["total_cached_body_bytes"]
    cache=BoundedCache(CACHE/"observations",budget)
    targets,study_source=monitor_bundle(cache,scope["sites"],origins)
    wind,wind_receipts=wind_sources(cache,scope)
    manifest=assemble(scope,origins,forecast,targets,wind)
    assert len(manifest)==1620
    write_csv(OUT/"AIRQ_ASTRA_V6_3_UK_DATASET_MANIFEST.csv",manifest)
    write_csv(OUT/"uk_target_source_manifest.csv",study_source)
    write_csv(OUT/"uk_weather_diagnostic_sources.csv",wind_receipts)
    support=support_audit(scope,manifest)
    write_json(OUT/"uk_registered_support_audit.json",support)
    if not support["passed"]:
        write_json(OUT/"uk_benchmark_execution.json",dict(status="BLOCKED_BEFORE_FIT_BY_REGISTERED_SUPPORT",
            model_fits=0,skill_tables_generated=False,scored_rows=0,
            obs_and_diagnostic_bytes=cache.received,wall_seconds=perf_counter()-started,
            cpu_seconds=process_time()-cpu,protocol_sha256=digest(PROTOCOL)))
        print(json.dumps(dict(status="BLOCKED_BEFORE_FIT_BY_REGISTERED_SUPPORT",failures=support["failures"])))
        return 2
    eval_rows,coefficients,counts=out_of_fold(scope,manifest)
    metrics,intervals,diagnostics=tables(eval_rows)
    write_csv(OUT/"AIRQ_ASTRA_V6_3_UK_BENCHMARK_RESULTS.csv",metrics)
    write_csv(OUT/"AIRQ_ASTRA_V6_3_UK_PAIRED_UNCERTAINTY.csv",intervals)
    write_csv(OUT/"AIRQ_ASTRA_V6_3_UK_ERROR_DIAGNOSTICS.csv",diagnostics)
    write_csv(OUT/"uk_development_predictions.csv",eval_rows)
    write_csv(OUT/"uk_cadence_sensitivity.csv",cadence_sensitivity(scope))
    write_json(OUT/"uk_frozen_development_coefficients.json",coefficients)
    write_json(OUT/"uk_benchmark_execution.json",dict(status="COMPLETED",support=counts,development_validation_rows=len(eval_rows),
        obs_and_diagnostic_bytes=cache.received,offline_cold_or_cached_wall_seconds=perf_counter()-started,
        cpu_seconds=process_time()-cpu,no_operational_monitor_history=True,
        realised_weather_used_in_model_fit=False,protocol_sha256=digest(PROTOCOL)))
    primary=[d for d in intervals if d["year"]=="pooled" and d["lead"]=="all" and
             d["model"]=="calibrated_gefs" and d["reference"]=="climatology"][0]
    print(json.dumps({"support":counts,"primary":primary}))


if __name__=="__main__":
    raise SystemExit(run())
