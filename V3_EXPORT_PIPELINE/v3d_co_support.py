"""Coverage-triggered CO training extension within the original GFS v16 era."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .v3a_dataset import csv_write, histories
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import EVAL, verify_seals
from .v3c_predictability import OUT as V3C, save
from .v3d_gfs_source import CONFIG, OUT, logged_delivery, retrieve
from .v3d_weather import b, plan, score_case, weather_at


def main():
    start = perf_counter()
    config, protocol, folds, data, schedule = plan()
    metrics = OUT/"metrics.csv"
    main_run = read_json(OUT/"run_receipt.json")
    if digest(metrics)!=main_run["results_sha256"] or digest(OUT/"acquisition.json")!=main_run["acquisition_sha256"]:
        raise ValueError("Primary experiment changed")
    row = next(r for r in csv_rows(metrics) if r["fold"]=="fold_2022" and r["product"]=="CO"
               and r["scope"]=="original_delivery_evidenced" and r["season"]=="all")
    if row["status"]!="NOT_RUN_COVERAGE" or int(row["fit_weather_origins"])>=config["minimum_training_origins"]:
        raise ValueError("The prespecified operating gate did not trigger this coverage-only extension")
    extended = dict(config, first_cycle="2021-03-22T12:00:00Z")
    j = PRODUCTS.index("CO")
    train = b.issues(data,j,5,fit_cutoff=utc(folds[0]["outer_fit_cutoff_utc"]))
    dates = [data["dates"][i] for i in train if utc("2021-03-23T00:00:00Z")<=data["dates"][i]<utc(config["first_cycle"])]
    seal = dict(config=extended,main_config_sha256=digest(CONFIG),main_results_sha256=digest(metrics),
                trigger="CO fold_2022 training origins below minimum",fit_dates=[x.isoformat() for x in dates],
                changed="Expand training only within GFS v16. Feature arms, threshold, score protocol and validation stay fixed.")
    path = OUT/"co_support_config.json"
    if path.exists() and read_json(path)!=seal:
        raise ValueError("CO extension specification changed")
    save(path,seal)
    with ThreadPoolExecutor(4) as pool:
        extra = list(pool.map(lambda d: retrieve(d,extended),dates))
        retries = [d for d,r in zip(dates,extra,strict=True) if r["status"]!="MEASURED"]
        repaired = {r["issue"]:r for r in pool.map(lambda d: retrieve(d,extended,alternate=True),retries)}
    extra = [repaired.get(r["issue"],r) for r in extra]
    main = read_json(OUT/"acquisition.json")["rows"]
    receipt = dict(rows=extra,acquisition_seconds=perf_counter()-start,config_sha256=digest(path),
                   attempted_issues=len(dates),complete_issues=sum(r["status"]=="MEASURED" for r in extra),
                   original_evidenced_issues=sum(logged_delivery(r,extended) for r in extra))
    save(OUT/"co_support_acquisition.json",receipt)
    grid = read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    date_index = {d:i for i,d in enumerate(data["dates"])}
    fields, proof = {}, {}
    for row in [*extra,*main]:
        if row["status"]=="MEASURED":
            stamp = utc(row["issue"])
            i = date_index[stamp]
            fields[i] = weather_at(stamp,row,extended,grid)
            if logged_delivery(row,extended):
                proof[i] = fields[i]
    compare = {"co_extended_delivery_evidenced":proof}
    if len(proof)!=len(fields):
        compare["co_extended_retrospective_mixed_delivery"] = fields
    hist, anchors = histories(data)
    basis = b.calendar(data["dates"])
    cohort_path = V3C/"predictions_scored.csv"
    if digest(cohort_path)!=read_json(V3C/"run_receipt.json")["results_sha256"]:
        raise ValueError("V3C cohort seal differs")
    cohort = {(r["fold"],r["product"]):(r["mask_sha256"],r["issue_sha256"]) for r in
              csv_rows(cohort_path) if r["horizon_days"]=="5"}
    all_rows, diagnostics = [], []
    for fold in folds:
        cutoff = utc(fold["outer_fit_cutoff_utc"])
        climate = b.seasonal(data["gas"][:,j],basis,b.train_labels(data,j,cutoff),read_json(EVAL/"B0.json"))
        for scope, maps in compare.items():
            rows, detail = score_case(data,maps,hist,anchors,basis,fold,j,climate,extended,protocol,cohort,scope)
            all_rows.extend(rows)
            if detail:
                diagnostics.append(detail)
            print(f"{fold['id']} {scope} {rows[0]['status']} fitting origins {rows[0]['fit_weather_origins']}",flush=True)
    verify_seals({ROOT/p:h for p,h in schedule["seals"].items()})
    path = OUT/"co_support_metrics.csv"
    csv_write(path,all_rows,list(dict.fromkeys(k for row in all_rows for k in row)))
    save(OUT/"co_support_receipt.json",dict(metrics_sha256=digest(path),config_sha256=digest(OUT/"co_support_config.json"),
         acquisition_sha256=digest(OUT/"co_support_acquisition.json"),seconds=perf_counter()-start,diagnostics=diagnostics))


if __name__ == "__main__":
    main()
