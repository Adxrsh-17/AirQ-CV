"""Apply the existing baselines to frozen multiyear folds and inspect CO corrections."""

from collections import Counter
import csv
from datetime import timedelta
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .contract import HERE, PRODUCTS, ROOT, digest, read_json, utc
from .v3a_baselines import (CONFIGS, INPUT_NAMES, METRIC_FIELDS, PATTERN_FIELDS, evaluate, finite_metrics,
                            learner, paired_interval, supervised_predict)
from .v3a_dataset import HORIZONS, atomic, csv_write, read_archive
from .v3a_multiyear import RUN, SCHEMA, location, preflight


PROTOCOL = ROOT/"V3A_EVALUATION_PROTOCOL.json"
RESULT_FIELDS = ("fold", *METRIC_FIELDS, *PATTERN_FIELDS)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fold_protocol(protocol, fold):
    return dict(protocol, **fold, neural_training=False, feature_schema="V3_FEATURE_SCHEMA.json")


def load_protocol(path=PROTOCOL):
    protocol = read_json(path)
    if (protocol["authorized_final_access"] or protocol["operational_forecast"] or protocol["uses_sentinel2"]
            or not protocol["development_2024_access"] or tuple(protocol["horizons_days"]) != HORIZONS):
        raise ValueError("Evaluation protocol violates the approved scope")
    for year, fold in zip((2022,2023,2024), protocol["folds"], strict=True):
        inner = utc(fold["inner_fit_cutoff_utc"])
        start = utc(fold["outer_fit_cutoff_utc"])
        end = utc(fold["outer_validation_end_exclusive_utc"])
        if (inner != utc(f"{year-1}-01-01T00:00:00Z") or start != utc(f"{year}-01-01T00:00:00Z")
                or end != utc(f"{year+1}-01-01T00:00:00Z")):
            raise ValueError("Unexpected fold boundary or chronology")
    return protocol


def subset_fit(sample, columns):
    return (sample[0][:, columns], *sample[1:])


class COAnalysis:
    def __init__(self, output, protocol, weather_names):
        self.output = output
        self.protocol = protocol
        self.leads = protocol["lightgbm_co_ablation"]["leads_days"]
        self.smaller = protocol["lightgbm_co_ablation"]["lower_capacity"]
        self.inputs = (*INPUT_NAMES,*weather_names)
        self.ablations, self.importance, self.lags, self.fit_gap = [], [], [], []
        self.shared_pairs = {}

    def autocorrelation(self, observed, climatology, fit_indices):
        values = observed-climatology
        fits = set(fit_indices)
        for h in HORIZONS:
            lag = h//5
            based = [i for i in fit_indices if i-lag in fits]
            if not based:
                continue
            a,b = values[np.asarray(based)-lag], values[based]
            mask = np.isfinite(a)&np.isfinite(b)
            xa,xb = a[mask].astype(np.float64),b[mask].astype(np.float64)
            corr = None
            if xa.size>1 and np.std(xa)>0 and np.std(xb)>0:
                corr = float(np.corrcoef(xa,xb)[0,1])
            self.lags.append(dict(lag_days=h, pearson=corr, paired_cells=xa.size, paired_dates=len(based)))

    def inspect(self, lead, train, val, train_origins, val_origins, train_base, val_base, pred, model, cfg):
        if val[0].shape[1] != len(self.inputs):
            raise ValueError("CO predictor column names and values differ")
        names = model.named_steps["simpleimputer"].get_feature_names_out(self.inputs)
        gain = model.named_steps["lgbmregressor"].booster_.feature_importance(importance_type="gain")
        total = gain.sum()
        self.importance.extend(dict(horizon_days=lead, feature=name, gain_share=float(score/total) if total else 0.)
                               for name,score in zip(names,gain,strict=True))
        train_pred = np.full(train[2].shape,np.nan,np.float32)
        train_pred[train[3]] = train_base[train[3]]+model.predict(train[0])
        for name,sample,forecast,base,picks in (("fit",train,train_pred,train_base,train_origins),
                                                ("validation",val,pred,val_base,val_origins)):
            metrics=finite_metrics(sample[2],forecast,(base,)*3,sample[3])
            self.fit_gap.append(dict(horizon_days=lead, sample=name, origins=len(picks), rmse=metrics["rmse"],
                                     skill_vs_B2=metrics["skill_damped_persistence"]))
        columns = np.arange(len(self.inputs))
        for change,keep in (("omit_recent_history",np.arange(9,len(self.inputs))),
                            ("omit_seasonal_features",columns[(columns<9)|(columns>=13)]),
                            ("lower_capacity",columns)):
            spec = dict(cfg, parameters=dict(cfg["parameters"], **self.smaller)) if change=="lower_capacity" else cfg
            prediction = supervised_predict("B4",subset_fit(train,keep),subset_fit(val,keep),spec,None,val_base)
            self.compare(change,lead,val,prediction,pred,val_base,val_origins)
        self.shared_pairs[lead] = (train[0],train[1],val,pred,val_base,val_origins)

    def compare(self, change, lead, val, prediction, full, base, origins):
        y, mask = val[2:]
        stats = finite_metrics(y,prediction,(full,base,base),mask)
        bounds = paired_interval(y,prediction,full,mask,origins,lead,self.protocol)
        self.ablations.append(dict(horizon_days=lead, variant=change, rmse=stats["rmse"], r2=stats["r2"],
             skill_vs_full_B4=stats["skill_climatology"], skill_vs_B2=stats["skill_damped_persistence"],
             origins=stats["origins"], valid_observations=stats["valid_observations"],
             paired_lo=bounds.get("ci_damped_skill_lo"), paired_hi=bounds.get("ci_damped_skill_hi"),
             uncertainty_status=bounds["uncertainty_status"]))

    def finish(self, cfg):
        if set(self.shared_pairs) == set(self.leads):
            # Pool the same per-lead fit rows with a known lead indicator. No validation rows enter fitting.
            def tag(x, lead):
                return np.column_stack((x,np.full(x.shape[0],lead,dtype=x.dtype)))
            x=np.concatenate([tag(self.shared_pairs[h][0],h) for h in self.leads])
            y=np.concatenate([self.shared_pairs[h][1] for h in self.leads])
            model=learner("B4",cfg,None)
            model.fit(x,y)
            for h in self.leads:
                _,_,val,full,base,origins=self.shared_pairs[h]
                prediction=np.full(val[2].shape,np.nan,np.float32)
                prediction[val[3]]=base[val[3]]+model.predict(tag(val[0],h))
                self.compare("shared_10_to_30_day_head",h,val,prediction,full,base,origins)
        for name,rows in (("co_ablation", self.ablations),("co_feature_gain",self.importance),
                          ("co_autocorrelation",self.lags),("co_fit_vs_validation",self.fit_gap)):
            if rows:
                csv_write(self.output/f"{name}.csv",rows,list(rows[0]))


def freeze_inputs():
    out = RUN/"evaluation"
    out.mkdir(parents=True,exist_ok=True)
    files = (PROTOCOL, *(CONFIGS/f"B{k}.json" for k in range(5)),
             HERE/"v3a_baselines.py", HERE/"v3a_dataset.py", HERE/"v3a_multiyear_baselines.py",
             ROOT/"V3_FEATURE_SCHEMA.json")
    for path in files:
        dest = out/path.name
        if dest.exists() and digest(dest)!=digest(path):
            raise ValueError(f"Evaluation source/config changed after lock: {path.name}")
        if not dest.exists():
            shutil.copyfile(path,dest)
    return out


def combine(folders, protocol, output):
    model_results = []
    for fold in protocol["folds"]:
        tag = fold["id"]
        path = folders/tag/"baseline_results.csv"
        completed = folders/tag/"completed.json"
        if path.is_file() and completed.is_file():
            receipt = read_json(completed)
            if digest(path) != receipt["results_sha256"]:
                raise ValueError(f"Result checksum failed for {tag}")
            model_results.extend(dict(fold=tag,**r) for r in csv_rows(path))
        else:
            model_results.extend(dict(fold=tag,product=p,horizon_days=h,method=f"B{k}",status="NOT RUN",
                                      detail="Complete verified archive and chronological fold fit required")
                                 for p in PRODUCTS for h in HORIZONS for k in range(5))
    csv_write(output,model_results,RESULT_FIELDS)
    return Counter(row["status"] for row in model_results)


def run():
    archive_context = preflight()
    data = read_archive(RUN,context=archive_context,resolve=location,manifest_root=ROOT)
    if data["plan"]["schema"] != SCHEMA or any(r["status"]!="MEASURED" for r in data["rows"]):
        raise ValueError("The complete, verified multiyear archive is required for baseline fitting")
    out = freeze_inputs()
    protocol = load_protocol(out/PROTOCOL.name)
    cfg = archive_context[1]
    weather_names = [*cfg["weather"]["instantaneous"],*cfg["weather"]["accumulation"]]
    for fold in protocol["folds"]:
        folder = out/fold["id"]
        result = folder/"completed.json"
        if result.is_file():
            continue
        folder.mkdir(exist_ok=True)
        start = time.perf_counter()
        analysis = COAnalysis(folder,protocol,weather_names)
        print(f"Fitting {fold['id']}",flush=True)
        evaluate(RUN,folder,data=data,protocol=fold_protocol(protocol,fold),config_dir=out,co_analysis=analysis)
        analysis.finish(read_json(out/"B4.json"))
        content = csv_rows(folder/"baseline_results.csv")
        for p in PRODUCTS:
            for h in HORIZONS:
                group = [r for r in content if r["product"]==p and r["horizon_days"]==str(h)]
                supports = {(r["valid_observations"],r["origins"]) for r in group if r["status"]=="MEASURED"}
                assert len(group)==5 and len(supports)<=1
        atomic(result,json.dumps(dict(status="MEASURED",fold=fold,wall_seconds=time.perf_counter()-start,
            results_sha256=digest(folder/"baseline_results.csv"),protocol_sha256=digest(out/PROTOCOL.name),
            archive_plan_sha256=digest(RUN/"plan.json"),counts=Counter(r["status"] for r in content),
            final_access=False),indent=2))
    print(combine(out,protocol,RUN/"V3A_BASELINE_RESULTS_MULTYEAR.csv"))


if __name__=="__main__":
    run()
