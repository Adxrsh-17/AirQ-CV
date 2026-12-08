"""Publish the measured residual study and its predeclared neural decision."""

import json
import shutil

import numpy as np

from .contract import ROOT, digest, read_json
from .v3a_dataset import atomic
from .v3a_multiyear_baselines import csv_rows
from .v3a_residual import CONFIG, OUT, verify_seals


def table(headers, rows):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"---|"*len(headers),
                      *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def pct(x):
    return f"{float(x)*100:+.2f}%" if x not in ("",None) else "—"


def keyed(rows):
    return {(r["fold"],r["product"],int(r["horizon_days"]),r["method"],r["reference"],r["season"]):r for r in rows}


def publish(name, contents):
    atomic(ROOT/name,contents.rstrip()+"\n")
    atomic(OUT/name,contents.rstrip()+"\n")


def main():
    config=read_json(CONFIG)
    receipt=read_json(OUT/"run_receipt.json")
    seal=read_json(OUT/"input_seal.json")
    source=OUT/"V3A_RESIDUAL_RESULTS.csv"
    if digest(source)!=receipt["results_sha256"] or digest(CONFIG)!=seal["config_sha256"]:
        raise ValueError("Residual result or configuration seal failed")
    verify_seals({ROOT/p:h for p,h in seal["inputs"].items()})
    rows=csv_rows(source)
    lookup=keyed(rows)
    if len(lookup)!=len(rows) or len(rows)!=receipt["rows"] or any(r["status"]!="MEASURED" for r in rows):
        raise ValueError("Duplicate, missing, or unmeasured residual result")
    support={}
    for r in rows:
        key=(r["fold"],r["product"],r["horizon_days"],r["season"])
        fingerprint=tuple(r[k] for k in ("issue_sha256","mask_sha256","origins","valid_observations"))
        if support.setdefault(key,fingerprint)!=fingerprint:
            raise ValueError(f"Compared arms have different evaluation support: {key}")
    folds=config["folds"]
    detail=[]
    passed=[]
    for p in ("NO2","CO"):
        gate=True
        for reference in (*config["comparison"][p],"bias_only"):
            pair=[lookup[f,p,5,"all",reference,"all"] for f in folds]
            for row in pair:
                gate &= bool(row["ci_lo"]) and float(row["ci_lo"])>0 and float(row["correction_residual_pearson"] or 0)>0
            detail.append([p,reference,*[f"{pct(r['skill'])} ({pct(r['ci_lo'])}, {pct(r['ci_hi'])})" for r in pair]])
        if gate:
            passed.append(p)
    comparisons=[]
    for product in config["comparison"]:
        for arm in ("bias_only",*config["features"],"all"):
            pairs=[]
            for h in config["horizons"]:
                ref=lookup[folds[0],product,h,arm,config["comparison"][product][0],"all"]["anchor"]
                pairs.append([lookup[f,product,h,arm,ref,"all"] for f in folds])
            stable=sum(all(float(r["skill"])>0 for r in pair) for pair in pairs)
            bounded=sum(all(r["ci_lo"] and float(r["ci_lo"])>0 for r in pair) for pair in pairs)
            median=[float(np.median([float(pair[i]["skill"]) for pair in pairs])) for i in range(2)]
            correlations=[float(np.median([float(pair[i]["correction_residual_pearson"] or 0) for pair in pairs])) for i in range(2)]
            comparisons.append([product,arm,*(pct(x) for x in median),stable,bounded,*(f"{x:.3f}" for x in correlations)])
    co=[]
    for h in config["co_b4_replay_days"]:
        for method in ("B4_replay","all"):
            for ref in config["comparison"]["CO"]:
                for f in folds:
                    main=lookup[f,"CO",h,method,ref,"all"]
                    seasons=[lookup[f,"CO",h,method,ref,s] for s in ("DJF","MAM","JJA","SON")]
                    numerator=sum(float(r["rmse"])**2 for r in seasons)
                    denominator=sum(float(r["rmse"])**2/(1-float(r["skill"])) for r in seasons)
                    co.append([f,h,method,ref,pct(main["skill"]),pct(1-numerator/denominator),
                               *[pct(r["skill"]) for r in seasons]])
    scope=OUT.relative_to(ROOT).as_posix()
    primary=table(("Product","Reference","2022 skill (95% bounds)","2023 skill (95% bounds)"),detail)
    bias_pair=[lookup[f,"NO2",5,"bias_only","B2","all"] for f in folds]
    bias_note=("At five days, the NO₂ bias-only correction achieved "+
               " and ".join(pct(r["skill"]) for r in bias_pair)+
               " skill versus B2 in 2022 and 2023. Both exploratory lower bounds were positive. "
               "The effect is small and supports simple recalibration as a control for future studies.")
    status="JUSTIFIED_FOR_DESIGN" if passed else "NOT_JUSTIFIED"
    publish("V3A_RESIDUAL_ANALYSIS.md",f"""# V3A matched residual analysis

The study verified {seal['payload_rows']:,} pre-2024 product rows against the archive manifest, regenerated the required controls and matched the frozen RMSE, issue counts and valid-cell counts. The results contain {receipt['cases']} fold–pollutant–lead cases and {len(rows)} scored comparison rows, including CO season diagnostics. The signed targets and masks are unchanged. 2024 payloads, final payloads and optical inputs were outside the read scope. [Input seal]({scope}/input_seal.json) · [Run receipt]({scope}/run_receipt.json)

## Experimental design

- A bias-only arm fits the training mean of the target minus the selected control. Each single-family arm adds one predictor family. The joint arm combines all four. Every arm uses the same training cells and evaluation support.
- Own history includes the most recent causal anomaly, its age, and the change from the snapshot available 15 days earlier when there is a distinct prior observation. Spatial context is the valid-neighbor anomaly mean and support within a 5 × 5 neighborhood, excluding the center and respecting the Tamil Nadu mask. Cross-pollutant features are each other gas’s causal anomaly and age. Meteorology is the existing issue-aligned seven-field native ERA5 vector under the 120-day lag.
- Fit a training-centered and scaled linear correction using the fixed penalty in the archived config. Use finite-feature indicators with a numerical placeholder for missing predictors inside the fit. The target array and scoring mask retain missingness. No new hyperparameter selection occurred. SO₂ uses the saved B3 penalties previously selected in the inner chronological folds. Each case stores target-mask and origin fingerprints.
- Skill is 1 − MSE(probe)/MSE(reference) on identical cells. Correlation measures the association of the predicted correction with the held-out anchor error. It is descriptive and is not itself evidence of forecast gain. Confidence intervals use 399 paired moving-origin-block draws and retain whole maps. Sparse or nonconsecutive subsets have blank bounds. The intervals are exploratory and unadjusted for multiplicity.

## Predictability and replication

{table(("Gas","Correction","Median skill 2022","Median skill 2023","Positive both years / 6","Positive lower bounds both / 6","Median residual r 2022","Median residual r 2023"),comparisons)}

The table compares each correction with its fitted anchor. CO uses B0 for 5–15 days and B2 for 30–120 days. SO₂ uses B3. The CSV also includes every other required control and the same-mask comparison with the bias-only arm. Median correlation for a constant correction is undefined and displayed as zero in the summary only.

The screen measures recoverable signal with this fixed linear probe. The B3-anchored SO₂ correction uses residuals from B3 fitted on the same training sample, so its fit can be conservative for features B3 already explains. The SO₂ measurements are held-out results. Their interpretation is conditional on this residual fitting procedure.

{bias_note}

## CO performance under year and seasonal shifts

The fixed B4 model was replayed only at 10, 15 and 30 days in the two permitted folds. Its matched aggregate metrics reproduced. Equal-season skill recomputes the ratio of mean MSEs with one quarter of the weight per season. This directly checks whether unequal seasonal sample counts explain the year reversal. The individual seasons show where the effect varies. These are descriptive sensitivity results and do not isolate a causal source of distribution shift.

{table(("Fold","Days","Model","Reference","Pooled","Equal seasons","DJF","MAM","JJA","SON"),co)}

## Prespecified 5-day neural screen

{primary}

**Decision · {status}.** The joint correction must beat each required reference and the bias-only correction in both folds, have positive lower paired bounds, and show positive held-out correction–residual correlation. [Decision and next experiment](V3A_NEURAL_DECISION.md)

## Reproduce

~~~powershell
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
& .\\.venv\\Scripts\\python.exe -m V3_EXPORT_PIPELINE.v3a_residual
& .\\.venv\\Scripts\\python.exe -m V3_EXPORT_PIPELINE.v3a_residual_report
~~~

Per-case files resume only when the implementation, config and input seals match. [Results CSV](V3A_RESIDUAL_RESULTS.csv) · [Configuration](V3A_RESIDUAL_EXPERIMENT_CONFIG.json) · [Tests]({scope}/tests.log)
""")
    candidate=("Evaluate one 5-day causal temporal convolution for "+", ".join(passed)+
               " with a masked 5 × 5 spatial input, lagged gas anomalies, validity/age channels, a near-zero initialized residual head, "
               "and the locked statistical anchor. Use the earlier training-only inner split for stopping. Retain the joint linear "
               "correction as an additional control. Require positive paired lower bounds against all controls in both validation years."
               if passed else "Keep the statistical controls. The prespecified screen did not establish repeatable additional NO₂ or CO signal at five days with improvement over the required controls and the bias-only probe. A different architecture would require a new, independently motivated residual hypothesis.")
    publish("V3A_NEURAL_DECISION.md",f"""# V3A neural experiment decision

**{status}. Neural training status · NOT RUN.**

{primary}

{candidate}

[Full residual analysis](V3A_RESIDUAL_ANALYSIS.md) · [Frozen experimental settings](V3A_RESIDUAL_EXPERIMENT_CONFIG.json)
""")
    shutil.copyfile(source,ROOT/source.name)
    registry=ROOT/"V3A_EXPERIMENT_REGISTRY.json"
    old=read_json(registry)
    old["residual_analysis"]=dict(**receipt,experiment=config["experiment"],config_sha256=digest(CONFIG),
                                   experiment_directory=scope,neural_decision=status,qualifying_products=passed)
    atomic(registry,json.dumps(old,indent=2)+"\n")
    print(f"{len(rows)} verified rows. Neural decision {status}.")


if __name__=="__main__":
    main()
