"""Target-free AirQ-Astra column inference on a sealed issue snapshot."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import PRODUCTS, ROOT, digest, read_json, utc
from .v3a_baselines import calendar
from .v3a_dataset import HORIZONS
from .v3e_source import save

CONFIG = ROOT/"AIRQ_ASTRA_FINAL_CONFIG.json"
OUT = ROOT/"experiments/AIRQ_ASTRA_FINAL_SYSTEM_20261126"
EPOCH = utc("2019-01-01T00:00:00Z")
METHOD_ID = {"B0":0,"B1":1,"B2":2,"B3":3}
WX_FIELDS = ("temperature_2m","dewpoint_temperature_2m","u_component_of_wind_10m",
             "v_component_of_wind_10m","surface_pressure","boundary_layer_height","total_precipitation")


@dataclass(frozen=True)
class Issue:
    time: datetime
    history: np.ndarray
    ages: np.ndarray
    released: np.ndarray
    weather: np.ndarray | None = None
    weather_end: datetime | None = None
    weather_released: datetime | None = None


def write_arrays(path, values):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream,**values)
    temp.replace(path)


def verify_issue(issue, domain, wx_shape, config):
    stamp = issue.time
    if stamp.tzinfo is None or stamp<EPOCH or (stamp-EPOCH)%timedelta(days=5) or stamp.year==2024:
        raise ValueError("Issue must use the frozen five-day cadence outside the frozen 2024 data")
    expected = (len(PRODUCTS),*domain.shape)
    if any(values.shape!=expected for values in (issue.history,issue.ages,issue.released)):
        raise ValueError("Issue does not match the sealed gas grid")
    if not np.issubdtype(issue.ages.dtype,np.integer) or not np.issubdtype(issue.released.dtype,np.integer):
        raise ValueError("Issue ages and release timestamps must be integers")
    observed = np.isfinite(issue.history)
    if (np.isinf(issue.history).any() or not np.array_equal(observed,issue.ages>=0) or
            (issue.released[~observed]!=-1).any() or (issue.ages[~observed]!=-1).any() or observed[:,~domain].any()):
        raise ValueError("Issue gas values and missingness disagree")
    ages = issue.ages[observed].astype(np.int64)
    release = issue.released[observed]
    timestamp = int(stamp.timestamp())
    minimum = 5+config["gas_minimum_lag_days_after_interval"]
    if ((ages%5!=0).any() or (ages<minimum).any() or (ages>(stamp-EPOCH).days).any() or
            (release>timestamp).any() or (release<timestamp-(ages-minimum)*86400).any()):
        raise ValueError("Gas anchors fail the frozen availability rule")
    if issue.weather is not None:
        if issue.weather.shape!=(len(WX_FIELDS),*wx_shape) or np.isinf(issue.weather).any():
            raise ValueError("Issue weather does not match the sealed native grid")
        if (issue.weather_end is None or issue.weather_released is None or
                issue.weather_end+timedelta(days=config["weather_minimum_lag_days_after_interval"])!=stamp or
                not issue.weather_end<=issue.weather_released<=stamp):
            raise ValueError("Issue weather fails the frozen availability rule")
    elif issue.weather_end is not None or issue.weather_released is not None:
        raise ValueError("Weather release metadata appears without a field")


def climate(coefficients, date):
    return (calendar([date])[0]@coefficients.reshape(coefficients.shape[0],-1)).reshape(coefficients.shape[1:]).astype(np.float32)


def ridge_predict(data, matrix):
    kept = data["ridge_keep"]
    raw = matrix.astype(np.float64)
    observed = raw[:,kept]
    filled = np.where(np.isnan(observed),data["ridge_median"],observed)
    augmented = np.column_stack([filled,np.isnan(raw[:,data["ridge_indicators"]])])
    normalized = (augmented-data["ridge_mean"])/data["ridge_scale"]
    return normalized@data["ridge_weights"]+float(data["ridge_intercept"].item())


class Forecast:
    def __init__(self, arrays, configuration, cutoff, grid_shape):
        self.arrays = arrays
        self.config = configuration
        self.cutoff = cutoff
        self.wx_shape = tuple(grid_shape)

    def predict(self, issue, *, controls=False):
        if issue.time<self.cutoff:
            raise ValueError("Forecast issue precedes the fitted model cutoff")
        data = self.arrays
        domain = data["domain"]
        verify_issue(issue,domain,self.wx_shape,self.config)
        shape = (len(PRODUCTS),len(HORIZONS),*domain.shape)
        values = np.full(shape,np.nan,np.float32)
        lower,upper = values.copy(),values.copy()
        actual = np.full(shape,-1,np.int8)
        comparisons = np.full((3,*shape),np.nan,np.float32) if controls else None
        rows,cols = np.indices(domain.shape)
        grid_r,grid_c = data["lookup"]
        age_features = np.where(issue.ages>=0,issue.ages,np.nan)
        for j,pollutant in enumerate(PRODUCTS):
            coefficients = data["climate"][j]
            gas = issue.history[j]
            ages = issue.ages[j]
            supported = ages>=0
            anomaly = np.zeros(domain.shape,np.float32)
            methods = self.config["selection"][pollutant]
            if controls or any(m!="B0" for m in methods.values()):
                for age in np.unique(ages[supported]):
                    cells = ages==age
                    back = climate(coefficients,issue.time-timedelta(days=int(age)))
                    anomaly[cells] = gas[cells]-back[cells]
            for k,lead in enumerate(HORIZONS):
                target = issue.time+timedelta(days=lead-5)
                b0 = climate(coefficients,target)
                method = methods[str(lead)]
                if controls or method!="B0":
                    b2 = b0+anomaly*np.exp(-(ages.astype(np.float64)+lead-5)/data["tau"][j,k])
                if comparisons is not None:
                    comparisons[:,j,k,domain] = np.stack([b0,np.where(supported,gas,b0),b2])[:,domain]
                actual[j,k,domain] = METHOD_ID[method]
                if method=="B0":
                    prediction = b0
                else:
                    prediction = b2.copy()
                    actual[j,k,domain&supported] = METHOD_ID["B2"]
                    actual[j,k,domain&~supported] = METHOD_ID["B0"]
                    if method=="B3" and issue.weather is not None:
                        local = issue.weather[:,grid_r[domain],grid_c[domain]].T
                        eligible = np.isfinite(local).all(axis=1)
                        mask = domain.copy()
                        mask[domain] = eligible
                        if mask.any():
                            cyclical = np.broadcast_to(calendar([target])[0,1:],(mask.sum(),4))
                            matrix = np.column_stack([issue.history[:,mask].T,age_features[:,mask].T,
                                       (issue.ages[:,mask]>=0).T,cyclical,rows[mask],cols[mask],b2[mask],
                                       local[eligible]]).astype(np.float32)
                            prediction[mask] = b2[mask]+ridge_predict(data,matrix)
                            actual[j,k,mask] = METHOD_ID["B3"]
                values[j,k,domain] = prediction[domain]
                radius = data["interval_radii"][j,k]
                supported_band = domain&(actual[j,k]==METHOD_ID[method])&np.isfinite(radius)
                lower[j,k,supported_band] = prediction[supported_band]-radius
                upper[j,k,supported_band] = prediction[supported_band]+radius
        if not np.isfinite(values[...,domain]).all():
            raise ValueError("Nonfinite prediction on the locked domain")
        result = dict(prediction=values,lower=lower,upper=upper,method_code=actual)
        if comparisons is not None:
            result["controls_b0_b1_b2"] = comparisons
        return result


def open_bundle(folder):
    manifest = read_json(folder/"bundle.json")
    config = read_json(folder/"config.json")
    arrays_path = folder/"model.npz"
    if (manifest["arrays_sha256"]!=digest(arrays_path) or manifest["config_sha256"]!=digest(folder/"config.json") or
            manifest["schema"]!=config["schema"] or config["products"]!=list(PRODUCTS) or
            config["horizons_days"]!=list(HORIZONS)):
        raise ValueError("Forecast bundle digest or schema mismatch")
    with np.load(arrays_path,allow_pickle=False) as compressed:
        data = {key:compressed[key] for key in compressed.files}
    return Forecast(data,config,utc(manifest["fit_cutoff"]),manifest["weather_shape"]),manifest


def open_issue(folder, bundle):
    meta = read_json(folder/"issue.json")
    path = folder/"inputs.npz"
    if (digest(path)!=meta["arrays_sha256"] or meta["grid_identity"]!=bundle["grid_identity"] or
            meta["units"]!=bundle["units"] or meta["product_order"]!=list(PRODUCTS) or
            meta["weather_order"]!=list(WX_FIELDS) or meta["source_mode"] not in ("synthetic","archive_replay","external_issue_receipt")):
        raise ValueError("Issue snapshot digest or scientific schema mismatch")
    if meta["source_mode"]=="external_issue_receipt":
        lineage_path=folder/"lineage.json"
        if not lineage_path.is_file() or digest(lineage_path)!=meta.get("lineage_sha256"):
            raise ValueError("Externally supplied issue requires a sealed lineage receipt")
        lineage=read_json(lineage_path)
        if (lineage.get("issue_utc")!=meta["issue_utc"] or lineage.get("arrays_sha256")!=meta["arrays_sha256"]):
            raise ValueError("Issue lineage refers to a different snapshot")
    stamp = utc(meta["issue_utc"])
    with np.load(path,allow_pickle=False) as state:
        issue = Issue(stamp,state["history"],state["ages"],state["released"],state["weather"] if "weather" in state else None,
                      utc(meta["weather_end"]) if meta["weather_end"] else None,
                      utc(meta["weather_released"]) if meta["weather_released"] else None)
    return issue,meta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=OUT/"bundle")
    parser.add_argument("--issue",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--controls",action="store_true")
    args=parser.parse_args()
    forecast,manifest=open_bundle(args.bundle)
    issue,meta=open_issue(args.issue,manifest)
    if args.out.exists():
        raise ValueError("Choose an unused output directory")
    with threadpool_limits(limits=2):
        prediction=forecast.predict(issue,controls=args.controls)
    write_arrays(args.out/"forecast.npz",prediction)
    windows={str(lead):[(issue.time+timedelta(days=d)).isoformat() for d in (lead-5,lead)] for lead in HORIZONS}
    save(args.out/"forecast.json",dict(issue_utc=meta["issue_utc"],source_mode=meta["source_mode"],
          issue_receipt_sha256=digest(args.issue/"issue.json"),bundle_receipt_sha256=digest(args.bundle/"bundle.json"),
          grid=manifest["grid"],units=manifest["units"],product_order=list(PRODUCTS),horizon_windows=windows,
          interval_type="empirical_cross_fitted_archive_radius",method_codes=METHOD_ID,final_evaluation_executed=False,
          forecast_sha256=digest(args.out/"forecast.npz")))


if __name__=="__main__":
    main()
