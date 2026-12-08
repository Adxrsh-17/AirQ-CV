from datetime import timedelta
import subprocess
import sys

import numpy as np

from V3_EXPORT_PIPELINE.contract import HERE, read_json, utc
from V3_EXPORT_PIPELINE.v3a import EarthView, PROJECT, failed_type, rows, START, STOP, WORKLOAD
from V3_EXPORT_PIPELINE.v3a_dataset import forecast_pairs, gas_availability, histories
from V3_EXPORT_PIPELINE.v3a_baselines import anchor_predictions, calendar, design, finite_metrics, seasonal, supervised_predict


def test_scope_is_complete_original_phase_without_optical():
    planned = list(rows(read_json(HERE/"pilot.json")))
    assert {p["kind"] for p in planned} == {"s5p","weather"}
    gas = [p for p in planned if p["product"]=="NO2"]
    assert len(gas)==72 and len(planned)==288
    assert all(START<=utc(p["start"])<utc(p["end"])<=STOP for p in gas)
    assert all(a["end"]==b["start"] for a,b in zip(gas,gas[1:]))
    assert all(utc(p["issue"])-utc(p["end"])==timedelta(days=120) for p in planned if p["kind"]=="weather")


def test_download_tag_and_bytes_do_not_change_raster_recipe():
    class Fake:
        data = None
        def computePixels(self,request):
            assert request=={"expression":"approved_graph","workloadTag":WORKLOAD}
            return b"abc"
    model=Fake()
    model.data=model
    view=EarthView(model)
    assert view.data.computePixels({"expression":"approved_graph","workloadTag":"old"})==b"abc"
    assert view.data.bytes==3


def test_retry_classification_is_bounded_and_specific():
    assert PROJECT=="psyched-scene-453319-g3"
    assert failed_type(RuntimeError("Permission denied for caller"))=="access"
    assert failed_type(RuntimeError("429 resource_exhausted"))=="quota"
    assert failed_type(RuntimeError("deadline exceeded"))=="transient"
    assert failed_type(RuntimeError("orbit schema changed"))=="permanent"


def test_horizon_target_and_gas_cutoff_use_known_processing():
    start=utc("2023-01-05T00:00:00Z")
    days=[start+timedelta(days=5*i) for i in range(72)]
    late=utc("2023-02-01T00:00:00Z")
    record={"end":"2023-01-10T00:00:00Z","source_records":[{"timestamp_utc":"2023-01-06T00:00:00Z",
             "properties":{"L3_PROCESSING_TIME":int(late.timestamp()*1000)}}]}
    assert gas_availability(record,10)==(late,late,1)
    g=np.ones((72,3,1,1),np.float32)
    ready={(k,j):d+timedelta(days=15) for k,d in enumerate(days) for j in range(3)}
    ready[(0,0)]=late
    d=dict(gas=g,ready=ready,dates=days,weather={i:object() for i in range(72)})
    _,anchor=histories(d)
    assert anchor[3,0,0,0]==-1 and anchor[4,0,0,0]==1
    joined,totals=forecast_pairs(d,anchor)
    row=next(p for p in joined if p["product"]=="CO" and p["horizon_days"]==120)
    assert row["target_start_utc"]=="2023-04-30T00:00:00Z" and row["target_end_exclusive_utc"]=="2023-05-05T00:00:00Z"
    row=next(p for p in totals if p["product"]=="CO" and p["horizon_days"]==120)
    assert row["nominal_calendar_pairs"]==49 and row["origins_with_causal_history_and_era5"]==46


def test_baselines_use_physical_values_and_same_target_mask():
    g=np.arange(48,dtype=np.float32).reshape(4,3,2,2)
    g[2,0,0,1]=np.nan
    dates=[START+timedelta(days=5*i) for i in range(4)]
    t=calendar(dates)
    data=dict(gas=g,lookup=np.indices((2,2)),weather={1:np.ones((7,2,2)),2:np.ones((7,2,2))})
    anchors=np.zeros(g.shape,np.int16)
    history=np.broadcast_to(g[:1],g.shape).copy()
    fit=seasonal(g[:,0],t,[0,1],dict(penalty=4.,minimum_cell_training_observations=2))
    idx=np.array([2])
    a=anchor_predictions(fit,history[:,0],anchors[:,0],idx,5,30.)
    f=design(data,history,anchors,t,idx,5,0,a[2],weather=True)
    without=design(data,history,anchors,t,idx,5,0,a[2],weather=False)
    assert f[0].shape[0]==3 and f[0].shape[1]-without[0].shape[1]==7
    assert f[3].sum()==3
    scores=finite_metrics(f[2],f[2],a,f[3])
    assert scores["mae"]==0 and scores["r2"]==1 and scores["skill_damped_persistence"]==1


def test_v3a_entry_points_do_not_import_optical_package():
    script=("import sys; import V3_EXPORT_PIPELINE.v3a, V3_EXPORT_PIPELINE.v3a_baselines; "
            "assert all(not name.startswith('airq_s2_earthsearch') for name in sys.modules)")
    subprocess.run([sys.executable,"-c",script],check=True)


def test_ridge_fits_duplicate_columns_in_double_precision(monkeypatch):
    from sklearn.linear_model import Ridge

    class CheckedRidge(Ridge):
        def fit(self, X, y, sample_weight=None):
            assert X.dtype == y.dtype == np.float64
            return super().fit(X, y, sample_weight)

    monkeypatch.setattr("sklearn.linear_model.Ridge", CheckedRidge)
    trend = np.linspace(-1, 1, 200, dtype=np.float32)
    val = trend[:, None, None]
    data = (np.column_stack((trend, trend, trend)), trend, val, np.isfinite(val))
    pred = supervised_predict("B3", data, data, {"solver": "cholesky", "fit_precision": "float64"}, 0.1, np.zeros_like(val))
    np.testing.assert_allclose(pred, val, atol=0.001)
