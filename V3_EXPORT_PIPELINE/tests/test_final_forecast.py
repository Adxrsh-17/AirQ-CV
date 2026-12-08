from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from V3_EXPORT_PIPELINE.contract import PRODUCTS, digest, read_json, utc
from V3_EXPORT_PIPELINE.final_confirmation import primary_result
from V3_EXPORT_PIPELINE.final_forecast import CONFIG, WX_FIELDS, Forecast, Issue, open_issue, verify_issue, write_arrays
from V3_EXPORT_PIPELINE.final_fit import climate_terms, coverage_interval
from V3_EXPORT_PIPELINE.v3a_baselines import calendar, seasonal
from V3_EXPORT_PIPELINE.v3e_source import save


def fixture():
    config=read_json(CONFIG)
    # B3 is exercised through its weather-missing fallback in this fixture.
    domain=np.array([[True,False],[True,True]])
    coefficients=np.zeros((3,5,2,2),np.float32)
    coefficients[:,0]=-.25
    array=dict(domain=domain,climate=coefficients,tau=np.full((3,6),5.),
               lookup=np.zeros((2,2,2),int),interval_radii=np.full((3,6),.1))
    issue=utc("2023-08-23T00:00:00Z")
    values=np.full((3,2,2),np.nan,np.float32)
    values[:,0,0]=0.
    ages=np.full(values.shape,-1,np.int32)
    ages[:,0,0]=15
    released=np.where(ages>=0,int(issue.timestamp()),-1)
    return Forecast(array,config,issue-timedelta(days=100),(1,1)),Issue(issue,values,ages,released)


def test_signed_predictions_missing_gas_weather_and_controls():
    model,issue=fixture()
    with threadpool_limits(limits=1):
        out=model.predict(issue,controls=True)
    assert out["prediction"].shape==(3,6,2,2)
    assert np.isnan(out["prediction"][:,:,0,1]).all()
    assert np.isfinite(out["prediction"][:,:,1,1]).all()
    assert out["prediction"][1,0,0,0]==-.25
    assert out["prediction"][0,0,0,0]>-.25
    assert out["method_code"][2,0,0,0]==2
    assert out["method_code"][2,0,1,0]==0
    assert np.isnan(out["lower"][2,0,0,0])
    assert np.isfinite(out["lower"][1,0,0,0])
    assert out["controls_b0_b1_b2"][1,0,0,0,0]==0.


def test_rejects_future_input_release_and_frozen_issue():
    model,issue=fixture()
    future=issue.released.copy()
    future[0,0,0]+=1
    with pytest.raises(ValueError,match="availability"):
        model.predict(replace(issue,released=future))
    with pytest.raises(ValueError,match="frozen"):
        model.predict(replace(issue,time=utc("2024-01-05T00:00:00Z")))


def test_fit_reuses_harmonic_output_and_calibration_blocks():
    t=utc("2020-01-01T00:00:00Z")
    basis=calendar([t+timedelta(days=5*k) for k in range(30)])
    y=np.linspace(-.2,.3,30).reshape(30,1,1)
    cfg=dict(penalty=4.,minimum_cell_training_observations=8)
    exact,coeff=climate_terms(y,basis,list(range(25)),cfg)
    assert np.array_equal(exact,seasonal(y,basis,list(range(25)),cfg))
    assert np.allclose(exact[:,0,0],basis@coeff[:,0,0],atol=1e-8)
    rules=dict(bootstrap_minimum_nominal_blocks=4,bootstrap_draws=399,bootstrap_seed=2023)
    assert coverage_interval(np.full(12,9),np.full(12,10),np.arange(12),5,rules)==(.9,.9)
    assert coverage_interval(np.full(12,9),np.full(12,10),np.arange(12),120,rules)==(None,None)


def test_independent_bands_require_consecutive_blocks_and_classify_loss():
    index=np.arange(96)
    ref=np.linspace(1,2,len(index))
    assert primary_result(ref,ref,index*2,120)["status"]=="INCONCLUSIVE"
    assert primary_result(ref,ref,index,120,identical_predictions=True)["status"]=="EQUALITY"
    assert primary_result(ref,ref,index,120)["status"]=="INCONCLUSIVE"
    assert primary_result(ref*.8+np.sin(index)*.001,ref,index,120)["status"]=="PASS"
    assert primary_result(ref*1.2+np.sin(index)*.001,ref,index,120)["status"]=="FAIL"


def test_external_snapshot_requires_lineage_bound_to_input_hash(tmp_path):
    _,issue=fixture()
    path=tmp_path/"inputs.npz"
    write_arrays(path,dict(history=issue.history,ages=issue.ages,released=issue.released))
    key={"grid_identity":"test_grid","units":"mol m-2"}
    receipt=dict(**key,source_mode="external_issue_receipt",arrays_sha256=digest(path),
                 product_order=list(PRODUCTS),weather_order=list(WX_FIELDS),issue_utc=issue.time.isoformat(),
                 weather_end=None,weather_released=None)
    save(tmp_path/"issue.json",receipt)
    with pytest.raises(ValueError,match="lineage receipt"):
        open_issue(tmp_path,key)
    save(tmp_path/"lineage.json",dict(issue_utc=receipt["issue_utc"],arrays_sha256="wrong"))
    receipt["lineage_sha256"]=digest(tmp_path/"lineage.json")
    save(tmp_path/"issue.json",receipt)
    with pytest.raises(ValueError,match="different snapshot"):
        open_issue(tmp_path,key)
