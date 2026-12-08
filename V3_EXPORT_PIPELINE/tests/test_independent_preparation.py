from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from V3_EXPORT_PIPELINE import independent_workflow as work
from V3_EXPORT_PIPELINE.contract import PRODUCTS, read_json, utc, z
from V3_EXPORT_PIPELINE.independent_plan import HOUR, HISTORICAL_END, LEADS, first_issue, schedule, weather_clock
from V3_EXPORT_PIPELINE.independent_workflow import (
    Issue, PinnedProvider, case, gas_inputs, prediction_seal, publish_prediction, require_authorization,
)
from V3_EXPORT_PIPELINE.v3e_source import save


def test_earliest_calendar_candidate_and_all_119_target_windows():
    start=first_issue(HISTORICAL_END)
    issues,targets,history=schedule(start)
    assert issues[0]==utc("2025-01-04T00:00:00Z")
    assert issues[-1]==utc("2026-04-24T00:00:00Z")
    assert targets[-1][1]==utc("2026-08-22T00:00:00Z")
    assert len(issues)==len(history)==96 and len(targets)==119
    assert all(a[1]==b[0] for a,b in zip(targets,targets[1:]))


def test_weather_coverage_can_be_complete_and_all_assets_ineligible():
    issue=utc("2025-01-04T00:00:00Z")
    start=issue-timedelta(days=121)
    late=utc("2026-09-09T00:00:00Z")
    rows=[dict(properties={"system:index":f"x_{i}","system:time_start":int((start+i*HOUR).timestamp()*1000),
                           "system:version":int(late.timestamp()*1_000_000)}) for i in range(25)]
    _,clock=weather_clock(rows,start,start+24*HOUR,issue,"ECMWF/ERA5/HOURLY")
    assert clock==dict(hours_present=25,complete=True,after_issue_hours=25,unknown_release_hours=0,eligible=False)


def test_authorization_checked_before_target_paths(tmp_path):
    scope=dict(readiness="BLOCKED",first_issue="first",target_end_exclusive="end")
    path=tmp_path/"missing"
    with pytest.raises(PermissionError,match="readiness gate"):
        require_authorization(scope,"target",path,"digest")
    scope["readiness"]="ELIGIBLE_FOR_ROLE_AUTHORIZATION"
    with pytest.raises(PermissionError,match="explicit target"):
        require_authorization(scope,"target",path,"digest")
    save(path,dict(role="predictor",run_config_sha256="digest",first_issue="first",target_end_exclusive="end",
                   explicitly_authorized=True,authorization_reference="test fixture"))
    with pytest.raises(PermissionError,match="exact role"):
        require_authorization(scope,"target",path,"digest")


def test_only_pinned_images_are_loaded():
    class Collection:
        fromImages=staticmethod(tuple)

    class Stub:
        Image=staticmethod(lambda *args:args)
        ImageCollection=Collection

    stub=PinnedProvider(Stub(),{"sample/good":42})
    assert stub.Image("sample/good")==("sample/good",42)
    assert stub.ImageCollection("sample")==(("sample/good",42),)
    with pytest.raises(ValueError,match="outside the sealed"):
        stub.Image("other")
    with pytest.raises(ValueError,match="Unapproved collection"):
        stub.ImageCollection("other")


def test_asof_accumulator_ignores_later_release_and_older_overwrites():
    stamp=utc("2025-01-04T00:00:00Z")
    next_issue=stamp+timedelta(days=5)
    seed=Issue(stamp,np.zeros((3,1,1)),np.full((3,1,1),20),np.full((3,1,1),int(stamp.timestamp())))
    day=int(stamp.timestamp())//86400
    gas=[(next_issue,day-15,0,np.array([[-1.]])),(next_issue,day-24,0,np.array([[99.]]))]
    weather={i:(np.zeros((7,1,1)),i-timedelta(days=120),i) for i in (stamp,next_issue)}
    states=list(gas_inputs(seed,gas,weather,[stamp,next_issue],(7,1,1),np.zeros((2,1),int)))
    assert states[0].history[0,0,0]==0 and states[1].history[0,0,0]==-1


def test_prediction_resume_and_96_issue_scorer(tmp_path):
    dates=schedule(first_issue(HISTORICAL_END))[0]
    class Stub:
        def predict(self,issue,controls):
            return {"prediction":np.array([issue.time.day])}
    point=Issue(dates[0],np.zeros((3,1,1)),np.zeros((3,1,1),int),np.zeros((3,1,1),int))
    row=publish_prediction(tmp_path,point,Stub(),"safe")
    assert publish_prediction(tmp_path,point,Stub(),"safe")==row
    wrong=Issue(dates[0],point.history+1,point.ages,point.released)
    with pytest.raises(ValueError,match="inputs differ"):
        publish_prediction(tmp_path,wrong,Stub(),"safe")
    save(tmp_path/"prediction_index.json",dict(run_config_sha256="safe",forecasts={dates[0].isoformat():row}))
    with pytest.raises(ValueError,match="exact frozen cohort"):
        prediction_seal(tmp_path,dates,"safe")
    truth=np.linspace(-1,1,96)[:,None,None]+np.array([[0.,.5],[.25,-.25]])
    missing=~np.eye(2,dtype=bool)
    truth[0,missing]=np.nan
    base=np.zeros_like(truth)
    pred=.8*np.nan_to_num(truth)+.005*np.sin(np.arange(96))[:,None,None]
    copied=np.stack([base,base,base])
    outputs=(pred,pred-.4,pred+.4,np.zeros(truth.shape,np.int8),copied)
    result=case(truth,np.maximum(np.isfinite(truth),1),outputs,"B2","B0",dates,120,np.ones((2,2),bool))
    assert result["primary"]["status"]=="PASS" and result["band"]["status"]=="PASS"
    assert result["metrics"]["valid_observations"]==382


def test_all_cases_score_and_seal_on_synthetic_role_rows(tmp_path,monkeypatch):
    issues,targets,_=schedule(first_issue(HISTORICAL_END))
    rows=[]
    for lo,_ in targets:
        for p in PRODUCTS:
            key=f"{p}/{lo.date()}"
            rows.append(dict(product=p,start=z(lo),directory=key))
            save(tmp_path/"targets"/key/"record.json",dict(synthetic=True))
    refs={p:{str(h):"B0" for h in LEADS} for p in PRODUCTS}
    config=tmp_path/"config.json"
    save(config,dict(primary_references=refs))
    monkeypatch.setattr(work,"CONFIG",config)

    def fixture_source(rows,*args):
        for row in rows:
            yield row,{},dict(values=np.array([[[-1.,2.]]]),contributor_count=np.ones((1,1,2),int))
    monkeypatch.setattr(work,"load_role",fixture_source)

    shape=(3,6,1,2)
    for issue in issues:
        point=np.full(shape,issue.day/31)
        work.write_arrays(tmp_path/"predictions"/issue.date().isoformat()/"maps.npz",
                          dict(prediction=point,lower=point-4,upper=point+4,method_code=np.zeros(shape,int),
                               controls_b0_b1_b2=np.stack([point]*3)))
    model=SimpleNamespace(config=dict(selection=refs))
    args=(model,issues,rows,None,None,None,np.ones((1,2),bool),tmp_path,"spec","predictions")
    work.score(*args)
    assert len(list((tmp_path/"evaluation/cases").glob("*.json")))==18
    assert read_json(tmp_path/"evaluation/completed.json")["point_status"]=="PASS"
    with pytest.raises(ValueError,match="already sealed"):
        work.score(*args)


def test_bounded_acquisition_resumes_verified_fixture_rows(tmp_path,monkeypatch):
    rows=[dict(kind="s5p",product="NO2",start=f"day{i}",directory=f"row{i}") for i in range(3)]
    ledger=dict(gas=dict(NO2={r["start"]:dict(sources={f"mock/{r['start']}":17}) for r in rows}))
    seen=[]
    fixture_check=dict(n_valid_cells=1)

    def export(provider,root,cfg,boundary,grid,domain,row,workload,check_extra):
        asset=f"mock/{row['start']}"
        assert provider.Image(asset)==(asset,17)
        receipt=dict(source_records=[dict(asset_id=asset,properties={"system:version":17})])
        stage=root/"fixture_stage"
        save(stage/row["directory"]/"record.json",receipt)
        check_extra(stage,row,fixture_check)
        save(root/row["directory"]/"record.json",receipt)
        seen.append(row["directory"])
        return "MEASURED"

    monkeypatch.setattr(work,"export_row",export)
    monkeypatch.setattr(work,"verify_product",lambda *args:fixture_check)
    provider=SimpleNamespace(Image=lambda *args:args)
    args=(provider,tmp_path,rows,ledger,None,None,None,None,None)
    assert work.acquire(*args,2)==2
    assert work.acquire(*args,2)==1
    assert work.acquire(*args,2)==0
    assert seen==["row0","row1","row2"]
