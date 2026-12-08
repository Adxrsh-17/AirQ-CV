from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.contract import PRODUCTS, read_json, utc, z
from V3_EXPORT_PIPELINE.final_forecast import Issue, open_issue, write_arrays
from V3_EXPORT_PIPELINE.independent_plan import FINAL, FIVE, LEADS, frozen, scheduled, target_window
from V3_EXPORT_PIPELINE import retrospective_validation as r


def test_sealed_case_schedule_and_target_exclusion():
    dates=scheduled(r.FIRST)
    targets=r.target_rows(dates)
    assert len(dates)==96 and len(targets)==356
    assert z(dates[-1])=="2026-06-23T00:00:00Z"
    assert z(max(d for _,d in targets)+FIVE)=="2026-10-21T00:00:00Z"
    assert ("NO2",r.FIRST) in targets and ("SO2",r.FIRST) not in targets
    assert r.FIRST-r.HISTORY_START==12*FIVE


def test_current_source_reprocessing_may_delay_but_never_advance_availability():
    start=r.FIRST-3*FIVE
    latest=r.FIRST+timedelta(hours=1)
    entry=dict(valid_metadata=True,unknown_release_records=0,ready_at_utc=z(latest),
            sources={"asset":int(latest.timestamp()*1e6)})
    row=r.gas_row("NO2",start)
    assert not r.looks_released(row,entry,r.FIRST)
    assert r.looks_released(row,entry,r.FIRST+FIVE)
    assert not r.looks_released(row,dict(entry,ready_at_utc=z(r.FIRST)),r.FIRST)
    assert not r.looks_released(row,dict(entry,unknown_release_records=1),r.FIRST+FIVE)


def test_signed_replay_uses_latest_finite_and_stays_causal():
    dates=scheduled(r.FIRST,3)
    day=int((dates[0]-3*FIVE).timestamp())//86400
    items=[(dates[0],day,0,np.array([[-1.,2.]])),
           (dates[1],day+5,0,np.array([[np.nan,0.]])),
           (dates[2],day-5,0,np.array([[99.,99.]]))]
    first,second,third=r.replay_states(dates,items,(3,1,2))
    np.testing.assert_array_equal(first.history[0,0],[-1.,2.])
    np.testing.assert_array_equal(second.history[0,0],[-1.,0.])
    np.testing.assert_array_equal(third.history[0,0],[-1.,0.])
    assert np.isnan(first.history[1:]).all() and first.weather is None


def test_weather_exclusion_suppresses_all_scores_without_changing_other_forecasts():
    model,bundle,*_=frozen()
    issue,_=open_issue(FINAL/"synthetic_issue",bundle)
    result=r.RetrospectiveMaps(model).predict(replace(issue,weather=None,weather_end=None,weather_released=None),True)
    original=model.predict(issue,controls=True)
    keep=np.ones((3,6),bool)
    keep[2,0]=False
    for key in ("prediction","lower","upper","method_code"):
        np.testing.assert_array_equal(result[key][keep],original[key][keep])
    assert np.isnan(result["prediction"][2,0]).all() and (result["method_code"][2,0]==-1).all()
    assert np.isnan(result["controls_b0_b1_b2"][:,2,0]).all()


@pytest.mark.parametrize("action",("acquire-predictors","predict","acquire-targets","score"))
def test_no_role_payload_without_authorization(action,tmp_path,monkeypatch):
    monkeypatch.setattr(r,"RUN",tmp_path)
    monkeypatch.setattr(r,"load_spec",lambda:({"source_inventory_sha256":"source"},"scope",None,[],[],[]))
    monkeypatch.setattr(r,"frozen",lambda:pytest.fail("payload preflight ran before role proof"))
    with pytest.raises(PermissionError,match="Explicit"):
        r.run(action,16)
    assert not list(tmp_path.iterdir())


def test_rehearsal_requires_own_permission_before_inbox(tmp_path,monkeypatch):
    monkeypatch.setattr(r,"REHEARSAL_DIR",tmp_path)
    r.save(tmp_path/"plan.json",dict(issue=z(r.REHEARSAL)))
    with pytest.raises(PermissionError,match="rehearsal"):
        r.rehearsal(r.REHEARSAL-timedelta(minutes=30))
    assert not (tmp_path/"inbox").exists()


def test_rehearsal_applies_policy_lag_at_issue_and_physical_availability_at_capture(monkeypatch):
    issue=r.REHEARSAL
    captured=issue-timedelta(minutes=4)
    state=Issue(issue,None,None,None,weather_released=captured)
    version=lambda time:int(time.timestamp()*1e6)
    row=dict(window_start=z(issue-3*FIVE),latest_l3_processing_utc=z(captured-timedelta(days=1)),
             source_versions={"gas":version(captured)})
    roster=dict(era5={"weather":version(captured)},gas={"NO2":[row]})
    called=[]
    monkeypatch.setattr(r,"check_capture",lambda stamp,*args:called.append((stamp,args[1]["captured_utc"])))
    r.verify_rehearsal_inputs(state,dict(captured_utc=z(captured)),roster,None,None)
    assert called==[(issue,z(issue))]
    row["source_versions"]["gas"]=version(issue)
    with pytest.raises(ValueError,match="postdates physical capture"):
        r.verify_rehearsal_inputs(state,dict(captured_utc=z(captured)),roster,None,None)


def test_96_issue_synthetic_scoring_has_17_cases_and_one_explicit_exclusion(tmp_path,monkeypatch):
    dates=scheduled(r.FIRST)
    rows=[r.gas_row(p,d) for p,d in r.target_rows(dates)]
    monkeypatch.setattr(r,"RUN",tmp_path)
    gas={p:{} for p in PRODUCTS}
    for row in rows:
        r.save(tmp_path/"targets"/row["directory"]/"record.json",{"synthetic":True})
        gas[row["product"]][row["start"]]=dict(processor_versions={"fixture":1})
    def fixture_rows(rows,*args):
        for row in rows:
            yield row,{},dict(values=np.array([[[-1.,2.]]]),contributor_count=np.ones((1,1,2),int))
    monkeypatch.setattr(r,"load_role",fixture_rows)
    cases=[dict(product=p,horizon_days=h,method="B0",primary_reference="B0") for p in PRODUCTS for h in LEADS]
    shape=(3,6,1,2)
    for i in dates:
        point=np.full(shape,i.day/31)
        write_arrays(tmp_path/"predictions"/i.date().isoformat()/"maps.npz",
                     dict(prediction=point,lower=point-4,upper=point+4,method_code=np.zeros(shape,int),
                          controls_b0_b1_b2=np.stack([point]*3)))
    r.score(dict(cases=cases),"scope",dict(gas=gas),dates,rows,None,None,np.ones((1,2),bool),"forecast")
    assert len(list((tmp_path/"evaluation/cases").glob("*.json")))==17
    assert (tmp_path/"evaluation/results.csv").read_text().count("OUT_OF_SCOPE_WEATHER_DEPENDENT")==1
    assert read_json(tmp_path/"evaluation/completed.json")["point_status"]=="PASS"
