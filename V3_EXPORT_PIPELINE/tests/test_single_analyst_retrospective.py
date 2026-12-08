from datetime import timedelta

import pytest

from V3_EXPORT_PIPELINE import single_analyst_retrospective as s


def test_exposure_and_disjoint_calendar_use_frozen_inventory():
    info,_,_,issues,predictors,targets=s.baseline.scope()
    footprint=s.exposure(issues,predictors,targets)
    assert footprint==dict(predictor_rows=315,predictor_rows_also_labels=278,target_only_rows=78,
                          target_rows=356,issue_case_joins=1632,joins_with_a_predictor_role_label=1455)
    record=s.disjoint_calendar(info,issues)
    assert record["label_only_left_complete_5d_windows"]==12 and record["label_only_right_complete_5d_windows"]==8
    assert record["complete_disjoint_120d_issues_left"]==record["complete_disjoint_120d_issues_right"]==0
    assert record["post_holdout_spinup_target_end_exclusive"]=="2028-08-06T00:00:00Z"


def test_active_runner_never_uses_original_workspace():
    with pytest.raises(PermissionError,match="separate prepared checkout"):
        s.specification()


@pytest.mark.parametrize("action",("acquire-predictors","predict","acquire-targets","score"))
def test_no_authorization_produces_no_data_access(action,tmp_path,monkeypatch):
    monkeypatch.setattr(s,"ROOT",tmp_path)
    monkeypatch.setattr(s,"specification",lambda:({"source_inventory_sha256":"pins"},"config",None,None,[],[],[]))
    monkeypatch.setattr(s.baseline,"frozen",lambda:pytest.fail("Started data worker before approval"))
    with pytest.raises(PermissionError,match="Separate single-analyst"):
        s.run(action,1)
    assert not list(tmp_path.iterdir())


def test_approval_is_exact_separate_and_explicit(tmp_path,monkeypatch):
    monkeypatch.setattr(s,"ROOT",tmp_path)
    with pytest.raises(PermissionError,match="consumption"):
        s.authorize("predictor","plan","pins","note",False)
    s.authorize("predictor","plan","pins","approved test fixture",True)
    assert s.require("predictor","plan","pins")["independently_blinded"] is False
    with pytest.raises(PermissionError,match="does not bind"):
        s.require("predictor","changed","pins")
    with pytest.raises(PermissionError,match="target approval"):
        s.require("target","plan","pins")


def test_target_approval_requires_actual_freeze_before_creating_receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(s,"ROOT",tmp_path)
    monkeypatch.setattr(s,"specification",lambda:({"source_inventory_sha256":"pins"},"config",None,None,[],[],[]))
    s.authorize("predictor","config","pins","synthetic approval",True)
    stage=dict(prediction_index_sha256="maps",causal_overlap_sha256="overlap")
    monkeypatch.setattr(s,"sealed_predictor_stage",lambda *_:stage)
    with pytest.raises(PermissionError,match="literal forecast"):
        s.run("authorize-target",1,"synthetic approval",True,"config",dict(stage,causal_overlap_sha256="wrong"))
    assert not (tmp_path/"single_analyst_approved_target.json").exists()
    s.run("authorize-target",1,"synthetic approval",True,"config",stage)
    assert s.require("target","config","pins")["causal_overlap_sha256"]=="overlap"


def test_shared_target_cache_requires_forecast_bound_payload(tmp_path,monkeypatch):
    monkeypatch.setattr(s.frozen_runner,"RUN",tmp_path)
    row=s.frozen_runner.gas_row("NO2",s.frozen_runner.FIRST)
    folder=tmp_path/"predictor_inputs"/row["directory"]
    folder.mkdir(parents=True)
    payload=folder/"arrays.npz"
    payload.write_bytes(b"synthetic payload")
    receipt=folder/"record.json"
    s.save_once(receipt,dict(arrays_sha256=s.digest(payload),transport_bytes=17,source_records=[]))
    index=tmp_path/"prediction_index.json"
    s.save_once(index,dict(receipts={row["directory"]:s.digest(receipt)}))
    monkeypatch.setattr(s,"verify_product",lambda *_:None)
    monkeypatch.setattr(s,"verify_versions",lambda *_:None)
    monkeypatch.setattr(s,"source_inventory",lambda *_:dict(sources={}))
    args=([row],[row],{},None,None,None,"scope",index)
    with pytest.raises(ValueError,match="missing"):
        s.prepare_target_cache(*args,copy_missing=False)
    s.prepare_target_cache(*args)
    target=tmp_path/"targets"/row["directory"]
    assert (target/"arrays.npz").read_bytes()==payload.read_bytes()
    assert s.read_json(target/"record.json")["transport_bytes"]==0
    assert s.read_json(receipt)["transport_bytes"]==17
    s.prepare_target_cache(*args,copy_missing=False)
    receipt.write_text("{}")
    with pytest.raises(ValueError,match="differs from the forecast seal"):
        s.prepare_target_cache(*args,copy_missing=False)
