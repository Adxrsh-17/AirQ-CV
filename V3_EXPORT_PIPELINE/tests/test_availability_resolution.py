from datetime import UTC, datetime, timedelta
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from V3_EXPORT_PIPELINE.availability_audit import dependencies, object_status
from V3_EXPORT_PIPELINE.contract import PRODUCTS, digest, read_json, utc, z
from V3_EXPORT_PIPELINE.covariates import windows
from V3_EXPORT_PIPELINE.final_forecast import Issue, open_issue, write_arrays
from V3_EXPORT_PIPELINE.independent_plan import CONFIG, FINAL, FIVE, HOUR, frozen
from V3_EXPORT_PIPELINE import prospective_confirmation as p


@pytest.fixture(scope="module")
def bundle():
    model,info,_,_,cfg,*_=frozen()
    return model,info,cfg


def test_frozen_era5_inference_and_common_mask(bundle):
    model,info,_=bundle
    rows=dependencies(model,info,read_json(CONFIG)["primary_references"])
    assert len(rows)==18 and all(r["fixture_controls_weather_invariant"] for r in rows)
    assert [(r["product"],r["horizon_days"]) for r in rows if not r["fixture_selected_weather_invariant"]]==[("SO2",5)]
    assert sum(bool(r["selected_gas_channels"] or r["primary_reference_gas_channels"]) for r in rows)==10
    assert all(r["locked_common_mask_requires_era5"] and not r["case_eligible"] for r in rows)


def test_cloud_object_creation_is_a_vintage_bound_and_respects_replacement():
    issue=utc("2025-09-01T00:00:00Z")
    old=dict(timeCreated="2025-07-01T00:00:00Z",md5Hash="old",timeDeleted="2025-10-02T00:00:00Z")
    new=dict(timeCreated="2025-10-02T00:00:00Z",md5Hash="new")
    assert object_status(dict(complete=True,versions=[old,new]),issue)=="OBJECT_EXISTS_BY_ISSUE"
    assert object_status(dict(complete=True,versions=[new]),issue)=="VINTAGE_UNVERIFIED"
    assert object_status(dict(complete=False,versions=[old,new]),issue)=="QUERY_INCOMPLETE"


def test_schedule_preserves_96_issues_horizons_and_delay():
    plan=p.draft(utc("2026-11-30T00:00:00Z"))
    assert plan["last_issue"]=="2028-03-19T00:00:00Z"
    assert plan["target_end_exclusive"]=="2028-07-17T00:00:00Z"
    assert plan["target_inventory_not_before"]=="2028-08-16T00:00:00Z"
    assert len(plan["issue_origins"])==96
    assert plan["success"]==read_json(CONFIG)["success"]
    with pytest.raises(ValueError,match="cadence"):
        p.draft(utc("2026-12-01T00:00:00Z"))


def test_roles_close_before_inbox_or_target_paths(tmp_path):
    plan=p.draft(utc("2026-11-30T00:00:00Z"))
    p.save_once(tmp_path/"plan.json",plan)
    with pytest.raises(PermissionError,match="predictor"):
        p.forecast(tmp_path,utc(plan["first_issue"]),utc(plan["first_issue"])-HOUR)
    with pytest.raises(PermissionError,match="target"):
        p.target_gate(tmp_path,utc(plan["target_inventory_not_before"]))
    with pytest.raises(PermissionError,match="target"):
        p.run_targets(tmp_path,"acquire-targets",utc(plan["target_inventory_not_before"]),16)
    assert [item.name for item in tmp_path.iterdir()]==["plan.json"]


def test_target_gate_waits_for_inventory_maturity(tmp_path,monkeypatch):
    plan=p.draft(utc("2026-11-30T00:00:00Z"))
    monkeypatch.setattr(p,"scope",lambda *_:(plan,"hash",{},None))
    with pytest.raises(PermissionError,match="maturity"):
        p.target_gate(tmp_path,utc(plan["target_end_exclusive"]))


def test_delayed_inventory_exact_scope_and_revision_clock(tmp_path,bundle,monkeypatch):
    _,_,cfg=bundle
    first=utc("2026-11-30T00:00:00Z")
    info=p.draft(first)
    maturity=utc(info["target_inventory_not_before"])
    _,_,rows=p.planned(first,cfg)
    gas={product:{} for product in PRODUCTS}
    for row in rows:
        product=row["product"]
        gas[product][row["start"]]=dict(valid_metadata=True,sources={
            cfg["s5p"][product]["collection"]+"/fixture":int((maturity-HOUR).timestamp()*1_000_000)})
    ledger=tmp_path/"target_metadata_ledger.json"
    p.save(ledger,dict(captured_utc=z(maturity),plan_sha256="plan",gas=gas))
    monkeypatch.setattr(p,"timestamp_time",lambda *_:maturity)
    assert p.target_inventory(tmp_path,info,"plan",{"target_metadata_ledger_sha256":digest(ledger)},None,rows,maturity)==dict(gas=gas)
    gas["NO2"].pop(next(iter(gas["NO2"])))
    p.save(ledger,dict(captured_utc=z(maturity),plan_sha256="plan",gas=gas))
    with pytest.raises(ValueError,match="exact 357"):
        p.target_inventory(tmp_path,info,"plan",{"target_metadata_ledger_sha256":digest(ledger)},None,rows,maturity)


def test_staged_signed_anchor_and_weather_roster(tmp_path,bundle,monkeypatch):
    model,info,cfg=bundle
    example,meta=open_issue(FINAL/"synthetic_issue",info)
    stamp=example.time
    start,end=windows(stamp,cfg)[1]
    pre=stamp-timedelta(minutes=10)
    recorded=pre-HOUR
    version=int((recorded-HOUR).timestamp()*1_000_000)
    roster=dict(era5={f"{cfg['weather']['collection']}/{start+h*HOUR:%Y%m%dT%H}":version for h in range(25)},
                gas={p_:[] for p_ in PRODUCTS})
    history=np.full_like(example.history,np.nan)
    ages=np.full_like(example.ages,-1)
    releases=np.full_like(example.released,-1)
    row,col=np.argwhere(model.arrays["domain"])[0]
    history[0,row,col]=-.0001
    age=20
    b=stamp-timedelta(days=age)
    release=b+3*FIVE
    ages[0,row,col]=age
    releases[0,row,col]=int(release.timestamp())
    roster["gas"]["NO2"].append(dict(window_start=z(b),latest_l3_processing_utc=z(b+FIVE),
               source_versions={cfg["s5p"]["NO2"]["collection"]+"/sample":int((b+FIVE+HOUR).timestamp()*1_000_000)}))
    state=Issue(stamp,history,ages,releases,example.weather,end,recorded)
    plan=p.draft(stamp)
    checksum="fixture"
    inbox=tmp_path/"inbox"/stamp.date().isoformat()
    write_arrays(inbox/"inputs.npz",dict(history=history,ages=ages,released=releases,weather=state.weather))
    arrays=digest(inbox/"inputs.npz")
    p.save_once(inbox/"lineage.json",dict(issue_utc=z(stamp),arrays_sha256=arrays))
    p.save_once(inbox/"issue.json",{**meta,"issue_utc":z(stamp),"source_mode":"external_issue_receipt","arrays_sha256":arrays,
               "lineage_sha256":digest(inbox/"lineage.json"),"weather_released":z(recorded)})
    p.save_once(inbox/"roster.json",roster)
    capture=dict(issue=z(stamp),captured_utc=z(recorded),plan_sha256=checksum,
                 issue_sha256=digest(inbox/"issue.json"),roster_sha256=digest(inbox/"roster.json"),
                 older_pending_accounted=True,last_finite_lineage_attestation=True)
    p.save_once(inbox/"capture.json",capture)
    assert p.check_capture(stamp,state,capture,roster,cfg,model)==recorded
    key=next(iter(roster["era5"]))
    bad={**roster,"era5":{k:v for k,v in roster["era5"].items() if k!=key}}
    with pytest.raises(ValueError,match="25 exact"):
        p.check_capture(stamp,state,capture,bad,cfg,model)
    monkeypatch.setattr(p,"scope",lambda *_:(plan,checksum,{},None))
    monkeypatch.setattr(p,"openssl",lambda *args:Path(args[-1]).write_bytes(b"synthetic query"))
    with pytest.raises(PermissionError,match="deadline"):
        p.forecast(tmp_path,stamp,stamp+HOUR)
    query=p.forecast(tmp_path,stamp,pre)
    original=digest(query.parent/"commitment.json")
    assert p.forecast(tmp_path,stamp,pre)==query
    assert digest(query.parent/"commitment.json")==original


def test_real_rfc3161_authentication_and_negative_imprint(tmp_path):
    binary=shutil.which("openssl") or Path("C:/Program Files/Git/usr/bin/openssl.exe")
    if not Path(binary).is_file():
        pytest.skip("Requires an OpenSSL CLI")
    def cli(*args):
        result=subprocess.run([str(binary),*args],cwd=tmp_path,capture_output=True,text=True)
        assert result.returncode==0,result.stderr
    (tmp_path/"req.cnf").write_text("[req]\ndistinguished_name=dn\n[dn]\n",encoding="ascii")
    cli("req","-config","req.cnf","-x509","-newkey","rsa:2048","-nodes","-days","1","-subj","/CN=Local fixture TSA",
        "-addext","extendedKeyUsage=critical,timeStamping","-addext","keyUsage=critical,digitalSignature",
        "-keyout","tsa.key","-out","tsa.pem")
    config=tmp_path/"tsa.cnf"
    config.write_text(
        "[tsa]\ndefault_tsa=fixture\n[fixture]\nserial=serial.txt\nsigner_cert=tsa.pem\nsigner_key=tsa.key\n"
        "signer_digest=sha256\ndefault_policy=1.2.3.4.1\ndigests=sha256\nordering=no\ntsa_name=yes\n"
        "ess_cert_id_chain=no\n",encoding="ascii")
    (tmp_path/"serial.txt").write_text("01\n",encoding="ascii")
    payload=tmp_path/"message"
    payload.write_bytes(b"permitted synthetic commitment")
    p.openssl("-query","-data",payload,"-sha256","-cert","-out",tmp_path/"request.tsq")
    cli("ts","-reply","-config","tsa.cnf","-queryfile","request.tsq","-out","reply.tsr")
    proved=p.timestamp_time(payload,tmp_path/"reply.tsr",tmp_path/"tsa.pem")
    assert abs((datetime.now(UTC)-proved).total_seconds())<60
    payload.write_bytes(b"tampered")
    with pytest.raises(subprocess.CalledProcessError):
        p.timestamp_time(payload,tmp_path/"reply.tsr",tmp_path/"tsa.pem")
