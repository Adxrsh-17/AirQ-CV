from zipfile import ZipFile
import csv
import json
import subprocess
import sys

import pytest

from V3_EXPORT_PIPELINE import retrospective_custody as c


def test_custody_package_verifies_from_another_checkout(tmp_path):
    kit=tmp_path/"kit.zip"
    c.package(kit)
    with ZipFile(kit) as archive:
        contents=archive.namelist()
        assert not any(name.endswith("authorized_predictor.json") or "predictor_inputs/" in name or
                       "/targets/" in name or "credentials" in name for name in contents)
        assert len([name for name in contents if name.endswith((".npy",".npz"))])==4
        manifest=json.loads(archive.read("custody_manifest.json"))
        assert manifest["config_sha256"]==c.CONFIG_SHA256 and manifest["inventory_sha256"]==c.SOURCE_SHA256
        archive.extractall(tmp_path/"checkout")
    cmd=[sys.executable,"-m","V3_EXPORT_PIPELINE.retrospective_custody"]
    good=subprocess.run([*cmd,"preflight"],cwd=tmp_path/"checkout",capture_output=True,text=True,check=True)
    assert "81 frozen seals" in good.stdout and "315 predictors" in good.stdout
    blocked=subprocess.run([*cmd,"acquire-predictors"],cwd=tmp_path/"checkout",capture_output=True,text=True)
    assert blocked.returncode!=0 and "Explicit predictor authorization receipt is required" in blocked.stderr


def test_integrity_report_refuses_missing_custody_before_prediction_reads(monkeypatch,tmp_path):
    monkeypatch.setattr(c,"RUN",tmp_path)
    monkeypatch.setattr(c,"scope",lambda:({},c.CONFIG_SHA256,{},[],[],[]))
    monkeypatch.setattr(c,"prediction_seal",lambda *_:pytest.fail("Forecasts opened before authorization"))
    with pytest.raises(PermissionError,match="Explicit predictor authorization"):
        c.verify_predictor_output()


def test_custody_record_must_match_hash_and_use_separate_identities(monkeypatch,tmp_path):
    root=tmp_path
    monkeypatch.setattr(c,"ROOT",root)
    monkeypatch.setattr(c,"RUN",root)
    record=root/"local_custody_record.json"
    record.write_text(json.dumps(dict(analyst_sid="fixture",custodian_sid="fixture",custodian_reference="fixture")))
    auth={"custody_record_sha256":"wrong"}
    monkeypatch.setattr(c,"permission",lambda *_:auth)
    with pytest.raises(PermissionError,match="differs"):
        c.require_custody(c.CONFIG_SHA256)
    auth["custody_record_sha256"]=c.digest(record)
    with pytest.raises(PermissionError,match="Independent custody"):
        c.require_custody(c.CONFIG_SHA256)


@pytest.mark.skipif(sys.platform!="win32",reason="NTFS custody launcher")
def test_analyst_readable_synthetic_canary_cannot_generate_proof(tmp_path):
    row=subprocess.check_output(["whoami","/user","/fo","csv","/nh"],text=True).strip()
    sid=next(csv.reader([row]))[1]
    location=tmp_path/"AirQAstra"/"RetrospectiveCustody-20261130"
    location.mkdir(parents=True)
    canary=location/f"access-canary-{'a'*32}.txt"
    canary.write_text("fixture")
    proof=tmp_path/"proof.json"
    proc=subprocess.run(["powershell.exe","-NoProfile","-File",str(c.HERE/"retrospective_custody.ps1"),
                         "-Action","AnalystProbe","-AnalystSid",sid,"-Canary",str(canary),"-Proof",str(proof)],
                         capture_output=True,text=True)
    assert proc.returncode!=0 and "The analyst could read the synthetic canary." in proc.stderr
    assert not proof.exists()
