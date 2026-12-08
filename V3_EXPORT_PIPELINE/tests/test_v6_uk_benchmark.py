from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v6_observation_evidence import PM
from V3_EXPORT_PIPELINE.v6_uk_acquire import config, schedule
from V3_EXPORT_PIPELINE.v6_uk_benchmark import (
    fit, metric, out_of_fold, paired_uncertainty, read_defra_pm25, support_audit, thresholds, wind_bin,
)


def test_brighton_bam_unit_suffix_preserves_signed_ratified_values():
    site = {"name": "Brighton Preston Park"}
    body = (
        "Data supplied by UK-AIR\nAll Data GMT hour ending  NB:  Upto 20/08/2024 PM10 were measured "
        "with a BAM 1020 heated, from 21/08/2024 PM10 were measured with a FIDAS\n"
        "Status: R =Ratified P=Provisional,P*=As supplied\n,,Brighton Preston Park\n"
        f"Date,time,{PM},status,unit,Nitrogen dioxide,status,unit,Ozone,status,unit\n"
        "03-01-2023,01:00,-2.5,R,ugm-3 (BAM),5,R,ugm-3,10,R,ugm-3\n"
        "03-01-2023,02:00,3,P,ugm-3 (BAM),5,R,ugm-3,10,R,ugm-3\n"
    ).encode()
    first = datetime(2023, 1, 3, 1, tzinfo=UTC)
    second = first + timedelta(hours=1)
    (values, _, _), tagged, clock = read_defra_pm25(body, site, {first, second})
    assert tagged == 2
    assert clock.startswith("All Data GMT hour ending")
    assert values[first][PM] == -2.5
    assert PM not in values[second]
    with pytest.raises(ValueError, match="Unverified Defra"):
        read_defra_pm25(body.replace(b"ugm-3 (BAM)", b"mgm-3 (BAM)"), site, {first})
    with pytest.raises(ValueError, match="timestamp declaration"):
        read_defra_pm25(body.replace(b"GMT hour ending", b"BST hour ending"), site, {first})


def test_calibration_recovers_training_only_anomaly_and_separate_site_offsets():
    rows=[]
    for site, offset in (("a",3),("b",8)):
        for month in range(1,13):
            for tick in (3,4):
                issue=datetime(2023,month,tick,tzinfo=UTC).isoformat()
                x=tick-3
                rows.append(dict(issue_utc=issue,start_utc=issue,site=site,pm25=offset+2*x,raw_gefs=x))
    y, x, slope=fit(rows,["a","b"])
    assert slope==pytest.approx(2)
    assert y[:2].tolist()==pytest.approx([4,9])
    assert x[:2].tolist()==pytest.approx([.5,.5])
    assert thresholds(rows,["a","b"])["a"]==(4,5)


def test_one_station_lead_below_fit_floor_blocks_whole_benchmark():
    scope=config()
    panel=[]
    for index, issue in enumerate(schedule(scope)):
        for station in scope["sites"]:
            for lead in (24,48,72):
                paired=not (issue.year==2023 and station["id"]=="BRT3" and lead==72 and index>=41)
                panel.append(dict(issue_utc=issue.isoformat(),year=issue.year,month=issue.month,
                    end_exclusive_utc=(issue+timedelta(hours=lead)).isoformat(),
                    site=station["id"],lead=lead,paired=paired))
    result=support_audit(scope,panel)
    assert not result["passed"]
    assert result["failures"]==[dict(gate="site_lead_training_support",validation_year=2024,
        site="BRT3",lead=72,eligible_train_rows=41,minimum=42)]
    with pytest.raises(ValueError,match="Registered benchmark support gate failed"):
        out_of_fold(scope,panel)


def test_within_site_centering_and_paired_interval():
    rows=[]
    for month in (1,2,12):
        for site,offset in (("a",4),("b",9)):
            for level in (5,20):
                rows.append(dict(issue_utc=str(month),year=2024,month=month,season="DJF",site=site,
                    pm25=level,climatology=level+2,raw_gefs=level+offset,
                    calibrated_gefs=level+1,station_train_p90=15))
    stats=metric(rows,"raw_gefs")
    assert stats["within_site_R2"]==pytest.approx(1)
    assert stats["pooled_R2"]<1
    assert stats["hits"]==6
    interval=paired_uncertainty(rows,"calibrated_gefs","climatology")
    assert interval["n_month_year_blocks"]==3
    assert interval["skill_lower"]==interval["skill_upper"]==pytest.approx(.75)


def test_observed_wind_wrap_hour_dedup_and_missingness():
    start=datetime(2024,1,3,tzinfo=UTC)
    rows=[(start+timedelta(hours=h),direction,5.) for h in range(12) for direction in (359,1)]
    assert wind_bin(rows,start,start+timedelta(days=1))==("other_sector",12,0.)
    assert wind_bin(rows[:12],start,start+timedelta(days=1))[:2]==("unknown",6)
    rows=[(start+timedelta(hours=h),180,6.) for h in range(24)]
    assert wind_bin(rows,start,start+timedelta(days=1))==("south_sector",24,180.)
