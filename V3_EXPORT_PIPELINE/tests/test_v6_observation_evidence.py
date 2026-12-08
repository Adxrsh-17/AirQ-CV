from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v6_observation_evidence import (
    PM, constant_runs, defra_time, hour_sets, inferred_complete_hours, read_defra,
)


def test_hour_end_boundary_and_distinct_targets():
    issue = datetime(2025, 9, 16, tzinfo=UTC)
    assert defra_time("15/09/2025", "24:00") == issue
    assert defra_time("16-09-2025", "00:00") == issue
    assert issue not in hour_sets([issue])
    assert issue + timedelta(hours=72) in hour_sets([issue])
    assert len(hour_sets([issue, issue+timedelta(days=1)])) == 96
    for bad in ("24:30", "25:00", "23:01"):
        with pytest.raises(ValueError):
            defra_time("16/09/2025",bad)


def fixture_csv(extra=""):
    return (f"Data supplied by UK-AIR on 14/3/2026\n"
        "All Data GMT hour ending \n"
        "Status: R =Ratified P=Provisional,P*=As supplied\n"
        ",,Portsmouth\n"
        f"Date,time,\"{PM}\",status,unit,Nitrogen dioxide,status,unit,Ozone,status,unit\n"
        "16/09/2025,01:00,-0.3,R,ugm-3,7,P,ugm-3,9,R,ugm-3\n"
        "16/09/2025,02:00,100,P,ugm-3,9,R,ugm-3,120,P*,ugm-3\n"
        "01/12/2025,01:00,DO_NOT_READ,R,illegal,7,R,ugm-3,9,R,ugm-3\n"+extra).encode()


def test_defra_filters_provisional_preserves_signed_and_checks_unit():
    issue=datetime(2025,9,16,tzinfo=UTC)
    fields,counts,_=read_defra(fixture_csv(),{"name":"Portsmouth"},hour_sets([issue]))
    assert fields[issue+timedelta(hours=1)]=={PM:-.3,"Ozone":9}
    assert fields[issue+timedelta(hours=2)]=={"Nitrogen dioxide":9}
    assert counts[PM]=={"R":1,"P":1}
    with pytest.raises(ValueError,match="Unexpected Defra"):
        read_defra(fixture_csv(),{"name":"Unexpected"},hour_sets([issue]))
    with pytest.raises(ValueError,match="Duplicate UK-AIR hour"):
        read_defra(fixture_csv("16/09/2025,01:00,8,R,ugm-3,7,R,ugm-3,9,R,ugm-3\n"),
                   {"name":"Portsmouth"},hour_sets([issue]))


def test_assumed_quarter_support_is_exact_and_no_rounding():
    start=datetime(2025,9,16,tzinfo=UTC)
    samples=[{"sensor":"1","time":start+timedelta(minutes=m),"value":float(m)} for m in (15,30,45,60,74,90,105,120)]
    supported=inferred_complete_hours(samples)
    assert supported=={("1",start):37.5}
    conflict=samples[1]|{"value":99}
    assert not inferred_complete_hours(samples+[conflict])


def test_constant_span_does_not_bridge_gaps():
    start=datetime(2025,9,16,tzinfo=UTC)
    samples=[{"sensor":"10","time":start+timedelta(minutes=15*i),"value":0} for i in range(24)]
    assert constant_runs(samples,24)=={"zero_runs":1}
    assert not constant_runs(samples[:12]+samples[13:],24)
