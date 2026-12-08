from datetime import date

import pytest

from V3_EXPORT_PIPELINE.contract import utc
from V3_EXPORT_PIPELINE.v3f_cams import advertised, coverage, request_inputs


SCHEDULE = {"00:00":"10:00","12:00":"22:00"}
ISSUE = utc("2023-08-23T00:00:00Z")


def test_selects_single_deliverable_vintage_and_does_not_stitch_future_cycles():
    audit = coverage(ISSUE,120,lambda *_:list(range(121)),SCHEDULE,30)
    assert audit["covered_hours"]==108 and audit["uncovered_hours"]==12
    assert audit["best"]["cycle"]=="2023-08-22T12:00:00+00:00"
    assert audit["best"]["required_end_lead"]==132
    current = next(row for row in audit["alternatives"] if row["cycle"]==ISSUE.isoformat())
    assert current["contiguous_hours"]==120 and not current["schedule_eligible"]
    assert not audit["scheduled_full_window"] and not audit["historical_delivery_verified"]


def test_full_advertised_window_has_no_automatic_delivery_claim_and_gaps_fail():
    hypothetical = coverage(ISSUE,120,lambda *_:list(range(133)),SCHEDULE,30)
    assert hypothetical["scheduled_full_window"] and not hypothetical["historical_delivery_verified"]
    incomplete = coverage(ISSUE,120,lambda *_:[h for h in range(133) if h!=129],SCHEDULE,30)
    assert incomplete["covered_hours"]==116


def test_constraints_filter_by_variable_product_cycle_and_initialization_date():
    var = "total_column_sulphur_dioxide"
    rows = [dict(variable=[var],date=["2021-01-01/2023-06-27"],type=["forecast"],time=["12:00"],leadtime_hour=["120","1","0"]),
            dict(variable=[var],date=["2023-06-28/2023-12-31"],type=["forecast"],time=["12:00"],leadtime_hour=["132"]),
            dict(variable=[var],date=["2022-08-22"],type=["analysis"],time=["12:00"],leadtime_hour=["500"])]
    assert advertised(rows,date(2022,8,22),"12:00",var,"forecast")==[0,1,120]
    assert advertised(rows,date(2023,6,28),"12:00",var,"forecast")==[132]
    assert advertised(rows,date(2023,6,28),"00:00",var,"forecast")==[]
    with pytest.raises(ValueError,match="pre-2024"):
        coverage(utc("2024-01-01T00:00:00Z"),120,lambda *_:[],SCHEDULE,30)


def test_costing_payload_preserves_init_date_and_requests_only_one_field():
    config = {"source_variable":"total_column_sulphur_dioxide","forecast_type":"forecast",
              "pilot_area_nwse":[11.6,78,11.2,78.4]}
    request = request_inputs(config,"2022-08-22T12:00:00+00:00",132)
    assert request["date"]=="2022-08-22/2022-08-22"
    assert request["time"]==["12:00"] and request["leadtime_hour"]==["132"]
    assert request["type"]==["forecast"] and len(request["variable"])==1
