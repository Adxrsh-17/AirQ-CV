from datetime import UTC, datetime

from V3_EXPORT_PIPELINE import v6_india_recovery as recovery
from V3_EXPORT_PIPELINE.v6_cupig_audit import finite_hour_ends
from V3_EXPORT_PIPELINE.v6_india_clock import comparisons
from datetime import timedelta


def test_excel_columns_handle_full_workbook_width():
    assert [recovery.col_id(c) for c in ("A3","B3","Z3","AA3","SQ2954")] == [1,2,26,27,511]


def test_source_only_fallback_keeps_next_72_hours(monkeypatch):
    def catalogue(cache, spec, issue):
        low, high = spec["required_start_lead_hours"], spec["required_end_lead_hours"]
        assert high-low==72
        leads=list(range(low,high+1,6))
        assets={k:{"last_modified":issue} for k in leads} if spec["cycle_utc_hour"]==12 else {}
        return issue,leads,assets,{"sha256":"test","url":"original"}
    monkeypatch.setattr(recovery,"eligible_assets",catalogue)
    rows=recovery.inventory_day(None,datetime(2022,1,3,tzinfo=UTC),[18,12,6,0])
    assert [r["prior_day_cycle_utc_hour"] for r in rows]==[18,12]
    assert [r["status"] for r in rows]==["INCOMPLETE","COMPLETE_PUBLIC_OBJECT_INVENTORY"]


def test_cupig_ends_use_published_utc_offset_and_no_missing_values():
    csv = (b"date,dateUTC,pm2.5,,\n,,mean,std,N\n"
           b"2022-10-03 06:00,2022-10-03 00:30,20,3,52\n"
           b"2022-10-03 07:00,2022-10-03 01:30,-99999,0,0\n")
    first,second=(datetime(2022,10,3,h,30,tzinfo=UTC) for h in (0,1))
    assert finite_hour_ends(csv,{first,second})==({first},2)


def test_ordinal_clock_check_distinguishes_half_hour_and_end_offsets():
    start=datetime(2022,4,1,tzinfo=UTC)
    published={i:float(i*i) for i in range(50,100)}
    mirror={start+timedelta(hours=i,minutes=30):v for i,v in published.items()}
    checked={offset:(pairs,agree) for offset,pairs,agree in comparisons(published,mirror,4)}
    assert checked[.5]==(50,1)
    assert checked[0]==(0,None)
    assert checked[1.5]==(49,0)
