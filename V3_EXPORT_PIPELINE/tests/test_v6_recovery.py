from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v6_observation_evidence import PM
from V3_EXPORT_PIPELINE.v6_recovery_cupig import exact_integral, grid_anchor
from V3_EXPORT_PIPELINE.v6_recovery_princeton import reference_label
from V3_EXPORT_PIPELINE.v6_recovery_sources import eligible
from V3_EXPORT_PIPELINE.v6_recovery_uk import choose_earliest_by_month


def test_recovery_selects_earliest_fully_supported_origin_per_month():
    origin=datetime(2022,1,3,tzinfo=UTC)
    later=origin+timedelta(days=1)
    hours={later+timedelta(hours=h):{PM:1.} for h in range(1,97)}
    selected, support=choose_earliest_by_month([origin,later,later+timedelta(days=1)],{"site":hours})
    assert selected==[later]
    assert [r["all_sites_leads_eligible"] for r in support]==[False,True,True]


def test_origins_require_pinned_index_and_value_before_issue():
    cycle=datetime(2022,1,2,18,tzinfo=UTC)
    cutoff=cycle+timedelta(hours=5,minutes=45)
    asset=dict(last_modified=cycle+timedelta(hours=5),etag='"etag"',size=12)
    listing={"asset":asset,"asset.idx":dict(asset,last_modified=cutoff+timedelta(seconds=1))}
    with pytest.raises(ValueError,match=r"asset\.idx"):
        eligible(cycle,cutoff,listing,"asset")
    listing["asset.idx"]["last_modified"]=cutoff
    assert eligible(cycle,cutoff,listing,"asset")==tuple(listing.values())


def test_grid_precision_masks_ambiguous_native_cells():
    site=dict(site="NS-P3",lat="31.3",lon="74.9",kajino_lat="",kajino_lon="")
    assert not grid_anchor(site)["stable_original_cell"]
    site.update(kajino_lat="31.29",kajino_lon="74.91")
    result=grid_anchor(site)
    assert (result["grid_lat"],result["grid_lon"])==(31.25,75.0)


def test_half_hour_verification_windows_have_brackets_and_exact_linear_integrals():
    values={6:6,12:12,18:18,24:24,30:30,36:36}
    assert exact_integral(values,6.5,30.5)==pytest.approx(18.5)
    with pytest.raises(ValueError,match="brackets"):
        exact_integral(values,5.5,30.5)


def test_reference_preserves_two_distinct_archive_clock_conventions():
    source="2022-01-05 00:00:00"
    assert reference_label(source,True).isoformat()=="2022-01-04T18:30:00+00:00"
    assert reference_label(source,False).isoformat()=="2022-01-05T00:00:00+00:00"
    with pytest.raises(ValueError,match="naive"):
        reference_label(source+"+00:00",True)
