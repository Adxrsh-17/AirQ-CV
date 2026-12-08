import json
from datetime import UTC, datetime

import pytest

from V3_EXPORT_PIPELINE.v6_uk_acquire import PROTOCOL, daily_gefs, schedule, uk_pmtf_index_range


def test_registered_origins_complete_and_disjoint_from_prior_probe():
    scope = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    origins = schedule(scope)
    assert len(origins) == len(set(origins)) == 180
    assert all(t.hour == 0 and 3 <= t.day <= 7 for t in origins)
    assert all(sum(t.year == year for t in origins) == 60 for year in (2023, 2024, 2025))


def test_six_hour_interval_integration_uses_all_nodes():
    assert daily_gefs([0, 1, 2, 3, 4]) == 2
    assert daily_gefs([8, 0, 0, 0, 0]) == 1
    with pytest.raises(ValueError):
        daily_gefs([1] * 4)


def test_old_total_aerosol_index_capitalization_is_the_same_field():
    cycle=datetime(2023,1,2,18,tzinfo=UTC)
    index=b"1:0:d=2023010218:PMTF:surface:6 hour fcst:aerosol=Dust Dry:aerosol_size <2.5e-06:\n2:12:d=2023010218:PMTF:surface:6 hour fcst:aerosol=Total Aerosol:aerosol_size <2.5e-06:\n"
    assert uk_pmtf_index_range(index,cycle,6,100)==(12,99)
