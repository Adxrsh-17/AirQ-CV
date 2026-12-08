from datetime import UTC, datetime, timedelta

import pytest

from V3_EXPORT_PIPELINE.v65_feasibility import campaign_archive
from V3_EXPORT_PIPELINE.v65_india import contained_ends, corroborate, qc_station_month
from V3_EXPORT_PIPELINE.v65_tn_supplement import select
from V3_EXPORT_PIPELINE.v65_uk_information import history_bins


def test_expanded_clock_recovers_minus_seven_and_half_as_interior():
    origin=datetime(2022,1,1,tzinfo=UTC)
    series={i:float(i*3) for i in range(40)}
    ref={origin+timedelta(hours=i-7.5):v for i,v in series.items()}
    settings=dict(minimum_offset_half_hours=-20,maximum_offset_half_hours=8,min_pairs=24,
                  minimum_agreement=.95,minimum_gap=.20)
    _, result=corroborate(series,ref,1,settings)
    assert result['passed'] and result['pairs']==40 and result['offset_hours']==-7.5 and not result['boundary']


def test_ist_interval_containment_and_conflicting_duplicates():
    i=datetime(2022,1,3,tzinfo=UTC)
    ends=contained_ends(i,24)
    assert len(ends)==23 and ends[0]==i+timedelta(hours=1.5) and ends[-1]==i+timedelta(hours=23.5)
    row=dict(station_id='site_1',parameter_name='PM2.5',unit='ug/m3',collected_at='2022-01-03 06:00:00',value='9')
    valid,_,notes=qc_station_month([row,row,dict(row,value='10')], 'site_1')
    assert not valid and notes['identical_duplicate']==1 and notes['conflicting_time']==1


def test_fixed_twelve_hour_run_is_sensitivity_only():
    row=dict(station_id='site_1',parameter_name='PM2.5',unit='ug/m3',value='18')
    valid, repeats, _=qc_station_month([dict(row,collected_at=f'2022-01-03 {h:02d}:00:00') for h in range(12)],'site_1')
    assert len(valid)==len(repeats)==12


def test_history_never_reads_later_than_declared_latency_cutoff():
    issue=datetime(2025,1,17,tzinfo=UTC)
    obs={issue-timedelta(hours=n):float(n) for n in range(75)}
    first=history_bins(obs,issue,3)
    obs[issue-timedelta(hours=2)]=99999.
    assert first==history_bins(obs,issue,3)
    assert first==[14.5,38.5,62.5,5.5]


def test_2024_campaign_payload_is_closed():
    with pytest.raises(ValueError,match='limited'):
        campaign_archive(None,2024)


def test_training_selection_requires_all_months_and_geographic_stratum():
    settings=dict(issue_days_inclusive=[6,7],fit_months=[1,4,7,10],leads=[24,48,72],
        roster_preflight=dict(chennai=['A','B'],other=['C']))
    indexed=[dict(site=s,month=m,lead=h) for s in 'ABC' for m in (1,4,7,10) for h in (24,48,72) for _ in range(2)]
    selected,_=select(indexed,settings)
    assert selected==['A','B','C']
    selected,_=select([r for r in indexed if not (r['site']=='C' and r['month']==10)],settings)
    assert selected==['A','B']
