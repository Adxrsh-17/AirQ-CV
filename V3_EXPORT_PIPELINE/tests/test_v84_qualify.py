from datetime import date

from V3_EXPORT_PIPELINE.v84_qualify import distance_bearing, onset_counts


def test_local_daily_onsets_have_explicit_verified_low_history_and_independence_gap():
    data={date(2024,1,i):(v,'No Events') for i,v in
          ((1,20),(2,10),(3,40),(4,5),(5,5),(6,40),(8,30),(9,50),(12,5),(13,7),(14,42))}
    r=onset_counts(data)
    assert r['crossing_days']==3
    assert r['episode_dates']==['2024-01-03','2024-01-14']


def test_source_receiver_distance_and_bearing_orientation():
    d,az=distance_bearing((0.,0.),(0.,1.))
    assert 111<d<112 and az==90
