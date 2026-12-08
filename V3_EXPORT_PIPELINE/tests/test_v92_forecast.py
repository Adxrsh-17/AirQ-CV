import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v92_forecast import alarm_cut,boundary,extra,sampled_total


def test_hourly_delays_are_nested_and_24h_cannot_cross_a_fold_boundary():
    r = {'recent':[7,8,9]}
    assert [extra(r,d) for d in (180,120,60,0)]==[[],[7],[7,8],[7,8,9]]
    with pytest.raises(ValueError):
        extra(r,15)
    assert boundary('2021-01-01','2021-01-06',24)[-1].day==4
    assert boundary('2021-01-01','2021-01-06',6)[-1].day==5


def test_alarm_cut_respects_false_positive_budget_with_ties():
    p = [.7,.7,.7,.5,.4,.4,.3,.2,.1,.0]
    c = alarm_cut(p,[False]*10)
    assert sum(x>=c for x in p)<=1


def test_full_and_remainder_circular_blocks_preserve_pairing():
    src = np.array([[1,10],[2,20],[3,30],[4,40],[5,50]])
    assert sampled_total(src,3,np.array([[4,1]]))[0].tolist()==[13,130]
