import numpy as np

from V3_EXPORT_PIPELINE.v93_forecast import clock,endpoint,episodes,xmatrix


def test_dense_candidate_only_adds_measured_innovations_and_filters_peer():
    peer = {'included':[1,2,3],'held':[1000,2000,3000]}
    row = dict(site='station',origin=clock('2017-01-02'),local=[3,4,5,6,7],recent=[4,5,999],
               peers=peer,clocks={60:[2,3,4,5,6,7,8,9]})
    baseline = xmatrix([row],('included',),60,'regional_dense',1.)
    candidate = xmatrix([row],('included',),60,'adaptive_innovation',1.)
    assert np.array_equal(baseline,candidate[:,:baseline.shape[1]])
    assert candidate.shape[1]-baseline.shape[1]==6
    assert not np.any(np.abs(candidate)>100)


def test_retains_already_elevated_case_as_warning_negative_and_merges_dates():
    assert endpoint(4,12,14,10)==(True,True,False,True)
    assert endpoint(4,5,14,10)==(True,True,True,False)
    rows=[dict(day=d,risk=True,onset=True) for d in ('2017-01-01','2017-01-02','2017-01-04','2017-01-07')]
    assert episodes(rows)==2
