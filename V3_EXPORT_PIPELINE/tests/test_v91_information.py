from datetime import datetime, timezone, timedelta

import numpy as np

from V3_EXPORT_PIPELINE.v91_information import same_masks, partition


def test_future_predictors_are_absent_from_fresh_panel():
    start = datetime(2023,6,15,tzinfo=timezone.utc)
    values = {start+timedelta(hours=h):float(h) for h in (0,3,6,7,8,14,15,-9,-18)}
    scope = dict(issue_utc_hour=9,lead_hours=6,local_lags_hours_before_issue=[3,6,9,18,27],
                 stations={'A':['north'],'B':['north']})
    data = {'A':values,'B':values}
    row = same_masks(data,[start],scope,False)[0]
    assert row['local_07_08_scenario']==[7,8]
    assert not any(k.startswith('oracle') for k in row)
    assert same_masks(data,[start],scope,True)[0]['oracle_local_14']==[7,8,14]


def test_orthogonal_partition_closes_unbalanced_site_date_design():
    residual = np.array([6.,5.,-2.,2.,-1.])
    parts = partition(residual,np.array(['A','A','B','B','B']),np.array([1,2,1,2,3]))
    assert np.isclose(sum(parts.values()),np.mean(residual**2))
    assert all(v>=0 for v in parts.values())
