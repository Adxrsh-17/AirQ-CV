from math import isclose

from V3_EXPORT_PIPELINE.v93_verify import concentration_metrics


def test_independent_anomaly_metric_does_not_credit_station_offsets():
    rows=[dict(site=a,y=y,regional_dense=y+1,p=y+b)
          for a,b in [('A',2),('B',-3)] for y in (2,4,6)]
    metrics=concentration_metrics(rows,'p')
    assert isclose(metrics['temporal_anomaly_r2'],1)
    assert isclose(metrics['mse_skill_vs_regional_ridge'],-5.5)
