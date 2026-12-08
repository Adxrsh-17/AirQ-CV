from datetime import UTC,datetime,timedelta
import numpy as np
import pytest

from V3_EXPORT_PIPELINE.v78_benchmark import available_history, joint_bootstrap, metrics, predictors, predict, calibrate, add_uncertainty
from V3_EXPORT_PIPELINE.v78_profile import level_pressure
from V3_EXPORT_PIPELINE.v78_roster import available_days


def test_target_interval_and_recent_observation_boundary():
    assert available_days(('2025-02-27','2025-02-28'),24)=={'2025-02-27'}
    issue=datetime(2025,2,27,9,tzinfo=UTC)
    h=timedelta(hours=1)
    records={issue-n*h:float(n) for n in (3,4,6,27,75)}
    records[issue-h]=999.0
    assert available_history(issue,records)==(3.,4.,6.,27.,75.)
    records.pop(issue-3*h)
    assert available_history(issue,records) is None


def test_lower_hybrid_level_pressure_order():
    coeff=np.concatenate((np.zeros(138),np.linspace(0,1,138)))
    ps=np.array([98000.,100000.])
    assert np.all(level_pressure(coeff,ps,137)>level_pressure(coeff,ps,130))
    with pytest.raises(ValueError,match='hybrid'):
        level_pressure(coeff[:-2],ps,137)


def test_calibration_and_skill_on_common_rows():
    rows=[dict(site='FR00001',y=5.+i,raw=8.+i,mos=7.+i,history=(5.+i,4.,3.,2.,1.),following=7.)
          for i in range(20)]
    fit=predictors(rows[:10],10.)
    cal=predict(rows[10:15],fit)
    outcome=predict(rows[15:],fit)
    add_uncertainty(outcome,calibrate(cal))
    result=metrics(outcome,'mos')
    assert result['MAE']==pytest.approx(2.)
    assert result['interval_90_coverage']==1
    assert result['temporal_anomaly_R2']==pytest.approx(1.)
    assert all(0<r['mos_prob']<1 for r in outcome)


def test_temporal_bootstrap_reuses_site_day_alignment():
    plan=dict(leads_hours=[1],groups={'south':['A'],'north':['B']},contrasts=[['mos','raw']],
              bootstrap=dict(draws=500,seed=123),dates={'winter':['2025-01-01','2025-01-08'],'summer':['2025-07-01','2025-07-08']})
    outcomes={}
    for season,dates in plan['dates'].items():
        days=[(datetime.fromisoformat(dates[0])+timedelta(days=j)).date().isoformat() for j in range(8)]
        outcomes[season,1]=[dict(issue=d,site=s,y=1.,mos=2.,raw=3.) for d in days for s in ('A','B')]
    results=joint_bootstrap(outcomes,plan,3)
    assert len(results)==2 and all(r['MSE_skill']==pytest.approx(.75) for r in results)
