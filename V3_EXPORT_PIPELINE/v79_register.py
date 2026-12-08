"""Seal the coverage-qualified V7.9 development benchmark before fitting."""

import json

from .contract import digest
from .v76_ads import atomically, sealed_scope
from .v79_acquire import OUT, PREFLIGHT
from .v79_benchmark import CONTENTION, PROTOCOL
from .v79_fusion import CANDIDATES, CONTROLS


def register():
    if PROTOCOL.exists() or PROTOCOL.with_suffix('.sha256').exists():
        raise FileExistsError('V7.9 protocol has already been registered')
    scope,pin=sealed_scope(PREFLIGHT)
    evidence=('V79_COVERAGE_PREFLIGHT.json','V79_COVERAGE_PREFLIGHT.csv',
              'V79_PREDECESSOR_DIAGNOSTIC_VERIFICATION.json','V79_ISSUED_WEATHER_RETRY.json')
    screen=json.loads((OUT/evidence[0]).read_bytes())
    if not screen['matched_geographic_gate'] or screen['scope_sha256']!=pin:
        raise ValueError('Coverage gate failed')
    plan=dict(
        experiment='AIRQ_ASTRA_V7_9_REGIME_FUSION_20261204',
        qualification='PASS_ARCHIVED_DEVELOPMENT', claim_tier='retrospective development; nominal issue anchor',
        acquisition_scope_sha256=pin, preflight_sha256={n:digest(OUT/n) for n in evidence},
        groups=screen['groups'],coords_deg=screen['coords_deg'],dates=scope['dates'],
        excluded_origins=scope['days_to_exclude_from_primary'],protected_cohorts=scope['holdouts'],
        lead_and_units=dict(init_utc='00:00',nominal_issue_utc='09:00',standard_valid_hour_utc='15:00',
            init_lead_hours=15,decision_lead_hours=6,target='hourly PM2.5 mean (14:00,15:00] UTC',
            physical_units='µg m⁻³',publication_latency='unverified for historical CAMS and observations',
            following_hour_sensitivity='(15:00,16:00] UTC on common support; same CAMS forecasts'),
        missingness='complete paired EEA E1a flag-eligible history and target with both CAMS forecasts; no target imputation',
        history=dict(primary_cutoff='06:00 UTC',secondary_cutoff='03:00 UTC on common support',
            ending_hour_offsets_from_date=[6,5,3,-18,-66],regularization='standardized Ridge alpha 10',
            peers='same-zone median at newest eligible time, with local fallback'),
        controls=list(CONTROLS),candidates=list(CANDIDATES),
        models=dict(equal_mix='fixed average of raw CAMS, MOS and Regional Ridge',
            convex_mix='nonnegative simplex; regularization 0.03 toward equal; select dates only',
            regime_mix='same simplex by CAMS raw-MOS disagreement relative to selection P70; penalty 0.12 and 40% shrinkage toward overall weights; minimum 35 rows per branch',
            robust_mix='minimax normalized subgroup squared error over geographic, high/remainder, disagreement/remainder cells; minimum 20 rows each; selection only',
            shrunken_residual='MOS + 50% of history-based Ridge correction clipped at ±4 µg m⁻³',
            adaptive_residual='mean raw/MOS at six-hour assumed age; mean plus heavily clipped 20% residual at high disagreement; otherwise 80% MOS plus 20% raw with season-dependent residual shrinkage and asymmetric clips; limit downward correction above selection forecast P75'),
        stratification=dict(high='site P90 of fit-period hourly targets; fit-zone pooled P90 for unseen sites; statistical event only',
            wet='ERA5 precipitation ≥1 mm from 09:00 to 15:00 at verification; diagnostic only',
            dry='ERA5 precipitation ≤0.1 mm over same interval; diagnostic only',
            weather_inputs='no bounded weather snapshot or future weather enters models; no India model'),
        calibration=dict(method='distribution of signed residuals by training-fixed prediction regime, with pooled-method fallback under 35 calibration rows',
            interval='5th to 95th residual percentiles; pooled residual comparator',
            probabilities='empirical event exceedance with add-one binary smoothing; CRPS, Brier, AP, q90 pinball, interval score and reliability bins'),
        bootstrap=dict(draws=100000,seed=790023,block_days=[5,3,10],
            family='joint max-standardized-deviation intervals across methods, controls and both fresh folds within each block length',
            weighting='equal station daily-block case means; preserve same-day station dependence and eligible-calendar gaps'),
        contrasts=[[c,b] for c in CANDIDATES for b in CONTENTION],
        min_support=dict(high_origins_each_fold=20,wet_origins_each_fold=20,dry_origins_each_fold=20),
        promotion=dict(primary='>=5% equal-station MSE skill and simultaneous lower bound >0 vs every registered contrast control in both folds at 5d blocks',
            sensitivity='positive primary contrast estimates and limits at 3d and 10d and positive paired alternate-window MSE skill against both external products',
            geography_and_weather='no worse than -5% pooled MSE skill against raw and MOS on supported (>=20 origin days) zone transfer and wet/dry cells',
            extremes='compare raw and MOS, each fold; peak MAE and absolute bias no more than 0.5 µg m⁻³ worse, Brier no greater, high-event coverage >=85%, interval width <=1.25× each comparator',
            missing_support='required support failure blocks promotion; disclose all available cases without date or station replacement after fitting'),
        stop='one registered benchmark run; no post-outcome tuning or neural training; no OpenAQ or protected targets')
    atomically(PROTOCOL,plan)
    PROTOCOL.with_suffix('.sha256').write_text(digest(PROTOCOL)+'\n',encoding='ascii')
    print(digest(PROTOCOL))


if __name__=='__main__':
    register()
