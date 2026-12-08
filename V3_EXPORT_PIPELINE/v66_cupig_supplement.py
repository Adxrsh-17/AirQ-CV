"""Recover the western training panel by conditioning on training-only coverage."""

import json
from time import perf_counter

from .contract import digest
from .v6_surface_pilot import write_csv, write_json
from .v6_uk_benchmark import records
from .v66_common import OUT, calendar, scope
from .v66_history import build_panel
from .v66_india import benchmark, cupig, support


POLICY=OUT/'CUPIG_TRAINING_QUALITY_SUPPLEMENT.json'


def run():
    start=perf_counter(); s=scope(); policy=digest(POLICY)
    if policy!=POLICY.with_suffix('.sha256').read_text(encoding='ascii').strip():
        raise ValueError('Training-quality rule changed')
    prior=json.loads((OUT/'INDIA_EXECUTION.json').read_bytes())
    if prior['cupig']['passes'] or prior['cupig']['scored_rows'] or prior['cupig']['support']['2023']['fraction']<.70:
        raise ValueError('The registered training-only recovery does not apply')
    geography=records(OUT/'CUPIG_LOCATION_SAFETY_AUDIT.csv')
    groups={y:{r['site'] for r in geography if r['year']==str(y) and r['role']==role} for y,role in ((2022,'west'),(2023,'east'))}
    dates={y:calendar([y],[9,10,11],3,25,30) for y in groups}
    train=build_panel(cupig(groups[2022],2022,dates[2022]),dates[2022],history_days=3)
    counts=[]; frozen=set()
    for site in sorted(groups[2022]):
        r=support([r for r in train if r['site']==site],dates[2022],{site})
        passes=r['fraction']>=.70 and r['months']==3
        if passes: frozen.add(site)
        counts.append(dict(site=site,selected=passes,**r))
    train=[r for r in train if r['site'] in frozen]
    write_csv(OUT/'CUPIG_TRAINING_ONLY_COVERAGE.csv',counts)
    lock=OUT/'CUPIG_SUPPLEMENT_FROZEN_FIT_ROSTER.json'
    roster=dict(protocol_sha256=policy,fit_sites=sorted(frozen),complete_fixed_east=sorted(groups[2023]),fit_year=2022)
    if lock.exists():
        if json.loads(lock.read_bytes())!=roster:
            raise ValueError('Sealed western fit roster differs')
    else:
        write_json(lock,roster)
    report=dict(protocol_sha256=policy,training_sites=len(frozen),validation_opened=False,scored_rows=0,independent_cohort_access=False)
    if len(frozen)>=5:
        earlier=support(train,dates[2022],frozen)
        report['training']=earlier
        if earlier['origins']>=36 and earlier['months']==3 and earlier['fraction']>=.70:
            validation=build_panel(cupig(groups[2023],2023,dates[2023]),dates[2023],history_days=3)
            later=support(validation,dates[2023],groups[2023]); report.update(validation=later,validation_opened=True)
            if later['origins']>=24 and later['sites']>=5 and later['months']==3 and later['fraction']>=.70:
                report.update(benchmark('CUPIG_QUALITY_TRANSFER',train,validation,[],s['events']))
    report.update(wall_seconds=perf_counter()-start,status='COMPLETED_EXPLORATORY' if report['scored_rows'] else 'SUPPORT_GATE_FAILED')
    write_json(OUT/'CUPIG_TRAINING_QUALITY_EXECUTION.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
