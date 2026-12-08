"""Audit source cadence and run the sealed same-end receptor recovery screen."""

import argparse
from collections import defaultdict
from datetime import UTC, datetime
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import digest
from .v6_surface_pilot import write_csv, write_json
from .v67_short import score
from .v69_network import gzip_csv
from .v72_diagnostics import block_range
from .v72_native import STORE, read_native
from .v73_native_state import OUT, PRIOR, PEER, QUARTER, T0, TRANSFER
from .v73_native_state import cases, fold_features, open_cache, point_predictions, verified_scope


def phase_counts(series, phase):
    """Count complete four-quarter sequences starting at one UTC phase."""
    complete=constant=0
    for t in series:
        if t.minute!=phase:
            continue
        q=[series.get(t+i*QUARTER) for i in range(4)]
        if None not in q:
            complete+=1
            constant+=len(set(q))==1
    return complete,constant


def audit():
    existing=OUT/'V73_SOURCE_CADENCE_AUDIT.json'
    if existing.exists():
        print(existing.read_text(encoding='utf-8'),flush=True)
        return
    start=perf_counter()
    receipt=json.loads((PRIOR/'V72_NATIVE_ACQUISITION.json').read_bytes())
    records=[]
    for item in receipt['files']:
        site=item['site']
        year=item['year']
        path=STORE/f'{site}_{year}.csv'
        if digest(path)!=item['sha256']:
            raise ValueError('Frozen source hash differs')
        raw,_,_=read_native(path.read_bytes(),year)
        q={t+QUARTER:x for t,x in raw.items()}
        for phase in (0,15,30,45):
            n,constant=phase_counts(q,phase)
            records.append(dict(site=site,year=year,first_quarter_end_utc_minute=phase,valid_quarters=len(q),
                                complete_groups=n,constant_groups=constant,
                                constant_fraction=constant/n if n else None,source_sha256=item['sha256']))
    write_csv(OUT/'V73_SOURCE_CADENCE_AUDIT.csv',records)
    write_json(OUT/'V73_SOURCE_CADENCE_AUDIT.json',dict(rows=len(records),source_years=6,seconds=perf_counter()-start,
                                                      raw_or_matched_payloads_written_to_workspace=0))


def same_end(quarters,cutoff):
    return cutoff.minute==30 and all(cutoff-i*QUARTER in quarters for i in range(4))


def recovery():
    if (OUT/'V73_CADENCE_RECOVERY_EXECUTION.json').exists():
        raise FileExistsError('V7.3 cadence recovery is sealed. Use v73_verify for read-only checks.')
    start=perf_counter()
    private=verified_scope()
    protocol=OUT/'V73_CADENCE_RECOVERY_PROTOCOL.json'
    if digest(protocol)!=protocol.with_suffix('.sha256').read_text('ascii').strip():
        raise ValueError('Recovery protocol seal differs')
    raw,_=open_cache()
    results=[]
    records=[]
    gates=[]
    paired=defaultdict(list)
    boundaries=[datetime(2022,m,1,tzinfo=UTC) for m in (3,5,7)]
    arms=['hourly_region','native_ar','native_region']
    with threadpool_limits(limits=2):
        for site,peer in ((PEER,TRANSFER),(TRANSFER,PEER)):
            for fold,left,right in zip(('A','B'),boundaries[:-1],boundaries[1:],strict=True):
                cut=float(np.quantile([v for t,v in raw[site].items() if t<left],.9))
                for delay in (30,120):
                    features,_=fold_features(raw[site],raw[peer],site,f'lag{delay}',delay//15,False,left,cut)
                    panel={t:r for t,r in features.items() if same_end(raw[site],r['cutoff'])}
                    for lead in (15,30,60,120,180,360):
                        fit=cases(panel,raw[site],lead,15,T0,left)
                        check=cases(panel,raw[site],lead,15,left,right)
                        eligible=len(fit)>=300 and len(check)>=200
                        gate=dict(site=site,fold=fold,delay_min=delay,lead_min=lead,fit=len(fit),
                                  matched=len(check),eligible=eligible)
                        gates.append(gate)
                        if not eligible:
                            continue
                        pred=point_predictions(fit,check,arms)
                        for r in pred:
                            r['hourly_persistence']=r['base'][0]
                        methods=('persistence','hourly_persistence','damped',*arms)
                        for name in methods:
                            results.append(dict(**gate,method=name,**score(pred,name,'native_region')))
                        for r in pred:
                            keys=('issue','cutoff','terminal','y','calendar',*methods)
                            records.append(dict(site=site,fold=fold,delay_min=delay,lead_min=lead,
                                                averaging_minutes=15,**{k:r[k] for k in keys}))
                        if lead==60 and delay==30:
                            for ref in ('hourly_region','persistence'):
                                paired[ref].extend((r['issue'],(r['native_region']-r['y'])**2,(r[ref]-r['y'])**2) for r in pred)
    write_csv(OUT/'V73_CADENCE_RECOVERY_SUPPORT.csv',gates)
    uncertainty=[]
    for ref,values in paired.items():
        for size in (7,14,28):
            uncertainty.append(dict(reference=ref,candidate='native_region',delay_min=30,lead_min=60,
                                    **block_range(values,size,family=2)))
    if results:
        write_csv(OUT/'V73_CADENCE_RECOVERY_RESULTS.csv',results)
        write_csv(OUT/'V73_CADENCE_RECOVERY_UNCERTAINTY.csv',uncertainty)
        match=private/'V73_CADENCE_RECOVERY_MATCHED.csv.gz'
        gzip_csv(match,records)
    report=dict(seconds=perf_counter()-start,matched=len(records),metrics=len(results),
                blocked_gates=sum(not g['eligible'] for g in gates),openaq_requests=0,
                private_bytes=match.stat().st_size if results else 0,
                private_sha256=digest(match) if results else None,protected_targets_accessed=False)
    write_json(OUT/'V73_CADENCE_RECOVERY_EXECUTION.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('audit','recovery'))
    mode=parser.parse_args().mode
    if mode=='audit':
        audit()
    else:
        recovery()
