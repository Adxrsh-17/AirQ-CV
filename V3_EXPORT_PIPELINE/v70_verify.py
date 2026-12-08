"""Independently reconcile V7 metrics, scope seals and preserved predecessor artifacts."""

from ast import literal_eval
import argparse
from collections import defaultdict
import csv
import gzip
import json
from math import sqrt
from statistics import fmean
from time import perf_counter

from .contract import ROOT, digest, utc
from .v6_surface_pilot import write_json
from .v6_surface_sources import HOUR
from .v6_uk_verify import ancestors
from .v68_verify import ap, close
from .v70_prospective import confirmation
from .v70_sources import CAL_END, HALF, OUT, STOP, TARGETS, monitors


def metrics(data, name):
    with (OUT/f'V70_{name}_RESULTS.csv').open(newline='',encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            yield r, data[(int(r['lead']),r['fold'])]


def reconcile(name, observations):
    onset=name=='ONSET'
    by=defaultdict(list); keys=set()
    with gzip.open(OUT/f'V70_{name}_PREDICTIONS.csv.gz','rt',newline='',encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            issue,terminal,cutoff=map(utc,(r['issue'],r['terminal'],r['cutoff'])); h=int(r['lead']); s=r['site']; key=(s,issue,h)
            if key in keys or s not in TARGETS or h not in (1,3,6) or cutoff!=issue-HOUR or terminal!=issue+h*HOUR:
                raise ValueError('Unexpected issue or repeated case')
            if not CAL_END<=issue<=terminal<=STOP:raise ValueError('Development target outside sealed years')
            keys.add(key); close(r['y'],observations[s][terminal])
            fold='H1' if issue<HALF else 'H2'
            if onset:
                values=[observations[s][issue+i*HOUR] for i in range(h+2)]
                t=float(r['limit']); first=next((j for j in range(1,h+1) if values[j-1]<=t<min(values[j:j+2])),0)
                latest=next(observations[s][cutoff-j*HOUR] for j in range(4) if cutoff-j*HOUR in observations[s])
                if (terminal+HOUR > (HALF if fold=='H1' else STOP) or list(literal_eval(r['path']))!=values or
                    int(r['onset'])!=first or (r['onset_window']=='True')!=bool(first) or latest>t):
                    raise ValueError('Incident eligibility or label differs')
                r['event']=r['onset_window']
            by[h,'all'].append(r); by[h,fold].append(r)
    count=0
    for r, rows in metrics(by,name):
        m=r['method']; count+=1
        if len(rows)!=int(r['n']):raise ValueError('Panel support mismatch')
        if onset:
            close(r['ap'],ap(rows,m))
            ys=[x['event']=='True' for x in rows]
            if sum(ys)!=int(r['positive_cases']):raise ValueError('Incident count mismatch')
            if r['brier']: close(r['brier'],fmean((float(x[m])-y)**2 for x,y in zip(rows,ys,strict=True)))
        else:
            errors=[float(x[m])-float(x['y']) for x in rows]; mse=fmean(e**2 for e in errors)
            close(r['rmse'],sqrt(mse)); close(r['mae'],fmean(map(abs,errors)))
            close(r['mse_skill'],1-mse/fmean((float(x['regional_pm'])-float(x['y']))**2 for x in rows))
    return dict(predictions=len(keys),metric_rows=count)


def run(record=False):
    start=perf_counter()
    prior=ancestors(); registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    for name,entry in registry.items():
        if name.startswith(tuple(f'v6_{i}_' for i in range(3,10))):
            for path,sha in entry['artifacts_sha256'].items():
                if digest(ROOT/path)!=sha:raise ValueError(f'Predecessor SHA-256 differs for {path}')
                prior['prior_v6_sealed_artifacts_verified']+=1
    seals={}
    for file in sorted(OUT.glob('*.sha256')):
        observed=digest(file.with_suffix('.json'))
        if file.read_text('ascii').strip()!=observed:raise ValueError(f'V7 protocol SHA-256 differs for {file.name}')
        seals[file.stem]=observed
    config,_,identity=confirmation()
    obs,_,sites=monitors()
    results={k.lower():reconcile(k,obs) for k in ('ARCHITECTURE','ONSET')}
    with (OUT/'V70_DAILY_OPTICAL_PREDICTIONS.csv').open(newline='',encoding='utf-8') as stream:
        optical=list(csv.DictReader(stream))
    with (OUT/'V70_DAILY_OPTICAL_RESULTS.csv').open(newline='',encoding='utf-8') as stream:
        for r in csv.DictReader(stream):
            group=[x for x in optical if r['fold']=='all' or (utc(x['issue'])<HALF)==(r['fold']=='H1')]
            if len(group)!=int(r['n']):raise ValueError('Optical support mismatch')
            a,b=[fmean((float(x[k])-float(x['pm25']))**2 for x in group) for k in ('baseline','optical')]
            close(r['base_rmse'],sqrt(a)); close(r['aod_rmse'],sqrt(b)); close(r['skill'],1-b/a)
    result=dict(seconds=perf_counter()-start,protocols=seals,predecessors=prior,metrics=results,optical_days=len(optical),
                monitor_provider_files_verified=sum(r['status']=='VERIFIED' for r in sites),interval_protocol_sha256=identity,
                interval_bundle_sha256=config['bundle_sha256'],independent_targets_read=False)
    if record:write_json(OUT/'V70_VERIFICATION.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    run(parser.parse_args().record)
