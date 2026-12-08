"""Build and verify an offline review ZIP without private caches or credentials."""

import argparse
from collections import defaultdict
import csv
from importlib.metadata import version
import gzip
import json
from math import isclose, sqrt
import os
from pathlib import Path
import re
from shutil import copyfileobj
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from .contract import ROOT,digest
from .v71_review import write_zip,verify_zip
from .v76_ads import atomically,sealed_scope
from .v78_acquisition import OUT as V78
from .v78_review import DEPENDENCIES
from .v78_roster import write_csv
from .v79_acquire import OUT as V79
from .v79_verify import verify_rows
from .v80_acquire import OUT as V80
from .v80_close import reconcile,table
from .v81_acquire import OUT as V81
from .v81_verify import independent_scores
from .v82_diagnostics import OUT,PROTOCOL,allowed_sources,data,headroom

ARCHIVE='AIRQ_ASTRA_V82_INDEPENDENT_REVIEW.zip'
FOCUSED=tuple(f'V3_EXPORT_PIPELINE/tests/test_{x}.py' for x in (
    'v78_benchmark','v79_fusion','v80_sources','v81_gases','v82_diagnostics'))
SENSITIVE=re.compile(rb'(?i)(?:[?&](?:sig|X-Amz-Signature|X-Amz-Credential)=|'
                     rb'"(?:api_key|access_token|client_secret|password)"\s*:\s*"[^"<>]{14,}")')


def preds(path):
    with gzip.open(path,'rt',encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def phase_scores():
    panel=table(OUT/'V82_NO2_FRESH_PHASE_PAIRS.csv')
    if not panel:
        raise ValueError('Missing qualified short independent-date diagnostic')
    keys={(r['day'],r['site']) for r in panel}
    if len(keys)!=len(panel):
        raise ValueError('Repeated fresh diagnostic row')
    y=[float(r['y']) for r in panel]
    groups=defaultdict(list)
    for i,row in enumerate(panel):
        groups[row['site']].append(i)
    cent=[y[i]-mean(y[j] for j in ix) for ix in groups.values() for i in ix]
    pooled_var=mean((z-mean(y))**2 for z in y); within_var=mean(z*z for z in cent)
    reference=mean((float(r['mos'])-yy)**2 for r,yy in zip(panel,y,strict=True))
    result=[]
    for method in ('persist_03','persist_06','raw','mos'):
        errors=[float(r[method])-yy for r,yy in zip(panel,y,strict=True)]
        mse=mean(x*x for x in errors)
        deviations=[errors[i]-mean(errors[j] for j in ix) for ix in groups.values() for i in ix]
        result.append(dict(method=method,pairs=len(panel),origins=len({r['day'] for r in panel}),rmse=sqrt(mse),mae=mean(map(abs,errors)),
                           r2=1-mse/pooled_var,temporal=1-mean(x*x for x in deviations)/within_var,skill=1-mse/reference))
    return result


def matrix():
    prior=table(V81/'V81_POLLUTANT_PERFORMANCE_MATRIX.csv')
    for r in phase_scores():
        prior.append(dict(species='NO2',target_kind='French EEA E1a surface hourly',unit='ug m-3',horizon=6,horizon_unit='hours',
                          source='V8.2 1–10 November 2024 clock diagnostic',method=r['method'],evidence_status='DESCRIPTIVE_NO_FIT',
                          observations=r['pairs'],origins=r['origins'],MAE=r['mae'],RMSE=r['rmse'],pooled_R2=r['r2'],temporal_anomaly_R2=r['temporal'],
                          comparator='mos',relative_MSE_skill=r['skill'],skill_simultaneous_lo='',skill_simultaneous_hi='',
                          physical_predictors='Hour-ending recent history and CAMS station forecasts',blockers='Only ten dates, operational vintage unverified',
                          next_opportunity='Phase-matched causal reference on longer untouched chronological cohorts'))
    write_csv(OUT/'V82_POLLUTANT_PERFORMANCE_MATRIX.csv',prior)


def verify_numeric():
    records=preds(V79/'V79_MATCHED_PREDICTIONS.csv.gz')
    baseline=table(V79/'V79_REGIME_FUSION_RESULTS.csv'); geography=table(V79/'V79_GEOGRAPHIC_GENERALIZATION.csv')
    for fold in ('spring','autumn'):
        for zone in ('all','north','south'):
            pair=[r for r in records if r['fold']==fold and r['fit_zone']==zone]
            scores=[r for r in baseline+geography if r['fold']==fold and r.get('fit_zone','all')==zone]
            verify_rows(pair,scores)
    v80a=table(V80/'V80_MATCHED_PILOT.csv'); v80b=table(V80/'V80_SURFACE_PILOT_METRICS.csv')
    reconcile(v80a,v80b)
    v81a=table(V81/'V81_METRICS.csv'); v81b=table(V81/'V81_GEOGRAPHY.csv'); intervals=table(V81/'V81_PAIRED_UNCERTAINTY.csv')
    v81plan,_=sealed_scope(V81/'V81_ACQUISITION_PROTOCOL.json')
    independent_scores(preds(V81/'V81_MATCHED_PREDICTIONS.csv.gz'),v81a,v81b,intervals,v81plan)
    originals={(r['version'],r['pollutant'],r['fold'],int(r['lead'])):r for r in table(OUT/'V82_ERROR_DECOMPOSITION.csv')}
    config,_=sealed_scope(PROTOCOL)
    panels,_=data(config,allowed_sources())
    with threadpool_limits(limits=2):
        for key,rows in panels.items():
            computed=headroom(rows)
            for name in ('mse','case_oracle_mse_skill','additional_date_fraction','interaction_and_noise_fraction'):
                if not isclose(computed[name],float(originals[key][name]),abs_tol=1e-9):
                    raise ValueError('Independent arithmetic check of diagnostic rows differs')
    supplied={r['method']:float(r['RMSE']) for r in table(OUT/'V82_NO2_FRESH_PHASE_SCORES.csv')}
    for r in phase_scores():
        if not isclose(r['rmse'],supplied[r['method']],abs_tol=1e-9):
            raise ValueError('Fresh phase diagnostic differs')
    ss=defaultdict(lambda:[0.,0.])
    for r in table(OUT/'V82_LATENCY_DAILY_ERRORS.csv'):
        key=r['version'],r['pollutant'],r['fold']
        ss[key][0]+=float(r['squared_error_06']); ss[key][1]+=float(r['squared_error_03'])
    checks=table(OUT/'V82_LATENCY_SENSITIVITY.csv')
    for r in checks:
        a,b=ss[r['version'],r['pollutant'],r['fold']]
        if not isclose(1-b/a,float(r['point']),abs_tol=1e-9) or not float(r['lower'])<=float(r['point'])<=float(r['upper']):
            raise ValueError('Latency skill check differs')
    return dict(v79_metrics=len(baseline)+len(geography),v80_metrics=len(v80b),v81_metrics=len(v81a)+len(v81b),
                v81_paired_skill_points=len(intervals),v82_decomposition_rows=len(originals),v82_latency_skill_points=len(checks),
                v82_fresh_prediction_metrics=len(supplied),no_fits_or_resamples=True)


def catalogue():
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    catalogue={}; excluded={}
    named_gzip={f'V{i}_MATCHED_PREDICTIONS.csv.gz' for i in (78,79,81)}
    selected=('.py','.csv','.json','.md','.ps1','.sha256')
    for key,entry in registry.items():
        if not key.startswith(('v7_9_','v8_0_','v8_1_','v8_2_predictability')):
            continue
        for path,want in entry['artifacts_sha256'].items():
            item=ROOT/path
            if digest(item)!=want:
                raise ValueError('Existing registered file differs: '+path)
            if item.suffix in selected or item.name in named_gzip:
                catalogue[path]=item
            else:
                excluded[path]='Transient logs and unavailable underlying or redundant payloads'
    for name in ('V78_MATCHED_PREDICTIONS.csv.gz','V78_BENCHMARK_PROTOCOL.json','V78_BENCHMARK_PROTOCOL.sha256'):
        path=V78/name; catalogue[path.relative_to(ROOT).as_posix()]=path
    for path in sorted((ROOT/'V3_EXPORT_PIPELINE').glob('*.py')):
        catalogue[path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/'s2_earthsearch/airq_s2_earthsearch').glob('*.py'):
        catalogue['airq_s2_earthsearch/'+path.name]=path
    for filename in ('AIRQ_ASTRA_PROJECT_HISTORY.md','V3A_EXPERIMENT_REGISTRY.json','AGENTS.md','pytest.ini',*FOCUSED):
        catalogue[filename]=ROOT/filename
    catalogue['README.md']=OUT/'V82_REVIEW_README.md'
    for path,item in list(catalogue.items()):
        if item.suffix in selected and SENSITIVE.search(item.read_bytes()):
            excluded[path]='Potential credential or signed URL pattern; kept outside archive'
            del catalogue[path]
    return catalogue,excluded


def build():
    start=perf_counter(); config,_=sealed_scope(PROTOCOL)
    files,excluded=catalogue(); final=ROOT/ARCHIVE
    if final.exists():
        raise FileExistsError(final)
    extras={'requirements-review.txt':'\n'.join(f'{n}=={version(n)}' for n in DEPENDENCIES)+'\n',
            'REVIEW_EXCLUDED_REGISTERED_PATHS.json':json.dumps(excluded,indent=2)+'\n',
            'REVIEW_FOCUSED_TESTS.json':json.dumps(FOCUSED,indent=2)+'\n'}
    with TemporaryDirectory(prefix='aq82-review-') as name:
        base=Path(name); staged=base/'bundle.zip'; extracted=base/'extracted'
        expected=write_zip(staged,files,extras)
        if staged.stat().st_size>config['budgets']['max_retained_archive_bytes'] or verify_zip(staged)!=expected:
            raise ValueError('Archive exceeds its budget or failed integrity checks')
        with ZipFile(staged) as archive:
            archive.extractall(extracted)
        if any(digest(extracted/p)!=h for p,h in expected.items()):
            raise ValueError('Extracted file checksums differ')
        guard=base/'guard'; guard.mkdir(); local=base/'local'; local.mkdir()
        (guard/'sitecustomize.py').write_text('import socket\ndef deny(*args, **kwargs):\n    raise RuntimeError("Network disabled in review")\nsocket.socket.connect = deny\nsocket.socket.connect_ex = deny\nsocket.create_connection = deny\n','utf-8')
        clean={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('TOKEN','KEY','SECRET','PASSWORD','PYTHONPATH','PYTEST','PROXY'))}
        clean.update(LOCALAPPDATA=str(local),PYTHONPATH=str(guard),PYTHONNOUSERSITE='1')
        timeout=config['budgets']['archive_test_wall_seconds']
        args=[sys.executable,'-m','pytest','-q',*FOCUSED]
        tests=subprocess.run(args,cwd=extracted,env=clean,text=True,capture_output=True,timeout=timeout)
        if tests.returncode:
            raise ValueError('Offline extracted tests failed\n'+tests.stdout[-2300:]+tests.stderr[-800:])
        child=subprocess.run([sys.executable,'-m','V3_EXPORT_PIPELINE.v82_review','--numeric'],cwd=extracted,env=clean,
                             text=True,capture_output=True,timeout=timeout)
        if child.returncode:
            raise ValueError('Extracted numerical verification failed\n'+child.stderr[-2300:])
        if perf_counter()-start>config['budgets']['review_build_wall_seconds']:
            raise ValueError('Archive build exceeded its wall budget')
        with final.open('xb') as a,staged.open('rb') as b:
            copyfileobj(b,a,1<<20)
    if verify_zip(final)!=expected:
        raise ValueError('Published ZIP differs from verified copy')
    result=dict(archive=final.name,archive_sha256=digest(final),bytes=final.stat().st_size,members=len(expected)+1,
                manifested_files=len(expected),extracted_tests=tests.stdout.strip().splitlines()[-1],
                numeric=json.loads(child.stdout),duration_seconds=perf_counter()-start,offline=True,exclusions=excluded)
    atomically(OUT/'V82_REVIEW_VERIFICATION.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='exclusions'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--numeric',action='store_true'); parser.add_argument('--matrix',action='store_true')
    args=parser.parse_args()
    if args.numeric:
        print(json.dumps(verify_numeric()))
    elif args.matrix:
        matrix()
    else:
        build()
