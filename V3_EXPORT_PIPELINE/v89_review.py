"""Build and verify the compact V8.3–V8.9 research audit archive."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from .contract import ROOT,digest
from .v71_review import verify_zip,write_zip
from .v76_ads import atomically,sealed_scope
from .v82_review import SENSITIVE
from .v84_verify import REGISTRY,table
from .v88_scope import OUT as V88
from .v89_ads import OUT,load

ARCHIVE='AIRQ_ASTRA_V89_INDEPENDENT_REVIEW.zip'


def arithmetic():
    v83=ROOT/'experiments/AIRQ_ASTRA_V8_3_PHASE_AND_SOURCES_20261206'
    v84=ROOT/'experiments/AIRQ_ASTRA_V8_4_PHYSICAL_SOURCES_20261206'
    v85=ROOT/'experiments/AIRQ_ASTRA_V8_5_RECEPTORS_AND_L2_20261206'
    v86=ROOT/'experiments/AIRQ_ASTRA_V8_6_QUALIFICATION_20261207'
    v87=ROOT/'experiments/AIRQ_ASTRA_V8_7_COVERAGE_20261207'
    artifacts={
        'V83_existing_performance_rows':len(table(v83/'V83_PHASE_RECOVERED_METRICS.csv')),
        'V84_archived_mass_comparisons':len(table(v84/'V84_CHENNAI_MASS_CLOSURE.csv')),
        'V85_native_cases':len(table(v85/'V85_NATIVE_OPERATOR_CASES.csv')),
        'V86_native_cases':len(table(v86/'V86_NATIVE_OPERATOR_SUPPORT.csv')),
        'V87_window_rows':len(table(v87/'V87_CHENNAI_96H_INVENTORY.csv')),
        'V88_QA_rows':len(table(V88/'V88_NATIVE_COVERAGE.csv')),
    }
    pressure=table(OUT/'V89_SURFACE_PRESSURE_CLEARANCE.csv')
    full=Counter(r['gas'] for r in pressure if r['status']=='FULL_PRESSURE_DOMAIN')
    counts=Counter(r['date'] for r in pressure if r['status']=='FULL_PRESSURE_DOMAIN' and r['gas']=='NO2')
    verification=load(OUT/'V89_PHYSICAL_QUALIFICATION.json')
    if full!=verification['pressure_domain_screen_only']['full_domain_by_gas'] or counts!=verification['pressure_domain_screen_only']['full_domain_by_date']:
        raise ValueError('Review pressure counts differ')
    cost=table(OUT/'V89_V88_ACQUISITION_EFFICIENCY.csv')
    original=load(V88/'V88_VERIFICATION.json')
    for col,metric in (('requests','source_requests'),('transferred_bytes','received_bytes')):
        if sum(int(r[col]) for r in cost)!=original[metric]:
            raise ValueError('Review transfer-accounting mismatch')
    for row in table(v84/'V84_CHENNAI_MASS_CLOSURE.csv'):
        computed=(float(row['integrated_mol_m2'])-float(row['archived_mol_m2']))/float(row['archived_mol_m2'])
        if abs(computed-float(row['relative_delta']))>1e-12:
            raise ValueError('V8.4 archived mass calculation differs')
    return dict(**artifacts,V89_pressure_cases=len(pressure),V89_full_pressure_by_gas=dict(full),
                V89_full_no2_by_date=dict(counts),reconciled_V88_requests=original['source_requests'],
                recreated_forecast_scores=0)


def catalogue():
    registry=load(REGISTRY)
    included={}
    excluded={}
    paths={}
    for key,record in registry.items():
        if key.startswith(tuple(f'v8_{x}_' for x in range(3,10))) and 'artifacts_sha256' in record:
            for rel,d in record['artifacts_sha256'].items():
                current=ROOT/rel
                if digest(current)!=d:
                    raise ValueError('Sealed predecessor differs: '+rel)
                paths[rel]=current
    for folder in (ROOT/'V3_EXPORT_PIPELINE',ROOT/'s2_earthsearch/airq_s2_earthsearch'):
        for p in folder.glob('*.py'):
            paths[p.relative_to(ROOT).as_posix()]=p
    tests=sorted(p for p in (ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v8*.py') if re.match('test_v8[3-9]_',p.name))
    for p in tests:
        paths[p.relative_to(ROOT).as_posix()]=p
    for name in ('AIRQ_ASTRA_PROJECT_HISTORY.md','V3A_EXPERIMENT_REGISTRY.json','AGENTS.md','pytest.ini'):
        paths[name]=ROOT/name
    for suffix in ('V81_POLLUTANT_PERFORMANCE_MATRIX.csv','V82_POLLUTANT_PERFORMANCE_MATRIX.csv'):
        path=next((ROOT/'experiments').glob(f'*/{suffix}'))
        paths[path.relative_to(ROOT).as_posix()]=path
    for name,p in paths.items():
        if p.suffix not in ('.py','.ps1','.csv','.json','.sha256','.md','.log','.ini') and not name.endswith('_PREDICTIONS.csv.gz'):
            excluded[name]='Binary/provider payload excluded'
        elif p.stat().st_size>8_000_000:
            excluded[name]='Large artifact excluded under the compact archive scope'
        elif p.suffix!='.gz' and SENSITIVE.search(p.read_bytes()):
            excluded[name]='Possible signed URL or credential literal'
        elif re.search(r'(?i)(?:/|_)(?:PRIVATE_VALUES|RESTRICTED_MEASUREMENTS|RAW_PAYLOAD|JOB_HANDLE)(?:/|_|\.)',name):
            excluded[name]='Private payload or provider handle excluded'
        else:
            included[name]=p
    included['README.md']=OUT/'V89_REVIEW_README.md'
    selected=[p.relative_to(ROOT).as_posix() for p in tests]
    if not set(selected)<=included.keys():
        raise ValueError('A required test was removed by the package allowlist')
    return included,excluded,selected


def build():
    start=perf_counter()
    config,_=sealed_scope(OUT/'V89_REVIEW_SCOPE.json')
    paths,excluded,tests=catalogue()
    target=ROOT/ARCHIVE
    if target.exists():
        verified=verify_zip(target)
        receipt=load(OUT/'V89_REVIEW_VERIFICATION.json')
        if digest(target)!=receipt['archive_sha256'] or len(verified)!=receipt['manifested_files']:
            raise ValueError('Existing review archive differs')
        return receipt
    dependencies={}
    for dep in ('numpy','pandas','scipy','scikit-learn','requests','threadpoolctl','rasterio','affine',
                'pyproj','shapely','pytest','matplotlib','PyYAML'):
        dependencies[dep]=version(dep)
    numeric=arithmetic()
    extras={'requirements-review.txt':'\n'.join(f'{k}=={v}' for k,v in dependencies.items())+'\n',
            'EXCLUSIONS.json':json.dumps(excluded,indent=2)+'\n',
            'OFFLINE_NUMERIC_AUDIT.json':json.dumps(numeric,indent=2)+'\n',
            'FOCUSED_TESTS.json':json.dumps(tests,indent=2)+'\n'}
    with TemporaryDirectory(prefix='a89-review-') as name:
        base=Path(name)
        arc=base/'review.zip'
        expected=write_zip(arc,paths,extras)
        if verify_zip(arc)!=expected or arc.stat().st_size>config['max_archive_bytes']:
            raise ValueError('Review ZIP failed budget or internal manifest verification')
        extracted=base/'x'
        with ZipFile(arc) as packed:
            packed.extractall(extracted)
        for rel,wanted in expected.items():
            if digest(extracted/rel)!=wanted:
                raise ValueError('Extracted SHA-256 differs '+rel)
        guard=base/'guard'
        guard.mkdir()
        (guard/'sitecustomize.py').write_text(
            'import socket\ndef deny(*a, **k):\n    raise RuntimeError("Review network disabled")\n'
            'socket.socket.connect = deny\nsocket.socket.connect_ex = deny\nsocket.create_connection = deny\n',encoding='utf-8')
        local=base/'local'
        local.mkdir()
        environment={k:v for k,v in os.environ.items() if not any(n in k.upper() for n in
                     ('TOKEN','KEY','SECRET','PASSWORD','PYTHONPATH','PYTEST','PROXY'))}
        environment.update(PYTHONPATH=str(guard),LOCALAPPDATA=str(local),PYTHONNOUSERSITE='1')
        cmd=[sys.executable,'-m','pytest','-q',*tests]
        result=subprocess.run(cmd,cwd=extracted,env=environment,capture_output=True,text=True,timeout=config['max_focused_test_seconds'])
        if result.returncode:
            raise ValueError(result.stdout[-2000:]+result.stderr[-1000:])
        numeric_result=subprocess.run([sys.executable,'-m','V3_EXPORT_PIPELINE.v89_review','--numeric'],cwd=extracted,
            env=environment,capture_output=True,text=True,timeout=config['max_focused_test_seconds'])
        if numeric_result.returncode or json.loads(numeric_result.stdout)!=numeric:
            raise ValueError('Extracted arithmetic audit differs')
        if perf_counter()-start>config['max_wall_seconds']:
            raise ValueError('Registered review packaging time exceeded')
        with target.open('xb') as output,arc.open('rb') as inp:
            copyfileobj(inp,output)
    if verify_zip(target)!=expected:
        raise ValueError('Published archive differs from the tested ZIP')
    proof=dict(path=target.name,archive_sha256=digest(target),bytes=target.stat().st_size,
               manifested_files=len(expected),zip_members=len(expected)+1,
               extracted_focus_tests=result.stdout.strip().splitlines()[-1],
               numeric_audit=numeric,archive_seconds=perf_counter()-start,excluded_registered_paths=excluded,
               no_network=True)
    atomically(OUT/'V89_REVIEW_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--numeric',action='store_true')
    print(json.dumps(arithmetic() if parser.parse_args().numeric else build()))
