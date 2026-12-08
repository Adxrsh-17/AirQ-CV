"""Assemble the V7.2–V7.8 review evidence and verify an offline extraction."""

import argparse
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

from .contract import ROOT, digest
from .v71_review import verify_zip, write_zip
from .v76_ads import atomically
from .v78_acquisition import OUT, private
from .v78_verify import review_metrics

ARCHIVE='AIRQ_ASTRA_V78_INDEPENDENT_REVIEW.zip'
PHASES=tuple(f'v7_{i}_' for i in range(2,9))
TESTS=tuple(f'V3_EXPORT_PIPELINE/tests/test_{name}.py' for name in (
    'v71_collection','v72_independent_followup','v73_capture_reliability','v73_native_state',
    'v74_collection_analysis','v74_measurement_integrity','v76_data_qualification','v77_qualification','v78_benchmark'))
DEPENDENCIES=('numpy','pandas','scipy','scikit-learn','threadpoolctl','joblib','requests','rasterio','affine',
              'pyproj','shapely','pytest','matplotlib','PyYAML','lightgbm','pyarrow')
COLLECTOR='experiments/AIRQ_ASTRA_V7_1_DELIVERY_AND_REVIEW_20261202/V71_INDIA_PREDICTOR_COLLECTION_PROTOCOL'


def catalogue():
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes())
    picked={}
    exclusions={}
    eligible_extensions={'.py','.ps1','.md','.json','.sha256','.csv'}
    cases='V78_MATCHED_PREDICTIONS.csv.gz'
    for key,entry in registry.items():
        if not key.startswith(PHASES):
            continue
        for name,want in entry['artifacts_sha256'].items():
            path=ROOT/name
            if digest(path)!=want:
                raise ValueError(f'Frozen source artifact changed: {name}')
            if path.suffix not in eligible_extensions and path.name!=cases:
                exclusions[name]='Raw, compressed prior payload, binary or transient process log'
                continue
            picked[name]=path
    # Source-only dependencies let an extracted test run independently of the checkout.
    for path in (ROOT/'V3_EXPORT_PIPELINE').glob('*.py'):
        picked[path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/'s2_earthsearch/airq_s2_earthsearch').glob('*.py'):
        picked['airq_s2_earthsearch/'+path.name]=path
    for p in (*TESTS,'V3A_EXPERIMENT_REGISTRY.json','AIRQ_ASTRA_PROJECT_HISTORY.md','pytest.ini','AGENTS.md',
              COLLECTOR+'.json',COLLECTOR+'.sha256','V3_EXPORT_PIPELINE/deploy_v71_collection.ps1'):
        picked[p]=ROOT/p
    for p in (ROOT/'experiments/AIRQ_ASTRA_V7_1_ARUMBAKKAM_CAPTURE_20261207').glob('V71_COLLECTION_*'):
        if p.suffix in eligible_extensions:
            picked[p.relative_to(ROOT).as_posix()]=p
    picked['README.md']=OUT/'V78_REVIEW_README.md'
    sensitive=re.compile(rb'(?i)(?:[?&](?:sig|X-Amz-Signature|X-Amz-Credential)=|"(?:api_key|access_token|client_secret)"\s*:\s*"[^"<]{12,}")')
    for name,path in tuple(picked.items()):
        if not path.is_file() or 'private' in path.name.lower() and path.suffix not in ('.md','.json','.py'):
            raise ValueError(f'Archive input missing or not shareable: {name}')
        if path.suffix in ('.json','.md','.csv') and sensitive.search(path.read_bytes()):
            exclusions[name]='Potential signed asset URL or sensitive provider field; only aggregate evidence retained'
            del picked[name]
    return picked,exclusions


def build():
    start=perf_counter()
    final=ROOT/ARCHIVE
    if final.exists():
        raise FileExistsError(final)
    picked,exclusions=catalogue()
    extra={
        'requirements-review.txt':'\n'.join(f'{name}=={version(name)}' for name in DEPENDENCIES)+'\n',
        'REVIEW_FOCUSED_TESTS.json':json.dumps(list(TESTS),indent=2)+'\n',
        'REVIEW_EXCLUDED_REGISTERED_PATHS.json':json.dumps(exclusions,indent=2)+'\n',
    }
    with TemporaryDirectory(prefix='review-',dir=private()) as temp:
        root=Path(temp)
        staged=root/'staged.zip'
        expected=write_zip(staged,picked,extra)
        if verify_zip(staged)!=expected:
            raise ValueError('Staged ZIP membership or hashes differ')
        extracted=root/'review'
        local=root/'temp_local'
        local.mkdir()
        guard=root/'offline_guard'
        guard.mkdir()
        # Offline enforcement at Python socket boundaries for extracted test fixtures.
        (guard/'sitecustomize.py').write_text(
            'import socket\n'
            'def deny(*args, **kwargs):\n    raise RuntimeError("Live sockets disabled for review tests")\n'
            'socket.create_connection = deny\nsocket.socket.connect = deny\nsocket.socket.connect_ex = deny\n',
            encoding='utf-8')
        with ZipFile(staged) as package:
            package.extractall(extracted)
        if any(digest(extracted/name)!=want for name,want in expected.items()):
            raise ValueError('Extracted file checksum differs')
        clean={k:v for k,v in os.environ.items() if not any(word in k.upper()
               for word in ('TOKEN','KEY','SECRET','PASSWORD','PYTHONPATH','PYTEST'))}
        clean.update(LOCALAPPDATA=str(local),PYTHONPATH=str(guard),PYTHONNOUSERSITE='1')
        tests=subprocess.run([sys.executable,'-m','pytest','-q',*TESTS],cwd=extracted,env=clean,
                             text=True,capture_output=True,timeout=100)
        if tests.returncode:
            raise ValueError('Extracted tests failed\n'+tests.stdout[-2400:]+tests.stderr[-800:])
        numbers=review_metrics(extracted/OUT.relative_to(ROOT))
        with final.open('xb') as destination, staged.open('rb') as source:
            copyfileobj(source,destination,length=1<<20)
    if verify_zip(final)!=expected:
        raise ValueError('Workspace ZIP differs from the extracted and verified contents')
    proof=dict(archive=final.name,archive_sha256=digest(final),bytes=final.stat().st_size,members=len(expected)+1,
               manifest_sha256_members=len(expected),zip_integrity=True,extraction_verified=True,
               extracted_focused_tests=tests.stdout.strip().splitlines()[-1],
               offline_network_guard=True,numeric_verification=numbers,registered_exclusions=exclusions,
               elapsed_seconds=perf_counter()-start)
    atomically(OUT/'V78_REVIEW_ARCHIVE_VERIFICATION.json',proof)
    print(json.dumps(proof))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    modes=cli.add_mutually_exclusive_group(required=True)
    modes.add_argument('--build',action='store_true')
    modes.add_argument('--audit-zip',type=Path)
    opts=cli.parse_args()
    if opts.build:
        build()
    else:
        manifest=verify_zip(opts.audit_zip)
        print(json.dumps(dict(verified_members=len(manifest),archive_sha256=digest(opts.audit_zip))))
