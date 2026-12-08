"""Publish a checked offline review package for V9.0–V9.3."""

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
from .v84_verify import REGISTRY
from .v90_ads import load
from .v93_forecast import OUT,RULES
from .v93_verify import PHASE

ARCHIVE='AIRQ_ASTRA_V93_INDEPENDENT_REVIEW.zip'
DEPS=('numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl','requests','rasterio','affine',
      'pyproj','shapely','pytest','matplotlib','PyYAML','pyarrow')


def files_for_review():
    registry=load(REGISTRY)
    admitted={k:r for k,r in registry.items() if re.match(r'^v9_[0-3]_',k) and 'artifacts_sha256' in r}
    if len(admitted)!=4 or PHASE not in admitted:
        raise ValueError('V9.0–V9.3 experiment seals are incomplete')
    wanted={}
    excluded={}
    for record in admitted.values():
        d=ROOT/record['directory']
        manifest=next(d.glob('V9?_ARTIFACT_MANIFEST.json'))
        if digest(manifest)!=record['manifest_sha256']:
            raise ValueError('Phase manifest differs')
        wanted[manifest.relative_to(ROOT).as_posix()]=manifest
        for path,sha in record['artifacts_sha256'].items():
            item=ROOT/path
            if digest(item)!=sha:
                raise ValueError('Phase artifact seal differs '+path)
            if item.suffix.lower() not in ('.csv','.json','.md','.log','.py','.ps1','.sha256','.ini'):
                excluded[path]='Excluded binary, original ZIP or provider artifact'
            else:
                wanted[path]=item
    relevant_tests=sorted((ROOT/'V3_EXPORT_PIPELINE/tests').glob('test_v9*.py'))
    relevant_tests=[p for p in relevant_tests if re.fullmatch(r'test_v9[0-3]_.+\.py',p.name)]
    for path in [*relevant_tests,*(ROOT/'V3_EXPORT_PIPELINE').glob('*.py'),
                 *(ROOT/'s2_earthsearch/airq_s2_earthsearch').glob('*.py'),
                 ROOT/'pytest.ini', ROOT/'AIRQ_ASTRA_PROJECT_HISTORY.md']:
        wanted[path.relative_to(ROOT).as_posix()]=path
    for rel,path in list(wanted.items()):
        if re.search(r'(?i)(?:^|/)(?:\.env|\.cdsapirc|credentials|secrets|raw|protected|values)(?:/|\.|$)',rel):
            raise ValueError('Nonpublic path selected for review')
        if SENSITIVE.search(path.read_bytes()):
            excluded[rel]='Excluded potential signed URL or secret by literal scan'
            del wanted[rel]
    wanted['README.md']=OUT/'V93_REVIEW_README.md'
    tests=[p.relative_to(ROOT).as_posix() for p in relevant_tests]
    if not tests or any(t not in wanted for t in tests):
        raise ValueError('An extracted verification test is absent')
    extras={
        'REVIEW_PHASE_REGISTRY.json':json.dumps(admitted,indent=2)+'\n',
        'EXCLUSIONS.json':json.dumps(excluded,indent=2)+'\n',
        'FOCUSED_TESTS.json':json.dumps(tests,indent=2)+'\n',
        'requirements-review.txt':''.join(f'{name}=={version(name)}\n' for name in DEPS)}
    return wanted,extras,tests,excluded


def build():
    start=perf_counter()
    study,_=sealed_scope(RULES)
    target=ROOT/ARCHIVE
    verification=OUT/'V93_REVIEW_VERIFICATION.json'
    if target.exists():
        previous=load(verification)
        if digest(target)!=previous['archive_sha256'] or len(verify_zip(target))!=previous['files_sha256']:
            raise ValueError('Published archive differs')
        return previous
    wanted,extras,tests,excluded=files_for_review()
    with TemporaryDirectory(prefix='airq-v93-review-') as folder:
        root=Path(folder)
        candidate=root/'review.zip'
        expected=write_zip(candidate,wanted,extras)
        if verify_zip(candidate)!=expected or candidate.stat().st_size>study['budget']['package_bytes']:
            raise ValueError('Archive content or byte ceiling differs')
        clean=root/'extract'
        with ZipFile(candidate) as pack:
            pack.extractall(clean)
        if any(digest(clean/relative)!=sha for relative,sha in expected.items()):
            raise ValueError('Extracted package fails SHA-256')
        guard=root/'guard'
        private=root/'private'
        guard.mkdir()
        private.mkdir()
        (guard/'sitecustomize.py').write_text(
            'import socket\ndef blocked(*args, **kwargs):\n    raise RuntimeError("Offline review")\n'
            'socket.socket.connect = blocked\nsocket.socket.connect_ex = blocked\nsocket.create_connection = blocked\n',
            encoding='utf-8')
        env={k:v for k,v in os.environ.items() if not any(n in k.upper() for n in
             ('KEY','TOKEN','SECRET','PASSWORD','PROXY','PYTHONPATH','PYTEST'))}
        env.update(PYTHONPATH=os.pathsep.join((str(guard),str(clean))),PYTHONNOUSERSITE='1',LOCALAPPDATA=str(private))
        test=subprocess.run([sys.executable,'-m','pytest','-q',*[str(clean/rel) for rel in tests]],
                            cwd=root,env=env,capture_output=True,text=True,timeout=study['budget']['extracted_test_seconds'])
        if test.returncode:
            raise ValueError(test.stdout[-2200:]+test.stderr[-1200:])
        audited=subprocess.run([sys.executable,'-m','V3_EXPORT_PIPELINE.v93_verify','numerics'],cwd=root,
                                env=env,capture_output=True,text=True,timeout=60,check=True)
        fresh=json.loads(audited.stdout)
        if fresh['v93']!=load(OUT/'V93_VERIFICATION.json')['scientific_verification']:
            raise ValueError('Extracted numeric proof differs')
        with target.open('xb') as output,candidate.open('rb') as inp:
            copyfileobj(inp,output)
    if verify_zip(target)!=expected:
        raise ValueError('Published archive differs from tested archive')
    result=dict(archive=ARCHIVE,archive_sha256=digest(target),bytes=target.stat().st_size,files_sha256=len(expected),
                zip_members=len(expected)+1,extracted_tests=test.stdout.strip().splitlines()[-1],
                numeric_checks=fresh,offline_network_guard=True,excluded_phase_paths=excluded,
                wall_seconds=perf_counter()-start,pyarrow=version('pyarrow'))
    atomically(verification,result)
    registry=load(REGISTRY)
    registry[PHASE+'_review']=dict(status='VERIFIED_OFFLINE_REVIEW',archive=ARCHIVE,sha256=result['archive_sha256'],
        receipt=verification.relative_to(ROOT).as_posix(),receipt_sha256=digest(verification))
    atomically(REGISTRY,registry)
    return result


if __name__=='__main__':
    print(build())
