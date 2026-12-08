"""Publish an append-only dependency correction for the V8.9 review ZIP."""

from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from .contract import ROOT, digest
from .v71_review import verify_zip
from .v76_ads import atomically
from .v89_review import ARCHIVE
from .v90_ads import OUT, load

CORRECTED = 'AIRQ_ASTRA_V89_INDEPENDENT_REVIEW_PORTABLE.zip'
INSTRUCTIONS = '''
## Portable test environment correction

The pinned requirements include PyArrow, imported by the archived benchmark
code when pytest collects the focused tests. Use Python 3.12, install the
review requirements in a fresh environment, and run from the extracted root.

```powershell
python -m pip install -r requirements-review.txt
$reviewRoot = (Get-Location).Path
$env:PYTHONPATH = $reviewRoot
$reviewTests = Get-Content (Join-Path $reviewRoot FOCUSED_TESTS.json) -Raw | ConvertFrom-Json
python -m pytest -q @reviewTests
python -m V3_EXPORT_PIPELINE.v89_review --numeric
```

On POSIX, set `export PYTHONPATH="$PWD"` and use
`python -m pytest -q $(python -c 'import json; print(" ".join(json.load(open("FOCUSED_TESTS.json"))))')`.
Add the extracted root to `PYTHONPATH` when invoking a Python interpreter
located elsewhere. Original V8.9 evidence and the original ZIP remain sealed.
Only this README, the requirements and their internal manifest entries differ.
'''


def correction(old, target):
    before = verify_zip(old)
    with ZipFile(old) as src, ZipFile(target, 'x', ZIP_DEFLATED, 6) as dst:
        spec = src.read('requirements-review.txt').decode().rstrip() + f'\npyarrow=={version("pyarrow")}\n'
        files = {'README.md':src.read('README.md')+INSTRUCTIONS.encode(),
                 'requirements-review.txt':spec.encode()}
        from hashlib import sha256
        manifest = {}
        for name, expected in before.items():
            payload = files[name] if name in files else src.read(name)
            dst.writestr(name,payload)
            manifest[name] = sha256(payload).hexdigest() if name in files else expected
        dst.writestr('SHA256SUMS.json',json.dumps(manifest,indent=2)+'\n')
    after = verify_zip(target)
    changes = {k for k in before if after[k]!=before[k]}
    if changes!=set(files):
        raise ValueError('Portable correction changed evidence')
    return after, changes


def run():
    start = perf_counter()
    old, published = ROOT/ARCHIVE, ROOT/CORRECTED
    published_receipt = OUT/'V90_REVIEW_PORTABILITY.json'
    v89 = load(ROOT/'experiments/AIRQ_ASTRA_V8_9_RECOVERY_20261207/V89_REVIEW_VERIFICATION.json')
    if digest(old)!=v89['archive_sha256']:
        raise ValueError('V8.9 review archive seal differs')
    if published.exists() and published_receipt.exists():
        result = load(published_receipt)
        if result['sha256']!=digest(published) or len(verify_zip(published))!=result['files']:
            raise ValueError('Portable review receipt differs')
        return result
    with TemporaryDirectory(prefix='a90-review-') as folder:
        home = Path(folder)
        draft = home/'corrected.zip'
        manifest, changes = correction(old,draft)
        extracted = home/'review'
        with ZipFile(draft) as source:
            source.extractall(extracted)
        guard, local = home/'guard', home/'local'
        for directory in (guard,local):
            directory.mkdir()
        (guard/'sitecustomize.py').write_text('''import socket
def deny(*a, **k):
    raise RuntimeError("Network disabled for review")
socket.socket.connect = deny
socket.socket.connect_ex = deny
socket.create_connection = deny
''',encoding='utf-8')
        env = {k:v for k,v in os.environ.items() if not any(x in k.upper() for x in
               ('KEY','TOKEN','SECRET','PROXY','PASSWORD','PYTHONPATH','PYTEST'))}
        env.update(PYTHONPATH=os.pathsep.join((str(guard),str(extracted))),
                   PYTHONNOUSERSITE='1',LOCALAPPDATA=str(local))
        tests = [str(extracted/name) for name in load(extracted/'FOCUSED_TESTS.json')]
        proof = subprocess.run([sys.executable,'-m','pytest','-q',*tests],cwd=home,env=env,
                               capture_output=True,text=True,timeout=90)
        if proof.returncode:
            raise ValueError(proof.stdout[-1800:]+proof.stderr[-900:])
        calculation = subprocess.run([sys.executable,'-m','V3_EXPORT_PIPELINE.v89_review','--numeric'],
                                     cwd=home,env=env,capture_output=True,text=True,timeout=60,check=True)
        if json.loads(calculation.stdout)!=load(extracted/'OFFLINE_NUMERIC_AUDIT.json'):
            raise ValueError('Extracted calculation differs')
        if any(digest(extracted/rel)!=wanted for rel,wanted in manifest.items()):
            raise ValueError('Extracted portable archive differs')
        if published.exists() or draft.stat().st_size>12_000_000 or perf_counter()-start>150:
            raise ValueError('Portable release already exists or test budget exceeded')
        with published.open('xb') as handle:
            handle.write(draft.read_bytes())
    result = dict(name=published.name,sha256=digest(published),original_sha256=digest(old),bytes=published.stat().st_size,
                  files=len(verify_zip(published)),changed=sorted(changes),pyarrow=version('pyarrow'),
                  tests=proof.stdout.strip().splitlines()[-1],network_disabled=True,wall_seconds=perf_counter()-start)
    atomically(published_receipt,result)
    return result


if __name__ == '__main__':
    print(run())
