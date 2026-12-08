"""Repair the review package dependency without altering the predecessor archive."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

from .contract import ROOT, digest
from .v6_surface_pilot import write_json
from .v68_inputs import OUT


def verify(archive):
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        files=json.loads(z.read('SHA256SUMS.json'))
        assert set(z.namelist())==files.keys()|{'SHA256SUMS.json'}
        for n,h in files.items():
            assert not Path(n).is_absolute() and '..' not in Path(n).parts and sha256(z.read(n)).hexdigest()==h
        return files


def run():
    start=perf_counter(); original=ROOT/'AIRQ_ASTRA_V67_INDEPENDENT_REVIEW.zip'; pinned=digest(original); previous=verify(original)
    corrected=ROOT/'AIRQ_ASTRA_V67_INDEPENDENT_REVIEW_CORRECTED.zip'
    package=ROOT/'s2_earthsearch/airq_s2_earthsearch'
    additions={f'airq_s2_earthsearch/{p.name}':p.read_bytes() for p in package.glob('*.py')}
    additions['review_dependency_correction.md']=(
        '# Focused test dependency correction\n\n'
        'Run `python -m pytest -q V3_EXPORT_PIPELINE/tests` from the extracted root. '
        'The original files are kept byte for byte. This release adds the workspace Sentinel-2 Earth Search package at the Python import root. '
        'It does not add protected inputs or change scientific results.\n').encode()
    assert not previous.keys() & additions.keys()
    with TemporaryDirectory(prefix='airq-v68-review-') as folder:
        candidate=Path(folder)/'candidate.zip'
        with ZipFile(original) as source, ZipFile(candidate,'x',ZIP_DEFLATED,8) as dest:
            for n in previous: dest.writestr(n,source.read(n))
            for n,b in sorted(additions.items()): dest.writestr(n,b)
            manifest=dict(previous,**{n:sha256(b).hexdigest() for n,b in additions.items()})
            dest.writestr('SHA256SUMS.json',json.dumps(manifest,indent=2)+'\n')
        verify(candidate); path=Path(folder)/'extracted'
        with ZipFile(candidate) as z: z.extractall(path)
        command=('from pathlib import Path; import airq_s2_earthsearch as s; '
                 'assert Path(s.__file__).resolve().is_relative_to(Path.cwd()); '
                 'import pytest; raise SystemExit(pytest.main(["-q","V3_EXPORT_PIPELINE/tests"]))')
        proc=subprocess.run([sys.executable,'-c',command],cwd=path,text=True,capture_output=True,timeout=90)
        if proc.returncode:
            raise ValueError('Extracted archive test failed\n'+proc.stdout[-2200:]+'\n'+proc.stderr[-500:])
        with corrected.open('xb') as out: out.write(candidate.read_bytes())
    assert digest(original)==pinned and verify(corrected)==manifest
    result=dict(prior_zip_sha=pinned,original_members_preserved=len(previous),members=len(manifest)+1,corrected_sha=digest(corrected),
                bytes=corrected.stat().st_size,tests=proc.stdout.strip().splitlines()[-1],elapsed=perf_counter()-start)
    write_json(OUT/'V68_REVIEW_ARCHIVE_VERIFICATION.json',result); print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
