"""Apply the documented V9.3 import fix and verify an isolated extraction."""

from importlib.metadata import distribution
import json
import os
from pathlib import Path
from shutil import copy2
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from packaging.requirements import Requirement

from .contract import ROOT, digest
from .v71_review import verify_zip
from .v76_ads import atomically
from .v84_verify import REGISTRY
from .v90_ads import load
from .v93_review import ARCHIVE
from .v93_verify import PHASE

OUT = ROOT / "experiments/AIRQ_ASTRA_V9_5_EXTERNAL_READINESS_20261208"
PORTABLE = ROOT / "AIRQ_ASTRA_V93_INDEPENDENT_REVIEW_PORTABLE_V95.zip"

GUARD = """import runpy, socket, sys
def blocked(*args, **kwargs):
    raise RuntimeError('Offline review')
socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
module, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_module(module, run_name='__main__', alter_sys=True)
"""


def corrected_readme(original):
    old_windows = "$env:PYTHONPATH = $reviewRoot"
    old_posix = 'export PYTHONPATH="$PWD"'
    if original.count(old_windows) != 1 or original.count(old_posix) != 1:
        raise ValueError("Original portable instructions differ")
    return (
        "# V9.5 portable correction\n\n"
        "The requirements and scientific members are unchanged from V9.3. "
        "The import instructions below include both directories required by the extraction.\n\n"
        + original.replace(old_windows,
            "$env:PYTHONPATH = $reviewRoot + [IO.Path]::PathSeparator + (Join-Path $reviewRoot 's2_earthsearch')")
        .replace(old_posix, 'export PYTHONPATH="$PWD:$PWD/s2_earthsearch"')
    )


def seed_dependencies(requirements, site):
    pending = [Requirement(line) for line in requirements.splitlines() if line.strip()]
    seeded = {}
    for req in pending:
        if req.marker and not req.marker.evaluate():
            continue
        dep = distribution(req.name)
        if dep.version not in req.specifier:
            raise ValueError(f"The cached distribution {req.name} fails its version constraint")
        if dep.name in seeded:
            continue
        source = Path(dep.locate_file("")).resolve()
        for name in dep.files or ():
            path = Path(dep.locate_file(name)).resolve()
            if not path.is_relative_to(source) or not path.is_file() or path.suffix in (".pyc", ".pth"):
                continue
            destination = site / path.relative_to(source)
            destination.parent.mkdir(exist_ok=True, parents=True)
            copy2(path, destination)
        seeded[dep.name] = dep.version
        pending.extend(Requirement(line) for line in dep.requires or ())
    return seeded


def build():
    old = ROOT / ARCHIVE
    expected_hash = load(REGISTRY)[PHASE + "_review"]["sha256"]
    if digest(old) != expected_hash or PORTABLE.exists():
        raise ValueError("Original seal mismatch or the correction was already published")
    original_hashes = verify_zip(old)
    with TemporaryDirectory(prefix="airq-v95-portable-") as work:
        temp = Path(work)
        candidate = temp / "portable.zip"
        with ZipFile(old) as before, ZipFile(candidate, "w", ZIP_DEFLATED) as after:
            import hashlib
            corrected = corrected_readme(before.read("README.md").decode("utf-8")).encode()
            expected = dict(original_hashes, **{"README.md": hashlib.sha256(corrected).hexdigest()})
            for member in expected:
                after.writestr(member, corrected if member == "README.md" else before.read(member))
            after.writestr("SHA256SUMS.json", json.dumps(expected, indent=2) + "\n")
        if verify_zip(candidate) != expected:
            raise ValueError("Corrected archive differs from manifest")
        extract = temp / "extract"
        private = temp / "private"
        private.mkdir()
        with ZipFile(candidate) as archive:
            archive.extractall(extract)
        reqs = (extract / "requirements-review.txt").read_text(encoding="utf-8")
        if not any(line.startswith("pyarrow==") for line in reqs.splitlines()):
            raise ValueError("The original PyArrow pin is absent")
        safe_vars = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "SYSTEMDRIVE"}
        env = {key: value for key, value in os.environ.items() if key.upper() in safe_vars}
        env.update(LOCALAPPDATA=str(private), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   PIP_NO_INDEX="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
        clean = temp / "venv"
        subprocess.run([sys.executable, "-I", "-m", "venv", str(clean)], cwd=temp, env=env, check=True, timeout=90)
        python = clean / "Scripts/python.exe" if sys.platform == "win32" else clean / "bin/python"
        site = Path(subprocess.check_output(
            [python, "-I", "-c", "import sysconfig;print(sysconfig.get_path('purelib'))"],
            cwd=temp, env=env, text=True, timeout=20).strip())
        if not site.is_relative_to(clean):
            raise ValueError("Dependency staging escaped from the fresh environment")
        versions = seed_dependencies(reqs, site)
        deps = subprocess.check_output([python, "-I", "-m", "pip", "check"], cwd=temp, env=env, text=True, timeout=45)
        env["PYTHONPATH"] = os.pathsep.join((str(extract), str(extract / "s2_earthsearch")))
        import_probe = (
            "import json, sys, pyarrow, V3_EXPORT_PIPELINE.contract, airq_s2_earthsearch.pipeline;"
            "print(json.dumps([sys.prefix, pyarrow.__version__, V3_EXPORT_PIPELINE.contract.__file__, "
            "airq_s2_earthsearch.pipeline.__file__]))"
        )
        imports = json.loads(subprocess.check_output([python, "-c", import_probe], cwd=temp, env=env, text=True, timeout=30))
        if Path(imports[0]) != clean or any(not Path(p).is_relative_to(extract) for p in imports[2:]):
            raise ValueError("An import came from outside the clean extraction")
        runner = temp / "offline.py"
        runner.write_text(GUARD, encoding="utf-8")
        tests = load(extract / "FOCUSED_TESTS.json")
        test = subprocess.run([python, runner, "pytest", "-q", *[extract / p for p in tests]],
                              cwd=temp, env=env, text=True, capture_output=True, timeout=120)
        if test.returncode:
            raise ValueError(test.stdout[-3000:] + test.stderr[-1200:])
        if digest(old) != expected_hash:
            raise ValueError("The original review archive changed")
        copy2(candidate, PORTABLE)
    if verify_zip(PORTABLE) != expected:
        raise ValueError("Published portable correction differs")
    receipt = {
        "original_sha256": expected_hash, "portable_sha256": digest(PORTABLE), "bytes": PORTABLE.stat().st_size,
        "verified_content_members": len(expected), "only_replaced_content_member": "README.md",
        "pyarrow_pin": imports[1], "requirements_unchanged": True, "focused_tests": test.stdout.strip().splitlines()[-1],
        "fresh_venv_offline_cached_distributions": len(versions), "dependency_check": deps.strip(),
        "working_directory_outside_extraction": True,
        "archive_import_roots": [".", "s2_earthsearch"], "socket_guard": True, "models_fitted_or_scored": 0,
    }
    atomically(OUT / "V95_PORTABLE_VERIFICATION.json", receipt)
    return receipt


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
