"""Profile the complete sealed forecast bundle on target-free synthetic inputs."""

from dataclasses import replace
from datetime import timedelta
import sys
from time import perf_counter
import tracemalloc

import numpy as np
from threadpoolctl import threadpool_limits

from .contract import ROOT, digest
from .final_confirmation import primary_result
from .final_forecast import OUT, open_bundle, open_issue
from .v3e_source import save


def peak_process_bytes():
    if sys.platform=="win32":
        import ctypes
        from ctypes import wintypes
        fields=("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage","QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")
        class Counters(ctypes.Structure):
            _fields_=[("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD)]+[(name,ctypes.c_size_t) for name in fields]
        counters=Counters()
        counters.cb=ctypes.sizeof(counters)
        current=ctypes.windll.kernel32.GetCurrentProcess
        current.restype=wintypes.HANDLE
        query=ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        return int(counters.PeakWorkingSetSize) if query(current(),ctypes.byref(counters),counters.cb) else None
    import resource
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform=="darwin" else value*1024)


def main():
    started=perf_counter()
    folder=OUT/"bundle"
    model,bundle=open_bundle(folder)
    issue,meta=open_issue(OUT/"synthetic_issue",bundle)
    if meta["source_mode"]!="synthetic" or bundle["protocol_sha256"]!=digest(ROOT/model.config["independent_protocol"]):
        raise ValueError("Verification requires the sealed synthetic fixture and protocol")
    load_seconds=perf_counter()-started
    with threadpool_limits(limits=2):
        expected=model.predict(issue,controls=True)
        compare,other=open_bundle(folder)
        np.testing.assert_array_equal(compare.predict(issue,controls=True)["prediction"],expected["prediction"])
        timings={}
        for controls in (False,True):
            duration=[]
            for _ in range(24):
                start=perf_counter()
                result=model.predict(issue,controls=controls)
                duration.append(perf_counter()-start)
            for name in result:
                np.testing.assert_array_equal(result[name],expected[name])
            timings["with_controls" if controls else "selected_only"]=dict(
                median_ms=float(np.median(duration)*1000),p95_ms=float(np.quantile(duration,.95)*1000),repeats=len(duration))
        tracemalloc.start()
        model.predict(issue,controls=True)
        _,trace=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        missing_weather=replace(issue,weather=None,weather_end=None,weather_released=None)
        missing_all=replace(missing_weather,history=np.full_like(issue.history,np.nan),
                            ages=np.full_like(issue.ages,-1),released=np.full_like(issue.released,-1))
        gaps={}
        domain=model.arrays["domain"]
        for name,state in (("gas_and_weather_absent",missing_all),("weather_absent",missing_weather)):
            data=model.predict(state)
            assert np.isfinite(data["prediction"][...,domain]).all()
            assert not np.isfinite(data["prediction"][...,~domain]).any()
            if name=="gas_and_weather_absent":
                np.testing.assert_array_equal(data["prediction"],expected["controls_b0_b1_b2"][0])
            gaps[name]=dict(finite_cells=int(np.isfinite(data["prediction"]).sum()),
                            method_counts={str(m):int((data["method_code"]==m).sum()) for m in (0,2,3)})
        expired=replace(issue,weather_end=issue.weather_end+timedelta(days=5))
        rejected=False
        try:
            model.predict(expired)
        except ValueError:
            rejected=True
        if not rejected:
            raise ValueError("Forecast accepted an ineligible weather interval")
    # Readiness of the independent test statistic is checked on synthetic losses only.
    indices=np.arange(96,dtype=np.int64)
    equality=primary_result(np.ones(96),np.ones(96),indices,120,identical_predictions=True)
    incomplete=primary_result(np.ones(95),np.ones(95),indices[:-1],120,identical_predictions=True)
    assert equality["status"]=="EQUALITY" and incomplete["status"]=="INCONCLUSIVE"
    replay=dict(status="PASSED",scope="synthetic_target_free",package_bytes=sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
                snapshot_bytes=sum(p.stat().st_size for p in (OUT/"synthetic_issue").iterdir() if p.is_file()),
                bundle_receipt_sha256=digest(folder/"bundle.json"),fixture_sha256=digest(OUT/"synthetic_issue/issue.json"),
                python=sys.version.split()[0],numpy=np.__version__,cpu_threads=2,load_seconds=load_seconds,timing=timings,
                peak_process_working_set_bytes=peak_process_bytes(),traced_inference_peak_bytes=trace,
                weather_window_rejected=rejected,identical_reload=other==bundle,missingness=gaps,
                signed_predictions=int((expected["prediction"]<0).sum()),target_access=False,independent_evaluation=False,
                independent_gate="Requires explicit data access, a sealed unseen archive and auditable issue inputs.")
    save(OUT/"profile.json",replay)
    print("Target-free inference, numeric reload, missingness, timing and confirmation math verified.",flush=True)


if __name__=="__main__":
    main()
