"""Reconcile the failed V8.8 gate and measure useful evidence per source cost."""

from collections import defaultdict
import re

from .v76_ads import atomically
from .v78_roster import write_csv
from .v84_verify import table
from .v88_scope import OUT as V88
from .v89_ads import OUT,load


def overlap_bytes(ranges):
    """Size of repeated successful transfers across all byte intervals of one object."""
    last=-1
    duplicates=0
    for a,b in sorted(ranges):
        if b<a:
            raise ValueError('Invalid received byte interval')
        duplicates+=max(0,min(last,b)-a+1)
        last=max(last,b)
    return duplicates


def run():
    ledgers=sorted(V88.glob('*_RANGE_LEDGER.json'))
    rows=defaultdict(list)
    for path in ledgers:
        label=path.stem.removeprefix('V88_').removesuffix('_RANGE_LEDGER')
        rows[label].extend(load(path))
    rows['NO2_28289'].extend(load(V88/'V88_KERNEL_RECOVERY_LEDGER.json'))
    rows['ADS'].extend(load(V88/'V88_ADS_LEDGER.json'))
    operator=table(V88/'V88_NATIVE_KERNEL_SUPPORT.csv')
    coverage=table(V88/'V88_NATIVE_ORIGIN_SUPPORT.csv')
    evidence=[]
    for label,records in rows.items():
        gas,_,orbit=label.partition('_')
        scene=next((r for r in coverage if r['gas']==gas and r['orbit']==orbit),None)
        sample=[r for r in operator if r['gas']==gas and scene and r['day']==scene['day']]
        n=sum(r['native_kernel_supported']=='True' for r in sample)
        bytes_=sum(r['bytes'] or 0 for r in records)
        accepted=[]
        for row in records:
            if row['status']==206 and row['error'] is None:
                m=re.search(r'_(\d+)_(\d+)(?:_retry)?$',row['purpose'])
                if not m:
                    raise ValueError('Exact original range lacks a byte identity')
                a,b=map(int,m.groups())
                if row['bytes']!=b-a+1:
                    raise ValueError('Successful range bytes differ')
                accepted.append((a,b))
        evidence.append(dict(source='ECMWF_ADS' if label=='ADS' else 'MEEO_ORIGINAL_OFFL',scope=label,requests=len(records),
            transferred_bytes=bytes_,qa_pixels=int(scene['qa_admitted']) if scene else 0,verified_kernel_pixels=n,
            qualified_origins=0,verified_kernels_per_request=n/len(records),
            verified_kernels_per_decimal_mb=n/(bytes_/1e6) if bytes_ else None,
            qualified_origins_per_request=0.,qualified_origins_per_decimal_mb=0.,
            duplicate_successful_range_bytes=overlap_bytes(accepted),failed_attempts=sum(bool(r.get('error')) for r in records),
            http_requests_excluding_head=sum(r['method']!='HEAD' for r in records)))
    write_csv(OUT/'V89_V88_ACQUISITION_EFFICIENCY.csv',evidence)
    verified=load(V88/'V88_VERIFICATION.json')
    total=lambda key:sum(row[key] for row in evidence)
    if total('requests')!=verified['source_requests'] or total('transferred_bytes')!=verified['received_bytes']:
        raise ValueError('V8.8 acquisitions did not reconcile')
    sources={}
    for key in ('ECMWF_ADS','MEEO_ORIGINAL_OFFL'):
        es=[x for x in evidence if x['source']==key]
        a=sum(r['requests'] for r in es)
        b=sum(r['transferred_bytes'] for r in es)
        k=sum(r['verified_kernel_pixels'] for r in es)
        sources[key]=dict(requests=a,transferred_bytes=b,verified_native_kernels=k,
                         kernels_per_request=k/a,kernels_per_decimal_mb=k/(b/1e6),
                         qualified_forecast_origins=0)
    rejected=[row for row in evidence if row['scope']!='ADS' and row['qa_pixels']<3]
    proof=dict(by_source=sources,requests=total('requests'),bytes=total('transferred_bytes'),
               verified_qa_values=total('qa_pixels'),native_kernel_cases=total('verified_kernel_pixels'),
               duplicate_successful_range_bytes=total('duplicate_successful_range_bytes'),
               bytes_spent_on_below_qa_threshold_scenes=sum(r['transferred_bytes'] for r in rejected),
               newly_qualified_forecast_origins=0,successful_surface_jobs=0,concentration_arrays_read=0)
    atomically(OUT/'V89_V88_COST_VERIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(run())
