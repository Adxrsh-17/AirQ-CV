"""Measure native HDF5 compressed-chunk floors from caches only."""

from datetime import datetime
from itertools import combinations
import re
import sys
from time import process_time

from .contract import ROOT
from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v85_l2 import RangeReader
from .v88_kernel_recovery import fill
from .v88_operator import preferred_scene, read_models
from .v88_scope import SCOPE, private as cache88
from .v89_ads import OUT as V89, private as cache89
from .v89_native import admitted_native, old_hdf5, pressure_ready
from .v90_ads import OUT as V90, RECEIPT, load, private as cache90
from .v90_native import PLAN

OUT = ROOT/'experiments/AIRQ_ASTRA_V9_1_INFORMATION_VALUE_20261207'
PLAN91 = OUT/'V91_PROTOCOL.json'


def combine(spans):
    """Union half-open byte ranges."""
    merged = []
    for start,stop in sorted(spans):
        if merged and start<=merged[-1][1]:
            merged[-1] = (merged[-1][0],max(merged[-1][1],stop))
        else:
            merged.append((start,stop))
    return merged


def subtract(needed, cached):
    leftover = []
    for start,stop in combine(needed):
        for lo,hi in cached:
            if hi<=start or lo>=stop:
                continue
            if start<lo:
                leftover.append((start,lo))
            start = max(start,hi)
            if start>=stop:
                break
        if start<stop:
            leftover.append((start,stop))
    return leftover


def cheapest(rows, cached, required):
    best = None
    for group in combinations(rows, required):
        missing = subtract([chunk for _,chunks in group for chunk in chunks], cached)
        key = (sum(b-a for a,b in missing),len(missing),sum(r['centre_distance_km'] for r,_ in group),
               tuple((r['scanline'],r['ground_pixel']) for r,_ in group))
        if best is None or key < best[0]:
            best = (key,missing,group)
    if best is None:
        raise ValueError('Insufficient complete pressure candidates for kernel pricing')
    return best


def refuse(*_):
    raise ValueError('Missing cache bytes during offline V9.1 audit')


class CachedScene:
    def __init__(self, orbit, scope):
        self.scope = scope
        old = cache88()/f'NO2_{orbit}'
        head = load(old/'head.json')
        self.original = preferred_scene('NO2',orbit)
        self.size = int(head['length'])
        if (self.size,head['etag'])!=(int(self.original['object_length']),self.original['object_etag']):
            raise ValueError('Cached orbit identity changed')
        self.reader = RangeReader(self.size,131072,refuse)
        coverage = []
        for root in (old,cache89()/old.name,cache90()/old.name):
            for p in root.glob('*.json'):
                note = load(p)
                if note.get('code')!=206 or 'file' not in note:
                    continue
                match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',note['range'])
                a,b,extent = map(int,match.groups())
                payload = checked_asset(root,note).read_bytes()
                if (extent,note['etag'],note['url'],len(payload))!=(self.size,head['etag'],head['url'],b-a+1):
                    raise ValueError('Cached native response differs')
                fill(self.reader,a,payload)
                coverage.append((a,b+1))
        self.coverage = combine(coverage)


def chunks_of(kernel, row):
    result = set()
    for k in range(0,kernel.shape[-1],kernel.chunks[-1]):
        info = kernel.id.get_chunk_info_by_coord((0,row['scanline'],row['ground_pixel'],k))
        if info.byte_offset is None or info.size<=0 or info.filter_mask!=0:
            raise ValueError('Unsupported stored kernel chunk')
        result.add((info.byte_offset,info.byte_offset+info.size))
    return result


def run():
    start = process_time()
    _,pin = sealed_scope(PLAN91)
    plan,_ = sealed_scope(PLAN)
    original,_ = sealed_scope(SCOPE)
    profiles = checked_asset(cache90(),load(RECEIPT))
    surface = checked_asset(cache89(),load(V89/'V89_ADS_SURFACE_RECEIPT.json'))
    data,coeff,xy,missing = read_models({'profile':profiles,'surface':surface},original)
    predecessor = load(V90/'V90_MINIMAL_NATIVE_QUALIFICATION.json')
    old_screen = load(V89/'V89_NATIVE_QA_SCREEN.json')
    fringe = load(V90/'V90_NATIVE_QUALIFICATION.json')['fringe_screen']
    sys.path.insert(0,str(old_hdf5()/'reader'))
    import h5py
    results = {}
    for orbit, prior in predecessor['per_orbit'].items():
        scene = CachedScene(orbit, plan)
        try:
            pixels = old_screen[orbit]['pixels']+fringe.get(orbit,{}).get('candidates',[])
            native = admitted_native(scene,{'pixels':pixels},h5py,(data,{},xy,missing),original['steps'])
            init = datetime.fromisoformat(native['cycle'])
            valid = [r for r in native['pixels'] if (gap:=pressure_ready(r,native,init,data,coeff,xy,original['steps']))
                     is not None and gap<=plan['maximum_uncovered_pressure_pa']]
            if len(valid)!=prior['complete_pressure_candidates']:
                raise ValueError('Pressure ranking candidate support changed')
            with h5py.File(scene.reader,'r') as h:
                kernel = h['PRODUCT/averaging_kernel']
                if kernel.compression!='gzip':
                    raise ValueError('Expected deflate-compressed kernel')
                key, ranges, group = cheapest([(r,chunks_of(kernel,r)) for r in valid],scene.coverage,
                                               plan['minimum_full_pressure_footprints_per_origin'])
                minimum,gets,_,pixels_selected = key
                stored = sum(b-a for a,b in combine([chunk for _,chunks in group for chunk in chunks]))
                results[orbit] = dict(day=prior['day'],kernel_layout=list(kernel.chunks),kernel_compression=kernel.compression,
                    pressure_candidates=len(valid),pixels=pixels_selected,
                    total_compressed_chunk_bytes=stored,bytes_reused=stored-minimum,
                    exact_missing_bytes=minimum,exact_ranges=[f'bytes={a}-{b-1}' for a,b in ranges],range_gets=gets,
                    aligned_missing_bytes=prior['minimum_kernel_bytes'],aligned_excess_bytes=prior['minimum_kernel_bytes']-minimum,
                    prior_remaining_bytes=prior['remaining_bytes'],
                    minimum_increase_above_remaining_bytes=max(0,minimum-prior['remaining_bytes']),
                    previously_verified_ancillary_bytes=prior['ancillary_cumulative_bytes'],
                    fits_current_cap=minimum<prior['remaining_bytes'] and gets<=prior['remaining_requests'])
        finally:
            scene.reader.close()
    cpu = process_time()-start
    if cpu>120:
        raise ValueError('Kernel metadata audit exceeded CPU budget')
    proof = dict(scope_sha256=pin,orbits=results,source_requests=0,received_bytes=0,satellite_outcomes_read=0,
                 physical_gate_unchanged=True,processing_cpu_seconds=cpu)
    atomically(OUT/'V91_NATIVE_KERNEL_EXACT_COST.json',proof)
    return proof


if __name__=='__main__':
    print(run())
