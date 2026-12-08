"""Select three full-pressure footprints by actual compressed range cost."""

from datetime import datetime
from itertools import combinations
import sys
from time import process_time

import requests

from .v76_ads import atomically, sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v86_acquire import sparse_field
from .v88_operator import evaluate, read_models
from .v88_scope import SCOPE
from .v89_ads import OUT as V89, private as raw89
from .v89_native import admitted_native, prefetch_kernel, pressure_ready
from .v90_ads import OUT, RECEIPT, load, private
from .v90_native import PLAN, RecoveredScene, old_hdf5

RULES = OUT / 'V90_NATIVE_MINIMAL_KERNEL_PROTOCOL.json'


def cost_choice(entries, block, size, required):
    def cost(group):
        blocks = set().union(*(r[1] for r in group))
        size_bytes = sum(min(block,size-offset*block) for offset in blocks)
        requests = sum(i-1 not in blocks for i in blocks)
        priority = sum(row[0]['centre_distance_km'] for row in group)
        return size_bytes,requests,priority,tuple((r[0]['scanline'],r[0]['ground_pixel']) for r in group)
    best = min(combinations(entries,required),key=cost,default=None)
    return ([r[0] for r in best],*cost(best)[:2]) if best else ([],None,None)


def kernel_blocks(dataset, scene, row):
    wanted = set()
    for level in range(0,dataset.shape[-1],dataset.chunks[-1]):
        chunk = dataset.id.get_chunk_info_by_coord((0,row['scanline'],row['ground_pixel'],level))
        if chunk.byte_offset is None or chunk.size<=0:
            raise ValueError('Native kernel chunk absent')
        block = scene.reader.block
        wanted.update(i for i in range(chunk.byte_offset//block,(chunk.byte_offset+chunk.size-1)//block+1)
                      if i not in scene.reader.cache)
    return wanted


def run():
    _, supplement_pin = sealed_scope(RULES)
    config,pin = sealed_scope(PLAN)
    predecessor = load(OUT/'V90_NATIVE_QUALIFICATION.json')
    original,_ = sealed_scope(SCOPE)
    paths = {'profile':checked_asset(private(),load(RECEIPT)),
             'surface':checked_asset(raw89(),load(V89/'V89_ADS_SURFACE_RECEIPT.json'))}
    data, coeff, xy, absent = read_models(paths,original)
    sys.path.insert(0,str(old_hdf5()/'reader'))
    import h5py
    base = load(V89/'V89_NATIVE_QA_SCREEN.json')
    evidence, completed, operator_cases = {}, [], []
    start = process_time()
    for orbit in config['orbits']:
        result = OUT/f'V90_{orbit}_MINIMAL_KERNEL_RECEIPT.json'
        if result.exists():
            record = load(result)
        else:
            scene = RecoveredScene(orbit,config,pin,'ancillary')
            ledger_start = len(scene.budget.records())
            record = dict(scope_sha256=supplement_pin, orbit=orbit, day=base[orbit]['day'], operators=[])
            try:
                original_pixels = base[orbit]['pixels']
                extra = predecessor['fringe_screen'].get(orbit,{})
                if extra and not extra.get('edge_truncated',True):
                    original_pixels = original_pixels+extra['candidates']
                native = admitted_native(scene,{'pixels':original_pixels},h5py,(data,{},xy,absent),original['steps'])
                init = datetime.fromisoformat(native['cycle'])
                record.update(candidates=len(native['pixels']))
                valid = []
                for row in native['pixels']:
                    gap = pressure_ready(row,native,init,data,coeff,xy,original['steps'])
                    if gap is not None and gap<=config['maximum_uncovered_pressure_pa']:
                        valid.append(row)
                record['complete_pressure_candidates'] = len(valid)
                with h5py.File(scene.reader,'r') as f:
                    kernel = f['PRODUCT/averaging_kernel']
                    entries = [(r,kernel_blocks(kernel,scene,r)) for r in valid]
                    selected, minimum, requests_needed = cost_choice(entries,scene.reader.block,scene.length,
                                                                    config['minimum_full_pressure_footprints_per_origin'])
                    past = scene.budget.records()
                    remaining = scene.cap-sum(r['bytes'] or 0 for r in past)
                    slots = scene.budget.total-len(past)
                    record.update(minimum_kernel_bytes=minimum,minimum_kernel_range_requests=requests_needed,
                                  remaining_bytes=remaining,remaining_requests=slots)
                    if not selected or minimum>=remaining or requests_needed>slots:
                        record['status'] = 'PRESSURE_OR_TRANSFER_GATE_FAILED'
                    else:
                        for field in ('air_mass_factor_total','air_mass_factor_troposphere'):
                            native['metadata'][field] = sparse_field(f,field,selected,native['native_axes'])
                        record['kernel_ranges'] = prefetch_kernel(scene,f,selected)
                        native['metadata']['averaging_kernel'] = sparse_field(f,'averaging_kernel',selected,native['native_axes'])
                        record['operators'] = [evaluate(r,native,{},'NO2',init,*original['steps'],data,coeff,xy) for r in selected]
                        record['status'] = 'DECODED_MATCHED_KERNELS'
            except (ValueError,RuntimeError,KeyError,OSError,requests.RequestException) as exc:
                record.update(status='STAGE_BLOCKED',error=str(exc)[:160])
            finally:
                scene.reader.close()
                scene.session.close()
                all_rows = scene.budget.records()
                atomically(OUT/f'V90_{orbit}_MINIMAL_KERNEL_LEDGER.json',all_rows[ledger_start:])
                record['ancillary_cumulative_gets'] = len(all_rows)
                record['ancillary_cumulative_bytes'] = sum(r['bytes'] or 0 for r in all_rows)
                atomically(result,record)
        cases = record['operators']
        operator_cases.extend(cases)
        count = sum(r['status']=='COMPLETE_NATIVE_PRESSURE' for r in cases)
        if count>=config['minimum_full_pressure_footprints_per_origin']:
            completed.append(record['day'])
        evidence[orbit] = {k:v for k,v in record.items() if k!='operators'} | {'operator_complete':count}
    if operator_cases:
        keys = dict.fromkeys(k for r in operator_cases for k in r)
        write_csv(OUT/'V90_MINIMAL_NATIVE_OPERATOR_CASES.csv',[{k:r.get(k) for k in keys} for r in operator_cases])
    qualified = sorted(set(completed+predecessor['qualified_no2_origins']))
    result = dict(source=predecessor['scope_sha256'],supplement_sha256=supplement_pin,per_orbit=evidence,
                  qualified_no2_origins=qualified,gate_passed=len(qualified)>=4 and len({d[5:7]<'07' for d in qualified})==2,
                  concentration_arrays_read=0, scores=0, processor_seconds=process_time()-start)
    atomically(OUT/'V90_MINIMAL_NATIVE_QUALIFICATION.json',result)
    return result


if __name__ == '__main__':
    print(run())
