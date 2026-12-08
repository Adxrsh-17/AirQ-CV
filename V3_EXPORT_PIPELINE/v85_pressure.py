"""Read the exact CO pressure-boundary ancillary for previously located footprints."""

import argparse
import json
import sys

from .v76_ads import atomically
from .v85_acquire import OUT,http,private,state
from .v85_l2 import RangeReader,clean,numeric,read_block,reuse_ranges


def run(recovery=False):
    stage='co_pressure_recovery' if recovery else 'co_pressure'
    scope,budget=state(stage)
    sys.path.insert(0,str(private()/'reader'))
    import h5py
    head=json.loads((OUT/'V85_L2_HEAD_CO_RECEIPT.json').read_bytes())
    known=json.loads((OUT/'V85_NATIVE_CO_PARTIAL.json').read_bytes())
    if known['object_etag']!=head['etag']:
        raise ValueError('CO footprint and source no longer agree')
    out=OUT/f'V85_{stage.upper()}_VERIFICATION.json'
    if out.exists():
        return json.loads(out.read_bytes())
    pts=[(row['scanline'],row['ground_pixel']) for row in known['pixels']]
    proof={}
    with http() as session:
        def get(start,end):
            if recovery and [start,end]!=scope['required_range']:
                raise ValueError('Read is outside the exact audited missing pressure range')
            return read_block(session,scope,budget,'CO',head['url'],head,start,end,phase=stage)
        reader=RangeReader(int(head['length']),131072,get)
        reader.cache=reuse_ranges('CO',head,reader.block,include_recovery=True,include_final=True,include_pressure=recovery)
        try:
            with h5py.File(reader,'r',rdcc_nbytes=32_000_000) as file:
                ds=file[scope['dataset_path']]
                y0,y1=min(y for y,_ in pts),max(y for y,_ in pts)
                x0,x1=min(x for _,x in pts),max(x for _,x in pts)
                arr,unit=numeric(ds,(0,slice(y0,y1+1),slice(x0,x1+1)))
                if unit!='Pa' or ds.shape[-1]!=50:
                    raise ValueError('Unexpected native CO pressure axis')
                proof=dict(scope_sha256=budget.pin,state='NATIVE_PRESSURE_AVAILABLE',shape=list(ds.shape),unit=unit,
                           pressure_rows=[dict(scanline=y,ground_pixel=x,layers_pa=clean(arr[y-y0,x-x0])) for y,x in pts])
        except (ValueError,OSError,KeyError) as exc:
            proof=dict(state='NATIVE_PRESSURE_INCOMPLETE',reason=str(exc)[:160],scope_sha256=budget.pin)
        finally:
            reader.close()
            atomically(OUT/f'V85_{stage.upper()}_LEDGER.json',budget.records())
            atomically(out,proof)
    return {k:v for k,v in proof.items() if k!='pressure_rows'}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--recover',action='store_true')
    print(json.dumps(run(parser.parse_args().recover)))
