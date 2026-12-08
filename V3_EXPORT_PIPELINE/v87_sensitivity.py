"""Measure physical operator effects on cached complete cases only."""

from .v76_ads import atomically,sealed_scope
from .v78_roster import write_csv
from .v84_verify import table
from .v85_acquire import OUT as V85
from .v86_acquire import OUT as V86
from .v87_acquire import OUT


def result():
    sealed_scope(OUT/'V87_DIAGNOSTIC_PROTOCOL.json')
    rows=[]
    for src,filename,strict,raw,observable in (
        (V85,'V85_NATIVE_OPERATOR_CASES.csv','strict_complete_operator','geometric_mapped_column','observable_mol_m2'),
        (V86,'V86_NATIVE_OPERATOR_SUPPORT.csv','support','raw_relevant_column_mol_m2','full_kernel_mol_m2')
    ):
        prior=src==V85
        for p in table(src/filename):
            if p[strict]!=('True' if prior else 'COMPLETE_NATIVE_PRESSURE'):
                continue
            gas=p['species']
            unweighted=float(p[raw])
            weighted=float(p[observable])
            trop=float(p['within_tropopause_kernel_mol_m2']) if gas=='SO2' else weighted
            # Compare like tropospheric quantities for SO2.
            row=dict(species=gas,orbit='30346' if prior else p['orbit'],scanline=p['scanline'],ground_pixel=p['ground_pixel'],
                common_definition_raw_mol_m2=unweighted,common_definition_weighted_mol_m2=trop,
                sensitivity_delta_percent=100*(trop/unweighted-1) if unweighted>0 else None,
                native_full_kernel_mol_m2=weighted,full_minus_trop_mol_m2=weighted-trop if gas=='SO2' else None,
                box_1km_to_default=None,box_7km_to_default=None,box_15km_to_default=None)
            for height in (1,7,15):
                col=f'box_{height}km_mol_m2'
                if gas=='SO2' and p.get(col) and weighted>0:
                    row[f'box_{height}km_to_default']=float(p[col])/weighted
            rows.append(row)
    write_csv(OUT/'V87_OPERATOR_INFORMATION_VALUES.csv',rows)
    proof={}
    for species in ('NO2','CO','SO2'):
        selected=[p for p in rows if p['species']==species]
        shifts=[p['sensitivity_delta_percent'] for p in selected if p['sensitivity_delta_percent'] is not None]
        proof[species]=dict(complete_native_pixels=len(selected),min_shift_percent=min(shifts),max_shift_percent=max(shifts))
    atomically(OUT/'V87_OPERATOR_INFORMATION_VERIFICATION.json',dict(by_species=proof,forecast_scores=0,
       evidence='CACHED_MODELED_OBSERVABLE_SENSITIVITY',retrieval_target_accesses=0))
    return proof


if __name__=='__main__':
    print(result())
