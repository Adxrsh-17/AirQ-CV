"""Seal a metadata-only sample before any new native retrieval reads."""

from datetime import UTC,date,datetime,timedelta
from pathlib import Path
import os

from .contract import ROOT,digest
from .v76_ads import atomically,sealed_scope
from .v84_verify import table
from .v87_acquire import OUT as V87

OUT=ROOT/'experiments/AIRQ_ASTRA_V8_8_NATIVE_OVERPASS_20261207'
PROTO=OUT/'V88_OVERPASS_PROTOCOL.json'
SCOPE=OUT/'V88_INITIAL_ACQUISITION_SCOPE.json'


def private():
    root=Path(os.environ['LOCALAPPDATA'])/'AirQAstra/V8-8-Private'
    root.mkdir(parents=True,exist_ok=True)
    if root.resolve()!=root or root.is_relative_to(ROOT) or 'onedrive' in str(root).casefold():
        raise ValueError('Private unsynced store required')
    return root


def iso(day):
    return datetime.combine(day,datetime.min.time(),UTC)


def eligible_scenes(inventory):
    candidates={}
    for row in inventory:
        if row['roi_center_contained']=='True' and float(row['coverage_fraction'])>=.90:
            candidates.setdefault((row['gas'],row['date']),[]).append(row)
    return {k:sorted(rows,key=lambda r:(-float(r['coverage_fraction']),r['orbit'],r['name']))[0] for k,rows in candidates.items()}


def make_panel(protocol,coverage,inventory):
    dates={row['issue'][:10] for row in coverage if row['gas']=='NO2' and row['geometry_advertisement_ceiling']=='True'}
    policy=protocol['sample_policy']
    candidates=eligible_scenes(inventory)
    selected=[]
    for first,last in policy['season_bins']:
        start=date(2023,first,1)
        end=date(2023,last+1,1) if last<12 else date(2024,1,1)
        mid=start+(end-start)//2
        choices=sorted((date.fromisoformat(day) for day in dates if start.isoformat()<=day<end.isoformat()
                        and day not in policy['excluded_dates'] and ('NO2',day) in candidates),
                       key=lambda day:(abs((day-mid).days),day))
        if len(choices)<policy['candidate_days_per_bin']:
            raise ValueError('Declared seasonal stratum lacks candidate days')
        for rank,day in enumerate(choices[:policy['candidate_days_per_bin']],1):
            asset=candidates['NO2',day.isoformat()]
            init=iso(day)-timedelta(hours=12)
            possible_history=[a for a in candidates.values() if a['gas']=='NO2' and a['publication'] and
                              iso(day)-timedelta(days=20) <= datetime.fromisoformat(a['interval_end']) <= init
                              and datetime.fromisoformat(a['publication'])<=init]
            prior=max(possible_history,key=lambda a:a['interval_end'],default=None)
            selected.append(dict(bin=[first,last],bin_rank=rank,day=day.isoformat(),cycle=init.isoformat(),gas='NO2',asset=asset,
                                 pilot=rank<=policy['initial_days_per_bin'],
                                 archived_history_candidate=prior['name'] if prior else None,
                                 archived_history_age_days=(init-datetime.fromisoformat(prior['interval_end'])).total_seconds()/86400 if prior else None))
    return selected,candidates


def run():
    protocol,pin=sealed_scope(PROTO)
    if SCOPE.exists():
        return sealed_scope(SCOPE)[0]
    coverage=V87/'V87_CHENNAI_96H_INVENTORY.csv'
    inventory=V87/'V87_OVERPASS_INVENTORY.csv'
    plan,index=make_panel(protocol,table(coverage),table(inventory))
    early=[row for row in plan if row['pilot']]
    # Select one fixed common-date pressure comparison, independent of outcome or QA.
    common=[r for r in early if all((g,r['day']) in index for g in ('CO','SO2'))]
    if not common:
        raise ValueError('No same-date companion products in the frozen panel')
    chemistry=common[2 if len(common)>2 else 0]
    companion=[dict(day=chemistry['day'],cycle=chemistry['cycle'],gas=gas,asset=index[gas,chemistry['day']])
               for gas in ('CO','SO2')]
    result=dict(protocol_sha256=pin,inventory_sha256=digest(inventory),coverage_sha256=digest(coverage),panel=plan,
                initial=early+companion,ads_cycles=[r['cycle'] for r in early],steps=[18,21],area=[13.8,79.6,12.6,80.8],
                gases=['NO2','CO','SO2'],target_arrays_authorized=[],resource_limits=protocol['resources'])
    atomically(SCOPE,result)
    SCOPE.with_suffix('.sha256').write_text(digest(SCOPE)+'\n',encoding='ascii')
    return result


if __name__=='__main__':
    result=run()
    print([(r['gas'],r['day'],r['asset']['orbit']) for r in result['initial']])
