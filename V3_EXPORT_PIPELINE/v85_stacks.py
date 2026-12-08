"""Acquire representative 2024-active EPA monitoring-plan details."""

from collections import defaultdict
import json
from urllib.parse import urlencode

from .v76_ads import atomically,sealed_scope
from .v76_qualification import checked_asset
from .v78_roster import write_csv
from .v85_acquire import OUT,call,http,private,state


def period(value):
    if value is None:
        return None
    year,q=value.split()
    return int(year),int(q[1:])


def plans(rows, target):
    eligible=defaultdict(list)
    audit=[]
    for r in rows:
        begin=period(r.get('beginReportPeriodDescription'))
        end=period(r.get('endReportPeriodDescription'))
        active=begin is not None and begin<=target and (end is None or target<=end)
        ids=[l['unitId'] if l['unitId'] else l['stackPipeId'] for l in r['monitoringLocationData']]
        audit.append(dict(oris=r['orisCode'],config_id=r['id'],name=r['name'],locators=';'.join(ids),
                          start=r.get('beginReportPeriodDescription'),end=r.get('endReportPeriodDescription'),
                          selected_period=active,unit_stack_relationships=len(r['unitStackConfigurationData'])))
        if active:
            eligible[r['orisCode']].append(r)
    return eligible,audit


def run():
    s,b=state('receptor')
    plan,_=sealed_scope(OUT/'V85_STACK_LOOKUP_SCOPE.json')
    cfg=json.loads((OUT/'V85_EPA_CONFIGURATIONS_RECEIPT.json').read_bytes())
    rows=json.loads(checked_asset(private(),cfg).read_bytes())['items']
    d=plan['reference_date']
    quarter=(int(d[:4]),(int(d[5:7])-1)//3+1)
    admitted,audit=plans(rows,quarter)
    write_csv(OUT/'V85_STACK_CONFIGURATIONS.csv',audit)
    proof={}
    with http() as session:
        try:
            for fac in plan['facilities']:
                # Prefer largest actual relationship; break ties by original unit name.
                if not admitted.get(fac):
                    continue
                choices=sorted(admitted[fac],key=lambda r:(-len(r['unitStackConfigurationData']),r['name']))
                candidate=choices[0]
                url=plan['export_endpoint']+'?'+urlencode(dict(planId=candidate['id'],reportedValuesOnly='true'))
                meta,raw=call(session,s,b,'epa_plan_'+str(fac),url,cap=850000)
                entry=dict(config_id=candidate['id'],code=meta['code'],bytes=meta['bytes'],
                           exported_active_locations=0,declared_relationships=0,attributes=[])
                if meta['code']==200:
                    packet=json.loads(raw)
                    entry['keys']=sorted(packet)
                    entry['exported_active_locations']=len(packet.get('monitoringLocationData',[]))
                    entry['declared_relationships']=len(packet.get('unitStackConfigurationData',[]))
                    for location in packet.get('monitoringLocationData',[]):
                        entry['unit_or_stack_id']=location.get('unitId') or location.get('stackPipeId')
                        entry['so2_method_history']=[{k:method.get(k) for k in ('monitoringMethodCode','beginDate','endDate')}
                           for method in location.get('monitoringMethodData',[]) if method['parameterCode']=='SO2']
                        for attrs in location.get('monitoringLocationAttribData',[]):
                            entry['attributes'].append({key:attrs[key] for key in ('groundElevation','stackHeight',
                                'crossAreaStackExit','shapeCode','beginDate','endDate') if key in attrs})
                proof[str(fac)]=entry
        finally:
            atomically(OUT/'V85_RECEPTOR_STACK_LEDGER.json',b.records())
    atomically(OUT/'V85_STACK_QUALIFICATION.json',proof)
    return proof


if __name__=='__main__':
    print(json.dumps(run()))
