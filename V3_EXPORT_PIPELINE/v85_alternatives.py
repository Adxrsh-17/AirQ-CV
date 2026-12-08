"""Screen a second modern alternative source cluster and bounded independent smoke archives."""

from datetime import datetime
import argparse
import json

from .v76_ads import atomically,sealed_scope
from .v85_acquire import OUT,aqs,call,http,state


def run(recover=False):
    scope,budget=state('alternatives')
    state_base='https://aqs.epa.gov/data/api'
    received={}
    with http() as session:
        try:
            plan=scope['mill_creek']
            entries=[('mill_emissions',plan['source'],600000)]
            for site,ident in plan['sites'].items():
                for lo,hi in plan['dates']:
                    start,end=map(datetime.fromisoformat,(lo,hi))
                    url=aqs(state_base,'sampleData',ident,'42401,42602,42101',start,end)
                    entries.append((f'aqs_{site}_{start:%m}',url,600000))
            for site,plan in scope['event_sites'].items():
                start,end=map(datetime.fromisoformat,plan['period'])
                url=aqs(state_base,'dailyData',plan['id'],'88101',start,end)
                entries.append((f'pm_{site}',url,1550000))
            entries.extend((key,url,700000) for key,url in scope['public_assets'].items())
            if recover:
                extra,_=sealed_scope(OUT/'V85_EVENT_RECOVERY_SCOPE.json')
                entries=[]
                for key,period in extra['windows'].items():
                    start,end=map(datetime.fromisoformat,period)
                    url=aqs(state_base,'dailyData',scope['event_sites'][key]['id'],'88101',start,end)
                    entries.append(('pm_'+key+'_window',url,700000))
            for key,url,cap in entries:
                note,_=call(session,scope,budget,key,url,cap=cap)
                received[key]=(note['code'],note['bytes'])
        finally:
            atomically(OUT/('V85_EVENT_RECOVERY_LEDGER.json' if recover else 'V85_ALTERNATIVES_LEDGER.json'),budget.records())
    return received


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--event-recovery',action='store_true')
    print(json.dumps(run(cli.parse_args().event_recovery)))
