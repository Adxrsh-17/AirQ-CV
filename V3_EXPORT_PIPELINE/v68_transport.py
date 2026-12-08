"""Descriptive wind alignment pilot on the original sparse 2021 calendar."""

from datetime import timedelta
import json
from math import cos, hypot, radians
from time import perf_counter

import numpy as np

from .contract import utc
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v6_uk_acquire import config
from .v67_short import forecast, merge, panel, score, serial
from .v68_benchmark import FIT_END, ordered
from .v68_inputs import OUT, monitor_inputs, scope


def offset(receiver,source):
    return np.array([111.2*(source['lon']-receiver['lon'])*cos(radians(receiver['lat'])),111.2*(source['lat']-receiver['lat'])])


def vector(nodes,site,lead):
    # Trapezoidal mean from issue to terminal, using issued forecast nodes only.
    leads=np.array([int(t)-6 for t in sorted(nodes,key=int)]); time=[*(j for j in leads if j<lead),lead]
    return np.array([sum((b-a)*(np.interp(a,leads,values)+np.interp(b,leads,values))/2 for a,b in zip(time[:-1],time[1:]))/lead
        for field in ('u','v') for values in [[nodes[str(t+6)][field][site] for t in leads]]])


def peer_signal(r,obs,sites,wind,angle=None):
    weighted=[]
    for s,peer in sites.items():
        if s==r['site']: continue
        d=offset(sites[r['site']],peer); dist=hypot(*d)
        if angle is None:
            when=r['cutoff']; weight=1/dist
        else:
            speed=hypot(*wind)
            if speed<.5: continue
            alignment=-float(d@wind)/(dist*speed)
            if alignment<cos(radians(angle)): continue
            travel=dist/(3.6*speed)
            if travel>18: continue
            arrival=r['terminal']-timedelta(hours=travel)
            when=arrival.replace(minute=0,second=0,microsecond=0)
            if when>r['cutoff']: continue
            weight=alignment/dist
        value=obs[s].get(when)
        if value is not None: weighted.append((weight,value))
    return sum(w*v for w,v in weighted)/sum(w for w,_ in weighted) if weighted else None


def run():
    start=perf_counter(); scope(); raw=json.loads((OUT/'V68_WIND_RECOVERY_RECEIPTS.json').read_bytes()); obs,_,_=monitor_inputs()
    sites={s['id']:s for s in config()['sites']}; forecast_points={utc(r['issue']):r['nodes'] for r in raw['receipts'] if r['status']=='VERIFIED'}
    time_sorted=sorted({t for s in obs.values() for t in s if t<FIT_END}); history_panel=panel(obs,time_sorted,1)
    tests=panel(obs,sorted(forecast_points),1); metrics=[]; saved=[]
    for lead in (1,3,6,12):
        f,_,_=ordered(history_panel,lead); t=[r for r in tests if r['lead']==lead]
        if not t: continue
        result=merge(t,forecast(f,t,sorted(sites)))
        for r in result:
            wind=vector(forecast_points[r['issue']],r['site'],lead)
            for arm,v,angle in [('aligned20',wind,20),('aligned45',wind,45),('reverse45',-wind,45),('distance',wind,None)]:
                proxy=peer_signal(r,obs,sites,v,angle)
                # Add a fixed contrast to AR+peer, with the same fallback for every arm.
                r[arm+'_available']=proxy is not None; r[arm]=max(0.,r['ar_peer']+.2*(proxy-r['persistence'])) if proxy is not None else r['ar_peer']
        saved.extend(result)
        for name in ('ar','ar_peer','damped','aligned20','aligned45','reverse45','distance'):
            metrics.append(dict(lead=lead,method=name,active=sum(r.get(name+'_available',True) for r in result),**score(result,name,'ar_peer')))
    if saved:
        write_csv(OUT/'V68_TRANSPORT_RESULTS.csv',metrics); write_csv(OUT/'V68_TRANSPORT_PREDICTIONS.csv',serial(saved))
    report=dict(issued_dates=len(forecast_points),supported_rows=len(saved),eligible_for_learning=False,seconds=perf_counter()-start)
    write_json(OUT/'V68_TRANSPORT_EXECUTION.json',report); print(json.dumps(report),flush=True)


if __name__=='__main__':
    run()
