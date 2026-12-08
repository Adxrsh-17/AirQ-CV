"""Bounded retrospective optics and frozen transport-design sensitivity."""

from collections import defaultdict
from datetime import datetime, timedelta, UTC
from math import ceil
from statistics import NormalDist
from time import perf_counter
import json

import numpy as np
from sklearn.linear_model import Ridge

from .contract import digest, utc
from .v6_observation_evidence import cache_index
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import HOUR
from .v69_verify import unzip as v69_rows
from .v70_architecture import paired
from .v70_sources import OUT, CACHE, FIT_END, CAL_END, HALF, aod_parse, monitors, protocol


def daily_optics():
    obs,_,_=monitors(); hours=obs['CHBO']; p=json.loads((OUT/'V70_AERONET_DAILY_RECEIPTS.json').read_bytes()); source=cache_index(CACHE/'aod_daily'); data=[]
    for entry in p['receipts']:
        if entry['status']!='VERIFIED':continue
        path,_=source[entry['sha256']]; assert digest(path)==entry['sha256']; d,_=aod_parse(path.read_bytes(),entry['year'])
        for t,aod in d.items():
            day=t.replace(hour=0,minute=0,second=0,microsecond=0); y=[hours[day+i*HOUR] for i in range(1,25) if day+i*HOUR in hours]
            prior=[hours[day-j*HOUR] for j in range(24) if day-j*HOUR in hours]
            if len(y)>=18 and len(prior)>=18:
                data.append(dict(issue=day,pm25=float(np.mean(y)),prior_pm25=float(np.mean(prior)),aod=aod,observed_hours=len(y)))
    fit=[r for r in data if r['issue']+timedelta(days=1)<=FIT_END]; test=[r for r in data if r['issue']>=CAL_END];
    h1=sum(r['issue']<HALF for r in test); h2=len(test)-h1; blocks=len({(r['issue'].month,(r['issue'].day-1)//7) for r in test});
    okay=len(fit)>=70 and len(test)>=60 and min(h1,h2)>=15 and blocks>=15
    receipt=dict(fit_days=len(fit),development_days=len(test),development_h1=h1,development_h2=h2,occupied_blocks=blocks,scored=okay,deployable=False)
    if okay:
        def matrices(data,add):
            return [[r['prior_pm25'],np.sin(2*np.pi*r['issue'].timetuple().tm_yday/365.25),np.cos(2*np.pi*r['issue'].timetuple().tm_yday/365.25),
                     *([np.log1p(10*r['aod'])] if add else [])] for r in data]
        y=np.asarray([r['pm25'] for r in test]); yfit=[r['pm25'] for r in fit]; baseline,alt=[Ridge(alpha=1).fit(matrices(fit,m),yfit).predict(matrices(test,m)) for m in (False,True)]
        scores=[]
        for label,mask in [('all',np.ones(len(test),bool)),('H1',np.array([r['issue']<HALF for r in test])),('H2',np.array([r['issue']>=HALF for r in test]))]:
            aa=(alt[mask]-y[mask])**2; bb=(baseline[mask]-y[mask])**2
            scores.append(dict(fold=label,n=int(sum(mask)),base_rmse=float(np.sqrt(bb.mean())),aod_rmse=float(np.sqrt(aa.mean())),
                               **paired([r for r,yes in zip(test,mask,strict=True) if yes],aa,bb,1)))
        write_csv(OUT/'V70_DAILY_OPTICAL_RESULTS.csv',scores)
        write_csv(OUT/'V70_DAILY_OPTICAL_PREDICTIONS.csv',[dict(r,issue=r['issue'].isoformat(),baseline=float(a),optical=float(b)) for r,a,b in zip(test,baseline,alt,strict=True)])
    write_json(OUT/'V70_DAILY_OPTICAL_EXECUTION.json',receipt);return receipt


def unit_result(group,block_days):
    anchors=defaultdict(lambda:np.zeros(2)); start=datetime(2021,5,5,tzinfo=UTC)
    for r in group:
        t=utc(r['issue']); y=float(r['y']); anchors[(t-start).days//block_days]+=[(float(r[k])-y)**2 for k in ('directed','ar_peer')]
    values=np.array(list(anchors.values())); t=values.sum(0); skill=1-t[0]/t[1]
    influence=(values[:,0]-(1-skill)*values[:,1])/values[:,1].mean(); sd=float(influence.std(ddof=1))
    z=NormalDist().inv_cdf(1-.05/6)+NormalDist().inv_cdf(.8); needed=(z*sd/.05)**2
    return dict(block_days=block_days,blocks=len(values),skill=float(skill),paired_ratio_influence_sd=sd,projected_blocks_80pct=ceil(needed),
        four_issue_design_icc025=ceil(needed*(.25+.75/4)),four_issue_design_icc050=ceil(needed*(.5+.5/4)),four_issue_design_icc080=ceil(needed*(.8+.2/4)))


def transport_design():
    points=v69_rows('TRANSPORT_PREDICTIONS'); output=[]
    for h in ('1','3','6'):
        rows=[r for r in points if r['lead']==h];
        for width in (7,14):
            values=unit_result(rows,width)
            output.append(dict(lead=h,n=len(rows),dates=len({r['issue'] for r in rows}),directed_active=sum(int(r['directed_edges'])>0 for r in rows),
                direction_free_age_active=sum(int(r['same_age_edges'])>0 for r in rows),**values))
    write_csv(OUT/'V70_TRANSPORT_DESIGN_SENSITIVITY.csv',output);return len(output)


if __name__=='__main__':
    protocol(); start=perf_counter(); optics=daily_optics(); rows=transport_design()
    out=dict(seconds=perf_counter()-start,privileged_optics=optics,design_rows=rows,new_weather_bytes=0,independent_targets=False)
    write_json(OUT/'V70_DIAGNOSTICS_EXECUTION.json',out);print(json.dumps(out),flush=True)
