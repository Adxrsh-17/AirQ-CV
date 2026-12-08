"""Acquire only the predeclared AtmoSud cohort for a forecast-overlap audit."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json

import requests

from .v76_ads import OUT, atomically, private, sealed_scope, utcnow


def acquire(url, params, path, cap):
    requested = utcnow()
    with requests.Session() as session:
        session.auth = lambda request: request
        with session.get(url,params=params,stream=True,timeout=(10,25),allow_redirects=False) as response:
            length = response.headers.get('Content-Length')
            if response.status_code!=200 or (length and int(length)>cap):
                return dict(status='NOT_ACQUIRED',http_status=response.status_code,requested_utc=requested,bytes=0)
            body = response.raw.read(cap+1,decode_content=True)
    if not body or len(body)>cap:
        return dict(status='NOT_ACQUIRED',requested_utc=requested,bytes=len(body))
    part = path.with_suffix(path.suffix+'.part')
    part.write_bytes(body)
    part.replace(path)
    return dict(status='ACQUIRED',bytes=len(body),sha256=sha256(body).hexdigest(),
                requested_utc=requested,received_utc=utcnow(),file=path.name)


def run():
    destination = OUT/'V76_ATMOSUD_ACQUISITION.json'
    if destination.exists():
        raise FileExistsError('Acquisition receipt already exists')
    scope, seal = sealed_scope(OUT/'V76_ATMOSUD_SUPPLEMENT_SCOPE.json')
    if scope['endpoint']!='https://api.atmosud.org/observations/stations':
        raise ValueError('Source endpoint not permitted')
    base, local = scope['endpoint'], private()
    common = dict(station_id=','.join(scope['stations']),polluant_id=scope['pollutant_id'])
    tasks = [(base,{**common,'format':'json','metadata':'true'},local/'atmosud_stations.json',scope['metadata_max_bytes'])]
    for j,(start,end) in enumerate(scope['periods'],1):
        params=dict(**common,format='csv',date_debut=start,date_fin=end,temporalite='quart-horaire',only_validate_values='false')
        tasks.append((base+'/mesures',params,local/f'atmosud_{j}.csv',scope['max_bytes_each_csv']))
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(lambda t:acquire(*t),tasks))
    proof=dict(scope_sha256=seal,requests=len(rows),items=rows,total_bytes=sum(x['bytes'] for x in rows))
    atomically(destination,proof)
    print(json.dumps(proof))


if __name__=='__main__':
    run()
