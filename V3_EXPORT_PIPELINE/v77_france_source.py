"""Bounded, inventory-only pilot for the northern France regulatory comparator."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
import re
from xml.etree import ElementTree as ET

import requests

from .v76_ads import atomically, download, sealed_scope, utcnow
from .v77_cams import OUT, private


def wfs_filter(ids, start=None, end=None):
    ns = 'http://www.opengis.net/ogc'
    root = ET.Element('Filter',xmlns=ns)
    conjunction = ET.SubElement(root,'And') if start else root
    roster = ET.SubElement(conjunction,'Or')

    def condition(parent, operator, field, value):
        node = ET.SubElement(parent,operator)
        ET.SubElement(node,'PropertyName').text = field
        ET.SubElement(node,'Literal').text = str(value)

    for station in ids:
        condition(roster,'PropertyIsEqualTo','code_station',int(station[2:]) if start else station[2:])
    if start:
        condition(conjunction,'PropertyIsEqualTo','id_poll_ue',6001)
        condition(conjunction,'PropertyIsGreaterThanOrEqualTo','date_debut',start)
        condition(conjunction,'PropertyIsLessThan','date_debut',end)
    return ET.tostring(root,encoding='unicode')


def plain_probe(url,params,name,limit):
    started=utcnow()
    with requests.Session() as session:
        session.auth=lambda req:req
        url=requests.Request('GET',url,params=params).prepare().url
        path=private()/name
        result=download(session,url,path,limit)
    return dict(**result,file=name,requested_utc=started)


def inspect_geojson(path, allowed):
    features = json.loads(path.read_bytes()).get('features')
    if not isinstance(features,list):
        raise ValueError('WFS did not return a feature collection')
    rows=[]
    for item in features:
        row=item['properties']
        code='FR'+str(row['code_station']).removeprefix('FR').zfill(5)
        if code not in allowed:
            raise ValueError('Station filter returned records outside the scope')
        rows.append((code,row))
    return rows


def run():
    scope,pin=sealed_scope(OUT/'V77_FRANCE_SOURCE_PROBE_SCOPE.json')
    out=OUT/'V77_FRANCE_SOURCE_PROBE.json'
    if out.exists():
        return json.loads(out.read_bytes())
    url=scope['source']
    if url!='https://api.atmonormandie.fr/index.php/lizmap/service/':
        raise ValueError('Unexpected monitoring provider')
    common=dict(repository='gmesures',project='mes_normandie_horaire_poll_princ',
                SERVICE='WFS',VERSION='1.1.0',REQUEST='GetFeature',OUTPUTFORMAT='GeoJSON')
    roster=scope['northern_stations']
    tasks=[(dict(common,TYPENAME='stations_mesures',FILTER=wfs_filter(roster),MAXFEATURES=20),'norm_sites.json')]
    for day in scope['dates_utc']:
        start=datetime.fromisoformat(day).replace(tzinfo=UTC)
        stop=start+timedelta(days=1)
        tasks.append((dict(common,TYPENAME='mes_normandie_horaire',FILTER=wfs_filter(
                     roster,start.isoformat(timespec='seconds'),stop.isoformat(timespec='seconds')),
                      MAXFEATURES=74),f'norm_{day}.json'))
    def worker(task):
        params,filename=task
        try:
            received=plain_probe(url,params,filename,scope['response_body_cap_bytes']//len(tasks))
        except (ValueError,OSError,requests.RequestException) as exc:
            return dict(file=filename,status='REQUEST_FAILED',exception=type(exc).__name__,bytes=0)
        try:
            rows=inspect_geojson(private()/filename,roster)
        except (ValueError,KeyError) as exc:
            return dict(**received,status='RESPONSE_NOT_QUALIFIED',exception=type(exc).__name__)
        if filename=='norm_sites.json':
            fields=('nom_station','date_mise_service','date_fermeture','longitude','latitude','localisation','influence')
        else:
            fields=('nom_station','date_debut','date_fin','nom_poll','id_poll_ue','unite','metrique','statut_valid')
        return dict(**received,status='INSPECTED',rows=len(rows),
                    stations=sorted({site for site,_ in rows}),
                    metadata=[dict(site=site,**{field:r.get(field) for field in fields}) for site,r in rows[:12]])
    with ThreadPoolExecutor(max_workers=3) as pool:
        proofs=list(pool.map(worker,tasks))
    result=dict(scope_sha256=pin,source=url,bounded_gets=len(tasks),responses=proofs,
                body_bytes=sum(r['bytes'] for r in proofs),score_or_fit=False)
    atomically(out,result)
    return result


if __name__=='__main__':
    for row in run()['responses']:
        print(row['file'],row['status'],row.get('rows'),row.get('stations'),row.get('bytes'))
