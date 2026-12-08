"""Read admitted development monitoring caches and emit aggregate cadence evidence."""

from collections import Counter, defaultdict
import csv
from datetime import UTC, datetime, timedelta, timezone
import gzip
import io
import json
import os
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import urlsplit
from zipfile import ZipFile

from .contract import ROOT, digest
from .v6_surface_pilot import write_csv, write_json
from .v68_capture import verify as verify_chain
from .v74_cadence import OUT, Q, Series, private_dir, qualification_protocol, report_series

LOCAL=Path(os.environ['LOCALAPPDATA'])/'AirQAstra'
IST=timezone(timedelta(hours=5,minutes=30))
STUDIES=ROOT/'experiments'
POLLS={'PM1','PM2.5','PM10','NO','NO2','NOx','NH3','SO2','CO','O3','Ozone','Benzene','Toluene',
       'Xylene','O Xylene','Eth-Benzene','MP-Xylene'}
SOURCES={
    'OPENAQ_BULK':(STUDIES/'AIRQ_ASTRA_V6_SURFACE_PILOT_20261201/cache',
                   LOCAL/'V6-3-SouthCoast-20261201/india_clock'),
    'AURN':(STUDIES/'AIRQ_ASTRA_V6_2_OBSERVATION_QUALITY_20261201/cache',
            LOCAL/'V6-3-SouthCoast-20261201/observations',LOCAL/'V6-4-Recovery-20261202/observations',
            LOCAL/'V6-8-Audit-Followup-20261202/aurn',LOCAL/'V6-9-Network-20261202/monitor',
            LOCAL/'V7-0-Information-20261202/monitor'),
    'XKDR':(LOCAL/'V6-5-Information-20261202/xkdr',LOCAL/'V6-4-Recovery-20261202/princeton_reference'),
    'CUPIG':(LOCAL/'V6-3-SouthCoast-20261201/india_alternative',LOCAL/'V6-5-Information-20261202/cupig')
}


def numeric_text(raw):
    return raw.decode('utf-8-sig',errors='strict')


def cached(group, domains, path_match, allowed=None):
    used=set()
    for folder in SOURCES[group]:
        for record in sorted(folder.rglob('*.json')):
            receipt=json.loads(record.read_bytes())
            u=urlsplit(receipt.get('url',''))
            if u.hostname not in domains or not path_match(u.path):
                continue
            body=record.with_suffix('.body')
            if receipt.get('http_status')!=200 or not body.exists():
                # Failed acquisitions carry no values.
                continue
            if allowed is not None and not allowed(receipt):
                continue
            if digest(body)!=receipt['sha256']:
                raise ValueError(f'{group} cached observation digest differs')
            if receipt['sha256'] not in used:
                used.add(receipt['sha256'])
                yield u.path,body.read_bytes(),receipt['sha256']


def cpcb(add):
    prior=STUDIES/'AIRQ_ASTRA_V7_2_INDEPENDENT_FOLLOWUP_20261203'
    sources=json.loads((prior/'V72_NATIVE_ACQUISITION.json').read_bytes())['files']
    clocks=json.loads((prior/'V72_NATIVE_DATA_GATE.json').read_bytes())
    for r in sources:
        site,year=r['site'],r['year']
        p=LOCAL/f'V7-2-Native-Eligibility/{site}_{year}.csv'
        if digest(p)!=r['sha256']:
            raise ValueError('CPCB source SHA-256 differs')
        blob=p.read_bytes()
        try:
            s=numeric_text(blob)
        except UnicodeDecodeError:
            s=blob.decode('cp1252')
        records=csv.DictReader(io.StringIO(s))
        columns={n:n.split(' (',1)[0] for n in records.fieldnames if n.split(' (',1)[0] in POLLS}
        clock_ok=clocks[f'{site}/{year}']['clock_verified']
        for r in records:
            t=datetime.fromisoformat(r['Timestamp'].strip())
            if t.year!=year or t.tzinfo or t.minute%15:
                raise ValueError('CPCB archive timestamp outside station year')
            t=t.replace(tzinfo=IST).astimezone(UTC)+Q
            for col,pol in columns.items():
                add(('CPCB_CCR',site,col,pol,year),t,r[col],
                    clock='UTC after IST start hypothesis; aligned PM2.5 only' if clock_ok else 'IST label; physical period unconfirmed',
                    note='Export channel only. Instrument ID, transformations and native cadence unverified.')


def openaq_and_xkdr(add):
    archives=cached('OPENAQ_BULK',{'openaq-data-archive.s3.amazonaws.com'},
                    lambda p:'/records/csv.gz/' in p and p.endswith('.csv.gz'))
    for _,data,_ in archives:
        for r in csv.DictReader(io.StringIO(numeric_text(gzip.decompress(data)))):
            t=datetime.fromisoformat(r['datetime']).astimezone(UTC)
            sensor=r.get('sensors_id') or r.get('sensor_id')
            if not sensor or not r['location_id'] or not r['parameter']:
                raise ValueError('Bulk monitor identity differs')
            add(('OPENAQ_BULK',r['location_id'],sensor,r['parameter'],t.year),
                t,r['value'],clock='UTC as exported; measurement duration absent',
                note='Archive value, with no per-row averaging support or QC in this export.')
    for _,data,_ in cached('XKDR',{'airquality.xkdr.org'},lambda p:p=='/v1/measurements'):
        for r in csv.DictReader(io.StringIO(numeric_text(data))):
            stamp=datetime.fromisoformat(r['collected_at'])
            add(('XKDR_HOURLY',r['station_id'],r['parameter_name']+'/'+r['unit'],r['parameter_name'],stamp.year),
                stamp,r['value'],averaging_minutes=60,clock='Provider hourly label retained',
                note='Downstream compilation using CPCB or AirNow; no independent Chennai instrument corroboration.')


def aurn(add):
    pattern=re.compile(r'/([A-Z0-9]+)(?:_([^/_]+))?_(20(?:1[89]|2[0-5])).csv$')
    for path,data,_ in cached('AURN',{'uk-air.defra.gov.uk'},lambda p:bool(pattern.search(p))):
        match=pattern.search(path)
        site,single,year=match[1],match[2],int(match[3])
        records=iter(csv.reader(io.StringIO(numeric_text(data))))
        header=[next(records) for _ in range(5)]
        if not header[1][0].strip().startswith('All Data GMT hour ending'):
            raise ValueError('Unexpected AURN timestamp declaration')
        if single:
            for row in records:
                if not row or row[0].lstrip().startswith('##') or len(row)!=25:
                    continue
                midnight=datetime.strptime(row[0],'%d-%m-%Y').replace(tzinfo=UTC)
                for h,value in enumerate(row[1:],1):
                    add(('DEFRA_AURN',site,single,single,year),midnight+timedelta(hours=h),value,
                        averaging_minutes=60,clock='GMT hour ending',note='Provider single-channel export, provisional rows excluded.')
        else:
            spec=[(i,name) for i,name in enumerate(header[4][2:],2)
                  if name.strip().lower() not in ('','status','unit')]
            for row in records:
                if not row or not re.match(r'\d{2}-\d{2}-\d{4}$',row[0]):
                    continue
                t=datetime.strptime(row[0],'%d-%m-%Y').replace(tzinfo=UTC)
                h,m=map(int,row[1].split(':'))
                if m or h not in range(25):
                    raise ValueError('AURN recorded hour differs')
                for i,name in spec:
                    value=row[i] if i<len(row) and (i+1>=len(row) or row[i+1].strip().startswith('R')) else None
                    add(('DEFRA_AURN',site,name,name,year),t+timedelta(hours=h),value,
                        averaging_minutes=60,clock='GMT hour ending',note='Only ratified rows from annual provider file.')


def cupig(add):
    for path,data,_ in cached('CUPIG',{'aakash-rihn.org'},lambda p:'/1H_' in p and p.endswith('.zip')):
        year=int(re.search(r'/1H_(20\d{2})',path)[1])
        with ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                if not Path(name).name.startswith('CUPIG_') or not name.endswith('.csv'):
                    continue
                site=Path(name).stem.removeprefix('CUPIG_')
                rows=iter(csv.reader(io.StringIO(numeric_text(z.read(name)))))
                hdr,sub=next(rows),next(rows)
                if hdr[:2]!=['date','dateUTC']:
                    raise ValueError('CUPI-G time schema differs')
                fields=[(i,h) for i,h in enumerate(hdr) if h.strip().lower() in ('pm2.5','co','delta_co') and sub[i]=='mean']
                for row in rows:
                    if not row or not row[1]:
                        continue
                    t=datetime.fromisoformat(row[1].replace('/','-')).replace(tzinfo=UTC)
                    for i,field in fields:
                        add(('CUPIG_CAMPAIGN',site,site+'/'+field,field,year),t,row[i],
                            averaging_minutes=60,clock='UTC hour ending, IST column independently documented',
                            note='Hourly public campaign archive. Sensor ID is campaign-specific.')


def atmosud(add):
    private=private_dir()
    metadata=private/'AtmoSud2025_metadata.json'
    body=private/'AtmoSud2025_measurements.csv'
    meta_proof=json.loads((OUT/'V74_ATMOSUD_REFERENCE_PROBE.json').read_bytes())['objects'][0]
    proof=json.loads((OUT/'V74_ATMOSUD_CSV_PROBE.json').read_bytes())
    if not meta_proof['admitted'] or not proof['admitted'] or digest(metadata)!=meta_proof['sha256'] or digest(body)!=proof['sha256']:
        raise ValueError('External station evidence differs')
    station,=json.loads(metadata.read_bytes())['stations']
    for row in csv.DictReader(io.StringIO(numeric_text(body.read_bytes())),delimiter=';'):
        if (row['id_station']!=station['id_station'] or row['nom_station']!=station['nom_station'] or
            row['polluant_id']!='39' or station['variables']['39']['label']!='PM2.5' or
            row['temporalite']!='quart-horaire' or row['unite']!='µg-m3'):
            raise ValueError('AtmoSud station, pollutant, unit or cadence differs')
        start=datetime.fromisoformat(row['date_debut'])
        if not datetime(2025,4,1,tzinfo=UTC)<=start<=datetime(2025,4,15,tzinfo=UTC) or start.utcoffset()!=timedelta():
            raise ValueError('AtmoSud source date support differs')
        add(('ATMOSUD_REGULATORY','FR03014','39','PM2.5',2025),start+Q,
            row['valeur'] if row['validation']=='validée' else None,
            averaging_minutes=15,actual_averaging_verified=True,anchor_verified=True,qc_verified=True,
            permitted_use=True,clock='Explicit UTC period start plus 15 minutes',
            note='Provider-validated reference sample. Instrument epoch and same-station independent corroboration outstanding.')


def inherited_evidence():
    prior=STUDIES/'AIRQ_ASTRA_V6_3_SURFACE_BENCHMARK_20261201'
    path=prior/'india_princeton_station_manifest.csv'
    for row in csv.DictReader(io.StringIO(numeric_text(path.read_bytes()))):
        n=sum(int(row[k]) for k in ('jan_finite','apr_finite','jul_finite','oct_finite'))
        yield dict(source='PRINCETON_QC',station=row['workbook_site'],sensor='workbook PM2.5 column',
                   pollutant='PM2.5',year=2022,clock='Nominal month-hour index; UTC mapping quarantined',
                   note='Sealed V6.3 station counts, workbook never promoted.',labels=2952,numeric_unique_times=n,
                   cadence_gate='INSUFFICIENT_OR_QUARANTINED')
    chain=verify_chain(LOCAL/'V70-OpenAQ-One-Shot/receipts.db')
    if chain['receipts']!=5:
        raise ValueError('One-shot cache receipt count differs')
    import sqlite3
    from contextlib import closing
    db=LOCAL/'V70-OpenAQ-One-Shot/receipts.db'
    with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as conn:
        for record,body in conn.execute('select record,body from chain'):
            d=json.loads(body)
            if 'obs' in d:
                yield dict(source='OPENAQ_V70_FILTERED_RECEIPT',station=json.loads(record)['source'].removeprefix('openaq_'),
                           sensor=str(d['sensor']),pollutant='PM2.5',year=2026,numeric_unique_times=len(d['obs']),
                           note='Legacy validator discarded all sub-hour payload records; zero admitted does not establish zero delivered.',
                           cadence_gate='INSUFFICIENT_OR_QUARANTINED')


def run():
    start=perf_counter()
    marker=OUT/'V74_MEASUREMENT_AUDIT_EXECUTION.json'
    if marker.exists():
        raise FileExistsError('V7.4 measurement audit already sealed')
    config=qualification_protocol()['phase_screen']
    items=defaultdict(Series)
    notes={}
    def add(key,t,value,**evidence):
        notes[key]=evidence
        items[key].append(t,value)
    for reader in (cpcb,openaq_and_xkdr,aurn,cupig,atmosud):
        reader(add)
    audits=[]
    for k,series in sorted(items.items()):
        evidence=notes[k]
        ids=dict(zip(('source','station','sensor','pollutant','year'),k,strict=True))
        audits.append(dict(**ids,averaging_minutes=evidence.get('averaging_minutes'),
                           clock=evidence['clock'],note=evidence['note'],**report_series(series,evidence,config)))
    audits.extend(inherited_evidence())
    columns=list(dict.fromkeys(k for r in audits for k in r))
    output=OUT/'V74_MEASUREMENT_INTEGRITY_AUDIT.csv'
    write_csv(output,[{k:r.get(k) for k in columns} for r in audits])
    result=dict(seconds=perf_counter()-start,rows=len(audits),
                source_rows=Counter(r['source'] for r in audits),outcomes=Counter(r['cadence_gate'] for r in audits),
                audit_sha256=digest(output),openaq_requests=0,independent_confirmation_targets_accessed=False)
    write_json(marker,result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    run()
