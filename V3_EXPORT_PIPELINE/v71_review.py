"""Build and verify the V6.8–V7.1 review archive using allowlisted evidence only."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from math import isclose, sqrt
import os
from pathlib import Path, PurePosixPath
from statistics import fmean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile


ROOT=Path(__file__).resolve().parents[1]
OUT=Path('experiments/AIRQ_ASTRA_V7_1_DELIVERY_AND_REVIEW_20261202')
ARCHIVE='AIRQ_ASTRA_V71_INDEPENDENT_REVIEW.zip'
PHASES=('v6_8_independent_audit_followup','v6_9_regional_network_and_interval_confirmation',
        'v7_0_new_information_and_incident_warning','v7_1_delivery_diagnostics_and_review')
TESTS=tuple(f'V3_EXPORT_PIPELINE/tests/test_{name}.py' for name in ('v68_followup','v69_network','v70_research','v71_delivery_review'))
DEPS=('numpy','pandas','scipy','scikit-learn','threadpoolctl','joblib','requests','rasterio','affine',
      'pyproj','shapely','pytest','matplotlib','PyYAML','lightgbm')


def digest(path):
    with path.open('rb') as stream:return sha256_stream(stream)


def sha256_stream(stream):
    value=sha256()
    for data in iter(lambda:stream.read(1<<20),b''):value.update(data)
    return value.hexdigest()


def verify_zip(path):
    with ZipFile(path) as z:
        names=z.namelist(); manifest=json.loads(z.read('SHA256SUMS.json'))
        if len(names)!=len(set(names)) or set(names)!=manifest.keys()|{'SHA256SUMS.json'}:
            raise ValueError('Manifest membership mismatch')
        for name,wanted in manifest.items():
            p=PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:raise ValueError('Unsafe archive path')
            with z.open(name) as item:
                if sha256_stream(item)!=wanted:raise ValueError(f'Archive hash differs for {name}')
        if z.testzip() is not None:raise ValueError('ZIP CRC mismatch')
    return manifest


def rows(root,phase,filename):
    bases={68:'AIRQ_ASTRA_V6_8_AUDIT_FOLLOWUP_20261202',69:'AIRQ_ASTRA_V6_9_NETWORK_20261202',
           70:'AIRQ_ASTRA_V7_0_INFORMATION_20261202',71:OUT.name}
    path=root/'experiments'/bases[phase]/f'V{phase}_{filename}'
    stream=gzip.open(path,'rt',encoding='utf-8',newline='') if path.suffix=='.gz' else path.open(newline='',encoding='utf-8')
    with stream:return list(csv.DictReader(stream))


def near(a,b):
    if not isclose(float(a),b,rel_tol=1.e-9,abs_tol=1.e-9):raise ValueError(f'Reported value {a} differs from recalculation {b}')


def average_precision(panel,method,label):
    groups=defaultdict(lambda:[0,0]); positive=0
    for r in panel:
        g=groups[float(r[method])]; g[0]+=1; event=r[label]=='True'; g[1]+=event; positive+=event
    seen=hit=0; ap=0.
    for score in sorted(groups,reverse=True):
        n,h=groups[score]; seen+=n; hit+=h; ap+=h/positive*hit/seen
    return ap


def panels(items,by_cadence=False):
    index=defaultdict(list); keys=set()
    for r in items:
        i,t,c=(datetime.fromisoformat(r[k]) for k in ('issue','terminal','cutoff')); lead=int(r['lead'])
        key=(i,r['site'],lead)
        if key in keys or i-c!=timedelta(hours=1) or t-i!=timedelta(hours=lead):raise ValueError('Duplicate or unpaired forecast')
        keys.add(key); half='H1' if i.month<7 else 'H2'
        for step in ((1,3) if by_cadence else (1,)):
            if i.hour%step==0:
                index[r['lead'],str(step),'all'].append(r); index[r['lead'],str(step),half].append(r)
    return index


def check_count(report,panel):
    if int(report['n'])!=len(panel):raise ValueError('Matched support differs from reported counts')


def optical_and_onset_uncertainty(root):
    from .v70_architecture import paired

    checks=(('ARCHITECTURE','1','graph_pm',18,'y'),('ONSET','3','hazard',9,'onset_window'))
    for name,lead,candidate,family,target in checks:
        p=[r for r in rows(root,70,name+'_PREDICTIONS.csv.gz') if r['lead']==lead]
        r=next(r for r in rows(root,70,name+'_UNCERTAINTY.csv') if (r['lead'],r['fold'],r['candidate'])==(lead,'all',candidate))
        y=[float(x[target]) if target=='y' else x[target]=='True' for x in p]
        a,b=[[(float(x[m])-yy)**2 for x,yy in zip(p,y,strict=True)] for m in (candidate,r['reference'])]
        result=paired([dict(issue=datetime.fromisoformat(x['issue'])) for x in p],a,b,family)
        for field in ('skill','lower','upper','blocks','effective_weight_blocks'):near(r[field],result[field])
    return len(checks)


def numeric(root):
    result={}
    v68=rows(root,68,'FRESH_PREDICTIONS.csv'); by=panels(v68,True); bands=rows(root,68,'INTERVAL_RESULTS.csv')
    seasons={'DJF':(12,1,2),'MAM':(3,4,5),'JJA':(6,7,8),'SON':(9,10,11)}
    for r in bands:
        label=r['stratum']; p=by[r['lead'],'1',label if label in ('H1','H2') else 'all']
        if label in ('events','nonevents'):p=[x for x in p if (x['event']=='True')==(label=='events')]
        if label in seasons:p=[x for x in p if datetime.fromisoformat(x['issue']).month in seasons[label]]
        check_count(r,p); name=r['method']; terms=[]
        for x in p:
            lo,hi,y=(float(x[k]) for k in (name+'_lo',name+'_hi','y'))
            if not 0<=lo<=hi:raise ValueError('Invalid interval')
            terms.append((lo<=y<=hi,hi-lo,hi-lo+10*max(lo-y,y-hi,0)))
        for k,values in zip(('coverage','width','winkler'),zip(*terms),strict=True):near(r[k],fmean(values))
    result['v68_interval_metric_rows']=len(bands)

    for phase,pred,report in [(69,'REGIONAL_PREDICTIONS.csv.gz','CONCENTRATION_RESULTS.csv'),
                              (70,'ARCHITECTURE_PREDICTIONS.csv.gz','ARCHITECTURE_RESULTS.csv')]:
        p=panels(rows(root,phase,pred)); output=rows(root,phase,report)
        for r in output:
            group=p[r['lead'],'1',r['fold']]; check_count(r,group); method=r['method']
            error=[float(x[method])-float(x['y']) for x in group]; mse=fmean(e**2 for e in error)
            near(r['rmse'],sqrt(mse)); near(r['mae'],fmean(map(abs,error)))
            near(r['mse_skill'],1-mse/fmean((float(x[r['reference']])-float(x['y']))**2 for x in group))
        result[f'v{phase}_point_metric_rows']=len(output)

    for phase,index,label,report in [(68,by,'event','TRANSITION_RESULTS.csv'),
                      (69,panels(rows(root,69,'EVENT_PREDICTIONS.csv.gz')),'event','EVENT_RESULTS.csv'),
                      (70,panels(rows(root,70,'ONSET_PREDICTIONS.csv.gz')),'onset_window','ONSET_RESULTS.csv')]:
        output=rows(root,phase,report)
        for r in output:
            g=index[r['lead'],r.get('cadence','1'),r['fold']]; check_count(r,g); method=r['method']
            if r['ap']:near(r['ap'],average_precision(g,method,label))
            if r['brier']:near(r['brier'],fmean((float(x[method])-(x[label]=='True'))**2 for x in g))
        result[f'v{phase}_event_metric_rows']=len(output)

    diagnosis=rows(root,71,'AOD_MATCHED_DIAGNOSTICS.csv'); summaries=rows(root,71,'AOD_DIAGNOSTIC_RESULTS.csv')
    for r in summaries:
        label=r['period']; g=[x for x in diagnosis if label in ('all',x['half'],x['month'].zfill(2))]; check_count(r,g)
        if not g:continue
        b,a=[fmean((float(x[k])-float(x['pm25']))**2 for x in g) for k in ('baseline','optical')]
        near(r['base_mse'],b); near(r['aod_mse'],a)
        near(b-a,float(r['benefit'])-float(r['correction_penalty']))
    result['v71_optical_days']=len(diagnosis)
    result['v70_paired_block_intervals_reproduced']=optical_and_onset_uncertainty(root)
    return result


def catalogue():
    registry=json.loads((ROOT/'V3A_EXPERIMENT_REGISTRY.json').read_bytes()); paths={}; exclusions={}
    for phase in PHASES:
        for name,value in registry[phase]['artifacts_sha256'].items():
            if digest(ROOT/name)!=value:raise ValueError(f'Registered artifact changed: {name}')
            if name.endswith('/audit_initial_onset/V70_ONSET_PREDICTIONS.csv.gz'):
                exclusions[name]=value
                continue
            if name.startswith(('experiments/','V3_EXPORT_PIPELINE/','docs/adr/')):paths[name]=ROOT/name
    # Source dependencies are lightweight and needed for verification in a checkout-free extraction.
    for path in (ROOT/'V3_EXPORT_PIPELINE').glob('*.py'):paths[path.relative_to(ROOT).as_posix()]=path
    for path in (ROOT/'s2_earthsearch/airq_s2_earthsearch').glob('*.py'):paths['airq_s2_earthsearch/'+path.name]=path
    for name in ('V3A_EXPERIMENT_REGISTRY.json','AIRQ_ASTRA_PROJECT_HISTORY.md','pytest.ini',*TESTS,
                 'experiments/AIRQ_ASTRA_V6_5_INFORMATION_20261202/TN_STATION_IDENTITIES.csv',
                 'experiments/AIRQ_ASTRA_V6_7_PREDICTABILITY_20261202/V67_INDIA_OPERATIONAL_FEASIBILITY.md',
                 'experiments/AIRQ_ASTRA_V6_7_PREDICTABILITY_20261202/UK_SHORT_PREDICTIONS.csv',
                 'experiments/AIRQ_ASTRA_V6_7_PREDICTABILITY_20261202/V67_NONDEPLOYABLE_HEADROOM_PREDICTIONS.csv'):
        paths[name]=ROOT/name
    paths['README.md']=ROOT/OUT/'V71_REVIEW_README.md'
    return paths,exclusions


def write_zip(path, files, extra):
    manifest={}
    with ZipFile(path,'x',ZIP_DEFLATED,6) as z:
        for name,p in sorted(files.items()):
            z.write(p,name); manifest[name]=digest(p)
        for name,value in sorted(extra.items()):
            z.writestr(name,value); manifest[name]=sha256(value.encode('utf-8')).hexdigest()
        z.writestr('SHA256SUMS.json',json.dumps(manifest,indent=2)+'\n')
    return manifest


def build():
    start=perf_counter(); paths,exclusions=catalogue(); final=ROOT/ARCHIVE
    if final.exists():raise FileExistsError(final)
    extra={'requirements-review.txt':'\n'.join(f'{k}=={version(k)}' for k in DEPS)+'\n',
           'REVIEW_EXCLUSION_HASHES.json':json.dumps(exclusions,indent=2)+'\n'}
    with TemporaryDirectory(prefix='airq-v71-review-') as tmp:
        base=Path(tmp); sample=base/'sample.zip'; extraction=base/'review'; local=base/'local'; local.mkdir()
        write_zip(sample,paths,extra); verify_zip(sample)
        with ZipFile(sample) as z:z.extractall(extraction)
        clean_env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('TOKEN','KEY','SECRET','PASSWORD','PYTHONPATH','PYTEST'))}
        clean_env['LOCALAPPDATA']=str(local)
        cmd=[sys.executable,'-m','pytest','-q',*TESTS]
        tests=subprocess.run(cmd,cwd=extraction,env=clean_env,text=True,capture_output=True,timeout=90)
        if tests.returncode:raise ValueError('Extracted focused tests failed\n'+tests.stdout[-2000:]+tests.stderr[-500:])
        measured=numeric(extraction)
        focused_summary=tests.stdout.strip().splitlines()[-1]
        extra['REVIEW_OFFLINE_VERIFICATION.json']=json.dumps(dict(focused_tests=focused_summary,numerical_checks=measured,
                                                                 verification_inputs='extracted members only'),indent=2)+'\n'
        staged=base/'final.zip'; expected=write_zip(staged,paths,extra)
        sample_hashes=verify_zip(sample)
        if any(expected[k]!=h for k,h in sample_hashes.items()) or verify_zip(staged)!=expected:
            raise ValueError('Final ZIP differs from verified content')
        with final.open('xb') as out, staged.open('rb') as src:
            for chunk in iter(lambda:src.read(1<<20),b''):out.write(chunk)
    verified=verify_zip(final)
    if verified!=expected:raise ValueError('Final manifest disagrees')
    result=dict(members=len(verified)+1,sha256_entries=len(verified),archive=final.name,size_bytes=final.stat().st_size,
                archive_sha256=digest(final),seconds=perf_counter()-start,focused_tests=focused_summary,
                numerical_checks=measured,zip_integrity=True)
    (ROOT/OUT/'V71_PACKAGE_VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--build',action='store_true'); group.add_argument('--verify',type=Path); group.add_argument('--numeric',action='store_true')
    args=parser.parse_args()
    if args.build:build()
    elif args.verify:print(json.dumps(dict(verified_sha256=len(verify_zip(args.verify)),sha256=digest(args.verify))))
    else:print(json.dumps(numeric(ROOT),indent=2))
