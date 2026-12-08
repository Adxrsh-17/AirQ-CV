"""Compare a second published monitor archive against the ordinal workbook clock."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import UTC, datetime, timedelta
from io import BytesIO, StringIO
import json
import re
from urllib.parse import urlencode
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .contract import digest
from .v6_india_clock import comparisons
from .v6_india_recovery import col_id, parse_sheet
from .v6_observation_evidence import cache_index, payload
from .v6_recovery_sources import CACHE, OUT, sealed
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, read_station
from .v6_uk_acquire import CACHE as V63_CACHE, OUT as V63, retry_transport
from .v6_uk_benchmark import records

URL="https://airquality.xkdr.org/v1/"


def reference_label(value,cpcb):
    label=datetime.fromisoformat(value)
    if label.tzinfo is not None:
        raise ValueError("Expected XKDR's declared naive archive label")
    offset=timedelta(hours=5,minutes=30) if cpcb else timedelta(0)
    return (label-offset).replace(tzinfo=UTC)


def run():
    spec,seal=sealed("PRINCETON_REFERENCE_PROTOCOL.json")
    p63=json.loads((V63/"AIRQ_ASTRA_V6_3_PRINCETON_CLOCK_CORROBORATION_PROTOCOL.json").read_bytes())
    anchors={int(k):v for k,v in spec["anchors"].items()}
    tn_spec,tn_seal=sealed("PRINCETON_TN_REFERENCE_PROTOCOL.json")
    targets={**anchors,tn_spec["workbook_site"]:tn_spec["site_id"]}
    workbook, _=payload(cache_index(V63_CACHE/"india"),spec["workbook_sha256"],"princeton_research_observations")
    prior=json.loads((V63/"india_princeton_clock_crosscheck.json").read_bytes())
    old_checks={(v["workbook_station"],v["month"]):v for v in prior["station_months"]}
    meta={int(r["workbook_site"]):r for r in records(V63/"india_princeton_station_manifest.csv")}
    cache=BoundedCache(CACHE/"princeton_reference",10_000_000,timeout=10)
    # XKDR publishes the demo key for read-only queries on its public API page.
    token="aqi_demo_wbf92Qx21zX-Wa_Tg8Dx1nXe"
    def get(endpoint,options,kind):
        query=URL+endpoint+("?"+urlencode(options) if options else "")
        return retry_transport(cache,lambda:cache.get(query,300_000,headers={"Authorization":f"Bearer {token}"},request_class="princeton_"+kind))
    authority, ap=get("meta",{},"xkdr_metadata")
    station_body,sr=get("stations",dict(source="us_embassy",format="csv"),"xkdr_station_metadata")
    sites={r["station_id"]:r for r in csv.DictReader(StringIO(station_body.decode("utf-8")))}
    tn_body,tr=get("stations",dict(source="cpcb_caaqm",state="Tamil Nadu",format="csv"),"xkdr_tn_metadata")
    tn=list(csv.DictReader(StringIO(tn_body.decode("utf-8"))))
    sites.update({r["station_id"]:r for r in tn})
    old_mirrors=defaultdict(dict)
    coordinates=defaultdict(set)
    for path,prior_ref in cache_index(V63_CACHE/"india_clock").values():
        if prior_ref["request_class"]!="airnow_clock_anchor":
            continue
        station_id=int(re.search(r"locationid=(\d+)",prior_ref["url"])[1])
        if digest(path)!=prior_ref["sha256"]:
            raise ValueError("Original mirror body hash changed")
        rows,_=read_station(path.read_bytes(),station_id)
        for row in rows:
            coordinates[station_id,row["time"].month].add((row["lat"],row["lon"],row["sensor"]))
            if row["value"] is not None:
                old_mirrors[station_id,row["time"].month][row["time"]]=row["value"]
    data=defaultdict(dict)
    with ZipFile(BytesIO(workbook)) as z:
        parts=z.namelist()
        strings=["".join(item.itertext()).strip() for item in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        runs=tuple(zip(p63["frozen_month_group_first_ordinals"],p63["months"],strict=True))
        for row,items in parse_sheet(z,"sheet1",strings):
            if row<=2:
                continue
            first,month=next((i,m) for i,m in reversed(runs) if row-2>=i)
            offset=row-2-first
            if not 70<=offset<192:
                continue
            for address,value in items:
                sid=col_id(address)-1
                if sid in targets:
                    data[sid,month][offset]=float(value) if value and value!="NaN" else None
    def check(job):
        sid,month=job
        st=targets[sid]; mapped=sites[st]; original=meta[sid]
        cpcb=st.startswith("site_")
        distance=max(abs(float(mapped[a])-float(original[b])) for a,b in (("latitude","lat"),("longitude","lon")))
        body,r=get("measurements",dict(station=st,parameter="PM2.5",start=f"2022-{month:02d}-04",end=f"2022-{month:02d}-08",format="csv"),"xkdr_fixed_reference")
        values={}
        for row in csv.DictReader(StringIO(body.decode("utf-8-sig"))):
            if row["station_id"]!=st or row["parameter_name"]!="PM2.5" or row["unit"].replace("μ","µ") not in {"µg/m³","ug/m3","µg/m3"}:
                raise ValueError("Unverified independent reference station or units")
            label=datetime.fromisoformat(row["collected_at"])
            if not 5<=label.day<=7:
                continue
            t=reference_label(row["collected_at"],cpcb)
            val=float(row["value"])
            if values.setdefault(t,val)!=val:
                raise ValueError("Conflicting reference timestamps")
        hypotheses=[]
        reporting_minutes=sorted({t.minute for t in values})
        for role,delta in (("as_published",0),("candidate_period_end",60 if cpcb else 30)):
            ref={t+timedelta(minutes=delta):v for t,v in values.items()}
            detail=comparisons(data[sid,month],ref,month) if len(reporting_minutes)==1 else []
            ranked=sorted((x for x in detail if x[1]>=24),key=lambda x:x[2],reverse=True)
            off,n,agreement=ranked[0] if ranked else (None,0,None)
            gap=agreement-ranked[1][2] if len(ranked)>1 else None
            hypotheses.append(dict(workbook_site=sid,month=month,reference_id=st,role=role,reference_valid_rows=len(ref),
                reference_sha256=r["sha256"],max_abs_coordinate_delta_deg=distance,geography_pass=distance<=.03,
                reported_utc_minutes="|".join(map(str,reporting_minutes)),
                best_offset_hours=off,pairs=n,agreement=agreement,runner_up_gap=gap,
                clock_check_pass=bool(distance<=.03 and agreement is not None and agreement>=.95 and gap is not None and gap>=.20),
                old_check=old_checks.get(job,{}).get("detail",""),old_match=old_checks.get(job,{}).get("best_agreement")))
        mirror_id={502:8039,503:8557}.get(sid)
        mirror=old_mirrors[mirror_id,month]
        comparisons_between_archives=[]
        for step in range(-14,15):
            shift=timedelta(minutes=30*step)
            pairs=[(x,values[t+shift]) for t,x in mirror.items() if t+shift in values]
            if len(pairs)>=24:
                comparisons_between_archives.append((sum(abs(x-y)<=.11 for x,y in pairs)/len(pairs),step/2,len(pairs)))
        best=max(comparisons_between_archives,default=(None,None,0))
        evidence=dict(workbook_site=sid,month=month,mirror_id=mirror_id,mirror_row_coordinates=sorted(coordinates[mirror_id,month]),
                      xkdr_lat=float(mapped["latitude"]),xkdr_lon=float(mapped["longitude"]),matching_pairs=best[2],
                      best_shift_hours=best[1],best_archive_agreement=best[0])
        return hypotheses,evidence
    with ThreadPoolExecutor(4) as pool:
        comparisons_out=list(pool.map(check,[(sid,m) for sid in targets for m in p63["months"]]))
    results=[row for rows,_ in comparisons_out for row in rows]
    write_csv(OUT/"PRINCETON_REFERENCE_COMPARISONS.csv",results)
    write_json(OUT/"PRINCETON_ARCHIVE_DISAGREEMENT.json",[e for _,e in comparisons_out])
    status=dict(status="QUARANTINED",workbook_hash=digest(next(p for p,r in cache_index(V63_CACHE/"india").values() if r["sha256"]==spec["workbook_sha256"])),
                workbook_secondary_metadata_parts=[p for p in parts if p.startswith(("customXml/","docProps/"))],
                publisher_period_axis_verified=False,clock_by_network_verified=False,
                accepted_targets=0,model_accuracy_used=False,protocol_sha256=seal,archive_metadata_note=json.loads(authority)["timezone_note"],
                reference_metadata_hash=ap["sha256"],reference_registry_hash=sr["sha256"],tn_registry_sha256=tr["sha256"],tn_protocol_sha256=tn_seal,
                passed_as_published=sum(r["clock_check_pass"] for r in results if r["role"]=="as_published"),
                checked_station_months=len(results)//2,reference_bytes=cache.received)
    write_json(OUT/"PRINCETON_CLOCK_EXECUTION.json",status)
    print(json.dumps(status))


if __name__=="__main__":
    run()
