"""Check two public AirNow site copies against Princeton's ordinal-hour axis."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO
import json
import math
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .v6_india_recovery import NS, col_id, parse_sheet
from .v6_observation_evidence import cache_index, payload
from .v6_surface_pilot import write_csv, write_json
from .v6_surface_sources import BoundedCache, HOUR, OPENAQ, op_object, read_station, s3_listing
from .v6_uk_acquire import CACHE, OUT


def comparisons(series, observed, month):
    start = datetime(2022, month, 1, tzinfo=UTC)
    result = []
    for step in range(-14,5):
        off = timedelta(minutes=30*step)
        pairs = [(x, observed[t]) for index,x in series.items()
                 if x is not None and (t:=start+index*HOUR+off) in observed]
        result.append((step/2,len(pairs),sum(abs(x-y)<=.11 for x,y in pairs)/len(pairs) if pairs else None))
    return result


def run():
    start=perf_counter()
    scope=json.loads((OUT/"AIRQ_ASTRA_V6_3_PRINCETON_CLOCK_CORROBORATION_PROTOCOL.json").read_text(encoding="utf-8"))
    reference=json.loads((OUT/"india_princeton_recovery.json").read_text(encoding="utf-8"))
    body,_=payload(cache_index(CACHE/"india"),reference["workbook_sha256"],"princeton_research_observations")
    sites={s["workbook_id"]:s for s in scope["anchors"]}
    with ZipFile(BytesIO(body)) as workbook:
        strings=["".join(row.itertext()).strip() for row in ET.fromstring(workbook.read("xl/sharedStrings.xml"))]
        coordinates={}
        for number,r in parse_sheet(workbook,"sheet2",strings):
            v=[c[1] for c in r]
            if number>1 and v and v[0] and int(v[0]) in sites:
                if v[1]!="US Air Now": raise ValueError("Crosscheck station network changed")
                coordinates[int(v[0])]=(float(v[2]),float(v[3]))
        starts=scope["frozen_month_group_first_ordinals"]
        monthly=defaultdict(dict)
        for row,cells in parse_sheet(workbook,"sheet1",strings):
            if row<=2: continue
            index=row-2
            end=max(i for i,s in enumerate(starts) if s<=index)
            within=index-starts[end]
            if within not in range(70,170): continue
            month=scope["months"][end]
            for address,value in cells:
                sid=col_id(address)-1
                if sid in sites:
                    monthly[sid,month][within]=float(value) if value and value!="NaN" else None
    cache=BoundedCache(CACHE/"india_clock",scope["maximum_download_bytes"])
    def check(sid,month):
        fixture=sites[sid]; station=fixture["openaq_id"]
        lon,lat=coordinates[sid]
        days=[datetime(2022,month,d,tzinfo=UTC) for d in scope["calendar_days"]]
        prefix=op_object(station,days[0]).rsplit("/",1)[0]+"/"
        matches={}
        note=""
        try:
            entries,_=s3_listing(cache,OPENAQ,prefix,40)
            for day in days:
                key=op_object(station,day)
                if key not in entries: continue
                obj=entries[key]
                data,receipt=cache.get(OPENAQ+key,25_000,headers={"If-Match":obj["etag"]},request_class="airnow_clock_anchor")
                if receipt["response_headers"]["ETag"]!=obj["etag"] or len(data)!=obj["size"]:
                    raise ValueError("Unpinned AirNow mirror bytes")
                values,_=read_station(data,station)
                for row in values:
                    if row["lat"] is None or row["lon"] is None or any(abs(x-y)>fixture["max_station_coordinate_degrees"]
                            for x,y in ((row["lat"],lat),(row["lon"],lon))):
                        raise ValueError("Coordinates do not uniquely corroborate the Princeton site")
                    t=row["time"]
                    if row["value"] is not None and math.isfinite(row["value"]):
                        old=matches.setdefault(t,row["value"])
                        if old!=row["value"]: raise ValueError("Conflicting duplicated AirNow anchors")
        except (ValueError,OSError,KeyError) as exc:
            matches.clear()
            note=str(exc)[:220]
        if len(matches)>1 and any((b-a)%HOUR for a,b in zip(sorted(matches)[:-1],sorted(matches)[1:])):
            matches.clear()
            note="Mirror has mixed reporting intervals"
        rows=comparisons(monthly[sid,month],matches,month)
        supported=sorted((r for r in rows if r[1]>=24),key=lambda row:row[2],reverse=True)
        passed=bool(len(supported)>1 and supported[0][2]>=.95 and supported[0][2]-supported[1][2]>=.20)
        summary=dict(workbook_station=sid,mirror_station=station,month=month,mirror_observations=len(matches),detail=note,
                     supported_hypotheses=len(supported),best_offset_h=supported[0][0] if supported else None,
                     best_pairs=supported[0][1] if supported else 0,best_agreement=supported[0][2] if supported else None,
                     confirmed=passed)
        return summary,[dict(workbook_station=sid,month=month,offset_h=o,pairs=n,agree=f) for o,n,f in rows]
    with ThreadPoolExecutor(5) as pool:
        output=list(pool.map(lambda pair:check(*pair),[(sid,month) for sid in sites for month in scope["months"]]))
    summary=[s for s,_ in output]
    consistent=len({v["best_offset_h"] for v in summary})==1 and all(v["confirmed"] for v in summary)
    write_csv(OUT/"india_princeton_clock_hypotheses.csv",[r for _,rows in output for r in rows])
    result=dict(clock_mapping_corroborated=consistent,station_months=summary,logged_body_bytes=cache.received,
                seconds=perf_counter()-start,upstream_cpcb_replay_promoted=False)
    write_json(OUT/"india_princeton_clock_crosscheck.json",result)
    print(json.dumps(result))


if __name__=="__main__":
    run()
