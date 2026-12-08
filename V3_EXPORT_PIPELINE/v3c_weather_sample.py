"""Measure a regional wind subset without fitting or asserting release times."""

from datetime import UTC, datetime, timedelta
from io import BytesIO
from time import perf_counter
from urllib.parse import urlencode

import requests
import numpy as np
from scipy.io import netcdf_file

from .contract import ROOT, digest, read_json
from .v3c_predictability import OUT, save
from .v3c_source_screen import stream_metadata

VARS=("u-component_of_wind_height_above_ground","v-component_of_wind_height_above_ground")


def run():
    metadata=read_json(OUT/"gfs_subset_screen.json")["metadata"]
    grid=read_json(ROOT/"V3A_DATASET_VERSION.json")["weather_grid"]
    dx,_,west,_,dy,north=grid["transform"]
    east=west+grid["width"]*dx
    south=north+grid["height"]*dy
    results=[]
    checkpoint=OUT/"gfs_regional_profile.json"
    prior={row["cycle"]:row for row in read_json(checkpoint)["results"]} if checkpoint.is_file() else {}
    for row in metadata:
        if row["status"]!=200:
            continue
        cycle=row["cycle"]
        existing=prior.get(cycle)
        if existing is not None and existing["status"]=="MEASURED":
            if digest(OUT/f"gfs_wind_{cycle}.nc")!=existing["sha256"]:
                raise ValueError("Saved regional weather payload differs from its checksum")
            results.append(existing)
            continue
        time=datetime.strptime(cycle,"%Y%m%d%H").replace(tzinfo=UTC)+timedelta(days=1)
        args=[("var",name) for name in VARS]+[
            ("north",north),("south",south),("west",west),("east",east),("vertCoord",10),
            ("time",time.isoformat().replace("+00:00","Z")),("accept","netcdf3")]
        url=row["url"].removesuffix("/dataset.xml")+"?"+urlencode(args)
        start=perf_counter()
        try:
            body=stream_metadata(url,512_000)
            with netcdf_file(BytesIO(body),mmap=False) as f:
                names=[next(k for k in f.variables if v.replace("-","_") in k.replace("-","_")) for v in VARS]
                for key in names:
                    v=f.variables[key]
                    if not np.isfinite(v[:]).all() or v.units!=b"m/s":
                        raise ValueError("Regional wind response is nonfinite or has unexpected units")
                lat,lon=(next(v[:] for v in f.variables.values() if getattr(v,"standard_name",b"")==k)
                         for k in (b"latitude",b"longitude"))
                if not np.all((lat>=south-.25)&(lat<=north+.25)) or not np.all((lon>=west-.25)&(lon<=east+.25)):
                    raise ValueError("Unexpected regional coordinates")
                if not any(name.startswith("height_above_ground") and np.array_equal(v[:],[10])
                           for name,v in f.variables.items() if name in f.variables[names[0]].dimensions):
                    raise ValueError("Requested 10 m height was not returned")
                references=[v for name,v in f.variables.items() if name in f.variables[names[0]].dimensions
                            and getattr(v,"standard_name",b"")==b"time"]
                if len(references)!=1 or references[0][:].size!=1:
                    raise ValueError("Expected one forecast valid time")
                amount=float(references[0][:].flat[0])
                unit,origin=references[0].units.decode().split(" since ",1)
                valid=datetime.fromisoformat(origin.replace("Z","+00:00"))
                if valid.tzinfo is None:
                    valid=valid.replace(tzinfo=UTC)
                unit=unit.lower().rstrip("s")+"s"
                if unit not in ("hours","minutes","seconds","days") or valid+timedelta(**{unit:amount})!=time:
                    raise ValueError("Forecast valid time differs from the request")
                reference=next(v for v in f.variables.values() if getattr(v,"standard_name",b"")==b"forecast_reference_time")
                reference_units=reference.units.decode().split(" since ",1)
                expected=datetime.strptime(cycle,"%Y%m%d%H").replace(tzinfo=UTC)
                actual=datetime.fromisoformat(reference_units[1].replace("Z","+00:00"))
                if float(reference.data)!=0 or actual!=expected:
                    raise ValueError("Unexpected model cycle")
                points=lat.size*lon.size
            path=OUT/f"gfs_wind_{cycle}.nc"
            path.write_bytes(body)
            results.append(dict(status="MEASURED",cycle=cycle,fields=names,bytes=len(body),points=points,
                                requested_valid_time=time.isoformat(),seconds=perf_counter()-start,sha256=digest(path),url=url))
        except (requests.RequestException,KeyError,StopIteration,ValueError) as exc:
            response=getattr(exc,"response",None)
            results.append(dict(status="FAILED",cycle=cycle,detail=response.status_code if response is not None
                                else f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}",
                                seconds=perf_counter()-start,url=url))
    save(checkpoint,dict(status="MEASURED",results=results,historical_release_verified=False,
                                            used_in_forecasts=False,full_grib_downloads=0))


if __name__=="__main__":
    run()
