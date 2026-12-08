"""Probe region-subset metadata for historical GFS cycles without downloading fields."""

import xml.etree.ElementTree as ET
from time import perf_counter

import requests

from .contract import read_json
from .v3c_predictability import OUT, save
from .v3c_source_screen import stream_metadata


def run():
    source=read_json(OUT/"source_screen.json")
    rows=[]
    for candidate in source["gfs"]:
        url=candidate["file"]["url"].replace("https://data.gdex.ucar.edu/d084001/",
              "https://tds.gdex.ucar.edu/thredds/ncss/grid/files/g/d084001/")+"/dataset.xml"
        start=perf_counter()
        try:
            metadata=stream_metadata(url,768_000)
            root=ET.fromstring(metadata)
            attributes=[n.get("name") or n.get("id") for n in root.iter()
                        if n.tag.rsplit("}",1)[-1]=="grid"]
            (OUT/f"gfs_metadata_{candidate['cycle']}.xml").write_bytes(metadata)
            rows.append(dict(cycle=candidate["cycle"],url=url,status=200,bytes=len(metadata),
                             grids=len(attributes),selected_names=[n for n in attributes if n and any(
                                 word in n.lower() for word in ("temperature","wind","precipitation","boundary_layer"))],
                             seconds=perf_counter()-start))
        except (requests.RequestException,ET.ParseError,ValueError) as exc:
            response=getattr(exc,"response",None)
            rows.append(dict(cycle=candidate["cycle"],url=url,status=response.status_code if response is not None else
                             type(exc).__name__,seconds=perf_counter()-start))
    save(OUT/"gfs_subset_screen.json",dict(status="MEASURED",metadata=rows,weather_fields_downloaded=0,
         release_evidence="No per-cycle historical publication receipt established by file or subset metadata"))


if __name__=="__main__":
    run()
