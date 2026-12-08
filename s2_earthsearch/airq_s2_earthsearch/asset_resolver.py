"""Probe bounded exact-product alternatives and seal readable native assets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import requests

from .assets import atomic_json, read_json, source_assets
from .native import NATIVE_BANDS


def alternate_urls(asset, product, band, metadata):
    """The original SAFE XML binds the Google path. tileInfo binds the alternate AWS layout."""
    href = asset["href"]
    resolution = abs(int(asset["stac_asset"]["proj:transform"][0]))
    folder, file = href.rsplit("/", 1)
    alternate = (folder.rsplit("/",1)[0] if folder.endswith(f"/R{resolution}m") else f"{folder}/R{resolution}m") + "/" + file
    xml = ElementTree.fromstring((metadata/f"{product}.xml").read_bytes())
    ref = next((el.text for el in xml.iter() if el.tag.rsplit("}",1)[-1] == "IMAGE_FILE" and
                el.text.endswith(f"_B04_10m" if band=="SCL" else f"_B{int(band[1:]):02}_{resolution}m")), None)
    if not ref:
        return [href,alternate]
    loc = product.split("_")[5][1:]
    assert ref.startswith("GRANULE/")
    if band=="SCL":
        ref = ref.replace("/R10m/", "/R20m/").replace("_B04_10m", "_SCL_20m")
    url = f"https://storage.googleapis.com/gcp-public-data-sentinel-2/L2/tiles/{loc[:2]}/{loc[2]}/{loc[3:]}/{product}/{ref}.jp2"
    return list(dict.fromkeys([href,alternate,url]))


def test_range(href):
    with requests.get(href, headers={"Range":"bytes=0-2047"}, stream=True,timeout=(10,20)) as response:
        cr = response.headers.get("Content-Range", "")
        length = response.headers.get("Content-Length")
        return dict(href=href, status=response.status_code, range=cr, content_length=length,
                    usable=response.status_code == 206 and cr.startswith("bytes 0-2047/") and length=="2048")


def resolve_branch(items, metadata):
    planned = {item["id"]: source_assets(item,("SCL",*NATIVE_BANDS),metadata) for item in items}
    products = {item["id"]: item["properties"]["s2:product_uri"] for item in items}
    def probe(job):
        item, band = job
        spec = planned[item][band]
        urls = alternate_urls(spec,products[item],band,metadata) if spec["format"]=="JP2" else [spec["href"]]
        attempts = []
        for href in urls:
            try:
                result = test_range(href)
            except requests.RequestException as error:
                result = dict(href=href, usable=False, error=str(error))
            attempts.append(result)
            if result["usable"]:
                break
        return item,band,attempts
    jobs = [(item,band) for item,assets in planned.items() for band in assets]
    with ThreadPoolExecutor(8) as threads:
        receipts = list(threads.map(probe,jobs))
    problems = []
    for item,band,attempts in receipts:
        spec = planned[item][band]
        spec["range_probes"] = attempts
        if attempts[-1]["usable"]:
            spec["href"] = attempts[-1]["href"]
        else:
            problems.append(f"{item}/{band}")
    return planned, problems


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("items","metadata","out"):
        p.add_argument(f"--{arg}",required=True,type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh source-selection receipt")
    records, unresolved = resolve_branch(read_json(args.items)["features"], args.metadata)
    atomic_json(args.out, dict(assets=records, unresolved=unresolved,
                               order="declared exact asset, same AWS tile alternate resolution path, XML-bound exact SAFE mirror"))
    print(f"{len(records)} products, {len(unresolved)} unresolved assets: {unresolved}", flush=True)
    raise SystemExit(bool(unresolved))
