"""Acquisition shared by the two bounded V6.4 development panels."""

from datetime import timedelta
import json

from .contract import ROOT, digest
from .v6_surface_gefs import decode_sample
from .v6_surface_pilot import write_json
from .v6_surface_sources import HOUR, s3_listing
from .v6_uk_acquire import CACHE as V63_CACHE, retry_transport, transient_get, uk_pmtf_index_range

OUT = ROOT / "experiments/AIRQ_ASTRA_V6_4_RECOVERY_20261202"
CACHE = V63_CACHE.parent / "V6-4-Recovery-20261202"
GEFS = "https://noaa-gefs-pds.s3.amazonaws.com/"


def sealed(name):
    spec = OUT / name
    if digest(spec) != spec.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise ValueError(f"Changed registered protocol {name}")
    return json.loads(spec.read_bytes()), digest(spec)


def eligible(cycle, cutoff, inventory, key):
    for suffix in ("", ".idx"):
        obj = inventory.get(key + suffix)
        if not obj or not cycle <= obj["last_modified"] <= cutoff or not obj["etag"] or obj["size"] <= 0:
            raise ValueError(f"Missing, late or invalid original NOAA asset {key + suffix}")
    return inventory[key], inventory[key + ".idx"]


def forecast_range(cache, url, original, start, stop, kind, ceiling):
    size = stop - start + 1
    if not 0 < size <= ceiling:
        raise ValueError("Outside the registered GRIB message budget")
    return transient_get(cache, url, size, headers={"If-Match": original["etag"], "Range": f"bytes={start}-{stop}"},
                         expected_range=f"bytes {start}-{stop}/{original['size']}", request_class=kind)


def forecast_index(cache, url, original, limit):
    body, receipt = transient_get(cache, url+".idx", limit, headers={"If-Match": original["etag"]})
    if receipt["response_headers"]["ETag"] != original["etag"] or len(body) != original["size"]:
        raise ValueError("Index bytes or ETag did not match original inventory")
    return body, receipt


def chemistry_issue(cache, inventory_cache, issue, leads, stations, protocol_sha, storage):
    saved = storage / f"{issue:%Y%m%d}.json"
    if saved.exists():
        existing = json.loads(saved.read_bytes())
        if existing["protocol_sha256"] != protocol_sha or existing["issue_utc"] != issue.isoformat():
            raise ValueError("Checkpoint does not match registered schedule")
        return existing
    cycle = issue.replace(minute=0)-6*HOUR
    cutoff = issue-timedelta(minutes=15)
    prefix = f"gefs.{cycle:%Y%m%d}/18/chem/pgrb2ap25/gefs.chem.t18z.a2d_0p25.f"
    inventory, source = retry_transport(inventory_cache, lambda: s3_listing(inventory_cache, GEFS, prefix, 90))
    parts, values = {}, {}
    for lead in leads:
        key = f"{prefix}{lead:03d}.grib2"
        obj, index = eligible(cycle, cutoff, inventory, key)
        body, idx = forecast_index(cache, GEFS+key, index, 15_000)
        low, high = uk_pmtf_index_range(body, cycle, lead, obj["size"])
        body, proof = forecast_range(cache, GEFS+key, obj, low, high, "v64_pmtf_message", 3_000_000)
        values[str(lead)], unit = decode_sample(body, stations, cycle, lead)
        parts[str(lead)] = dict(url=GEFS+key, valid=(cycle+lead*HOUR).isoformat(), unit=unit,
                                original_modified=obj["last_modified"].isoformat(), index_modified=index["last_modified"].isoformat(),
                                index_sha256=idx["sha256"], message_sha256=proof["sha256"],
                                etag=obj["etag"], index_etag=index["etag"], byte_range=[low,high])
    receipt = dict(protocol_sha256=protocol_sha, issue_utc=issue.isoformat(), cycle_utc=cycle.isoformat(),
                   catalogue_url=source["url"], catalogue_sha256=source["sha256"], parts=parts, values=values)
    storage.mkdir(parents=True, exist_ok=True)
    write_json(saved, receipt)
    return receipt
