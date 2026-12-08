"""Read-only provider adapters for the registered V6 station feasibility pilot."""

import csv
from datetime import UTC, datetime, timedelta
from gzip import GzipFile
import hashlib
from io import BytesIO, StringIO
import json
import math
from pathlib import Path
import re
from time import perf_counter
from threading import Lock, local
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

import numpy as np
from rasterio.io import MemoryFile
import requests

from .contract import utc
from .v3a_dataset import atomic
from .v3d_gfs_source import NODD, object_prefix


OPENAQ = "https://openaq-data-archive.s3.amazonaws.com/"
COLLECTION = "aqc_tavg_1hr_glo_L1440x721_slv"
NCCS = f"https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/v2/fcst/{COLLECTION}"
DATASHARE = "https://portal.nccs.nasa.gov/datashare/gmao/geos-cf/v2/fcst/"
HOUR = timedelta(hours=1)
DAY = timedelta(days=1)


class BoundedCache:
    """Persist first-retrieval receipts and enforce a conservative payload ceiling."""

    def __init__(self, root, limit, timeout=18):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.journal = self.root / "requests.jsonl"
        self.limit, self.timeout = limit, timeout
        self.attempts = [json.loads(line) for line in self.journal.read_text(encoding="utf-8").splitlines()] if self.journal.exists() else []
        self.received = sum(row["bytes_received"] for row in self.attempts)
        self.cache_hits = 0
        self.lock = Lock()
        self.held_bytes = 0
        self.worker = local()

    def get(self, url, limit, *, headers=None, request_class="metadata", expected_range=None, method="GET"):
        if urlsplit(url).scheme != "https" or limit < 1:
            raise ValueError("Expected a bounded HTTPS source request")
        headers = headers or {}
        request_key = json.dumps([url, headers] if method == "GET" else [method, url, headers], sort_keys=True)
        key = hashlib.sha256(request_key.encode()).hexdigest()
        body_path = self.root / (key + ".body")
        receipt_path = self.root / (key + ".json")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            body = body_path.read_bytes()
            if len(body) > limit or hashlib.sha256(body).hexdigest() != receipt["sha256"]:
                raise ValueError("Cached body did not match its receipt or request bound")
            with self.lock:
                self.cache_hits += 1
            return body, receipt
        with self.lock:
            if self.received + self.held_bytes + limit > self.limit:
                raise ValueError("Pilot payload budget exhausted")
            self.held_bytes += limit
        started = perf_counter()
        received = bytearray()
        row = dict(request_class=request_class, url=url, cache_key=key, request_headers=headers,
                   http_status=None, first_retrieved_utc=None, error=None, method=method)
        try:
            if not hasattr(self.worker, "session"):
                self.worker.session = requests.Session()
            with self.worker.session.request(method, url, headers=headers, stream=True,
                                             timeout=(self.timeout, self.timeout)) as response:
                row["http_status"] = response.status_code
                row["first_retrieved_utc"] = datetime.now(UTC).isoformat()
                row["response_headers"] = {name: response.headers.get(name) for name in (
                    "Content-Type", "Content-Length", "Last-Modified", "ETag", "Content-Range")}
                wanted_status = 206 if expected_range else 200
                if response.status_code != wanted_status:
                    raise ValueError(f"HTTP {response.status_code}, expected {wanted_status}")
                if expected_range and (response.headers.get("Content-Range") != expected_range or
                                       response.headers.get("ETag") != headers["If-Match"]):
                    raise ValueError("Byte range identity did not match the pinned object")
                length = response.headers.get("Content-Length")
                if method == "GET" and length is not None and int(length) > limit:
                    raise ValueError("Response size exceeds the request ceiling")
                for block in response.iter_content(chunk_size=2048):
                    received.extend(block)
                    if len(received) > limit:
                        raise ValueError("Response exceeded the request ceiling")
                if expected_range and len(received) != limit:
                    raise ValueError("Truncated pinned range")
        except (ValueError, requests.RequestException, OSError) as exc:
            row["error"] = str(exc)[:240]
        row.update(bytes_received=len(received), seconds=perf_counter() - started,
                   sha256=hashlib.sha256(received).hexdigest())
        with self.lock:
            self.held_bytes -= limit
            self.received += len(received)
            with self.journal.open("a", encoding="utf-8") as journal:
                journal.write(json.dumps(row, allow_nan=False) + "\n")
            self.attempts.append(row)
        if row["error"]:
            raise ValueError(f"{url.split('?')[0]}: {row['error']}")
        temporary = body_path.with_suffix(".part")
        temporary.write_bytes(received)
        temporary.replace(body_path)
        atomic(receipt_path, json.dumps(row, indent=2) + "\n")
        return bytes(received), row


def s3_listing(cache, base, prefix, max_keys):
    from urllib.parse import urlencode

    url = base + "?" + urlencode({"list-type": 2, "prefix": prefix, "max-keys": max_keys})
    body, receipt = cache.get(url, 115_000 if base == NODD else 65_000 if "noaa-gefs-pds" in base else 24_000)
    root = ET.fromstring(body)
    return {
        row.findtext("{*}Key"): {
            "last_modified": utc(row.findtext("{*}LastModified")),
            "size": int(row.findtext("{*}Size")),
            "etag": row.findtext("{*}ETag"),
        }
        for row in root.findall("{*}Contents")
    }, receipt


def op_object(station, day):
    return (f"records/csv.gz/locationid={station}/year={day:%Y}/month={day:%m}/"
            f"location-{station}-{day:%Y%m%d}.csv.gz")


def read_station(body, station):
    """Decode declared OpenAQ parameters; preserve observed values and sensor IDs."""
    with GzipFile(fileobj=BytesIO(body)) as zipped:
        expanded = zipped.read(400_001)
    if len(expanded) > 400_000:
        raise ValueError("Unexpected daily station CSV expansion")
    source = csv.DictReader(StringIO(expanded.decode("utf-8-sig")))
    columns = set(source.fieldnames or [])
    sensor_keys = columns & {"sensor_id", "sensors_id"}
    if len(sensor_keys)!=1 or {"location_id", "datetime", "parameter", "units", "value"} - columns:
        raise ValueError("Unexpected OpenAQ station CSV schema")
    sensor_key, = sensor_keys
    rows = []
    for row in source:
        if row["parameter"].lower() != "pm25":
            continue
        if int(row["location_id"]) != station or row["units"].replace("μ", "µ").lower() not in {
            "µg/m³", "µg/m3", "ug/m3", "ug/m³"
        }:
            raise ValueError("PM2.5 location or units did not match")
        value = float(row["value"]) if row["value"].strip() else None
        rows.append(dict(time=utc(row["datetime"]), original_time=row["datetime"],
                         sensor=row[sensor_key], value=value if value is not None and math.isfinite(value) else None,
                         lat=float(row["lat"]) if row.get("lat") else None, lon=float(row["lon"]) if row.get("lon") else None,
                         raw_units=row["units"]))
    return rows, source.fieldnames


def native_cell(lat, lon):
    j, i = round((lat + 90) * 4), round((lon + 180) * 4)
    return j, i, j / 4 - 90, i / 4 - 180


def nccs_cycle(cycle):
    return f"{NCCS}/{COLLECTION}.{cycle:%Y%m%d_%H}z"


def geos_origin_files(cycle, issue):
    folder = DATASHARE + f"{cycle:Y%Y/M%m/D%d}/"
    valid = [issue+HOUR/2, issue+71*HOUR+HOUR/2]
    return folder, [
        f"GEOS.cf.fcst.{COLLECTION}.{cycle:%Y%m%d_%H}z%2B{time:%Y%m%d_%H%M}z.R0.nc4"
        for time in valid
    ]


def geos_metadata(body, cycle, issue):
    das = body.decode("utf-8")
    if ('String title "GEOS-CF (Composition Forecast)"' not in das or
            not re.search(r'pm25_rh35\s*\{[^}]+ug m-3', das) or
            das.count("resolution 0.25;") != 2):
        raise ValueError("Unknown GEOS-CF forecast or PM2.5 field")
    time = re.search(r'\n\s*time\s*\{([^}]+)', das)
    if not time or 'String grads_step "60mn";' not in time[1]:
        raise ValueError("Unexpected GEOS time cadence")
    first, last = [datetime.strptime(value, "%H:%Mz%d%b%Y").replace(tzinfo=UTC)
                   for value in re.findall(r'String (?:minimum|maximum) "([^"]+)"', time[1])]
    count_match = re.search(r'grads_size "?([0-9]+)"?;', time[1])
    if count_match is None:
        raise ValueError("Missing GEOS-CF time dimension")
    count = int(count_match[1])
    if first != cycle + HOUR/2 or last != first + HOUR*(count-1):
        raise ValueError("GEOS-CF interval centres do not align to the named initialization")
    offset = int((issue - cycle) / HOUR)
    if not 0 <= offset <= count - 72 or count > 240:
        raise ValueError("GEOS-CF field does not span all target windows")
    imported = re.search(r'String history "([^"]+)"', das)
    return offset, count, imported[1] if imported else ""


def geos_values(body, expected_count):
    """Decode a single projected array from the GrADS OPeNDAP ASCII endpoint."""
    raw = body.decode("ascii")
    if not raw.startswith(f"pm25_rh35, [{expected_count}][1][1][1]"):
        raise ValueError("Invalid GEOS-CF data response")
    values = []
    for line in raw.splitlines()[1:]:
        row = re.fullmatch(r"\s*\[(\d+)\]\[0\]\[0\]\s*,\s*([^,\s]+)\s*", line)
        if row:
            if int(row[1]) != len(values):
                raise ValueError("Unexpected GEOS-CF projection order")
            value = float(row[2])
            values.append(value if math.isfinite(value) and 0 <= value < 1e14 else None)
    if len(values) != expected_count:
        raise ValueError(f"Unexpected GEOS-CF subset length {len(values)}")
    return values


def geos_fetch(cache, endpoint, offset, j, i, limit):
    url = f"{endpoint}.ascii?pm25_rh35[{offset}:1:{offset+71}][0:1:0][{j}:1:{j}][{i}:1:{i}]"
    data, receipt = cache.get(url, limit, request_class="chemistry_subset")
    return geos_values(data, 72), receipt["sha256"]


def gfs_listing(cache, cycle, issue, leads, margin):
    prefix = object_prefix(cycle)
    listed, receipt = s3_listing(cache, NODD, prefix, 180)
    assets = {}
    for lead in leads:
        key = f"{prefix}{lead:03d}"
        if key in listed:
            obj = listed[key]
            assets[lead] = dict(obj, url=NODD+key,
                                eligible=cycle <= obj["last_modified"] <= issue - timedelta(minutes=margin) and
                                bool(re.fullmatch(r'"[0-9a-f]{32}(?:-\d+)?"', obj["etag"])))
    return assets, receipt["sha256"]


def grib_ranges(index, cycle, lead, fields, total):
    parsed = [line.split(":") for line in index.decode("ascii").splitlines() if line]
    offsets = [int(row[1]) for row in parsed] + [total]
    if not offsets or sorted(set(offsets)) != offsets or len(offsets) == 1:
        raise ValueError("Invalid GFS index offsets")
    for name, key in fields.items():
        hits = [i for i, row in enumerate(parsed) if row[2] == f"d={cycle:%Y%m%d%H}" and
                row[3:5] == key and row[5] in (f"{lead} hour fcst", f"{lead//24} day fcst" if lead%24 == 0 else "")]
        if len(hits) != 1:
            raise ValueError(f"Expected one indexed GFS field {name} at lead {lead}")
        i, = hits
        yield name, offsets[i], offsets[i+1] - 1


def gfs_points(cache, asset, cycle, lead, fields, stations):
    if not asset["eligible"]:
        raise ValueError("GFS archive timestamp has insufficient issue-time margin")
    index, _ = cache.get(asset["url"] + ".idx", 135_000)
    output, hashes = {s["id"]: {} for s in stations}, {}
    for name, low, high in grib_ranges(index, cycle, lead, fields, asset["size"]):
        length = high - low + 1
        if not 0 < length <= 5_000_000:
            raise ValueError("GFS GRIB message outside registered subset limit")
        headers = {"Range": f"bytes={low}-{high}", "If-Match": asset["etag"]}
        bounds = f"bytes {low}-{high}/{asset['size']}"
        data, receipt = cache.get(asset["url"], length, headers=headers, expected_range=bounds,
                                  request_class="weather_grib_message")
        with MemoryFile(data, ext=".grib2") as mem, mem.open() as field:
            tags = field.tags(1)
            ready_time = int((cycle + lead*HOUR).timestamp())
            if (field.count != 1 or not np.allclose(field.res, [.25, .25]) or
                    int(tags["GRIB_REF_TIME"].split()[0]) != int(cycle.timestamp()) or
                    int(tags["GRIB_VALID_TIME"].split()[0]) != ready_time):
                raise ValueError("Decoded GFS grid/init/valid time failed verification")
            unit = tags["GRIB_UNIT"].strip("[]")
            if unit not in ({"m", "gpm"} if name == "pblh" else {"m/s", "m s-1"}):
                raise ValueError(f"Unexpected GFS {name} unit {unit}")
            for station, value in zip(stations, field.sample([(s["lon"], s["lat"]) for s in stations]), strict=True):
                val = float(value[0])
                if not math.isfinite(val) or (name == "pblh" and val < 0):
                    raise ValueError("Invalid GFS value")
                output[station["id"]][name] = val
        hashes[name] = receipt["sha256"]
    return output, hashes
