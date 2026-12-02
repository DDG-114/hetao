"""Read the issued NWS Pacific Southwest sky-cover grids used by the Stanford day-ahead forecasts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, time as clock_time, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

import eccodes as ec
import numpy as np
import requests

from .coastal_weather import SITES
from .run import file_hash, save_json

SERVER = "https://www.ncei.noaa.gov/thredds"
COLLECTION = "model-ndfd-file_kwbn-old"
DAILY_NAME = re.compile(r"YAQZ98_KWBN_(\d{12})$")
HEADER = re.compile(rb"(YAQ[A-Z]\d\d) KWBN (\d{6})(?: [A-Z]{3})?[\r\n]+$")
PACIFIC = ZoneInfo("America/Los_Angeles")
EXTRACTOR_SHA256 = file_hash(Path(__file__))
HTTP = requests.Session()
GRID = {}
GRID_KEYS = ("gridType", "Nx", "Ny", "latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees",
             "DxInMetres", "DyInMetres", "LoVInDegrees", "Latin1InDegrees", "Latin2InDegrees",
             "iScansNegatively", "jScansPositively", "jPointsAreConsecutive", "alternativeRowScanning")


def fetch(url, path, zipped=False):
    if path.is_file():
        return gzip.decompress(path.read_bytes()) if zipped else path.read_bytes()
    for attempt in range(5):
        try:
            response = HTTP.get(url, timeout=(15, 90))
            if response.status_code == 404:
                return None
            response.raise_for_status()
            data = response.content
            if zipped:
                ET.fromstring(data)
            elif not data:
                # Some historical listings point to a genuinely empty WMO object. Confirm the origin's byte count.
                probe = HTTP.get(url, headers={"Range":"bytes=0-0"}, timeout=(15,45))
                total = probe.headers.get("Content-Range", "")
                if probe.status_code in (206,416) and total.endswith("/0"):
                    return b""
                raise ValueError(f"Unconfirmed empty response for {url}")
            elif b"GRIB" not in data[:512] or not data.rstrip().endswith(b"7777"):
                raise ValueError(f"Unexpected NDFD payload for {url}")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(data, compresslevel=2, mtime=0) if zipped else data)
            tmp.replace(path)
            return data
        except (requests.RequestException, ValueError, ET.ParseError):
            if attempt == 4:
                raise
            time.sleep(1 + attempt * 2)


def issued_timestamp(stamp):
    return int(datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=timezone.utc).timestamp())


def read_clock(message, prefix):
    day = ec.codes_get(message, prefix + "Date")
    hhmm = ec.codes_get(message, prefix + "Time")
    return issued_timestamp(f"{day:08d}{hhmm:04d}")


def packed_point_index(position, nx, alternate_rows):
    """Convert ecCodes' geometrical nearest-point index into the GRIB values scan order."""
    row, column = divmod(position, nx)
    if alternate_rows and row % 2:
        column = nx - 1 - column
    return row * nx + column


def locations(handle):
    geometry = tuple(ec.codes_get(handle, k) for k in GRID_KEYS)
    if geometry not in GRID:
        if geometry[0] != "lambert" or tuple(geometry[-4:-1]) != (0, 1, 0):
            raise ValueError("Unexpected Pacific Southwest grid or scan direction")
        nx, alternate_rows = int(geometry[1]), bool(geometry[-1])
        points = []
        for site, (lat, lon) in SITES.items():
            point = ec.codes_grib_find_nearest(handle, lat, lon)[0]
            if float(point.distance) > 5.:
                raise ValueError(f"Forecast grid does not contain {site}")
            packed = packed_point_index(int(point.index), nx, alternate_rows)
            decoded = ec.codes_get_elements(handle, "values", [packed])[0]
            if not np.isclose(decoded, point.value, rtol=0, atol=1e-6, equal_nan=True):
                raise ValueError(f"Packed storage and geographical lookup disagree for {site}")
            points.append(dict(site=site, index=int(point.index), packed_index=packed,
                               latitude=float(point.lat), longitude=(float(point.lon) + 180) % 360 - 180,
                               distance_km=float(point.distance)))
        GRID[geometry] = points
    return GRID[geometry]


def read_bulletin(path, stamp):
    raw = path.read_bytes()
    p, count, duplicates = 0, 0, 0
    fields, grids = {}, {}
    seen, ambiguous = set(), set()
    while True:
        j = raw.find(b"GRIB", p)
        if j < 0:
            break
        header = HEADER.search(raw[p:j])
        size = int.from_bytes(raw[j+8:j+16], "big")
        block = raw[j:j+size]
        if not header or size < 20 or len(block) != size or block[-4:] != b"7777":
            raise ValueError(f"Malformed GRIB record in {path.name}")
        p = j + size
        inner_stamp = header.group(2).decode("ascii")
        outer = datetime.fromtimestamp(stamp, timezone.utc)
        # Files can be archived on either side of midnight. Resolve the printed day to its nearest actual UTC date.
        dates = [outer.date() + timedelta(days=d) for d in (-1, 0, 1)]
        days = [d for d in dates if d.day == int(inner_stamp[:2])]
        if len(days) != 1:
            raise ValueError("Ambiguous WMO day in NDFD archive")
        inner = issued_timestamp(days[0].strftime("%Y%m%d") + inner_stamp[2:])
        digest = hashlib.sha256(block).hexdigest()
        count += 1
        if (inner, digest) in seen:
            duplicates += 1
            continue
        seen.add((inner, digest))
        handle = ec.codes_new_from_message(block)
        try:
            keys = ("centre", "discipline", "parameterCategory", "parameterNumber", "typeOfLevel",
                    "stepType", "productDefinitionTemplateNumber", "stepUnits")
            signature = tuple(ec.codes_get(handle, k) for k in keys)
            if signature != ("8", 0, 6, 1, "surface", "instant", 0, 1):
                raise ValueError(f"GRIB record is not an instantaneous NWS total cloud forecast: {signature}")
            ref, target = read_clock(handle, "data"), read_clock(handle, "validity")
            if target < ref:
                raise ValueError("NDFD forecast validity precedes its reference")
            points = locations(handle)
            grid_hash = hashlib.sha256(json.dumps(points, sort_keys=True).encode()).hexdigest()
            grids[grid_hash] = points
            key = (ref, target)
            if key in fields:
                # A revised field at the same valid time is excluded, even when only the gridded payload differs.
                if fields[key]["message_sha256"] != digest:
                    ambiguous.add(key)
                else:
                    fields[key]["available"] = max(fields[key]["available"], inner)
                continue
            vals = ec.codes_get_elements(handle, "values", [x["packed_index"] for x in points])
            cloud = [None if not 0. <= value <= 100. else float(value)/100. for value in vals]
            fields[key] = dict(issued=stamp, reference=ref, available=max(stamp, inner, ref), valid=target,
                               cloud=cloud, grid_sha256=grid_hash, message_sha256=digest)
        finally:
            ec.codes_release(handle)
    if not fields:
        raise ValueError(f"No native sky-cover fields in {path.name}")
    for key in ambiguous:
        fields.pop(key)
    return sorted(fields.values(), key=lambda v:(v["reference"], v["valid"])), grids, dict(
        records=count, duplicate_messages=duplicates, conflicting_valid_times=len(ambiguous))


def daily(job):
    folder, day, reparse = job
    ymd = day.strftime("%Y%m%d")
    cache = folder/"days"/(ymd+".json")
    if cache.is_file() and not reparse:
        cached = json.loads(cache.read_text())
        if cached.get("extractor_sha256") == EXTRACTOR_SHA256:
            return cache
    cutoff = datetime.combine(day, clock_time(0), tzinfo=PACIFIC).timestamp() - 900
    rel = f"{COLLECTION}/{day:%Y%m}/{ymd}"
    catalog = folder/"catalog"/(ymd+".xml.gz")
    xml = fetch(f"{SERVER}/catalog/{rel}/catalog.xml", catalog, True)
    listed = {}
    if xml is not None:
        for item in ET.fromstring(xml).iter():
            key = item.get("urlPath", "")
            match = DAILY_NAME.fullmatch(key.rsplit("/", 1)[-1])
            if match and key.startswith(rel+"/"):
                stamp = issued_timestamp(match.group(1))
                listed[stamp] = key
    chosen = set()
    for minutes in (30, 90):
        older = sorted(s for s in listed if cutoff-86400 <= s <= cutoff - minutes*60)
        chosen.update(older[-2:])
    receipts, rows, grids = [], [], {}
    for stamp in sorted(chosen):
        key = listed[stamp]
        path = folder/"raw"/key.rsplit("/", 1)[-1]
        payload = fetch(f"{SERVER}/fileServer/{key}", path)
        if not payload:
            reason = "HTTP 404" if payload is None else "native object has zero bytes"
            receipts.append(dict(url=key, missing=True, reason=reason))
            continue
        extracted, positions, stats = read_bulletin(path, stamp)
        grids.update(positions)
        rows.extend(extracted)
        receipts.append(dict(url=key, sha256=file_hash(path), bytes=path.stat().st_size, **stats))
    result = dict(date=str(day), extractor_sha256=EXTRACTOR_SHA256,
                  catalog_sha256=file_hash(catalog) if catalog.exists() else None,
                  listed=len(listed), files=receipts, fields=rows, grids=grids)
    tmp = cache.with_suffix(".tmp")
    save_json(tmp, result)
    tmp.replace(cache)
    return cache


def build(folder, start, end, jobs, reparse=False):
    for name in ("days", "catalog", "raw"):
        (folder/name).mkdir(parents=True, exist_ok=True)
    days = [start + timedelta(days=n) for n in range((end-start).days+1)]
    with ProcessPoolExecutor(jobs) as pool:
        jobs_by_day = {pool.submit(daily, (folder, day, reparse)):day for day in days}
        for n, future in enumerate(as_completed(jobs_by_day), 1):
            future.result()
            if n % 25 == 0:
                print("completed", n, len(days), flush=True)
    fields, sources, grids = [], [], {}
    for day in days:
        cache = folder/"days"/(day.strftime("%Y%m%d")+".json")
        item = json.loads(cache.read_text())
        if item["date"] != str(day) or item["extractor_sha256"] != EXTRACTOR_SHA256:
            raise ValueError(f"Cached forecast date or extractor changed for {day}")
        grids.update(item.pop("grids"))
        fields.extend(item.pop("fields"))
        sources.append(item)
    if not fields:
        raise ValueError("No original sky-cover messages in requested dates")
    output = folder/"stanford_ndfd.npz"
    tmp = output.with_suffix(".part.npz")
    timestamps = {key:np.array([v[key] for v in fields], dtype=np.int64)
                  for key in ("issued", "reference", "available", "valid")}
    np.savez_compressed(tmp, **timestamps, cloud=np.asarray([v["cloud"] for v in fields], np.float32),
                        message=np.array([v["message_sha256"] for v in fields], dtype="U64"), sites=list(SITES))
    tmp.replace(output)
    inv = folder/"inventory.json"
    save_json(inv, sources)
    files = [f for s in sources for f in s["files"] if "sha256" in f]
    save_json(folder/"source.json", dict(source=SERVER, collection=COLLECTION, header="YAQZ98 KWBN",
              archive_sha256=file_hash(output), inventory_sha256=file_hash(inv), code_sha256=EXTRACTOR_SHA256,
              days=len(days), days_with_native_files=sum(any("sha256" in f for f in s["files"]) for s in sources),
              original_files=len(files), native_fields=len(fields), grids=grids,
              duplicate_native_messages=sum(f["duplicate_messages"] for f in files),
              conflicting_valid_times=sum(f["conflicting_valid_times"] for f in files)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2018,8,1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2019,12,31))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--reparse-cached", action="store_true", help="Rebuild daily receipts from native cached files")
    args = parser.parse_args()
    build(args.folder, args.start, args.end, args.jobs, args.reparse_cached)
