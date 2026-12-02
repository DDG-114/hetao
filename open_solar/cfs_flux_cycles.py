"""Retrieve and independently verify early leads of four historical CFSv2 forecast cycles.

NOAA archives the operational Level 3 time-series as one variable per file.
Those files are very large, but the first fifteen complete GRIB2 messages cover
the lead hours used by GEFCom. Only that exact byte prefix is retained by hash.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from hashlib import md5, sha256
import json
from pathlib import Path
import re
from threading import local
import time

import eccodes as ec
import numpy as np
import requests


ROOT = "https://www.ncei.noaa.gov"
STORE = ROOT + "/oa/prod-cfs-operational-forecast/time-series"
THREDDS = ROOT + "/thredds/fileServer/model-cfs_v2_for_ts"
FIELDS = (("dswsfc", "sdswrf", 1_100_000), ("csdsf", "csdsf", 500_000))
NAMES = ("shortwave", "clear_shortwave")
LEADS = np.arange(6, 91, 6)
BOUNDS = (-40.0, -30.0, 143.0, 155.0)
GRID_KEYS = ("gridType", "Ni", "Nj", "numberOfPoints", "scanningMode", "N",
             "latitudeOfFirstGridPoint", "longitudeOfFirstGridPoint", "latitudeOfLastGridPoint",
             "longitudeOfLastGridPoint", "iDirectionIncrement")
SESSION = local()


def session():
    if not hasattr(SESSION, "http"):
        SESSION.http = requests.Session()
        SESSION.http.headers.update({"Accept-Encoding": "identity", "User-Agent": "GEFCom CFSv2 research replay"})
    return SESSION.http


def address(source, cycle, field):
    return f"{source}/{cycle:%Y/%Y%m/%Y%m%d/%Y%m%d%H}/{field}.01.{cycle:%Y%m%d%H}.daily.grb2"


def message_prefix(payload, count):
    pos = 0
    for _ in range(count):
        if len(payload) - pos < 16:
            raise EOFError("Prefix ended in a GRIB message header")
        if payload[pos:pos+4] != b"GRIB" or payload[pos+7] != 2:
            raise ValueError(f"Missing GRIB2 marker at byte {pos}")
        size = int.from_bytes(payload[pos+8:pos+16], "big")
        stop = pos + size
        if size < 40:
            raise ValueError(f"Invalid GRIB2 length {size}")
        if stop > len(payload):
            raise EOFError("Prefix ended inside a GRIB message")
        if payload[stop-4:stop] != b"7777":
            raise ValueError(f"Missing GRIB2 end marker at byte {stop-4}")
        yield payload[pos:stop]
        pos = stop


def ranged(cycle, field, initial_size):
    errors = []
    for attempt in range(4):
        missing = 0
        for source in (STORE, THREDDS):
            url = address(source, cycle, field)
            size = initial_size
            for _ in range(3):
                try:
                    with session().get(url, headers={"Range": f"bytes=0-{size-1}"},
                                       timeout=(12, 35), stream=True) as resp:
                        if resp.status_code == 404:
                            missing += 1
                            break
                        resp.raise_for_status()
                        match = re.fullmatch(r"bytes 0-(\d+)/(\d+)", resp.headers.get("Content-Range", ""))
                        if resp.status_code != 206 or not match or int(match[1])+1 != size or int(match[2]) < size:
                            raise ValueError(f"Unexpected range response {resp.status_code} {resp.headers.get('Content-Range')}")
                        payload = resp.content
                        if len(payload) != size:
                            raise ValueError(f"Expected {size} bytes, got {len(payload)}")
                        messages = list(message_prefix(payload, len(LEADS)))
                        exact = sum(map(len, messages))
                        return messages, {"url": url, "source_bytes": int(match[2]),
                                          "request_bytes": size, "prefix_bytes": exact,
                                          "sha256": sha256(payload[:exact]).hexdigest(),
                                          "replica_etag": resp.headers.get("ETag"),
                                          "replica_last_modified": resp.headers.get("Last-Modified")}
                except EOFError:
                    size *= 2
                except (requests.RequestException, ValueError) as exc:
                    errors.append(f"{url}: {exc}")
                    break
        if missing == 2:
            return None
        time.sleep(attempt + 1)
    raise RuntimeError(f"Could not retrieve {cycle} {field}: {errors[-4:]}")


def decode(messages, cycle, field, units="W m**-2", level="surface", lower=-2., upper=1600.):
    if len(messages) != len(LEADS):
        raise ValueError("Incomplete flux messages")
    north, south, west, east = BOUNDS[1], BOUNDS[0], BOUNDS[2], BOUNDS[3]
    grid = lat = lon = indexes = None
    values = []
    for expected_lead, raw in zip(LEADS, messages):
        msg = ec.codes_new_from_message(raw)
        try:
            valid = cycle + timedelta(hours=int(expected_lead))
            keys = ("shortName", "typeOfLevel", "units", "dataDate", "dataTime",
                    "stepUnits", "stepType", "startStep", "endStep", "validityDate", "validityTime")
            expected = (field, level, units, int(cycle.strftime("%Y%m%d")), cycle.hour*100,
                        1, "instant", int(expected_lead), int(expected_lead),
                        int(valid.strftime("%Y%m%d")), valid.hour*100)
            actual = tuple(ec.codes_get(msg, key) for key in keys)
            if actual != expected:
                raise ValueError(f"{cycle} expected {expected}, got {actual}")
            this_grid = tuple(ec.codes_get(msg, key) for key in GRID_KEYS)
            if grid is None:
                grid = this_grid
                y = ec.codes_get_array(msg, "latitudes")
                x = ec.codes_get_array(msg, "longitudes") % 360
                indexes = np.flatnonzero((y >= south) & (y <= north) & (x >= west) & (x <= east)).tolist()
                if not indexes:
                    raise ValueError("No points in regional crop")
                lat, lon = y[indexes].astype("float32"), x[indexes].astype("float32")
            if grid != this_grid:
                raise ValueError("Inconsistent Gaussian grid or scanning order")
            field_values = np.asarray(ec.codes_get_elements(msg, "values", indexes), np.float32)
            if not np.isfinite(field_values).all() or np.any((field_values < lower) | (field_values > upper)):
                raise ValueError("Unexpected shortwave radiation values")
            values.append(np.maximum(field_values, 0))
        finally:
            ec.codes_release(msg)
    return lat, lon, np.stack(values)


def full_check(cycle, field, short_name, approx_size, folder):
    sample = ranged(cycle, field, approx_size)
    if sample is None:
        raise ValueError(f"Missing check cycle {cycle}")
    prefix, record = sample
    output = folder / f"{field}.{cycle:%Y%m%d%H}.full.grib2"
    url = address(STORE, cycle, field)
    announced = session().get(url + ".md5", timeout=(12, 30))
    announced.raise_for_status()
    expected_md5 = announced.text.split()[0]
    if not re.fullmatch(r"[a-f0-9]{32}", expected_md5):
        raise ValueError("Unexpected NOAA checksum file")
    if not output.exists():
        temporary = output.with_suffix(".part")
        with session().get(url, timeout=(12, 60), stream=True) as resp, temporary.open("wb") as file:
            resp.raise_for_status()
            for block in resp.iter_content(chunk_size=1_048_576):
                file.write(block)
        temporary.replace(output)
    data = output.read_bytes()
    if len(data) != record["source_bytes"] or md5(data).hexdigest() != expected_md5:
        raise ValueError(f"{output} did not match NOAA full-file MD5")
    fresh = list(message_prefix(data, len(LEADS)))
    if fresh != prefix:
        raise ValueError("Range calculation differs from NOAA full GRIB2")
    lat, lon, field_values = decode(fresh, cycle, short_name)
    return {**record, "cycle_utc": cycle.isoformat(), "field": field, "full_file_md5": expected_md5,
            "full_file_sha256": sha256(data).hexdigest(), "verified_messages": len(fresh),
            "verified_cell_values": field_values.size, "grid_cells": len(lat), "leads": LEADS.tolist(),
            "min_field_w_m2": float(field_values.min()), "max_field_w_m2": float(field_values.max())}


def cycle_file(cycle, folder):
    path = folder / f"{cycle:%Y%m%d%H}.npz"
    if path.exists():
        return path
    results = [ranged(cycle, file_field, size) for file_field, _, size in FIELDS]
    meta = [result[1] if result is not None else None for result in results]
    decoded = [decode(result[0], cycle, short_name) if result is not None else None
               for result, (_, short_name, _) in zip(results, FIELDS)]
    first = next((result for result in decoded if result is not None), None)
    save = {"cycle": int(cycle.timestamp()), "source_json": json.dumps(meta, separators=(",", ":"))}
    if first is not None:
        lat, lon = first[:2]
        columns = []
        for result in decoded:
            if result is None:
                columns.append(np.full_like(first[2], np.nan))
                continue
            if not np.array_equal(result[0], lat) or not np.array_equal(result[1], lon):
                raise ValueError("CFS all-sky and clear-sky grids differ")
            columns.append(result[2])
        save.update(lat=lat, lon=lon, weather=np.stack(columns, axis=-1))
    temporary = path.with_suffix(".part")
    with temporary.open("wb") as out:
        np.savez_compressed(out, **save)
    temporary.replace(path)
    return path


def pack(cycles, paths, out):
    examples = []
    lats = lons = None
    values = [None] * len(cycles)
    missing = []
    for i, (cycle, path) in enumerate(zip(cycles, paths)):
        with np.load(path) as archive:
            if int(archive["cycle"]) != int(cycle.timestamp()):
                raise ValueError(f"Cached GRIB date differs from {cycle}")
            row = json.loads(str(archive["source_json"]))
            examples.append(row)
            for field, meta in zip(NAMES, row):
                if meta is None:
                    missing.append({"cycle_utc": cycle.isoformat(), "field": field})
            if "weather" not in archive:
                continue
            lat, lon, values[i] = archive["lat"], archive["lon"], archive["weather"]
            if lats is None:
                lats, lons = lat, lon
            if not np.array_equal(lat, lats) or not np.array_equal(lon, lons):
                raise ValueError(f"Grid changed in {cycle}")
    target = out / "shortwave_cycles.npz"
    first = next((value for value in values if value is not None), None)
    if first is None:
        raise ValueError("No flux data found in the entire requested interval")
    np.savez_compressed(target, cycle=np.array([int(cycle.timestamp()) for cycle in cycles], np.int64),
                        lat=lats, lon=lons, leads=LEADS, names=NAMES,
                        weather=np.stack([v if v is not None else np.full_like(first, np.nan) for v in values]))
    details = {"cycle_utc": [c.isoformat() for c in cycles], "records": examples,
               "field_grib_var": FIELDS, "source": "NOAA NCEI CFSv2 Operational Forecast Level 3",
               "publication_clock": "Original GRIB reference time retained; HTTP dates are archive migration dates.",
               "bounds_s_n_w_e": BOUNDS, "expected_cycle_fields": len(cycles)*len(FIELDS),
               "missing": missing, "sha256": sha256(target.read_bytes()).hexdigest()}
    (out / "shortwave_source.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"packed {len(cycles)} cycles and {len(cycles)*len(FIELDS)-len(missing)} cycle-fields", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=date.fromisoformat, default=date(2012, 3, 29))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2014, 6, 30))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--full-check", type=datetime.fromisoformat)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.full_check:
        cycle = args.full_check.replace(tzinfo=timezone.utc) if args.full_check.tzinfo is None else args.full_check.astimezone(timezone.utc)
        proof = [full_check(cycle, *spec, args.output) for spec in FIELDS]
        (args.output / "full_file_check.json").write_text(json.dumps(proof, indent=2) + "\n")
        print(json.dumps(proof), flush=True)
        return
    if args.last < args.first:
        parser.error("Expected first <= last")
    cycles = [datetime.combine(args.first + timedelta(days=d), datetime.min.time(), timezone.utc) + timedelta(hours=h)
              for d in range((args.last - args.first).days+1) for h in (0, 6, 12, 18)]
    cache = args.output / "cycles"
    cache.mkdir(exist_ok=True)
    results = {}
    failures = []
    with ThreadPoolExecutor(args.jobs) as pool:
        submitted = {pool.submit(cycle_file, cycle, cache): cycle for cycle in cycles}
        for index, future in enumerate(as_completed(submitted), 1):
            cycle = submitted[future]
            try:
                results[cycle] = future.result()
            except Exception as exc:
                failures.append({"cycle": cycle.isoformat(), "error": str(exc)})
                print(f"error {cycle} {exc}", flush=True)
            if index % 100 == 0 or index == len(cycles):
                print(f"fetched {index}/{len(cycles)}, failures {len(failures)}", flush=True)
    if failures:
        (args.output / "fetch_failures.json").write_text(json.dumps(failures, indent=2) + "\n")
        raise SystemExit(f"{len(failures)} transient download or validation errors; re-run to resume")
    pack(cycles, [results[cycle] for cycle in cycles], args.output)


if __name__ == "__main__":
    main()
