"""Extract a fixed set of pre-issue NOAA GOES cloud-mask features for Stanford."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re
from threading import local
from time import sleep
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import h5py
import numpy as np
from pyproj import Proj
import requests

BUCKET = "https://noaa-goes{platform}.s3.amazonaws.com/"
PRODUCT = "ABI-L2-ACMC"
KEY_TIMES = re.compile(r"_s(\d{14})_e(\d{14})_c(\d{14})\.nc$")
REGIONS = {
    "roof_vicinity": (37.25, 37.60, -122.40, -121.95),
    "west_offshore": (37.2, 38.2, -125.0, -122.9),
    "north_bay": (37.65, 38.65, -123.05, -121.9),
    "north_coast": (38.5, 40.5, -125.3, -122.5),
    "far_northwest": (40.5, 44.0, -124.7, -122.5),
    "south_inland": (36.2, 37.25, -121.6, -120.3),
}
LAGS_MINUTES = (45, 90, 165)
FIRST_WEST_DAY = date(2018, 11, 16)
UTC = timezone.utc
STANFORD_TZ = ZoneInfo("America/Los_Angeles")
HTTP = local()
# Earlier completed rows used the same extractor and rejected zero-duration
# Mode 4 nominal timestamps. Their accepted rows remain valid.
LEGACY_EXTRACTORS = {
    16: ("71719376167e59b3086c7a5576095aaa3b96686ac23aa9ceeca147613c835466",
         "b28a57295bf8c6c5c97cec6a8c31b5b5f1147aa6ed93c9a4c31327c3c89a22de"),
    17: ("83257483faa0e0e00eb557d627fc1a11774a11280a306f026de1a59455533d30",),
}


def request(url, **params):
    if not hasattr(HTTP, "session"):
        HTTP.session = requests.Session()
    for attempt in range(4):
        try:
            response = HTTP.session.get(url, params=params, timeout=(12, 35))
            if response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
                return response.content
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 3:
                raise
        sleep(2**attempt)
    raise RuntimeError(f"Public archive unavailable: {url}")


def issue_for(day):
    prior = day - timedelta(days=1)
    return datetime.combine(prior, time(23, 45), STANFORD_TZ).astimezone(UTC)


def filename_time(value):
    return datetime.strptime(value[:13], "%Y%j%H%M%S").replace(
        microsecond=int(value[13]) * 100000, tzinfo=UTC)


def parse_key(key):
    stamp = KEY_TIMES.search(key)
    if stamp is None:
        raise ValueError(f"Unknown ABI timestamp format: {key}")
    return tuple(filename_time(value) for value in stamp.groups())


def list_hour(when, platform=16, product=PRODUCT):
    prefix = f"{product}/{when:%Y/%j/%H}/"
    raw = request(BUCKET.format(platform=platform), **{"list-type": 2, "prefix": prefix})
    tag = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    body = ElementTree.fromstring(raw)
    if body.findtext(tag + "IsTruncated") != "false":
        raise ValueError("Unexpected archive pagination")
    items = {}
    for entry in body.findall(tag + "Contents"):
        key = entry.findtext(tag + "Key")
        items[key] = int(entry.findtext(tag + "Size"))
    return items


def attribute(item, key):
    return np.asarray(item.attrs[key]).item()


def iso(value):
    text = value.decode() if isinstance(value, bytes) else value
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def axis(src, name):
    data = src[name]
    return np.asarray(data[:], dtype=np.float64) * attribute(data, "scale_factor") + attribute(data, "add_offset")


@lru_cache(maxsize=12)
def projected_indices(x_tuple, y_tuple, geometry):
    h, a, b, lon, sweep = geometry
    project = Proj(proj="geos", h=h, a=a, b=b, lon_0=lon, sweep=sweep)
    x, y = np.asarray(x_tuple), np.asarray(y_tuple)
    sites = {}
    for name, (south, north, west, east) in REGIONS.items():
        yy, xx = np.meshgrid(np.arange(south, north, 0.05),
                             np.arange(west, east, 0.05), indexing="ij")
        sx, sy = project(xx.ravel(), yy.ravel())
        in_view = ((sx / h >= x.min()) & (sx / h <= x.max())
                   & (sy / h >= y.min()) & (sy / h <= y.max()))
        if in_view.mean() < 0.9:
            raise ValueError(f"Inadequate satellite coverage for the fixed {name} region")
        target_x, target_y = sx[in_view] / h, sy[in_view] / h
        xi = np.rint((target_x - x[0]) / (x[1] - x[0])).astype(int)
        yi = np.rint((target_y - y[0]) / (y[1] - y[0])).astype(int)
        if np.any(np.abs(x[xi] - target_x) > abs(x[1] - x[0]) * 0.51):
            raise ValueError("Unexpected ABI x-axis spacing")
        if np.any(np.abs(y[yi] - target_y) > abs(y[1] - y[0]) * 0.51):
            raise ValueError("Unexpected ABI y-axis spacing")
        sites[name] = yi, xi
    return sites


def read_scan(raw, key, issue, platform=16):
    with h5py.File(io.BytesIO(raw), "r") as src:
        if attribute(src, "platform_ID") != f"G{platform}".encode("ascii"):
            raise ValueError("Unexpected satellite platform")
        if attribute(src, "dataset_name").decode() != key.rsplit("/", 1)[-1]:
            raise ValueError("ABI archive filename and payload differ")
        stamps = tuple(iso(attribute(src, label)) for label in
                       ("time_coverage_start", "time_coverage_end", "date_created"))
        if stamps != parse_key(key) or not stamps[0] <= stamps[1] < stamps[2] < issue:
            raise ValueError("ABI archive timestamps disagree")
        geometry = src["goes_imager_projection"]
        h, a, b, lon, sweep = [
            attribute(geometry, key) for key in
            ("perspective_point_height", "semi_major_axis", "semi_minor_axis",
             "longitude_of_projection_origin", "sweep_angle_axis")
        ]
        sites = projected_indices(tuple(axis(src, "x")), tuple(axis(src, "y")),
                                  (h, a, b, lon, sweep.decode()))
        line = dict(key=key, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                    scan_start=stamps[0].isoformat(), scan_end=stamps[1].isoformat(),
                    created=stamps[2].isoformat())
        if platform == 17:
            if not -140 <= lon <= -130:
                raise ValueError("Outside the registered West observing longitude")
            line["nadir_longitude"] = float(lon)
        for name, (yi, xi) in sites.items():
            y0, y1, x0, x1 = yi.min(), yi.max() + 1, xi.min(), xi.max() + 1
            mask = src["BCM"][y0:y1, x0:x1][yi-y0, xi-x0]
            dqf = src["DQF"][y0:y1, x0:x1][yi-y0, xi-x0]
            good = (dqf == 0) & ((mask == 0) | (mask == 1))
            line[name] = dict(fraction=float(mask[good].mean()) if good.mean() >= .8 else None,
                              good_count=int(good.sum()), sample_count=len(good))
        return line


def observe(day, output, platform=16):
    issue = issue_for(day)
    dest = output / "days" / f"{day.isoformat()}.json"
    if dest.exists():
        old = json.loads(dest.read_text())
        known = (SCRIPT_SHA, *LEGACY_EXTRACTORS[platform])
        if (old["issue"] != issue.isoformat() or old["script_sha256"] not in known
                or old.get("platform", platform) != platform):
            raise ValueError(f"Cached availability or extraction configuration differs for {day}")
        return old
    hours = {}
    records = {}
    downloaded = {}
    for lag in LAGS_MINUTES:
        if platform == 17 and day < FIRST_WEST_DAY:
            records[str(lag)] = None
            continue
        cutoff = issue - timedelta(minutes=lag)
        base = cutoff.replace(minute=0)
        candidates = {}
        for hours_before in (0, 1):
            hour = base - timedelta(hours=hours_before)
            if hour not in hours:
                hours[hour] = list_hour(hour, platform)
            candidates = {key: size for key, size in hours[hour].items()
                          if cutoff - timedelta(hours=1) <= parse_key(key)[2] <= cutoff}
            if candidates:
                break
        if not candidates:
            records[str(lag)] = None
            continue
        key = max(candidates, key=lambda name: parse_key(name)[2])
        if key not in downloaded:
            raw = request(BUCKET.format(platform=platform) + key)
            if len(raw) != candidates[key]:
                raise ValueError("Original NOAA cloud mask fails archive length check")
            downloaded[key] = read_scan(raw, key, issue, platform)
        records[str(lag)] = downloaded[key]
    result = dict(date=day.isoformat(), issue=issue.isoformat(),
                  script_sha256=SCRIPT_SHA, scans=records, platform=platform)
    part = dest.with_suffix(".part")
    part.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    part.replace(dest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", type=int, choices=(16,17), default=16)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--stop", type=date.fromisoformat, default=date(2019, 12, 31))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.start is None:
        args.start = date(2018,8,1) if args.platform == 17 else date(2018,1,1)
    (args.output / "days").mkdir(parents=True, exist_ok=True)
    days = [args.start + timedelta(days=i) for i in range((args.stop - args.start).days + 1)]
    with ThreadPoolExecutor(args.jobs) as executor:
        results = []
        for row in executor.map(lambda day: observe(day, args.output, args.platform), days):
            results.append(row)
            if len(results) % 75 == 0:
                print(f"{len(results)}/{len(days)}", flush=True)
    path = args.output / f"stanford_goes{args.platform}_daily.json"
    path.write_text(json.dumps(dict(source=BUCKET.format(platform=args.platform), product=PRODUCT, regions=REGIONS,
                                    lags_minutes=LAGS_MINUTES, days=results),
                               allow_nan=False, indent=2) + "\n")
    for lag in LAGS_MINUTES:
        rows = [x["scans"][str(lag)] for x in results]
        count = sum(x is not None for x in rows)
        print(lag, count, len(rows), {name: sum(x is not None and x[name]["fraction"] is not None
                                                for x in rows) for name in REGIONS}, flush=True)


SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
if __name__ == "__main__":
    main()
