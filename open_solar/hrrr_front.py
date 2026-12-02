"""Extract five operational HRRRv3 precipitation and vertical-cloud forecasts near Stanford."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from open_solar import hrrr

SITES = {
    "roof": (37.427, -122.174),
    "west_offshore": (37.8, -124.2),
    "north_bay": (38.3, -122.7),
    "north_coast": (39.5, -123.6),
    "far_northwest": (41.6, -124.4),
    "inland": (37.9, -121.3),
}
VARIABLES = {
    "precipitation": ("surface", "APCP_1hr_acc_fcst", 0., 500., .1, "kg m-2 per hour"),
    "reflectivity": ("entire_atmosphere", "REFC", -35., 95., 5., "dBZ"),
    "middle_cloud": ("middle_cloud_layer", "MCDC", 0., 100., 50., "percent"),
    "high_cloud": ("high_cloud_layer", "HCDC", 0., 100., 50., "percent"),
    "dewpoint": ("2m_above_ground", "DPT", 175., 350., 283.15, "K"),
}
STATISTICS = ("point", "mean", "coverage")
LEADS = np.arange(1, 37)
GRID_KEY = "grid/HRRR_chunk_index.zarr/"


def grid():
    x = hrrr.decode(hrrr.get(GRID_KEY+"x/0"), "<f8")
    y = hrrr.decode(hrrr.get(GRID_KEY+"y/0"), "<f8")
    lat0, lon0 = np.deg2rad([38.5, -97.5])
    exponent = np.sin(lat0)
    scale = 6371229*np.cos(lat0)*np.tan(np.pi/4+lat0/2)**exponent/exponent
    reference = scale/np.tan(np.pi/4+lat0/2)**exponent
    shapes = {f:json.loads(hrrr.get(GRID_KEY+f+"/.zarray")) for f in ("latitude", "longitude")}
    out, chunks = {}, {}
    for name, (latitude, longitude) in SITES.items():
        lat, lon = np.deg2rad([latitude, longitude])
        radius = scale/np.tan(np.pi/4+lat/2)**exponent
        angle = exponent*(lon-lon0)
        xp, yp = radius*np.sin(angle), reference-radius*np.cos(angle)
        i, j = int(np.argmin(abs(x-xp))), int(np.argmin(abs(y-yp)))
        computed = {}
        for f, meta in shapes.items():
            sy, sx = meta["chunks"]
            key = f"{f}/{j//sy}.{i//sx}"
            if key not in chunks:
                chunks[key] = hrrr.decode(hrrr.get(GRID_KEY+key), meta["dtype"]).reshape(sy, sx)
            computed[f] = float(chunks[key][j%sy, i%sx])
        computed["longitude"] = (computed["longitude"]+180)%360-180
        if abs(latitude-computed["latitude"]) > .04 or abs(longitude-computed["longitude"]) > .04:
            raise ValueError(f"The archive grid point does not match {name}")
        out[name] = dict(i=i, j=j, **computed)
    return out


def regions(points):
    files = {}
    for site, point in enumerate(points.values()):
        i, j = point["i"], point["j"]
        for row in range(j-2, j+3):
            for col in range(i-2, i+3):
                key = f"0.{row//150}.{col//150}"
                files.setdefault(key, []).append((site, row%150, col%150, (row-j)*5+(col-i)+12))
    return {key: np.asarray(pixels).T for key, pixels in files.items()}


def shape_and_fields(meta):
    return (meta["shape"] == [36, 1059, 1799] and meta["chunks"] == [36, 150, 150]
            and meta["dtype"] in ("<f2", "<f4") and meta["fill_value"] == -10000.0)


def extract_day(day, out, tiles):
    dst = out/"cycles"/(day.strftime("%Y%m%d")+".npz")
    cycle = int(datetime.combine(day, time(0), timezone.utc).timestamp())
    if dst.is_file():
        with np.load(dst) as file:
            if int(file["cycle"]) != cycle or str(file["code_sha256"]) != CODE_SHA:
                raise ValueError("Cached source date or extractor changed")
        return dst
    key = f"sfc/{day:%Y%m%d}/{day:%Y%m%d}_00z_fcst.zarr/"
    values = np.full((len(LEADS), len(SITES), len(VARIABLES), len(STATISTICS)), np.nan, np.float32)
    inventory = {}
    for k, (level, variable, low, high, threshold, _) in enumerate(VARIABLES.values()):
        prefix = key + f"{level}/{variable}/{level}/{variable}/"
        meta_key = prefix + ".zarray"
        metadata = hrrr.get(meta_key, optional=True)
        if metadata is None:
            continue
        meta = json.loads(metadata)
        if not shape_and_fields(meta):
            raise ValueError(f"Unexpected HRRRv3 encoding: {meta_key}")
        inventory[meta_key] = sha256(metadata).hexdigest()
        pixels = np.full((len(LEADS), len(SITES), 25), np.nan, np.float32)
        for tile, (site, y, x, cell) in tiles.items():
            obj = prefix+tile
            blob = hrrr.get(obj, optional=True)
            if blob is None:
                continue
            source = hrrr.decode(blob, meta["dtype"]).reshape(meta["chunks"])
            pixels[:, site, cell] = source[:, y, x]
            inventory[obj] = sha256(blob).hexdigest()
        pixels[(pixels < low) | (pixels > high)] = np.nan
        good = np.isfinite(pixels)
        n = good.sum(axis=-1)
        values[:, :, k, 0] = pixels[:, :, 12]
        values[:, :, k, 1] = np.divide(np.nansum(pixels, axis=-1), n,
                                       out=np.full(n.shape, np.nan), where=n>=15)
        values[:, :, k, 2] = np.divide((pixels >= threshold).sum(axis=-1), n,
                                       out=np.full(n.shape, np.nan), where=n>=15)
    part = dst.with_suffix(".part.npz")
    np.savez_compressed(part, cycle=cycle, weather=values, code_sha256=CODE_SHA,
                        inventory=np.asarray(json.dumps(inventory)))
    part.replace(dst)
    return dst


def prepare(start, stop, out, jobs):
    points = grid()
    tiles = regions(points)
    print(f"{len(tiles)} fixed archive tiles, grid {json.dumps(points)}", flush=True)
    dates = [start+timedelta(days=i) for i in range((stop-start).days+1)]
    (out/"cycles").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(jobs) as workers:
        paths = []
        for n, path in enumerate(workers.map(lambda day: extract_day(day, out, tiles), dates), 1):
            paths.append(path)
            if n % 40 == 0:
                print(f"{n}/{len(dates)} processed", flush=True)
    cycles, values, evidence = [], [], []
    for path in paths:
        with np.load(path) as item:
            cycle = int(item["cycle"])
            cycles.append(cycle)
            values.append(item["weather"])
            evidence.append({"cycle":cycle, "objects":json.loads(str(item["inventory"]))})
    data = np.stack(values)
    path = out/"stanford_hrrr_front.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, cycle=cycles, leads=LEADS, sites=list(SITES), variables=list(VARIABLES),
                        statistics=STATISTICS, weather=data)
    tmp.replace(path)
    inventory = out/"object_inventory.json"
    inventory.write_text(json.dumps(evidence, separators=(",",":"))+"\n")
    receipts = {
        "source":hrrr.URL, "fields":VARIABLES, "grid":points, "shape":list(data.shape),
        "start":str(start), "stop":str(stop), "nominal_cycle_utc":0, "release_delay_hours":4,
        "alternative_release_delay_hours":6, "sha256":sha256(path.read_bytes()).hexdigest(),
        "inventory_sha256":sha256(inventory.read_bytes()).hexdigest(), "code_sha256":CODE_SHA,
        "finite_point_values":dict(zip(VARIABLES, np.isfinite(data[:, :, :, :, 0]).sum(axis=(0,1,2)).tolist())),
        "whole_source_missing_utc_cycles":[datetime.fromtimestamp(c, timezone.utc).isoformat()
                                            for c, row in zip(cycles, data) if not np.isfinite(row).any()]
    }
    (out/"source.json").write_text(json.dumps(receipts, indent=2)+"\n")
    print(json.dumps(receipts), flush=True)


CODE_SHA = sha256(Path(__file__).read_bytes()).hexdigest()
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2018,8,1))
    parser.add_argument("--stop", type=date.fromisoformat, default=date(2019,12,31))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=22)
    a = parser.parse_args()
    prepare(a.start, a.stop, a.output, a.jobs)
