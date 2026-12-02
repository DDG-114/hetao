"""Collect original CFSv2 thermal radiation and humidity on the signed regional grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .cfs_flux_cycles import LEADS, decode, ranged
from .run import file_hash, save_json

# Archive filename, native parameter, units, vertical coordinate and valid range.
FIELDS = (
    ("dlwsfc", "sdlwrf", "W m**-2", "surface", 80., 650.),
    ("csdlf", "csdlf", "W m**-2", "surface", 60., 650.),
    ("pwat", "pwat", "kg m**-2", "atmosphereSingleLayer", 0., 100.),
)
NAMES = ("downward_longwave", "clear_downward_longwave", "precipitable_water")


def read_field(cycle, grid, remote, native, units, level, low, high):
    original = ranged(cycle, remote, 740_000)
    if original is None:
        return np.full((len(LEADS), len(grid[0])), np.nan, dtype=np.float32), None
    raw, source = original
    lat, lon, data = decode(raw, cycle, native, units=units, level=level, lower=low, upper=high)
    np.testing.assert_array_equal(lat, grid[0])
    np.testing.assert_array_equal(lon, grid[1])
    return data, source


def cached_cycle(cycle, output, grid):
    stamp = datetime.fromtimestamp(int(cycle), timezone.utc)
    dest = output / f"{stamp:%Y%m%d%H}.npz"
    if dest.is_file():
        return dest
    weather, receipts = zip(*(read_field(stamp, grid, *field) for field in FIELDS))
    partial = dest.with_suffix(".part.npz")
    np.savez_compressed(partial, cycle=cycle, weather=np.stack(weather, axis=-1),
                        receipt=json.dumps(receipts, separators=(",", ":")))
    partial.replace(dest)
    return dest


def collect(shortwave, output, jobs, first, last):
    with np.load(shortwave, allow_pickle=False) as base:
        raw = base["cycle"]
        grid = base["lat"], base["lon"]
        if not np.array_equal(base["leads"], LEADS):
            raise ValueError("Unexpected lead times in the existing archive")
    chosen = [tick for tick in raw if first <= datetime.fromtimestamp(int(tick), timezone.utc).strftime("%Y-%m-%d") <= last]
    if not chosen:
        raise ValueError("The requested dates do not overlap with the existing CFS forecast calendar")
    cache = output / "cycles"
    cache.mkdir(parents=True, exist_ok=True)
    completed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(cached_cycle,tick,cache,grid) for tick in chosen]
        for i,future in enumerate(as_completed(futures),1):
            completed.append(future.result())
            if i % 50 == 0 or i == len(chosen):
                print(f"{i}/{len(chosen)} original cycles", flush=True)
    records, cubes, clocks = [], [], []
    for file in sorted(completed):
        with np.load(file, allow_pickle=False) as batch:
            clocks.append(int(batch["cycle"]))
            cubes.append(batch["weather"])
            records.append(json.loads(str(batch["receipt"])))
    np.testing.assert_array_equal(clocks, chosen)
    data = np.stack(cubes)
    expected = [[item is not None for item in row] for row in records]
    present = np.isfinite(data)
    if not np.array_equal(expected, present.all(axis=(1,2))) or not np.array_equal(expected, present.any(axis=(1,2))):
        raise ValueError("Shortwave and longwave source coverage cannot be reconciled")
    filename = output / "cfs_atmosphere.npz"
    partial = filename.with_suffix(".part.npz")
    np.savez_compressed(partial, cycle=clocks, leads=LEADS, lat=grid[0], lon=grid[1], names=NAMES, weather=data)
    partial.replace(filename)
    save_json(output/"source.json", {
        "sha256":file_hash(filename), "shortwave_reference_sha256":file_hash(shortwave),
        "field_names":list(NAMES), "planned_cycles":len(clocks),
        "complete_cycles_by_field":dict(zip(NAMES,present.all(axis=(1,2)).sum(axis=0).tolist())),
        "source_receipts":records, "first_requested_date":first, "last_requested_date":last,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shortwave", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--first", default="2012-03-29")
    parser.add_argument("--last", default="2014-06-30")
    args = parser.parse_args()
    if args.jobs <= 0 or args.first > args.last:
        parser.error("Use a positive job count and chronological dates")
    collect(args.shortwave, args.output, args.jobs, args.first, args.last)
