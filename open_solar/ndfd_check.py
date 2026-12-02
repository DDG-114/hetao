"""Compare the local GRIB extraction with NOAA's independently served NetCDF-Java grid-point series."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
import io
import json
from pathlib import Path
import time

import numpy as np
import requests

from .coastal_weather import SITES
from .ndfd import SERVER
from .run import file_hash, save_json

DATES = ("2018-09-01", "2019-01-15", "2019-06-20", "2019-09-17", "2019-10-23")
CHECK_SITES = tuple(SITES)


def sample(job):
    file, site, positions, expected, raw, evidence = job
    url = SERVER + "/ncss/grid/" + file["url"]
    grid = positions[site]
    params = {"var":"Total_cloud_cover_surface", "latitude":grid["latitude"], "longitude":grid["longitude"],
              "time":"all", "accept":"csv"}
    name = file["url"].rsplit("/", 1)[-1]
    source = raw / name
    if file_hash(source) != file["sha256"]:
        raise ValueError("Original WMO file differs from its download record")
    path = evidence / (name+"_"+site+".csv")
    for attempt in range(4):
        if path.is_file():
            break
        try:
            response = requests.get(url, params=params, timeout=(15, 90))
            response.raise_for_status()
            if not response.content.startswith(b"time,station,latitude"):
                raise ValueError("NCSS point reply does not contain an observed grid value")
            path.write_bytes(response.content)
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2 + 2 * attempt)
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    value_key = 'Total_cloud_cover_surface[unit="%"]'
    errors = []
    for row in rows:
        t = int(datetime.fromisoformat(row["time"].replace("Z","+00:00")).timestamp())
        value = float(row[value_key])
        if t not in expected or not np.isfinite(value) or not 0 <= value <= 100:
            continue
        if (abs(float(row['latitude[unit="degrees_north"]'])-grid["latitude"]) > .002
                or abs(float(row['longitude[unit="degrees_east"]'])-grid["longitude"]) > .002):
            raise ValueError("Independent NOAA point maps to a different grid position")
        local = expected[t][list(SITES).index(site)]
        if np.isfinite(local):
            errors.append(abs(100*float(local)-value))
    if len(errors) < 12 or max(errors) > .001:
        raise ValueError(f"Original NDFD and NOAA subset disagree for {name}, {site}: {len(errors)} valid hours")
    return dict(file=name, site=site, native_source_sha256=file["sha256"], point_csv_sha256=file_hash(path),
                matched_times=len(errors), maximum_difference_percentage_points=max(errors), source=url, parameters=params)


def verify(folder, evidence):
    evidence.mkdir(parents=True, exist_ok=True)
    raw = folder / "raw"
    inv = json.loads((folder/"inventory.json").read_text())
    source = json.loads((folder/"source.json").read_text())
    if (file_hash(folder/"stanford_ndfd.npz") != source["archive_sha256"]
            or file_hash(folder/"inventory.json") != source["inventory_sha256"]):
        raise ValueError("Local archive differs from source receipt")
    jobs = []
    sampled_dates = {}
    with np.load(folder/"stanford_ndfd.npz") as z:
        issued, reference, valid, values = (z[k] for k in ("issued","reference","valid","cloud"))
        for requested in DATES:
            anchor = date.fromisoformat(requested)
            usable = [item for item in inv if item["date"][:7] == requested[:7]
                      and any("sha256" in f and not f["conflicting_valid_times"] for f in item["files"])]
            if not usable:
                raise ValueError(f"No issued bulletin to audit in the month of {requested}")
            item = min(usable, key=lambda d: (abs((date.fromisoformat(d["date"]) - anchor).days), d["date"]))
            day = item["date"]
            sampled_dates[requested] = day
            for file in item["files"]:
                if "sha256" not in file or file["conflicting_valid_times"]:
                    continue
                stamp = datetime.strptime(file["url"][-12:]+"+0000","%Y%m%d%H%M%z").timestamp()
                ok = issued == int(stamp)
                if len(np.unique(reference[ok])) != 1 or ok.sum() < 12:
                    continue
                cached = json.loads((folder/"days"/(day.replace("-", "")+".json")).read_text())
                maps = {f["grid_sha256"] for f in cached["fields"] if f["issued"] == int(stamp)}
                if len(maps) != 1:
                    continue
                coords = {p["site"]:p for p in source["grids"][maps.pop()]}
                expected = dict(zip(valid[ok], values[ok]))
                jobs.extend((file, site, coords, expected, raw, evidence) for site in CHECK_SITES)
                break
            else:
                raise ValueError(f"Missing independent NOAA check date {day}")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(sample, jobs))
    save_json(evidence/"independent_checks.json", {"method":"NCEI NCSS NetCDF-Java compared with the original GRIB",
              "dates_requested_and_used":sampled_dates,
              "date_rule":"Use the closest day with a native pre-issue bulletin in the requested month, then the earlier day",
              "original_bulletins":len(DATES), "site_series":len(results),
              "matched_cloud_values":sum(i["matched_times"] for i in results),
              "maximum_difference_percentage_points":max(i["maximum_difference_percentage_points"] for i in results),
              "checks":results})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--evidence",type=Path,required=True)
    a=parser.parse_args()
    verify(a.folder,a.evidence)
