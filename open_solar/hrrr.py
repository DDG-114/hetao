"""Extract Stanford-area HRRR forecast vintages from the public Utah Zarr archive."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import time

import blosc
import numpy as np
import pandas as pd
import requests

URL = "https://hrrrzarr.s3.amazonaws.com/"
FIELDS = {"tcdc": ("entire_atmosphere", "TCDC"), "lcdc": ("low_cloud_layer", "LCDC"),
          "hcdc": ("high_cloud_layer", "HCDC"), "temperature": ("2m_above_ground", "TMP")}
STATION = (37.427, -122.174)
local = threading.local()


def get(key, optional=False):
    if not hasattr(local, "web"):
        local.web = requests.Session()
    for attempt in range(4):
        try:
            res = local.web.get(URL+key, timeout=(6, 28))
            if optional and res.status_code == 404:
                return None
            res.raise_for_status()
            return res.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1+attempt)


def decode(payload, dtype):
    return np.frombuffer(blosc.decompress(payload), dtype=dtype)


def gridpoint():
    # Spherical Lambert conformal projection specified by the archive.
    lat, lon = np.deg2rad(STATION)
    lat0, lon0 = np.deg2rad([38.5, -97.5])
    exponent = np.sin(lat0)
    scale = 6371229*np.cos(lat0)*np.tan(np.pi/4+lat0/2)**exponent/exponent
    radius = scale/np.tan(np.pi/4+lat/2)**exponent
    reference = scale/np.tan(np.pi/4+lat0/2)**exponent
    angle = exponent*(lon-lon0)
    x, y = radius*np.sin(angle), reference-radius*np.cos(angle)
    key = "grid/HRRR_chunk_index.zarr/"
    xs = decode(get(key+"x/0"), "<f8")
    ys = decode(get(key+"y/0"), "<f8")
    i, j = int(np.argmin(abs(xs-x))), int(np.argmin(abs(ys-y)))
    verified = {}
    for field in ("latitude", "longitude"):
        meta = json.loads(get(key+field+"/.zarray"))
        dy, dx = meta["chunks"]
        buf = decode(get(key+f"{field}/{j//dy}.{i//dx}"), meta["dtype"]).reshape(dy, dx)
        verified[field] = float(buf[j%dy, i%dx])
    if abs(verified["latitude"]-STATION[0])>.04 or abs((verified["longitude"]-STATION[1]+180)%360-180)>.04:
        raise ValueError(f"Gridpoint does not match Stanford: {verified}")
    return i, j, verified


def extract_cycle(cycle, out, i, j):
    date, stamp = cycle.strftime("%Y%m%d"), cycle.strftime("%Y%m%d_%Hz")
    cache = out/"cycles"/(stamp+".csv")
    if cache.exists():
        return pd.read_csv(cache)
    data = {}
    for name, (level, var) in FIELDS.items():
        key = f"sfc/{date}/{stamp}_fcst.zarr/{level}/{var}/{level}/{var}/0.{j//150}.{i//150}"
        raw = get(key, optional=True)
        vals = np.full((36, 3), np.nan, np.float32)
        if raw:
            cube = decode(raw, "<f2").reshape(-1, 150, 150)
            y, x = j%150, i%150
            if len(cube) != 36 or not (4<=x<146 and 4<=y<146):
                raise ValueError(f"Unexpected forecast grid {stamp}, {cube.shape}, {y}, {x}")
            patch = cube[:, y-4:y+5, x-4:x+5].astype(np.float32)
            low, high = (180, 355) if name=="temperature" else (0, 100)
            patch[(patch < low) | (patch > high)] = np.nan
            count = np.isfinite(patch).sum(axis=(1,2))
            vals[:, 0] = patch[:,4,4]
            vals[:, 1] = np.divide(np.nansum(patch,axis=(1,2)), count,
                                   out=np.full(36,np.nan), where=count>0)
            vals[:, 2] = np.sqrt(np.divide(np.nansum((patch-vals[:,1,None,None])**2,axis=(1,2)), count,
                                         out=np.full(36,np.nan), where=count>0))
        for k, suffix in enumerate(("point","area_mean","area_sd")):
            data[name+"_"+suffix] = vals[:, k]
    tab = pd.DataFrame(data)
    tab.insert(0, "lead_h", np.arange(1,37))
    tab.insert(0, "cycle_utc", int(cycle.timestamp()))
    tmp = cache.with_suffix(".tmp")
    tab.to_csv(tmp, index=False, float_format="%.5f")
    tmp.replace(cache)
    return tab


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-date", default="2018-12-30")
    p.add_argument("--through", default="2019-12-31")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    (args.output/"cycles").mkdir(parents=True, exist_ok=True)
    i,j,where = gridpoint()
    start = datetime.strptime(args.from_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    stop = datetime.strptime(args.through, "%Y-%m-%d").replace(tzinfo=timezone.utc)+timedelta(days=1)
    cycles = [start+timedelta(hours=k) for k in range(0,int((stop-start).total_seconds()/3600),6)]
    print(f"Stanford grid i={i} j={j} {where}; {len(cycles)} forecast cycles",flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = []
        for n, frame in enumerate(pool.map(lambda t: extract_cycle(t,args.output,i,j), cycles),1):
            results.append(frame)
            if n%100==0:
                print(f"checked {n}/{len(cycles)}",flush=True)
    combined = pd.concat(results,ignore_index=True)
    outfile = args.output/"stanford_hrrr.csv.gz"
    temp = args.output/"stanford_hrrr.tmp.gz"
    combined.to_csv(temp,index=False,float_format="%.5f")
    temp.replace(outfile)
    summary = {"site":STATION,"grid":where,"i":i,"j":j,"cycles":len(cycles),
               "finite_values":{k:int(combined[k].notna().sum()) for k in combined if k not in ("cycle_utc","lead_h")},
               "from":args.from_date,"through":args.through,"archive":URL,"product":"fcst F01–F36"}
    (args.output/"source.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)


if __name__=="__main__":
    main()
