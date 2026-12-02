"""Extract single-scan echo coverage from the Australian Bureau of Meteorology AURA archive."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import io
from pathlib import Path
import re
import threading
import time
from xml.etree import ElementTree
import zipfile

import h5py
import numpy as np
import requests

from .run import file_hash, save_json

HOST = "https://thredds.nci.org.au/thredds"
FIELDS = tuple(f"{band}_{dbz}_{sector}" for band in ("inner","outer") for dbz in (15,35)
               for sector in ("all","north","east","south","west"))
THREAD = threading.local()
DATES = date(2012,3,30), date(2014,6,30)


def session():
    if not hasattr(THREAD,"http"):
        THREAD.http = requests.Session()
    return THREAD.http


def retrieve(url):
    for attempt in range(7):
        try:
            response = session().get(url,timeout=(20,120))
            response.raise_for_status()
            return response.content
        except (requests.RequestException, OSError):
            if attempt==6:
                raise
            time.sleep(min(60,2**attempt))


def catalogue(folder):
    scheduled = {DATES[0]+timedelta(days=n) for n in range((DATES[1]-DATES[0]).days+1)}
    items = {}
    for year in range(DATES[0].year,DATES[1].year+1):
        file = folder/f"catalog_{year}.xml"
        if not file.exists():
            file.write_bytes(retrieve(f"{HOST}/catalog/rq0/40/{year}/vol/catalog.xml"))
        for obj in ElementTree.fromstring(file.read_bytes()).iter():
            url = obj.attrib.get("urlPath","")
            m = re.fullmatch(r"rq0/40/(\d{4})/vol/40_(\d{8})\.pvol\.zip",url)
            if m:
                day = datetime.strptime(m[2],"%Y%m%d").date()
                if day in scheduled:
                    if day in items or day.year!=int(m[1]):
                        raise ValueError("Invalid or duplicate day in radar catalogue")
                    items[day] = HOST+"/fileServer/"+url
    return items,sorted(d.isoformat() for d in scheduled-set(items))


def clock(day,hhmmss):
    t = datetime.strptime(day+hhmmss,"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return int(t.timestamp())


def string(a):
    return a.decode().strip() if isinstance(a,(bytes,np.bytes_)) else str(a).strip()


def field(member, day, label):
    with h5py.File(io.BytesIO(member),"r") as h:
        location = h["where"].attrs
        if abs(float(location["lat"])+35.6614)>.03 or abs(float(location["lon"])-149.5122)>.03:
            raise ValueError("Canberra radar location changed")
        if "dataset2" not in h:
            return None
        sweep = h["dataset2"]
        options = [v for key,v in sweep.items() if key.startswith("data") and
                   "what" in v and string(v["what"].attrs.get("quantity",""))=="DBZH"]
        if len(options)!=1:
            return None
        obs = options[0]
        what,geo = sweep["what"].attrs,sweep["where"].attrs
        start = clock(string(what["startdate"]),string(what["starttime"]))
        stop = clock(string(what["enddate"]),string(what["endtime"]))
        if (not label-180<=start<=label+900 or not start<=stop<=label+1200):
            raise ValueError(f"Unexpected radar header time in {day}")
        packed = obs["data"][:]
        cfg = obs["what"].attrs
        # Many original ODIM scans use the same code for no echo and nodata. The denominator
        # is the fixed sampled footprint, so the statistic is detected echo area per footprint.
        measured = (packed!=cfg["nodata"])&(packed!=cfg["undetect"])
        dbz = packed.astype(np.float32)*float(cfg["gain"])+float(cfg["offset"])
        count,gates = packed.shape
        if (count,gates)!=(int(geo["nrays"]),int(geo["nbins"])):
            raise ValueError("Radar gate grid differs from metadata")
        distance = float(geo["rstart"])+(np.arange(gates)+.5)*float(geo["rscale"])/1000.
        how = sweep["how"].attrs if "how" in sweep else {}
        if "startazA" in how and "stopazA" in how:
            first,last = np.asarray(how["startazA"]),np.asarray(how["stopazA"])
            az = (first+(last-first)%360/2.)%360
        else:
            az = (float(how.get("astart",-180/count))+(np.arange(count)+.5)*360/count)%360
        sectors = ((az+45)%360//90).astype(int)
        values = []
        for a,b in ((20.,70.),(70.,140.)):
            pick = (distance>=a)&(distance<b)
            if pick.sum()<10:
                return None
            weights = distance[pick]
            for threshold in (15.,35.):
                hit = (measured[:,pick]&(dbz[:,pick]>=threshold))
                per_ray = (hit*weights).sum(axis=1)/weights.sum()
                values.extend([per_ray.mean(),*(per_ray[sectors==q].mean() for q in range(4))])
        return stop,np.asarray(values,dtype=np.float32)


def daily(item):
    folder,day,url = item
    name = url.rsplit("/",1)[-1]
    archive = folder/"original"/name
    features = folder/"days"/(day.strftime("%Y%m%d")+".npz")
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        tmp.write_bytes(retrieve(url))
        with zipfile.ZipFile(tmp) as z:
            if not z.namelist():
                raise ValueError("Empty radar zip")
        tmp.replace(archive)
    digest = file_hash(archive)
    if features.exists():
        with np.load(features) as d:
            if d["zip_sha256"].item()!=digest:
                raise ValueError("Raw radar bytes changed")
        return
    stamps,frames,names = [],[],[]
    selected = {}
    with zipfile.ZipFile(archive) as z:
        for n in sorted(z.namelist()):
            m = re.fullmatch(r"40_(\d{8})_(\d{6})\.pvol\.h5",n.rsplit("/",1)[-1])
            if not m or m[1]!=day.strftime("%Y%m%d"):
                continue
            label = clock(m[1],m[2])
            if label%1800<=420:
                selected.setdefault(label//1800,(label,n))
        for label,n in selected.values():
            result = field(z.read(n),day,label)
            if result is not None:
                stop,data = result
                stamps.append(stop)
                frames.append(data)
                names.append(n)
    tmp = features.with_suffix(".part.npz")
    np.savez_compressed(tmp,stop=np.asarray(stamps,dtype=np.int64),echo=np.asarray(frames,np.float32).reshape(-1,len(FIELDS)),
                         member=np.asarray(names,dtype="U64"),zip_sha256=digest)
    tmp.replace(features)


def run(folder,threads):
    folder.mkdir(parents=True,exist_ok=True)
    for sub in ("original","days"):
        (folder/sub).mkdir(exist_ok=True)
    items,missing = catalogue(folder)
    ordered = sorted(items.items())
    if not ordered:
        raise ValueError("No scheduled radar volumes")
    with ThreadPoolExecutor(threads) as pool:
        for k,_ in enumerate(pool.map(daily,[(folder,d,url) for d,url in ordered]),1):
            if k%25==0: print(k,"of",len(ordered),flush=True)
    stamps,fields,manifest = [],[],[]
    for d,url in ordered:
        small = folder/"days"/(d.strftime("%Y%m%d")+".npz")
        with np.load(small) as a:
            stamps.append(a["stop"])
            fields.append(a["echo"])
            manifest.append(dict(date=str(d),url=url,sha256=a["zip_sha256"].item(),
                                 extracted_sha256=file_hash(small),scans=len(a["stop"])))
    stop,echo = np.concatenate(stamps),np.concatenate(fields)
    if np.any(np.diff(stop)<=0) or not np.isfinite(echo).all() or np.any((echo<0)|(echo>1)):
        raise ValueError("Radar times or derived echo fractions failed validation")
    temp = folder/"canberra_echo.part.npz"
    np.savez_compressed(temp,stop=stop,echo=echo,names=FIELDS)
    temp.replace(folder/"canberra_echo.npz")
    save_json(folder/"source.json",{"provider":"Bureau of Meteorology, AURA, NCI","doi":"10.25914/508x-9a12",
        "radar_id":40,"latitude":-35.6614,"longitude":149.5122,"days_listed":len(ordered),"days_missing":missing,
        "scans":len(stop),"processed_sha256":file_hash(folder/"canberra_echo.npz"),"archives":manifest})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    run(a.output,a.jobs)
