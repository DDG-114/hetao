"""Collect issued CFSv2 daily forecasts over eastern Australia for GEFCom solar experiments."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np


BASE="https://www.ncei.noaa.gov/thredds/fileServer/model-cfs_v2_for_6h_flxf"
KEYS=(("sdswrf","surface"),("csdsf","surface"),("tcc","atmosphereSingleLayer"),
      ("tcc","lowCloudLayer"),("2t","heightAboveGround"))
NAMES=("solar_flux","clear_flux","cloud","low_cloud","temperature")
LEADS=(12,18,24,30,36)
session=None


def unpack(raw,cycle,lead):
    import eccodes as ec
    pos=0
    selected={}
    lat=lon=cells=None
    valid=cycle+timedelta(hours=lead)
    while pos<len(raw):
        length=int.from_bytes(raw[pos+8:pos+16],"big")
        if raw[pos:pos+4]!=b"GRIB" or length<32 or raw[pos+length-4:pos+length]!=b"7777":
            raise ValueError("Truncated CFS GRIB2 stream")
        gid=ec.codes_new_from_message(raw[pos:pos+length])
        pos+=length
        try:
            key=(ec.codes_get(gid,"shortName"),ec.codes_get(gid,"typeOfLevel"))
            if key not in KEYS:
                continue
            entries=("dataDate","dataTime","stepUnits","step","stepType","validityDate","validityTime")
            expected=(int(cycle.strftime("%Y%m%d")),1200,1,lead,"instant",
                      int(valid.strftime("%Y%m%d")),valid.hour*100)
            if tuple(ec.codes_get(gid,k) for k in entries)!=expected:
                raise ValueError("Incorrect source cycle, lead, or validity time")
            if cells is None:
                ys=ec.codes_get_array(gid,"latitudes")
                xs=ec.codes_get_array(gid,"longitudes")%360
                cells=np.flatnonzero((ys>=-45)&(ys<=-23)&(xs>=136)&(xs<=156))
                lat,lon=ys[cells].astype("float32"),xs[cells].astype("float32")
            values=np.asarray(ec.codes_get_elements(gid,"values",cells.tolist()),dtype="float32")
            values[~np.isfinite(values)|(values<-2)|(values>1800)]=np.nan
            selected[key]=values
        finally:
            ec.codes_release(gid)
    if set(selected)!=set(KEYS) or not len(lat):
        raise ValueError(f"Missing expected forecast fields {set(KEYS)-set(selected)}")
    return lat,lon,np.stack([selected[k] for k in KEYS],axis=-1)


def download(cycle,lead):
    import requests
    global session
    if session is None:
        session=requests.Session()
    valid=cycle+timedelta(hours=lead)
    url=(f"{BASE}/{cycle:%Y}/{cycle:%Y%m}/{cycle:%Y%m%d}/{cycle:%Y%m%d%H}/"
         f"flxf{valid:%Y%m%d%H}.01.{cycle:%Y%m%d%H}.grb2")
    for k in range(4):
        try:
            r=session.get(url,timeout=(10,45))
            if r.status_code==404:
                return None
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if k==3:
                raise
            time.sleep(1+k*2)


def extract(job):
    day,folder=job
    out=folder/"days"/f"{day}.npz"
    if out.exists():
        return str(out)
    cycle=datetime(day.year,day.month,day.day,tzinfo=timezone.utc)-timedelta(hours=12)
    entries=[]
    digests=[]
    for lead in LEADS:
        data=download(cycle,lead)
        entries.append(unpack(data,cycle,lead) if data else None)
        digests.append(sha256(data).hexdigest() if data else "")
    sample=next((p for p in entries if p is not None),None)
    if sample is None:
        return ""
    lat,lon=sample[:2]
    fields=np.full((5,len(lat),5),np.nan,np.float32)
    for i,entry in enumerate(entries):
        if entry is not None:
            if not np.array_equal(lat,entry[0]) or not np.array_equal(lon,entry[1]):
                raise ValueError("Grid changed within a forecast")
            fields[i]=entry[2]
    temp=out.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,cycle=int(cycle.timestamp()),lat=lat,lon=lon,weather=fields,sha256=digests)
    temp.replace(out)
    return str(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-date",type=date.fromisoformat,default="2012-04-01")
    p.add_argument("--through",type=date.fromisoformat,default="2014-06-30")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    (a.output/"days").mkdir(parents=True,exist_ok=True)
    dates=[a.from_date+timedelta(days=i) for i in range((a.through-a.from_date).days+1)]
    records=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for i,path in enumerate(pool.map(extract,((d,a.output) for d in dates)),1):
            if path:
                records.append(path)
            if i%25==0:
                print(i,len(dates),len(records),flush=True)
    if not records:
        raise ValueError("No operational forecasts retrieved")
    array,cycles,digests=[],[],[]
    with np.load(records[0]) as first:
        lat,lon=first["lat"],first["lon"]
    for path in records:
        with np.load(path) as f:
            if not np.array_equal(lat,f["lat"]) or not np.array_equal(lon,f["lon"]):
                raise ValueError("Forecast grid changed")
            array.append(f["weather"])
            cycles.append(int(f["cycle"]))
            digests.append(f["sha256"])
    out=a.output/"australia_cfs.npz"
    with out.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,lat=lat,lon=lon,weather=np.stack(array),cycle=cycles,
                            sha256=np.stack(digests),leads=LEADS,names=NAMES)
    out.with_suffix(".tmp").replace(out)
    sources={"archive":BASE,"fields":NAMES,"leads":LEADS,"cycle_utc":12,"release_lag_hours":6,
             "expected_dates":len(dates),"observed_cycles":len(cycles),"field_file_count":int(np.count_nonzero(digests)),
             "cells":len(lat),"from":str(a.from_date),"through":str(a.through),"sha256":sha256(out.read_bytes()).hexdigest()}
    (a.output/"source.json").write_text(json.dumps(sources,indent=2)+"\n")
    print(sources,flush=True)


if __name__=="__main__":
    main()
