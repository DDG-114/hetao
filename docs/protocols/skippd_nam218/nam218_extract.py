"""Read small ranges from original NCEI NAM-218 forecast objects and preserve native intervals."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, time, timedelta, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import sleep
from zoneinfo import ZoneInfo

import eccodes as ec
import numpy as np
import requests

SOURCE="https://www.ncei.noaa.gov/oa/prod-model/north-american-mesoscale-model/access/historical/forecast"
TDS="https://www.ncei.noaa.gov/thredds/fileServer/model-nam218-old"
FIELDS=("dswrf_wm2","tcc_pct","rh925_pct","rh950_pct","rh2m_pct","apcp3_mm")
LEADS=(15,18,21,24,27,30)
SITES={"roof":(37.427,-122.174),"halfmoon":(37.50,-122.48),"foothills":(37.36,-122.29),
       "moffett":(37.42,-122.05),"sfo":(37.62,-122.38),"sanjose":(37.36,-121.92),
       "hayward":(37.66,-122.12)}
SIG=((0,4,192,"surface",0,"instant"),(0,6,1,"atmosphereSingleLayer",0,"instant"),
     (0,1,1,"isobaricInhPa",925,"instant"),(0,1,1,"isobaricInhPa",950,"instant"),
     (0,1,1,"heightAboveGround",2,"instant"),(0,1,8,"surface",0,"accum"))
NAMES=(("DSWRF","surface"),("TCDC","entire atmosphere (considered as a single layer)"),
       ("RH","925 mb"),("RH","950 mb"),("RH","2 m above ground"),("APCP","surface"))
CLOCK=ZoneInfo("America/Los_Angeles")
UTC=timezone.utc
RUN_DELAY=21600
GRID_KEYS=("gridType","Nx","Ny","DxInMetres","DyInMetres","latitudeOfFirstGridPointInDegrees",
           "longitudeOfFirstGridPointInDegrees","LoVInDegrees","Latin1InDegrees","Latin2InDegrees",
           "iScansNegatively","jScansPositively","jPointsAreConsecutive","alternativeRowScanning")
VERSION=sha256(Path(__file__).read_bytes()).hexdigest()
SESSION=None
GRIDS={}


def sha(blob):
    return sha256(blob).hexdigest()


def put(path,data):
    tmp=path.with_name(path.name+f".{os.getpid()}.next")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path,obj,gz=False):
    data=json.dumps(obj,allow_nan=False,separators=(",",":")).encode()+b"\n"
    put(path,gzip.compress(data,compresslevel=5,mtime=0) if gz else data)


def get(url,span=None):
    global SESSION
    if SESSION is None:
        SESSION=requests.Session()
    request_headers={} if span is None else {"Range":f"bytes={span[0]}-{span[1]}"}
    for attempt in range(3):
        try:
            with SESSION.get(url,headers=request_headers,stream=True,timeout=(9,55)) as r:
                if r.status_code==404:
                    return None,{}
                r.raise_for_status()
                if r.status_code!=(200 if span is None else 206):
                    raise ValueError(f"Origin did not honor expected request at {url}")
                digest_headers={k:r.headers[k] for k in ("Content-Range","ETag","Last-Modified","Content-Length") if k in r.headers}
                data=r.content
                if span is not None:
                    m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",digest_headers.get("Content-Range",""))
                    if m is None or (int(m[1]),int(m[2]))!=span or len(data)!=span[1]-span[0]+1:
                        raise ValueError(f"Origin range body disagrees with the requested original bytes at {url}")
                return data,digest_headers
        except (requests.RequestException,ValueError):
            if attempt==2:
                raise
            sleep(1+attempt)


def interval_index(text,d,lead):
    rows=[]
    for line in text.decode("ascii").splitlines():
        _,offset,run,var,level,timing,*_=line.split(":")
        if run!="d="+d+"00":
            raise ValueError("NAM inventory contains an unrelated cycle")
        rows.append((int(offset),line,var,level,timing))
    if not rows or rows[0][0]!=0 or any(a[0]>b[0] for a,b in zip(rows,rows[1:])):
        raise ValueError("Native NAM inventory offsets are empty or unsorted")
    counts=Counter(r[0] for r in rows)
    offsets=list(counts)
    ends=dict(zip(offsets,offsets[1:]))
    picked={}
    for offset,line,var,level,timing in rows:
        for j,(channel,name) in enumerate(zip(FIELDS,NAMES)):
            wanted=f"{lead} hour fcst" if j<5 else f"{lead-3}-{lead} hour acc fcst"
            if (var,level)==name and timing==wanted:
                if channel in picked:
                    raise ValueError("Duplicate native parameter and interval in NAM inventory")
                if offset not in ends or counts[offset]!=1:
                    raise ValueError("Requested NAM field is a final or multiplexed GRIB message")
                picked[channel]=(offset,ends[offset],line)
    return picked


def nearby_ranges(parts):
    start=end=None
    records=[]
    for channel,(lo,hi,line) in sorted(parts.items(),key=lambda entry:entry[1][0]):
        if records and (lo-end>250_000 or hi-start>1_700_000):
            yield start,end,records
            start=None
            records=[]
        if start is None:
            start=lo
        end=hi
        records.append((channel,lo,hi,line))
    if records:
        yield start,end,records


def keys(h,names):
    return tuple(ec.codes_get(h,k) for k in names)


def sites(h):
    geometry=keys(h,GRID_KEYS)
    if geometry not in GRIDS:
        if (geometry[:3]!=("lambert",614,428) or abs(geometry[3]-12191)>2 or abs(geometry[4]-12191)>2
            or geometry[-4:-1]!=(0,1,0)):
            raise ValueError(f"NAM is not original grid 218 with the expected scan flags: {geometry}")
        points={}
        for name,p in zip(SITES,ec.codes_grib_find_nearest_multiple(h,False,*zip(*SITES.values()))):
            y,x=divmod(int(p["index"]),int(geometry[1]))
            packed=y*int(geometry[1])+(int(geometry[1])-1-x if geometry[-1] and y%2 else x)
            if float(p["distance"])>10 or abs(ec.codes_get_elements(h,"values",[packed])[0]-p["value"])>1e-6:
                raise ValueError("NAM nearest coordinates and packed grid sample disagree")
            points[name]=dict(lat=float(p["lat"]),lon=(float(p["lon"])+180)%360-180,distance_km=float(p["distance"]),packed=packed)
        info=dict(geometry=dict(zip(GRID_KEYS,geometry)),points=points)
        GRIDS[geometry]=sha(json.dumps(info,sort_keys=True).encode()),info
    return GRIDS[geometry]


def decode(block,channel,d,lead):
    i=FIELDS.index(channel)
    if block[:4]!=b"GRIB" or block[7]!=2 or block[-4:]!=b"7777" or int.from_bytes(block[8:16],"big")!=len(block):
        raise ValueError("Inventory range does not hold a complete original GRIB2 message")
    h=ec.codes_new_from_message(block)
    try:
        s=keys(h,("discipline","parameterCategory","parameterNumber","typeOfLevel","level","stepType"))
        if s!=SIG[i]:
            raise ValueError(f"{channel} inventory disagrees with its GRIB2 parameter and units: {s}")
        expected_start=lead if i<5 else lead-3
        expected_date=(datetime.strptime(d,"%Y%m%d")+timedelta(hours=lead)).strftime("%Y%m%d")
        expected_hour=(lead%24)*100
        clocks=keys(h,("dataDate","dataTime","validityDate","validityTime","startStep","endStep","stepUnits"))
        if clocks!=(int(d),0,int(expected_date),expected_hour,expected_start,lead,1):
            raise ValueError(f"{channel} native forecast origin or interval differs: {clocks}")
        if i==5 and keys(h,("numberOfTimeRange","indicatorOfUnitForTimeRange","lengthOfTimeRange","typeOfStatisticalProcessing"))!=(1,1,3,1):
            raise ValueError("APCP does not use the exact 3h native accumulation")
        g,grid=sites(h)
        vals=ec.codes_get_elements(h,"values",[v["packed"] for v in grid["points"].values()])
        mx=(1600,100,100,100,100,500)[i]
        return dict(values=[float(v) if np.isfinite(v) and 0<=v<=mx else None for v in vals],
                    message_sha256=sha(block),grid_sha256=g,native_start_h=expected_start,native_end_h=lead),g,grid
    finally:
        ec.codes_release(h)


def read_hour(d,lead,published_md5):
    base=f"{SOURCE}/{d[:6]}/{d}/nam_218_{d}_0000_{lead:03}"
    inv,h1=get(base+".inv")
    url=base+".grb2"
    if inv is None:
        return dict(lead_h=lead,url=url,missing="inventory 404",fields={}),{}
    if not published_md5:
        raise ValueError("Archived NAM original has inventory but no original MD5 record")
    chosen=interval_index(inv,d,lead)
    receipt, grids, native={},{},{}
    for begin,end,items in nearby_ranges(chosen):
        raw, headers=get(url,(begin,end-1))
        if raw is None:
            return dict(lead_h=lead,url=url,missing="native object 404",fields={}),{}
        if receipt and receipt["ETag"]!=headers["ETag"]:
            raise ValueError("Original NAM endpoint object changed between range reads")
        receipt=headers
        for channel,lo,hi,line in items:
            field,g,grid=decode(raw[lo-begin:hi-begin],channel,d,lead)
            field.update(byte_offset=lo,byte_count=hi-lo,inventory_record=line)
            native[channel]=field
            grids[g]=grid
    return dict(lead_h=lead,url=url,original_md5=published_md5,origin_range_headers=receipt,
                inventory_url=base+".inv",inventory_sha256=sha(inv),inventory_headers=h1,fields=native),grids


def day_extract(job):
    d, folder = job
    tag=d.strftime("%Y%m%d")
    cache=folder/"days"/f"{tag}.json"
    if cache.is_file():
        found=json.loads(cache.read_bytes())
        if found["extractor_sha256"]==VERSION:
            return
    cycle=int(datetime.combine(d,time(),UTC).timestamp())
    issue=int(datetime.combine(d-timedelta(days=1),time(23,45),CLOCK).timestamp())
    if cycle+RUN_DELAY>issue:
        raise ValueError("Conservative operational cycle delay crosses the forecast issue")
    url=f"{SOURCE}/{tag[:6]}/{tag}/md5sum.{tag}"
    manifest,headers=get(url)
    inventory={}
    if manifest is not None:
        inventory={p[-1]:p[0] for line in manifest.decode("ascii").splitlines()
                   if len(p:=line.split())==2 and len(p[0])==32}
    rows,grids=[],{}
    for lead in LEADS:
        name=f"nam_218_{tag}_0000_{lead:03}.grb2"
        if name not in inventory:
            rows.append(dict(lead_h=lead,missing="original day MD5 entry unavailable",fields={}))
            continue
        row,grid=read_hour(tag,lead,inventory.get(name))
        rows.append(row)
        grids.update(grid)
    save(cache,dict(date=str(d),cycle=cycle,issue_utc=issue,estimated_available_utc=cycle+RUN_DELAY,
                    extractor_sha256=VERSION,md5_manifest_url=url,manifest_sha256=None if manifest is None else sha(manifest),
                    manifest_headers=headers,leads=rows,grid_cells=grids))


def produce(day_list,root,out):
    data=[json.loads((root/"days"/f"{d:%Y%m%d}.json").read_bytes()) for d in day_list]
    values=np.full((len(data),len(LEADS),len(SITES),len(FIELDS)),np.nan,np.float32)
    message=np.full((len(data),len(LEADS),len(FIELDS)),"",dtype="U64")
    bounds=np.full((len(data),len(LEADS),len(FIELDS),2),-1,np.int16)
    for a,day in enumerate(data):
        for b,slot in enumerate(day["leads"]):
            if slot["lead_h"]!=LEADS[b] or day["extractor_sha256"]!=VERSION:
                raise ValueError("Cached NAM records differ from extraction version or lead schedule")
            for name,x in slot["fields"].items():
                c=FIELDS.index(name)
                values[a,b,:,c]=np.asarray(x["values"],np.float32)
                message[a,b,c]=x["message_sha256"]
                bounds[a,b,c]=[x["native_start_h"],x["native_end_h"]]
    out.mkdir(parents=True,exist_ok=True)
    inv=out/"inventory.json.gz"
    save(inv,data,gz=True)
    path=out/"stanford_nam218.npz"
    temp=out/"stanford_nam218.next.npz"
    np.savez_compressed(temp,values=values,message_sha256=message,native_bounds_h=bounds,
                        lead_h=np.array(LEADS,np.int16),sites=list(SITES),variables=list(FIELDS),
                        **{c:np.array([r[c] for r in data],np.int64) for c in ("cycle","issue_utc","estimated_available_utc")})
    temp.replace(path)
    report=dict(start=str(day_list[0]),end=str(day_list[-1]),days=len(day_list),sites=SITES,
                forecast_model="NCEP NAM218 regional operational 12.191 km",source=SOURCE,
                sha256=sha(path.read_bytes()),inventory_sha256=sha(inv.read_bytes()),extractor_sha256=VERSION,
                availability_status="schedule-based assumption from clock + 6 hours; archive ingest headers do not record historical issue",
                publication_reference="https://cdn.ioos.noaa.gov/attachments/2019/03/Coastal-Ocean-Modeling-Framework-on-NOAAS-High-Performance-Computer.pdf#page=23",
                elapsed_delay_seconds=RUN_DELAY,
                available_roof_days_all_leads={ch:int(np.isfinite(values[:,:,0,c]).all(axis=1).sum()) for c,ch in enumerate(FIELDS)},
                available_roof_slots_by_lead={ch:np.isfinite(values[:,:,0,c]).sum(axis=0).tolist() for c,ch in enumerate(FIELDS)})
    save(out/"source.json",report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--start",required=True,type=date.fromisoformat)
    p.add_argument("--end",required=True,type=date.fromisoformat)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    days=[a.start+timedelta(days=i) for i in range((a.end-a.start).days+1)]
    (a.folder/"days").mkdir(parents=True,exist_ok=True)
    errors=[]
    with ProcessPoolExecutor(a.jobs) as pool:
        futures={pool.submit(day_extract,(d,a.folder)):d for d in days}
        for i,future in enumerate(as_completed(futures),1):
            try:future.result()
            except Exception as err:
                errors.append((str(futures[future]),str(err)))
                print("FAILED",futures[future],err,flush=True)
            if i%5==0 or i==len(days):print("COMPLETED",i-len(errors),i,len(days),flush=True)
    if errors:
        save(a.folder/"errors.json",errors)
        raise SystemExit("Retry pending dates with the same options.")
    produce(days,a.folder,a.output)


if __name__=="__main__":
    main()
