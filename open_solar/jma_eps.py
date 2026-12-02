"""Collect the original JMA EPS1 50-member public forecast over the GEFCom area."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import time

import numpy as np
import requests

from open_solar.jma import ROOT, signed, uint
from open_solar.run import file_hash, save_json

VARIABLES = {
    "rh850": ("Lp850_Prh", 1, 1, 850, 0),
    "rh700": ("Lp700_Prh", 1, 1, 700, 0),
    "precipitation": ("Lsurf_Prr", 1, 210, 0, 1),
}
NAMES = tuple(VARIABLES)
LON, LAT = np.meshgrid([147.5,150.,152.5],[-32.5,-35.,-37.5])
CELLS = np.ravel_multi_index((((90-LAT)/2.5).astype(int),(LON/2.5).astype(int)),(73,144)).ravel()
FIRST,LAST = int(CELLS.min()),int(CELLS.max())
LEAD_DAYS = 8
MEMBERS = 25
FIELD_LENGTH = 21117
GRIB_HEADER = 109
META_LENGTH = 93
DAY = 24*3600
STAMP = "%Y%m%d"


def edition(day):
    return datetime(day.year,day.month,day.day,12,tzinfo=timezone.utc)


def discover(day):
    stamp=edition(day)
    url=f"{ROOT}/{stamp:%Y/%m/%d}/"
    for attempt in range(4):
        try:
            response=requests.get(url,timeout=(8,24))
            if response.status_code==404:
                return {}
            response.raise_for_status()
            break
        except requests.RequestException:
            if attempt==3:
                raise
            time.sleep(1+2*attempt)
    prefix=f"Z__C_RJTD_{stamp:%Y%m%d%H}0000_EPS1_MGPV_Rgl_"
    records={}
    for key,(stem,*_) in VARIABLES.items():
        matches=sorted(set(re.findall(re.escape(prefix)+r"(?:FD00-\d{2}_)?" + stem + r"_Emb_grib2\.bin",response.text)))
        if len(matches)>1:
            raise ValueError("Multiple original short-lead JMA EPS products")
        if matches:
            records[key]=url+matches[0]
    return records


def size_probe(url):
    with requests.get(url,headers={"Range":"bytes=0-108"},timeout=(8,24)) as r:
        r.raise_for_status()
        length=re.fullmatch(r"bytes 0-108/(\d+)",r.headers.get("Content-Range",""))
        if r.status_code!=206 or length is None or len(r.content)!=109:
            raise ValueError("EPS GRIB design header probe was not a complete byte range")
        count=int(length[1])
        first=uint(r.content[8:16])
    return first,count

def parts(url, intervals, expected_length=None):
    header = "bytes=" + ",".join(f"{a}-{b}" for a,b in intervals)
    for attempt in range(5):
        try:
            with requests.get(url,headers={"Range":header},timeout=(8,35),stream=True) as response:
                if response.status_code==404:
                    return None
                response.raise_for_status()
                if response.status_code!=206 or "multipart/byteranges" not in response.headers.get("Content-Type",""):
                    raise ValueError("EPS forecast source did not return exact multipart bytes")
                modified=parsedate_to_datetime(response.headers["Last-Modified"])
                content=response.content
                mime=response.headers["Content-Type"]
            break
        except requests.RequestException:
            if attempt==4:
                raise
            time.sleep(1+2*attempt)
    msg=BytesParser(policy=policy.default).parsebytes(("Content-Type: "+mime+"\r\n\r\n").encode()+content)
    data,lengths={},set()
    for item in msg.iter_parts():
        m=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",item["Content-Range"] or "")
        if m is None:
            raise ValueError("Missing EPS archive offsets")
        a,b,total=map(int,m.groups())
        payload=item.get_payload(decode=True)
        if (a,b) in data or len(payload)!=b-a+1:
            raise ValueError("Duplicate or truncated EPS range")
        data[a,b]=payload
        lengths.add(total)
    if set(data)!=set(intervals) or len(lengths)!=1 or (expected_length and lengths!={expected_length}):
        raise ValueError(f"The native forecast record layout changed: {lengths}")
    return data,int(modified.timestamp())


def file_header(raw, reference_date, group_length):
    if len(raw)!=109 or raw[:4]!=b"GRIB" or raw[6:8]!=b"\0\2" or uint(raw[8:16])!=group_length:
        raise ValueError("Unexpected EPS outer GRIB header")
    ident,grid=raw[16:37],raw[37:]
    if (uint(ident[:4]),ident[4],uint(ident[5:7]),uint(ident[12:14]),ident[14],ident[15],ident[16:19])!=(
            21,1,34,reference_date.year,reference_date.month,reference_date.day,b"\0\0\0"):
        raise ValueError("EPS actual ensemble initialisation differs from the published group")
    layout=(uint(grid[:4]),grid[4],uint(grid[12:14]),uint(grid[30:34]),uint(grid[34:38]),
            signed(grid[46:50]),uint(grid[50:54]),signed(grid[55:59]),uint(grid[59:63]),uint(grid[63:67]),uint(grid[67:71]),grid[71])
    if layout!=(72,3,0,144,73,90000000,0,-90000000,357500000,2500000,2500000,0):
        raise ValueError("EPS forecast is not on the documented 2.5 degree grid")


def field(header, payload, start, variable):
    product,rep=header[:61],header[61:82]
    _,category,number,level,statistic=VARIABLES[variable]
    steps=(product[17],uint(product[18:22]))
    end=(uint(product[37:39]),product[39],product[40],product[41:44])
    if ((uint(product[:4]),product[4],uint(product[7:9]),product[9],product[10],product[36],product[49])
          !=(61,4,11,category,number,50,statistic)):
        raise ValueError("Wrong EPS variable, member, or statistic")
    member=(product[34],product[35])
    if steps[0]!=2 or member[1]>=25 or (product[44],product[51],uint(product[52:56]))!=(1,11,4):
        raise ValueError("Expected a single native 24-hour window and a valid constituent member")
    end_date=start+timedelta(days=steps[1])
    if end!=(end_date.year,end_date.month,end_date.day,b"\0\0\0"):
        raise ValueError("Forecast window differs from the original statistical interval")
    if level:
        if product[22]!=100 or uint(product[24:28])*10.**(-signed(product[23:24]))!=level*100:
            raise ValueError("Wrong RH pressure level")
    elif product[22]!=1:
        raise ValueError("Wrong precipitation level")
    if (uint(rep[:4]),rep[4],uint(rep[5:9]),uint(rep[9:11]),rep[19],header[82:88],
        uint(header[88:92]),header[92])!=(21,5,144*73,0,16,b"\x00\x00\x00\x06\x06\xff",21029,7):
        raise ValueError("Unexpected EPS grid packing/bitmap")
    ref=struct.unpack(">f",rep[11:15])[0]
    value=np.frombuffer(payload,dtype=">u2")[CELLS-FIRST].astype(float)
    decoded=(ref+value*2.**signed(rep[15:17]))*10.**(-signed(rep[17:19]))
    if not np.isfinite(decoded).all():
        raise ValueError("Missing packed EPS weather values")
    return steps[1],member,decoded.astype(np.float32)


def forecast(day,key,url):
    old_day=day-timedelta(days=1)
    first_lead=VARIABLES[key][-1]
    message_length,file_size=size_probe(url)
    # The two lagged initialisations have the same published grammar and horizon.
    if file_size!=2*message_length:
        raise ValueError("One EPS release did not have two equally sized initialization groups")
    fields,extra=divmod(message_length-GRIB_HEADER-4,FIELD_LENGTH)
    if extra or fields%MEMBERS:
        raise ValueError("Unrecognized EPS native data size")
    per_member=fields//MEMBERS
    headers=[(0,GRIB_HEADER-1),(message_length,message_length+GRIB_HEADER-1)]
    items=[]
    for group in (0,1):
        for member in range(MEMBERS):
            for step in range(first_lead,LEAD_DAYS):
                off=group*message_length+GRIB_HEADER+(member*per_member+step-first_lead)*FIELD_LENGTH
                metadata=(off,off+META_LENGTH-1)
                slice_=(off+META_LENGTH+2*FIRST,off+META_LENGTH+2*LAST+1)
                items.append((group,member,step,metadata,slice_))
    rows=np.full((2,LEAD_DAYS,MEMBERS,len(CELLS)),np.nan,dtype=np.float32)
    signature=sha256()
    times=set()
    for pos in range(0,len(items),58):
        selected=items[pos:pos+58]
        intervals=([*headers] if pos==0 else [])+[p for row in selected for p in row[-2:]]
        fetched=parts(url,intervals,file_size)
        if fetched is None:
            if pos:
                raise ValueError("An EPS source disappeared during a file read")
            return None
        data,available=fetched
        if available<int(edition(day).timestamp()):
            raise ValueError("EPS publication timestamp precedes nominal daily release")
        times.add(available)
        if pos==0:
            for header,when in zip(headers,(old_day,day)):
                file_header(data[header],when,message_length)
        for rng in intervals:
            signature.update(data[rng])
        for group,member,step,header,slice_ in selected:
            found,actual_member,value=field(data[header],data[slice_],(old_day,day)[group],key)
            number=(member+1)//2+12*group if member else 0
            kind=1 if member==0 else 3 if member%2 else 2
            if found!=step or actual_member!=(kind,number):
                raise ValueError("The native EPS forecast lead order or member permutation changed")
            rows[group,step,member]=value
    if len(times)!=1:
        raise ValueError("Historical candidate changed while being read")
    return rows,times.pop(),signature.hexdigest()


def day_cache(item):
    day,output=item
    target=output/"days"/(day.isoformat()+".npz")
    if target.exists():
        return target
    data=np.full((len(NAMES),2,LEAD_DAYS,MEMBERS,len(CELLS)),np.nan,dtype=np.float32)
    stamps=np.full(len(NAMES),-1,dtype=np.int64)
    hashes=np.full(len(NAMES),"",dtype="U64")
    dates=discover(day)
    urls=[]
    for i,key in enumerate(NAMES):
        urls.append(dates.get(key,""))
        r=forecast(day,key,dates[key]) if key in dates else None
        if r is not None:
            data[i],stamps[i],hashes[i]=r
    temporary=target.with_suffix(".part.npz")
    np.savez_compressed(temporary,edition=int(edition(day).timestamp()),data=data,available=stamps,hashes=hashes,urls=urls)
    temporary.replace(target)
    return target


def download(item):
    try:
        return day_cache(item),None
    except (ValueError, requests.RequestException) as failure:
        return None,{"date":item[0].isoformat(),"error":str(failure)}


def collect(start,end,output,jobs):
    (output/"days").mkdir(parents=True,exist_ok=True)
    dates=[start+timedelta(days=i) for i in range((end-start).days+1)]
    files,failures=[],[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i,(file,failure) in enumerate(pool.map(download,((d,output) for d in dates)),1):
            files.append(file)
            if failure is not None:
                failures.append(failure)
                print(failure,flush=True)
            if i%25==0 or i==len(dates):
                print(i,len(dates),flush=True)
    if failures:
        save_json(output/"failures.json",failures)
        raise ValueError(f"{len(failures)} dates still need source verification")
    table={v:[] for v in ("edition","data","available","hashes","urls")}
    for file,day in zip(files,dates):
        with np.load(file) as x:
            if int(x["edition"])!=int(edition(day).timestamp()):
                raise ValueError("Wrong EPS forecast date in cache")
            for key,col in table.items():
                col.append(x[key])
    values={key:np.asarray(col) for key,col in table.items()}
    if not np.array_equal(values["available"]>=0,values["hashes"]!=""):
        raise ValueError("EPS publication timestamps and digests do not map to the same inputs")
    file=output/"canberra_jma_eps.npz"
    np.savez_compressed(file,**values,names=NAMES,lat=LAT.ravel(),lon=LON.ravel())
    safe_days=(values["available"]>=0).all(axis=1)
    observed=dict(zip(NAMES,(values["available"]>=0).sum(axis=0).tolist()))
    max_stamp=values["available"].max(axis=1)
    delays=(max_stamp[safe_days]-values["edition"][safe_days])/3600
    save_json(output/"source.json",{"sha256":file_hash(file),"source":ROOT,"calendar_days":len(dates),
        "complete_editions":int(safe_days.sum()),"by_variable":observed,"start":str(start),"end":str(end),
        "full_group_members":[25,25],"group_initialisations":"00 UTC previous and nominal date",
        "edition_time_utc_hour":12,"resolution_degrees":2.5,"fields":VARIABLES,
        "availability":"max Last-Modified header across the three original GRIB files; in inference enforce minimum release lag",
        "complete_delay_quantiles_h":np.quantile(delays,[0,.10,.50,.90,.99,1.]).tolist() if len(delays) else []})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",type=date.fromisoformat,default="2012-03-29")
    p.add_argument("--end",type=date.fromisoformat,default="2014-06-30")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    collect(a.start,a.end,a.output,a.jobs)
