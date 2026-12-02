"""Extract original daily/half-day Japan Meteorological Agency EPSW cloud and rain."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
import re
import struct
import time

import numpy as np
import requests

from .jma_eps import CELLS, LAT, LON, ROOT, parts, signed, uint
from open_solar.run import file_hash, save_json


MAX_STEP = 8
FIELDS = ("total_cloud", "total_precipitation")
SINGLE_SIZE = 15837
LEAD_BLOCK = 332601
MEMBER_BLOCK = 5638356
MEMBER_SLOTS = {51:(0,1,2,13,14,25,26,37,38,49,50), 27:(0,1,2,7,8,13,14,19,20,25,26)}
CLOUD = (4,37,6,1)
RAIN = (3,61,1,8)
BIT_POSITIONS = CELLS * 12
FIRST = int(BIT_POSITIONS.min()//8)
LAST = int(BIT_POSITIONS.max()//8+1)


def file_url(cycle):
    return (f"{ROOT}/{cycle:%Y/%m/%d}/"
            f"Z__C_RJTD_{cycle:%Y%m%d%H}0000_EPSW_GPV_Rgl_FD00-08_grib2.bin")


def probe(url):
    for attempt in range(4):
        try:
            with requests.get(url,headers={"Range":"bytes=0-108"},timeout=(8,24)) as r:
                if r.status_code==404:
                    return None
                r.raise_for_status()
                expected = re.fullmatch(r"bytes 0-108/(\d+)",r.headers.get("Content-Range",""))
                if r.status_code!=206 or expected is None or len(r.content)!=109:
                    raise ValueError("Invalid EPSW archive framing")
                return int(expected[1]),r.content,int(parsedate_to_datetime(r.headers["Last-Modified"]).timestamp())
        except requests.RequestException:
            if attempt==3:
                raise
            time.sleep(1+2*attempt)


def header(raw, cycle, length):
    if raw[:4]!=b"GRIB" or raw[6:8]!=b"\0\2" or uint(raw[8:16])!=length:
        raise ValueError("Wrong EPSW complete file grammar")
    r=raw[16:37]
    if (r[4],uint(r[5:7]),uint(r[12:14]),r[14],r[15],r[16],r[17],r[18],r[19],r[20])!=(
            1,34,cycle.year,cycle.month,cycle.day,cycle.hour,0,0,0,5):
        raise ValueError("EPSW is not an original operational forecast from the specified cycle")
    g=raw[37:109]
    bounds=(uint(g[30:34]),uint(g[34:38]),signed(g[46:50]),uint(g[50:54]),signed(g[55:59]),
            uint(g[59:63]),uint(g[63:67]),uint(g[67:71]),g[71])
    if bounds!=(144,73,90000000,0,-90000000,357500000,2500000,2500000,0):
        raise ValueError("Original EPSW grid differs from 2.5-degree native grid")


def field(response, payload, details, cycle, lead, count):
    order,p_size,category,parameter = details
    p,r = response[:p_size],response[p_size:p_size+21]
    kind,number,members=p[34:37]
    if (uint(p[:4]),p[4],int(p[9]),int(p[10]),p[22],p[17],members)!=(p_size,4,category,parameter,1,1,count):
        raise ValueError("Regional EPSW byte range did not contain the expected GRIB field")
    step=uint(p[18:22])
    if category==6:
        if step!=lead*12 or uint(p[7:9])!=1:
            raise ValueError("Wrong original hourly cloud lead")
    else:
        end = cycle+timedelta(hours=lead*12)
        if ((uint(p[7:9]),step,p[44],p[49],p[51],uint(p[52:56]))!=(11,0,1,1,1,lead*12) or
            (uint(p[37:39]),p[39],p[40],p[41],p[42],p[43])!=(end.year,end.month,end.day,end.hour,0,0)):
            raise ValueError("Wrong accumulated precipitation interval at source")
    if (uint(r[:4]),r[4],uint(r[5:9]),uint(r[9:11]),r[19],response[p_size+21:p_size+27],
        uint(response[-5:-1]),response[-1])!=(21,5,10512,0,12,b"\0\0\0\x06\x06\xff",15773,7):
        raise ValueError("Unexpected EPSW field packing")
    ix=BIT_POSITIONS//8-FIRST
    b=np.frombuffer(payload,dtype=np.uint8).astype(np.int64)
    pair=b[ix]*256+b[ix+1]
    data=(pair>>(4-BIT_POSITIONS%8))&4095
    value=(struct.unpack(">f",r[11:15])[0]+data*2.**signed(r[15:17]))*10.**-signed(r[17:19])
    return (kind,number),value.astype(np.float32)


def extract(cycle):
    url=file_url(cycle)
    record=probe(url)
    if record is None:
        return None
    file_size,first,modified=record
    header(first,cycle,file_size)
    count,rest=divmod(file_size-113,MEMBER_BLOCK)
    if rest or count not in MEMBER_SLOTS:
        raise ValueError(f"Unknown EPSW native member layout: {file_size}")
    if modified < cycle.timestamp():
        raise ValueError("Archive EPSW file predated its operational initialization")
    slots=MEMBER_SLOTS[count]
    requests_=[]
    shape=(len(FIELDS),MAX_STEP+1,len(slots),len(CELLS))
    packed=np.full(shape,np.nan,dtype=np.float32)
    ids={}
    checksum=sha256(first)
    for i,slot in enumerate(slots):
        for step in range(MAX_STEP+1):
            for field_id,details in enumerate((CLOUD,RAIN)):
                order,p_size,_,_=details
                if step==0 and field_id==1:
                    continue
                block=0 if step==0 else 20*SINGLE_SIZE+(step-1)*LEAD_BLOCK
                extra=24 if step>0 and field_id==0 else 0
                order=order+(step>0 and field_id==0)
                start=109+slot*MEMBER_BLOCK+block+order*SINGLE_SIZE+extra
                stop=start+p_size+32
                metadata=(start,stop-1)
                cells=(stop+FIRST,stop+LAST)
                requests_.append((i,step,field_id,details,metadata,cells))
    for j in range(0,len(requests_),68):
        batch=requests_[j:j+68]
        spans=[part for row in batch for part in row[-2:]]
        answer=parts(url,spans,file_size)
        if answer is None or answer[1]!=modified:
            raise ValueError("The original EPSW release changed during pilot extraction")
        data,_=answer
        for span in spans:
            checksum.update(data[span])
        for i,step,field_id,details,meta,cell_bytes in batch:
            identifier,values = field(data[meta],data[cell_bytes],details,cycle,step,count)
            if ids.setdefault(i,identifier)!=identifier:
                raise ValueError("Weather leads differ in original EPSW members")
            packed[field_id,step,i]=values
    if len(set(ids.values()))!=len(slots) or ids[0]!=(1,0):
        raise ValueError("Duplicate sampled member in original EPSW products")
    if not np.isfinite(packed[:,1:]).all() or np.any((packed[0]<-1e-6)|(packed[0]>100.01)):
        raise ValueError("Extracted regional cloud or rain GRIB slices are not physical")
    return packed,modified,checksum.hexdigest(),url,count,np.array([ids[i] for i in range(len(slots))])


def day_cache(item):
    day,output=item
    path=output/"days"/(day.isoformat()+".npz")
    if path.exists():
        return path
    versions=[]
    for hour in (0,12):
        cycle=datetime(day.year,day.month,day.day,hour,tzinfo=timezone.utc)
        result=extract(cycle)
        if result is not None:
            versions.append((int(cycle.timestamp()),*result))
    keys=("cycle","weather","mtime","digest","url","total_members","member_ids")
    records=dict(zip(keys,map(np.asarray,zip(*versions)))) if versions else {key:np.array([]) for key in keys}
    partial=path.with_suffix(".part.npz")
    np.savez_compressed(partial,**records)
    partial.replace(path)
    return path


def download(job):
    try:
        return day_cache(job),None
    except (requests.RequestException,ValueError) as error:
        return None,{"date":str(job[0]),"error":str(error)}


def collect(first,last,output,jobs):
    (output/"days").mkdir(parents=True,exist_ok=True)
    dates=[first+timedelta(days=x) for x in range((last-first).days+1)]
    files,errors=[],[]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for i,(path,error) in enumerate(pool.map(download,((d,output) for d in dates)),1):
            if error:
                errors.append(error)
                print(error,flush=True)
            else:
                files.append(path)
            if i%25==0 or i==len(dates):
                print(i,len(dates),flush=True)
    if errors:
        save_json(output/"failures.json",errors)
        raise ValueError(f"{len(errors)} EPSW dates require recovery")
    rows={}
    for file in files:
        with np.load(file) as pack:
            if len(pack["cycle"]):
                for key,data in pack.items():
                    rows.setdefault(key,[]).append(data)
    records={key:np.concatenate(data) for key,data in rows.items()}
    if not records or np.any(np.diff(records["cycle"])<=0):
        raise ValueError("Operational releases not found in chronological order")
    file=output/"canberra_epsw.npz"
    np.savez_compressed(file,**records,field_names=FIELDS,latitude=LAT.ravel(),longitude=LON.ravel())
    delays=(records["mtime"]-records["cycle"])/3600
    save_json(output/"source.json",{"sha256":file_hash(file),"source":ROOT,"start":str(first),"end":str(last),
        "calendar_days":len(dates),"forecast_cycles":len(delays),"grid_resolution_degrees":2.5,
        "native_lead_step_hours":12,"native_compact_lead_range_hours":[0,MAX_STEP*12],
        "actual_cycle_counts_utc":{str(hour):int((records["cycle"]//3600%24==hour).sum()) for hour in (0,12)},
        "native_sizes":{str(size):int((records["total_members"]==size).sum()) for size in MEMBER_SLOTS},
        "sampled_native_zero_based_slots":MEMBER_SLOTS,"fields":FIELDS,
        "release_quantiles_h":np.quantile(delays,[0,.1,.5,.9,.99,1]).tolist()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start",type=date.fromisoformat,default="2012-03-29")
    p.add_argument("--end",type=date.fromisoformat,default="2014-06-30")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    collect(a.start,a.end,a.output,a.jobs)
