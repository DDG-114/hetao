"""Acquire the exact registered half-hour scans without transferring unused radar volumes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from .radar import FIELDS,catalogue,clock,daily,field,session
from .radar_member import Directory,entries,get_range,member
from .run import file_hash,save_json


def wanted(items,day):
    slots={}
    for info,end in sorted(items,key=lambda row:row[0].filename):
        name=info.filename.rsplit("/",1)[-1]
        m=re.fullmatch(r"40_(\d{8})_(\d{6})\.pvol\.h5",name)
        if not m or m[1]!=day.strftime("%Y%m%d"): continue
        label=clock(m[1],m[2])
        if label%1800<=420:
            slots.setdefault(label//1800,(label,info,end))
    return list(slots.values())


def slice_day(folder,day,url,pool):
    date_id=day.strftime("%Y%m%d")
    daily_out=folder/"days"/(date_id+".npz")
    source_name=url.rsplit("/",1)[-1]
    full=folder/"original"/source_name
    sub=folder/"selected"/source_name
    details=folder/"selected"/(date_id+".json")
    if details.exists():
        record=json.loads(details.read_text())
        if file_hash(sub)!=record["sha256"] or file_hash(daily_out)!=record["extracted_sha256"]:
            raise ValueError("Changed cached selected radar scans")
        return record
    if full.exists():
        daily((folder,day,url))
        with np.load(daily_out) as d:
            return dict(date=str(day),url=url,storage="original",sha256=d["zip_sha256"].item(),
                        extracted_sha256=file_hash(daily_out),scans=len(d["stop"]),source_bytes=full.stat().st_size)
    remote=Directory(session(),url)
    with zipfile.ZipFile(remote) as z:
        chosen=wanted(entries(z),day)
        total_members=len(z.infolist())
    tmp=sub.with_suffix(".part")
    stops,echo,names,hashes=[],[],[],{}
    def read(item):
        label,info,end=item
        stream=get_range(session(),url,info.header_offset,end,remote.size)
        data=member(stream,info)
        return label,info,data,field(data,day,label)
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=2) as output:
        for label,info,data,derived in pool.map(read,chosen):
            output.writestr(info.filename,data)
            hashes[info.filename]=hashlib.sha256(data).hexdigest()
            if derived is not None:
                stop,values=derived
                stops.append(stop)
                echo.append(values)
                names.append(info.filename)
    tmp.replace(sub)
    digest=file_hash(sub)
    small=daily_out.with_suffix(".part.npz")
    np.savez_compressed(small,stop=np.asarray(stops,np.int64),echo=np.asarray(echo,np.float32).reshape(-1,len(FIELDS)),
                        member=np.asarray(names,dtype="U64"),zip_sha256=digest)
    small.replace(daily_out)
    record=dict(date=str(day),url=url,storage="selected",source_bytes=remote.size,
                original_member_count=total_members,source_directory_tail_sha256=hashlib.sha256(remote.tail).hexdigest(),
                selected_compressed_bytes=sum(info.compress_size for _,info,_ in chosen),source_member_sha256=hashes,
                sha256=digest,extracted_sha256=file_hash(daily_out),scans=len(stops))
    save_json(details,record)
    return record


def run(folder,days,jobs,only=None):
    for key in ("original","selected","days"):
        (folder/key).mkdir(parents=True,exist_ok=True)
    catalog,holes=catalogue(folder)
    if only is not None:
        catalog={only:catalog[only]}
    with ThreadPoolExecutor(jobs) as pool,ThreadPoolExecutor(days) as groups:
        records=[]
        futures=groups.map(lambda kv:slice_day(folder,*kv,pool),sorted(catalog.items()))
        for n,r in enumerate(futures,1):
            records.append(r)
            if n%25==0 or only:
                print(n,r["date"],r["storage"],r["scans"],flush=True)
    if only is not None: return
    arrays=[]
    for r in records:
        with np.load(folder/"days"/(r["date"].replace("-","")+".npz")) as a:
            arrays.append((a["stop"],a["echo"]))
    times,vals=(np.concatenate([r[j] for r in arrays]) for j in (0,1))
    if np.any(np.diff(times)<=0) or not np.isfinite(vals).all() or np.any((vals<0)|(vals>1)):
        raise ValueError("Radar geometry or timestamps failed validation")
    temp=folder/"canberra_echo.part.npz"
    np.savez_compressed(temp,stop=times,echo=vals,names=FIELDS)
    temp.replace(folder/"canberra_echo.npz")
    sources={p:file_hash(Path(__file__).with_name(p)) for p in ("radar.py","radar_member.py","radar_subset.py")}
    save_json(folder/"source.json",{"acquisition_code_sha256":sources,"provider":"Bureau of Meteorology, AURA, NCI","doi":"10.25914/508x-9a12",
        "radar_id":40,"latitude":-35.6614,"longitude":149.5122,"days_listed":len(records),"days_missing":holes,
        "scans":len(times),"processed_sha256":file_hash(folder/"canberra_echo.npz"),"archives":records})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    p.add_argument("--concurrent-days",type=int,default=3)
    p.add_argument("--only",type=date.fromisoformat)
    a=p.parse_args()
    run(a.folder,a.concurrent_days,a.jobs,a.only)
