"""Archive georeferenced IR1 display values from CEReS MTSAT-2 full-disk observations."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from ftplib import FTP, all_errors
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import threading
import time

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .run import file_hash, save_json

HOST = "mtsat.cr.chiba-u.ac.jp"
ROOT = "pub/MTSAT-2/gridded_V2.0/quicklooks"
HOURS = (0,1,2,3,4,5,6,7,8,9,12,15,18,19,20,21,22,23)
LAT = np.arange(-25.,-43.01,-.25)
LON = np.arange(137.,157.01,.25)
NAME = re.compile(r"MTSAT2-145E-(\d{12})UTC-IR1\.jpg$")
POOL = threading.local()


def connection():
    ftp=getattr(POOL,"ftp",None)
    if ftp is None:
        ftp=FTP(HOST,timeout=35)
        ftp.login()
        POOL.ftp=ftp
    return ftp


def retrieve(call):
    for attempt in range(5):
        try:
            return call(connection())
        except all_errors:
            ftp = getattr(POOL,"ftp",None)
            if ftp is not None:
                ftp.close()
            POOL.ftp = None
            if attempt==4:
                raise
            time.sleep(2+attempt*2)


def crop(raw,lat=LAT,lon=LON):
    # CEReS calibrated quicklook legend: white at 200 K, black at 300 K.
    # The plotted grid is 85–205 E and 60 N–60 S. Axes and coloured coastlines are removed.
    with Image.open(BytesIO(raw)) as img:
        if img.size!=(980,1049) or img.format!="JPEG" or not raw.endswith(b"\xff\xd9"):
            raise ValueError(f"Unexpected or incomplete CEReS picture {img.size}")
        rgb=np.asarray(img.convert("RGB"),dtype=np.int16)
    if (np.median(rgb[41,120:850,:])>75 or np.median(rgb[927,120:850,:])>75 or
            np.median(rgb[110:800,81,:])>75 or np.median(rgb[110:800,968,:])>75):
        raise ValueError("Map axes no longer match the documented grid")
    y=41+(60-np.asarray(lat))*886/120
    x=81+(np.asarray(lon)-85)*887/120
    bottom,top=int(np.floor(y.min()))-5,int(np.ceil(y.max()))+6
    left,right=int(np.floor(x.min()))-5,int(np.ceil(x.max()))+6
    area=rgb[bottom:top,left:right]
    yy,xx=np.mgrid[bottom:top,left:right]
    valid=(np.abs(area[:,:,1]-area[:,:,0])<12)&(np.abs(area[:,:,1]-area[:,:,2])<12)
    for line in 81+(np.arange(100,201,20)-85)*887/120:
        valid &= np.abs(xx-line)>1.0
    for line in 41+(60-np.arange(-60,61,15))*886/120:
        valid &= np.abs(yy-line)>1.0
    denominator=gaussian_filter(valid.astype(float),1.)
    intensity=gaussian_filter(np.where(valid,area[:,:,0],0.).astype(float),1.)/np.maximum(denominator,1e-8)
    py,px=np.meshgrid(y-bottom,x-left,indexing="ij")
    sample=map_coordinates(intensity,[py,px],order=1)
    supported=map_coordinates(denominator,[py,px],order=1)>.12
    return np.where(supported,np.rint(np.clip(sample,0,255)*254/255),255).astype(np.uint8)


def index_month(month,folder):
    out=folder/"indexes"/(month+".json")
    if out.is_file():
        return json.loads(out.read_text())
    listing=retrieve(lambda ftp:ftp.nlst(ROOT+"/"+month))
    chosen={}
    for remote in listing:
        match=NAME.fullmatch(remote.rsplit("/",1)[-1])
        if match is None:
            continue
        stamp=datetime.strptime(match[1],"%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        if stamp.hour not in HOURS or not 25<=stamp.minute<=37:
            continue
        key=stamp.strftime("%Y%m%d%H")
        prior=chosen.get(key)
        # Full disks start at about half past the hour; exclude the partial hemispheric scans.
        if prior is None or (abs(stamp.minute-32),remote)<(abs(prior["minute"]-32),prior["remote"]):
            chosen[key]={"remote":remote,"scan":int(stamp.timestamp()),"minute":stamp.minute}
    if not chosen:
        raise ValueError(f"No matching full-disk IR images found in {month}")
    save_json(out,chosen)
    return chosen


def download_day(job):
    day,listing,folder=job
    file=folder/"days"/(day.isoformat()+".npz")
    if file.is_file():
        return file
    stamps,values,hashes=[],[],[]
    for hour in HOURS:
        record=listing.get(day.strftime("%Y%m%d")+f"{hour:02d}")
        if record is None:
            continue
        remote=record["remote"]
        local=folder/"images"/day.strftime("%Y%m")/remote.rsplit("/",1)[-1]
        if local.is_file():
            raw=local.read_bytes()
        else:
            def get(ftp):
                buf=BytesIO()
                ftp.retrbinary("RETR "+remote,buf.write,blocksize=256*1024)
                return buf.getvalue()
            raw=retrieve(get)
        field=crop(raw)
        if not local.is_file():
            local.parent.mkdir(parents=True,exist_ok=True)
            part=local.with_suffix(".part")
            part.write_bytes(raw)
            part.replace(local)
        stamps.append(record["scan"])
        hashes.append(sha256(raw).hexdigest())
        values.append(field)
    part=file.with_suffix(".part.npz")
    matrix=np.stack(values) if values else np.empty((0,len(LAT),len(LON)),np.uint8)
    np.savez_compressed(part,scan=np.asarray(stamps,np.int64),image=matrix,hashes=np.asarray(hashes,dtype="U64"))
    part.replace(file)
    return file


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--from-date",default="2012-03-30",type=date.fromisoformat)
    p.add_argument("--through",default="2014-06-30",type=date.fromisoformat)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    if args.jobs<1 or args.through<args.from_date:
        p.error("Choose a positive reader count and a chronological period")
    folder=args.output
    for sub in ("days","images","indexes"):
        (folder/sub).mkdir(parents=True,exist_ok=True)
    days=[args.from_date+timedelta(days=i) for i in range((args.through-args.from_date).days+1)]
    catalogs={m:index_month(m,folder) for m in sorted({day.strftime("%Y%m") for day in days})}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        files=[]
        for index,file in enumerate(pool.map(download_day,[(day,catalogs[day.strftime("%Y%m")],folder) for day in days]),1):
            files.append(file)
            if index%25==0:
                print(index,len(days),flush=True)
    times,images,digests=[],[],[]
    for file in files:
        with np.load(file) as data:
            times.append(data["scan"]);images.append(data["image"]);digests.append(data["hashes"])
    stamps=np.concatenate(times)
    if not len(stamps) or not np.all(np.diff(stamps)>0):
        raise ValueError("Invalid chronological scan inventory")
    out=folder/"australia_ir1.npz"
    temp=out.with_suffix(".part.npz")
    np.savez_compressed(temp,scan=stamps,image=np.concatenate(images),hashes=np.concatenate(digests),lat=LAT,lon=LON)
    temp.replace(out)
    save_json(folder/"source.json",{"archive":"ftp://"+HOST+"/"+ROOT,"start":str(days[0]),"end":str(days[-1]),
        "expected_slots":len(days)*len(HOURS),"actual_scans":len(stamps),"scheduled_hours_utc":HOURS,
        "field":"IR1 limited-range display brightness; uint8 0=300 K, 254=200 K, 255=missing",
        "grid_degrees":.25,"map_extent":[85,205,-60,60],"source_latency":"nominal scan + 90 or 180 minutes",
        "sha256":file_hash(out),"sha256_scope":"one digest for every source JPEG included in the regional archive"})


if __name__=="__main__":
    main()
