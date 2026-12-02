"""Read east-Australian JMA operational cloud forecasts from Kyoto University's academic archive."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
import re
import struct
import time

import numpy as np
import requests

from .run import file_hash, save_json

ROOT = "https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original"
LEADS = (12,18,24,30,36)
NAMES = ("wind_east","wind_north","temperature","relative_humidity","low_cloud","middle_cloud","high_cloud")
PARAMS = ((2,2),(2,3),(0,0),(1,1),(6,3),(6,4),(6,5))
LON, LAT = np.meshgrid(np.arange(140.,155.1,.5),np.arange(-27.,-41.1,-.5))
CELLS = ((90-LAT)*2*720 + LON*2).astype(int).ravel()
FIRST = int(CELLS.min())//2*2
LAST = int(CELLS.max())//2*2+1


def uint(b):
    return int.from_bytes(b,"big")


def signed(b):
    n = uint(b)
    bit = 1<<(8*len(b)-1)
    return -(n-bit) if n&bit else n


def file_url(cycle, lead):
    return (f"{ROOT}/{cycle:%Y/%m/%d}/Z__C_RJTD_{cycle:%Y%m%d%H}0000_GSM_GPV_Rgl_"
            f"FD{lead//24:02d}{lead%24:02d}_grib2.bin")


def spans():
    result = [(0,108)]
    # Operational 0.5-degree product uses simple packing, twelve bits per global value.
    # Field offsets are only locators. Check every retrieved field/grid header before decoding.
    for field in range(2,9):
        base = 109+field*389946
        packed = base+66
        result.extend(((base,base+65),(packed+FIRST*3//2,packed+(LAST+1)*3//2-1)))
    return result


def unpack(parts, cycle, lead, total):
    head = parts[0]
    if head[:4]!=b"GRIB" or head[7]!=2 or uint(head[8:16])!=total:
        raise ValueError("Unexpected GRIB2 outer header")
    ident,grid = head[16:37],head[37:]
    y,m,d,h = uint(ident[12:14]),ident[14],ident[15],ident[16]
    if (uint(ident[:4])!=21 or ident[4]!=1 or uint(ident[5:7])!=34 or
        (y,m,d,h,ident[17],ident[18])!=(cycle.year,cycle.month,cycle.day,cycle.hour,0,0)):
        raise ValueError("Cycle in GRIB differs from archive path")
    layout = (uint(grid[:4]),grid[4],uint(grid[12:14]),uint(grid[30:34]),uint(grid[34:38]),
              signed(grid[46:50]),uint(grid[50:54]),signed(grid[55:59]),uint(grid[59:63]),
              uint(grid[63:67]),uint(grid[67:71]),grid[71])
    if layout!=(72,3,0,720,361,90000000,0,-90000000,359500000,500000,500000,0):
        raise ValueError(f"Unsupported JMA grid {layout}")
    columns = []
    for j,(category,number) in enumerate(PARAMS):
        header,raw = parts[1+2*j:3+2*j]
        product,rep = header[:34],header[34:55]
        if (uint(product[:4]),product[4],uint(product[7:9]),product[9],product[10],product[17],
                uint(product[18:22]))!=(34,4,0,category,number,1,lead):
            raise ValueError(f"Unexpected field or lead for {NAMES[j]}")
        if ((j<4 and (product[22]!=103 or product[23]!=0 or uint(product[24:28])!=(10 if j<2 else 2)))
                or (j>=4 and product[22]!=1)):
            raise ValueError("Unexpected parameter height or level")
        if ((uint(rep[:4]),rep[4],uint(rep[5:9]),uint(rep[9:11]),rep[19])!=(21,5,720*361,0,12)
                or header[55:61]!=b"\x00\x00\x00\x06\x06\xff" or
                (uint(header[61:65]),header[65])!=(389885,7)):
            raise ValueError("Unexpected packing or missing-value bitmap")
        triplets = np.frombuffer(raw,dtype=np.uint8).reshape(-1,3).astype(np.uint16)
        vals = np.empty(len(triplets)*2,dtype=np.uint16)
        vals[::2],vals[1::2] = triplets[:,0]*16+(triplets[:,1]>>4),(triplets[:,1]&15)*256+triplets[:,2]
        ref = struct.unpack(">f",rep[11:15])[0]
        decoded = (ref+vals[CELLS-FIRST].astype(float)*2.**signed(rep[15:17]))*10.**(-signed(rep[17:19]))
        columns.append(decoded.astype(np.float32))
    gathered = np.column_stack(columns)
    if (not np.isfinite(gathered).all() or np.abs(gathered[:,:2]).max()>130 or
        gathered[:,2].min()<180 or gathered[:,2].max()>350 or gathered[:,3:].min()<-.2 or gathered[:,3:].max()>101.):
        raise ValueError("Unexpected meteorological units or values")
    return gathered


def remote_field(cycle,lead):
    url = file_url(cycle,lead)
    intervals = spans()
    ranges = ",".join(f"{a}-{b}" for a,b in intervals)
    for attempt in range(5):
        try:
            with requests.get(url,headers={"Range":"bytes="+ranges},stream=True,timeout=(10,40)) as res:
                if res.status_code==404:
                    return None
                res.raise_for_status()
                ct = res.headers.get("Content-Type","")
                if res.status_code!=206 or "multipart/byteranges" not in ct:
                    raise ValueError("Server did not return verified byte ranges")
                modified = res.headers.get("Last-Modified")
                if not modified:
                    return None
                available = int(parsedate_to_datetime(modified).timestamp())
                if available<int(cycle.timestamp()):
                    raise ValueError("File timestamp predates model run")
                if int(res.headers.get("Content-Length",0))>2_000_000:
                    raise ValueError("Unexpectedly large regional response")
                body = res.content
            break
        except requests.RequestException:
            if attempt==4:
                raise
            time.sleep(1+2*attempt)
    msg = BytesParser(policy=policy.default).parsebytes(("Content-Type: "+ct+"\r\n\r\n").encode()+body)
    chunks = {}
    lengths = set()
    for part in msg.iter_parts():
        m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",part["Content-Range"] or "")
        if m is None:
            raise ValueError("Missing absolute GRIB offsets")
        a,b,total = map(int,m.groups())
        data = part.get_payload(decode=True)
        if (a,b) in chunks or len(data)!=b-a+1:
            raise ValueError("Incomplete or duplicate archive byte range")
        chunks[a,b] = data
        lengths.add(total)
    if len(lengths)!=1 or set(chunks)!=set(intervals):
        raise ValueError("Inconsistent file size or incomplete response")
    parts = [chunks[k] for k in intervals]
    return unpack(parts,cycle,lead,total),available,sha256(b"".join(parts)).hexdigest()


def collect(job):
    day,folder = job
    dest = folder/"days"/(day.isoformat()+".npz")
    if dest.exists():
        return dest
    cycle = datetime(day.year,day.month,day.day,12,tzinfo=timezone.utc)
    values = np.full((len(LEADS),len(CELLS),len(NAMES)),np.nan,dtype=np.float32)
    availability = np.full(len(LEADS),-1,dtype=np.int64)
    hashes = np.full(len(LEADS),"",dtype="U64")
    for j,h in enumerate(LEADS):
        result = remote_field(cycle,h)
        if result is not None:
            values[j],availability[j],hashes[j] = result
    temp = dest.with_suffix(".part.npz")
    np.savez_compressed(temp,cycle=int(cycle.timestamp()),weather=values,available=availability,hashes=hashes)
    temp.replace(dest)
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--from-date",default="2012-03-31",type=date.fromisoformat)
    p.add_argument("--through",default="2014-06-29",type=date.fromisoformat)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    (args.output/"days").mkdir(parents=True,exist_ok=True)
    days = [args.from_date+timedelta(days=i) for i in range((args.through-args.from_date).days+1)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        files=[]
        for idx,file in enumerate(pool.map(collect,[(d,args.output) for d in days]),1):
            files.append(file)
            if idx%50==0:
                print(idx,len(days),flush=True)
    data,cycles,releases,sums = [],[],[],[]
    for file in files:
        with np.load(file) as arrays:
            data.append(arrays["weather"])
            cycles.append(int(arrays["cycle"]))
            releases.append(arrays["available"])
            sums.append(arrays["hashes"])
    out = args.output/"australia_jma.npz"
    temp=out.with_suffix(".part.npz")
    np.savez_compressed(temp,weather=data,cycle=cycles,available=releases,hashes=sums,
                        lon=LON.ravel(),lat=LAT.ravel(),names=NAMES,leads=LEADS)
    temp.replace(out)
    valid=np.asarray(releases)>=0
    save_json(args.output/"source.json",{"source":ROOT,"from":str(days[0]),"through":str(days[-1]),
        "cycle_hour_utc":12,"leads":LEADS,"grid_cells":len(CELLS),"present":int(valid.sum()),
        "expected":int(valid.size),"sha256":file_hash(out),"sha256_scope":"ordered GRIB header and selected packed byte ranges",
        "availability":"HTTP Last-Modified per original forecast file; additionally enforce six hours after cycle in replay"})


if __name__=="__main__":
    main()
