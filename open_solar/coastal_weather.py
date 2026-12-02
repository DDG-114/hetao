"""Extract seven fixed coastal-to-inland locations from archived operational HRRR forecast cubes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import warnings

import numpy as np

from . import hrrr
from .run import file_hash, save_json

SITES = {"roof":(37.427,-122.174),"halfmoon":(37.50,-122.48),"foothills":(37.36,-122.29),
         "moffett":(37.42,-122.05),"sfo":(37.62,-122.38),"sanjose":(37.36,-121.92),"hayward":(37.66,-122.12)}
VARIABLES = {"flux":("surface","DSWRF",0,1450),"low":("low_cloud_layer","LCDC",0,100),
             "cloud":("entire_atmosphere","TCDC",0,100),"ceiling":("cloud_ceiling","HGT",0,18000),
             "pbl":("surface","HPBL",0,7000),"wind_u":("10m_above_ground","UGRD",-100,100),
             "wind_v":("10m_above_ground","VGRD",-100,100)}
HORIZON=36


def positions():
    root="grid/HRRR_chunk_index.zarr/"
    xs=hrrr.decode(hrrr.get(root+"x/0"),"<f8")
    ys=hrrr.decode(hrrr.get(root+"y/0"),"<f8")
    lat0,lon0=np.deg2rad([38.5,-97.5])
    exponent=np.sin(lat0)
    scale=6371229*np.cos(lat0)*np.tan(np.pi/4+lat0/2)**exponent/exponent
    reference=scale/np.tan(np.pi/4+lat0/2)**exponent
    grid={}
    shapes={k:json.loads(hrrr.get(root+k+"/.zarray")) for k in ("latitude","longitude")}
    cache={}
    for name,(latitude,longitude) in SITES.items():
        lat,lon=np.deg2rad([latitude,longitude])
        rad=scale/np.tan(np.pi/4+lat/2)**exponent
        angle=exponent*(lon-lon0)
        x,y=rad*np.sin(angle),reference-rad*np.cos(angle)
        i,j=int(np.argmin(np.abs(xs-x))),int(np.argmin(np.abs(ys-y)))
        coordinate=[]
        for field,meta in shapes.items():
            sy,sx=meta["chunks"]
            tag=(field,j//sy,i//sx)
            if tag not in cache:
                cache[tag]=hrrr.decode(hrrr.get(root+f"{field}/{j//sy}.{i//sx}"),meta["dtype"]).reshape(sy,sx)
            coordinate.append(float(cache[tag][j%sy,i%sx]))
        if abs(coordinate[0]-latitude)>.04 or abs((coordinate[1]-longitude+180)%360-180)>.04:
            raise ValueError("Georeferenced HRRR proxy grid differs from requested coast-to-valley site")
        grid[name]=dict(i=i,j=j,latitude=coordinate[0],longitude=(coordinate[1]+180)%360-180)
    return grid


def footprint(grid):
    tiles={}
    for n,site in enumerate(grid.values()):
        for j in range(site["j"]-1,site["j"]+2):
            for i in range(site["i"]-1,site["i"]+2):
                tiles.setdefault((j//150,i//150),[]).append((n,j%150,i%150,j==site["j"] and i==site["i"]))
    return tiles


def one_cycle(job):
    cycle,folder,tiles=job
    stamp=cycle.strftime("%Y%m%d_%Hz")
    dest=folder/"cycles"/(stamp+".npz")
    if dest.exists():return dest
    values=np.full((HORIZON,len(SITES),len(VARIABLES),2),np.nan,np.float32)
    keys,digests=[],[]
    for v,(level,field,lo,hi) in enumerate(VARIABLES.values()):
        key=f"sfc/{cycle:%Y%m%d}/{stamp}_fcst.zarr/{level}/{field}/{level}/{field}"
        meta=hrrr.get(key+"/.zarray",optional=True)
        if meta is None:continue
        config=json.loads(meta)
        if config["shape"][0]!=36 or config["chunks"]!=[36,150,150] or config["dtype"] not in ("<f2","<f4"):
            raise ValueError("Unexpected operational forecast variable axes")
        keys.append(key+"/.zarray");digests.append(sha256(meta).hexdigest())
        sums=np.zeros((HORIZON,len(SITES)),np.float64)
        count=np.zeros_like(sums,dtype=int)
        for (cy,cx),points in tiles.items():
            k=key+f"/0.{cy}.{cx}"
            payload=hrrr.get(k,optional=True)
            if payload is None:continue
            keys.append(k);digests.append(sha256(payload).hexdigest())
            cube=hrrr.decode(payload,config["dtype"]).reshape(36,150,150)
            for n,j,i,center in points:
                col=cube[:,j,i].astype(np.float32)
                valid=(col>=lo)&(col<=hi)&np.isfinite(col)
                if center:values[:,n,v,0]=np.where(valid,col,np.nan)
                sums[:,n]+=np.where(valid,col,0.)
                count[:,n]+=valid
        values[:,:,v,1]=np.divide(sums,count,out=np.full_like(sums,np.nan),where=count>=5)
    tmp=dest.with_suffix(".part.npz")
    np.savez_compressed(tmp,cycle=int(cycle.timestamp()),values=values,keys=np.asarray(keys,dtype="U180"),hashes=np.asarray(digests,dtype="U64"))
    tmp.replace(dest)
    return dest


def prepare(folder,jobs):
    (folder/"cycles").mkdir(parents=True,exist_ok=True)
    grid=positions()
    tiles=footprint(grid)
    first=datetime(2018,8,1,tzinfo=timezone.utc)
    finish=datetime(2019,12,31,tzinfo=timezone.utc)
    cycles=[first+timedelta(days=d,hours=h) for d in range((finish-first).days+1) for h in (0,18)]
    with ThreadPoolExecutor(jobs) as pool:
        paths=[]
        for i,path in enumerate(pool.map(one_cycle,[(c,folder,tiles) for c in cycles]),1):
            paths.append(path)
            if i%50==0:print(i,len(cycles),flush=True)
    values,inventory=[],[]
    for c,p in zip(cycles,paths):
        with np.load(p) as z:
            t=int(z["cycle"])
            if t!=int(c.timestamp()):raise ValueError("Cached operational weather cycle differs")
            values.append(z["values"])
            inventory.append({"cycle":t,"cache_sha256":file_hash(p),"objects":dict(zip(z["keys"].tolist(),z["hashes"].tolist()))})
    out=folder/"stanford_coastal.npz"
    tmp=out.with_suffix(".part.npz")
    values=np.stack(values)
    np.savez_compressed(tmp,cycle=[int(c.timestamp()) for c in cycles],weather=values,leads=np.arange(1,37),
                        sites=list(SITES),variables=list(VARIABLES),spatial=["point","mean3x3"])
    tmp.replace(out)
    save_json(folder/"object_inventory.json",inventory)
    save_json(folder/"source.json",{"source":hrrr.URL,"grid":grid,"sha256":file_hash(out),
        "inventory_sha256":file_hash(folder/"object_inventory.json"),"code_sha256":file_hash(Path(__file__)),
        "cycles":len(cycles),"total_target_hours":len(cycles)*36,"per_field_roof_hours":{k:int(np.isfinite(values[:,:,0,i,0]).sum())
            for i,k in enumerate(VARIABLES)},"objects_hashed":sum(len(i["objects"]) for i in inventory)})


class CoastalArchive:
    def __init__(self,folder):
        src=json.loads((folder/"source.json").read_text())
        if src["sha256"]!=file_hash(folder/"stanford_coastal.npz") or src["inventory_sha256"]!=file_hash(folder/"object_inventory.json"):
            raise ValueError("Coastal columns differ from original object hashes")
        with np.load(folder/"stanford_coastal.npz") as z:
            if tuple(z["sites"])!=tuple(SITES) or tuple(z["variables"])!=tuple(VARIABLES) or not np.array_equal(z["leads"],np.arange(1,37)):
                raise ValueError("Unexpected forecast location or time axis")
            self.cycles,self.data=z["cycle"],z["weather"]

    def lookup(self,issue,valid,cycle_hour,delay):
        issue,valid=np.asarray(issue),np.asarray(valid)
        base=(issue-delay*3600-cycle_hour*3600)//86400*86400+cycle_hour*3600
        row=np.searchsorted(self.cycles,base).clip(0,len(self.cycles)-1)
        frac=(valid-base)/3600.-1.
        l,r=np.floor(frac).astype(int),np.ceil(frac).astype(int)
        ok=(self.cycles[row]==base)&(l>=0)&(r<HORIZON)
        f=(frac-l)[:,None,None,None].astype(np.float32)
        x=self.data[row,l.clip(0,HORIZON-1)]*(1-f)+self.data[row,r.clip(0,HORIZON-1)]*f
        x[~ok]=np.nan
        used=np.isfinite(x).any(axis=(1,2,3))
        stamp=np.where(used,base,-1)
        if np.any((stamp>=0)&(stamp+delay*3600>issue)):raise ValueError("Future coastal operational weather")
        return x,stamp


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=12)
    a=p.parse_args()
    prepare(a.folder,a.jobs)
