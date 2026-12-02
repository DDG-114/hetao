"""Assemble the four as-issued JMA cycles using only original forecast files and their dated publication."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from . import jma, jma_cycles
from .run import file_hash, save_json

LEADS = np.arange(6,91,6)
EXTRA = tuple(range(6,49,6))


def fetch_cycle(job):
    stamp,folder = job
    cycle = datetime.fromtimestamp(int(stamp),timezone.utc)
    path = folder/"additions"/(cycle.strftime("%Y%m%d%H")+".npz")
    if path.exists():return path
    leads = (6,) if cycle.hour%12==0 else EXTRA
    weather = np.full((len(leads),len(jma.CELLS),len(jma.NAMES)),np.nan,np.float32)
    available = np.full(len(leads),-1,np.int64)
    hashes = np.full(len(leads),"",dtype="U64")
    for i,h in enumerate(leads):
        result = jma.remote_field(cycle,h)
        if result is not None:weather[i],available[i],hashes[i]=result
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp,cycle=stamp,leads=leads,weather=weather,available=available,hashes=hashes)
    tmp.replace(path)
    return path


def prepare(folder,previous,jobs):
    (folder/"additions").mkdir(parents=True,exist_ok=True)
    old = previous/"australia_jma_cycles.npz"
    manifest = json.loads((previous/"source.json").read_text())
    if file_hash(old)!=manifest["sha256"]:raise ValueError("The verified two-cycle archive changed")
    with np.load(old) as z:
        cycles = z["cycle"]
        if tuple(z["names"])!=jma.NAMES or tuple(z["leads"])!=jma_cycles.LEADS:
            raise ValueError("Unexpected original JMA collection")
    stamps = np.arange(cycles[0],cycles[-1]+21601,21600,dtype=np.int64)
    with ThreadPoolExecutor(jobs) as pool:
        paths=[]
        for n,path in enumerate(pool.map(fetch_cycle,[(t,folder) for t in stamps]),1):
            paths.append(path)
            if n%200==0:print(n,len(stamps),flush=True)
    available = np.full((len(stamps),len(LEADS)),-1,np.int64)
    hashes = np.full(available.shape,"",dtype="U64")
    weather = np.full((*available.shape,len(jma.CELLS),len(jma.NAMES)),np.nan,np.float32)
    with np.load(old) as z:
        slots = np.searchsorted(stamps,cycles)
        weather[slots,1:] = z["weather"]
        available[slots,1:] = z["available"]
        hashes[slots,1:] = z["hashes"]
    for i,(stamp,path) in enumerate(zip(stamps,paths)):
        with np.load(path) as z:
            if int(z["cycle"])!=stamp:raise ValueError("Incorrect cached weather cycle")
            sel = np.searchsorted(LEADS,z["leads"])
            weather[i,sel] = z["weather"]
            available[i,sel] = z["available"]
            hashes[i,sel] = z["hashes"]
    present=available>=0
    if np.any(present & (available<stamps[:,None])) or not np.array_equal(present,hashes!=""):
        raise ValueError("Invalid historical file publication metadata")
    output=folder/"australia_six_hourly.npz"
    tmp=output.with_suffix(".part.npz")
    np.savez_compressed(tmp,cycle=stamps,leads=LEADS,names=jma.NAMES,lat=jma.LAT.ravel(),lon=jma.LON.ravel(),
                        weather=weather,available=available,hashes=hashes)
    tmp.replace(output)
    inventory=[]
    for h in (0,6,12,18):
        use = stamps%86400==h*3600
        for k,lead in enumerate(LEADS):
            ok=present[use,k]
            if ok.any():
                lag=(available[use,k]-stamps[use])[ok]/3600
                inventory.append(dict(cycle_utc=h,lead=int(lead),present=int(ok.sum()),expected=int(use.sum()),
                                      minimum_publication_hours=float(lag.min()),median_publication_hours=float(np.median(lag))))
    save_json(folder/"source.json",{"source":jma.ROOT,"previous_sha256":manifest["sha256"],"sha256":file_hash(output),
        "cycles":len(stamps),"grid_cells":len(jma.CELLS),"inventory":inventory,"code_sha256":file_hash(Path(__file__)),
        "decoder_sha256":file_hash(Path(jma.__file__))})


class Forecast:
    def __init__(self,file):
        with np.load(file) as z:
            if tuple(z["names"])!=jma.NAMES or not np.array_equal(z["leads"],LEADS):
                raise ValueError("Four-cycle archive fields differ")
            self.cycle,self.available,self.weather=z["cycle"],z["available"],z["weather"]
        if not np.all(np.diff(self.cycle)==21600):raise ValueError("Four-cycle calendar is incomplete")

    def lookup(self,issue,midpoint,cells):
        issue,midpoint,cells=np.asarray(issue),np.asarray(midpoint),np.asarray(cells)
        values=np.full((len(issue),len(cells),len(jma.NAMES)),np.nan,np.float32)
        cycles=np.full(len(issue),-1,np.int64)
        arrival=cycles.copy()
        last=np.searchsorted(self.cycle,issue-21600,side="right")-1
        for back in range(16):
            pending=np.flatnonzero(cycles<0)
            if not len(pending):break
            rows=last[pending]-back
            possible=rows>=0
            ids,rows=pending[possible],rows[possible]
            lead=(midpoint[ids]-self.cycle[rows])/3600.
            coarse=(lead-LEADS[0])/6.
            lo,hi=np.floor(coarse).astype(int),np.ceil(coarse).astype(int)
            in_range=(lo>=0)&(hi<len(LEADS))
            ids,rows,l,r=ids[in_range],rows[in_range],lo[in_range],hi[in_range]
            t0,t1=self.available[rows,l],self.available[rows,r]
            end=np.maximum(t0,t1)
            ready=(t0>=self.cycle[rows])&(t1>=self.cycle[rows])&(end<=issue[ids])
            dest=ids[ready]
            frac=(coarse[in_range][ready]-l[ready]).astype(np.float32)[:,None,None]
            rid=rows[ready,None]
            values[dest]=(1-frac)*self.weather[rid,l[ready,None],cells]+frac*self.weather[rid,r[ready,None],cells]
            cycles[dest],arrival[dest]=self.cycle[rows[ready]],end[ready]
        if np.any((cycles>=0)&(cycles+21600>issue)) or np.any(arrival>issue):
            raise ValueError("Four-cycle source crossed the simulated release")
        return values,cycles,arrival


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    prepare(a.folder,a.previous,a.jobs)
