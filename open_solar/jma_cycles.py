"""Collect as-issued JMA 00 and 12 UTC forecasts covering the eastern Australian civil day."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
import threading

import numpy as np

from . import jma
from .run import file_hash,save_json

LEADS=tuple(range(12,91,6))
NAMES=jma.NAMES
DATES=(date(2012,3,29),date(2014,6,30))


def collect(job):
    t,folder,old_cursor,old_archive=job
    dest=folder/"cycles"/(t.strftime("%Y%m%d%H")+".npz")
    if dest.is_file(): return dest
    values=np.full((len(LEADS),len(jma.CELLS),len(NAMES)),np.nan,np.float32)
    times=np.full(len(LEADS),-1,np.int64)
    hashes=np.full(len(LEADS),"",dtype="U64")
    wanted=LEADS if t.hour==0 else LEADS[:8]
    for i,lead in enumerate(wanted):
        if t.hour==12 and lead in jma.LEADS and old_cursor>=0:
            j=jma.LEADS.index(lead)
            values[i],times[i],hashes[i]=(old_archive[k][old_cursor,j] for k in ("weather","available","hashes"))
        else:
            result=jma.remote_field(t,lead)
            if result is not None: values[i],times[i],hashes[i]=result
    tmp=dest.with_suffix(".part.npz")
    np.savez_compressed(tmp,cycle=int(t.timestamp()),weather=values,available=times,hashes=hashes)
    tmp.replace(dest)
    return dest


def prepare(folder,prior,jobs):
    (folder/"cycles").mkdir(parents=True,exist_ok=True)
    with np.load(prior) as src:
        if tuple(src["leads"])!=jma.LEADS or tuple(src["names"])!=NAMES:
            raise ValueError("Unexpected preceding forecast archive")
        earlier={k:src[k] for k in ("weather","available","hashes")}
        old={int(s):i for i,s in enumerate(src["cycle"])}
    dates=[DATES[0]+timedelta(days=i) for i in range((DATES[1]-DATES[0]).days+1)]
    cycles=[datetime(d.year,d.month,d.day,h,tzinfo=timezone.utc) for d in dates for h in (0,12)]
    with ThreadPoolExecutor(jobs) as pool:
        paths=[]
        for i,path in enumerate(pool.map(collect,[(t,folder,old.get(int(t.timestamp()),-1),earlier) for t in cycles]),1):
            paths.append(path)
            if i%100==0:print("cycles",i,len(cycles),flush=True)
    weather,age,sums=[],[],[]
    for path,cycle in zip(paths,cycles):
        with np.load(path) as a:
            if int(a["cycle"])!=int(cycle.timestamp()): raise ValueError("Cached JMA cycle changed")
            weather.append(a["weather"])
            age.append(a["available"])
            sums.append(a["hashes"])
    stamps=np.array([int(t.timestamp()) for t in cycles],np.int64)
    temp=folder/"australia_jma_cycles.part.npz"
    np.savez_compressed(temp,cycle=stamps,leads=LEADS,names=NAMES,weather=weather,available=age,hashes=sums,
                        lon=jma.LON.ravel(),lat=jma.LAT.ravel())
    out=folder/"australia_jma_cycles.npz"; temp.replace(out)
    meta=[]
    avail=np.asarray(age)
    for h in (0,12):
        ok=stamps%86400==h*3600
        for i,lead in enumerate(LEADS if h==0 else LEADS[:8]):
            valid=avail[ok,i]>=0
            lag=(avail[ok,i]-stamps[ok])[valid]/3600.
            meta.append(dict(cycle_utc=h,lead_hours=lead,present=int(valid.sum()),expected=int(ok.sum()),
                             median_file_age_hours=float(np.median(lag)) if len(lag) else None))
    save_json(folder/"source.json",{"source":jma.ROOT,"original_12utc_sha256":file_hash(prior),
        "sha256":file_hash(out),"archive_code_sha256":file_hash(Path(jma.__file__)),"collector_sha256":file_hash(Path(__file__)),
        "grid_cells":len(jma.CELLS),"catalogue":meta,"cycles":len(cycles)})


class CycleArchive:
    def __init__(self,path):
        with np.load(path) as a:
            self.cycle,self.available,self.weather=a["cycle"],a["available"],a["weather"]
            if tuple(a["leads"])!=LEADS or tuple(a["names"])!=NAMES: raise ValueError("Unexpected multi-cycle JMA archive")
        if not np.all(np.diff(self.cycle)>0):raise ValueError("Unordered multi-cycle forecast")

    def lookup(self,issue,midpoint,cells):
        values=np.full((len(issue),len(cells),len(NAMES)),np.nan,np.float32)
        cycles=np.full(len(issue),-1,np.int64)
        received=cycles.copy()
        newest=np.searchsorted(self.cycle,issue-21600,side="right")-1
        for back in range(8):
            pending=np.flatnonzero(cycles<0)
            if not len(pending):break
            rid=newest[pending]-back
            safe=rid.clip(0,len(self.cycle)-1)
            exact=(midpoint[pending]-self.cycle[safe])/21600.-2.
            left=np.floor(exact).astype(int)
            right=np.ceil(exact).astype(int)
            ok=(rid>=0)&(left>=0)&(right<len(LEADS))
            dest,rows,l,r=pending[ok],safe[ok],left[ok],right[ok]
            t0,t1=self.available[rows,l],self.available[rows,r]
            latest=np.maximum(t0,t1)
            ready=(t0>=self.cycle[rows])&(t1>=self.cycle[rows])&(latest<=issue[dest])
            idx,rows,l,r=dest[ready],rows[ready],l[ready],r[ready]
            f=(exact[ok][ready]-l).astype(np.float32)[:,None,None]
            v0=self.weather[rows[:,None],l[:,None],cells]
            v1=self.weather[rows[:,None],r[:,None],cells]
            values[idx]=v0*(1-f)+v1*f
            cycles[idx]=self.cycle[rows];received[idx]=latest[ready]
        if np.any((cycles>=0)&(cycles+21600>issue)) or np.any(received>issue):
            raise ValueError("Multi-cycle forecast reached the model before publication")
        return values,cycles,received


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--previous",required=True,type=Path)
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    prepare(a.output,a.previous,a.jobs)
