"""Collect the latest short HRRR cycles issued before Stanford's local D+1 deadline."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .irradiance import ARCHIVE,FIELDS,I,J,fetch
from .run import file_hash,save_json

LEADS=tuple(range(9,19))
HOUR=3600


def read_field(cycle,lead):
    import eccodes as ec
    stamp=datetime.fromtimestamp(cycle,timezone.utc)
    basename=f"{ARCHIVE}/hrrr.{stamp:%Y%m%d}/conus/hrrr.t{stamp:%H}z.wrfsfcf{lead:02d}.grib2"
    row={"cycle_utc":cycle,"lead_h":lead}
    index=fetch(basename+".idx")
    if index is None:
        return row
    lines=index.decode("ascii").splitlines()
    matches=[i for i,s in enumerate(lines) if ":DSWRF:surface:" in s]
    if len(matches)!=1 or matches[0]+1>=len(lines):
        raise ValueError("Missing unique indexed surface radiation")
    n=matches[0]
    left,right=(int(lines[k].split(":")[1]) for k in (n,n+1))
    block=fetch(basename,(left,right))
    if block is None:
        return row
    if len(block)!=right-left or block[:4]!=b"GRIB" or block[-4:]!=b"7777":
        raise ValueError("Incomplete source forecast field")
    gid=ec.codes_new_from_message(block)
    try:
        keys=("dataDate","dataTime","step","stepUnits","stepType","units","Nx","Ny","iScansNegatively",
            "jScansPositively","jPointsAreConsecutive","alternativeRowScanning")
        expected=(int(stamp.strftime("%Y%m%d")),stamp.hour*100,lead,1,"instant","W m**-2",1799,1059,0,1,0,0)
        if tuple(ec.codes_get(gid,k) for k in keys)!=expected:
            raise ValueError("Wrong original cycle, radiation field, or grid")
        cells=[(J+y)*1799+I+x for y in range(-4,5) for x in range(-4,5)]
        values=np.asarray(ec.codes_get_elements(gid,"values",cells))
        if np.isfinite(values).all() and values.min()>=0 and values.max()<=1600:
            row.update(flux_point=float(values[40]),flux_area_mean=float(values.mean()),flux_area_sd=float(values.std()),
                offset=left,bytes=len(block),grib_sha256=sha256(block).hexdigest())
        return row
    finally:
        ec.codes_release(gid)


def cycle_file(job):
    cycle,folder=job
    path=folder/(str(cycle)+".csv")
    if not path.exists():
        temp=path.with_suffix(".tmp")
        with temp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            for lead in LEADS:
                writer.writerow(read_field(cycle,lead))
        temp.replace(path)
    with path.open(newline="") as f:
        rows=list(csv.DictReader(f))
    if [int(r["lead_h"]) for r in rows]!=list(LEADS) or any(int(r["cycle_utc"])!=cycle for r in rows):
        raise ValueError("Incomplete cached short forecast")
    return rows


def collect(output,jobs):
    folder=output/"cycles"
    folder.mkdir(parents=True,exist_ok=True)
    midnight=pd.date_range("2019-01-01","2020-01-01",freq="D",inclusive="left",tz="America/Los_Angeles")
    issue=midnight.as_unit("s").asi8-900
    cycles=sorted({int(t) for delay in (4,6) for t in ((issue-delay*HOUR)//HOUR*HOUR) if t%(24*HOUR)!=0})
    records=[]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,rows in enumerate(pool.map(cycle_file,((c,folder) for c in cycles)),1):
            records.extend(rows)
            if i%60==0:
                print(i,len(cycles),flush=True)
    table=pd.DataFrame(records).replace("",np.nan)
    out=output/"stanford_recent_shortwave.csv"
    temp=out.with_suffix(".tmp")
    table.to_csv(temp,index=False)
    temp.replace(out)
    save_json(output/"source.json",{"archive":ARCHIVE,"field":"instantaneous DSWRF at surface, W/m2","grid_ij":[I,J],
        "radius":4,"leads":LEADS,"cycles":len(cycles),"scheduled":len(table),"present":int(table.flux_area_mean.notna().sum()),
        "asof":"most recent hourly initialization at least 4h or 6h before 23:45 local; 00Z uses the existing archive",
        "sha256":file_hash(out)})


class ShortFlux:
    def __init__(self,file):
        df=pd.read_csv(file)
        if df.empty or df.duplicated(["cycle_utc","lead_h"]).any() or not df.lead_h.isin(LEADS).all():
            raise ValueError("Invalid short-cycle archive")
        self.cycles,indices=np.unique(df.cycle_utc.to_numpy(np.int64),return_inverse=True)
        self.fields=np.full((len(self.cycles),len(LEADS),3),np.nan)
        self.fields[indices,df.lead_h.to_numpy(int)-LEADS[0]]=df[["flux_point","flux_area_mean","flux_area_sd"]]

    def lookup(self,issue,target,delay):
        eligible=(issue-delay*HOUR)//HOUR*HOUR
        row=np.searchsorted(self.cycles,eligible).clip(0,len(self.cycles)-1)
        phase=(target-eligible)/HOUR
        # Retain the last short-cycle forecast across the hand-off to 00Z, for a fixed decay candidate.
        clipped=np.clip(phase,LEADS[0],LEADS[-1])-LEADS[0]
        a,b=np.floor(clipped).astype(int),np.ceil(clipped).astype(int)
        fraction=(clipped-a)[:,None]
        values=self.fields[row,a]*(1-fraction)+self.fields[row,b]*fraction
        extra=np.maximum(0.,phase-LEADS[-1])
        ready=(self.cycles[row]==eligible)&(phase>=LEADS[0])&(extra<=6.)&np.isfinite(values).all(axis=1)
        direct=ready&(extra==0)
        valid_time=eligible+np.rint((clipped+LEADS[0])*HOUR).astype(np.int64)
        if ((eligible[ready]+delay*HOUR)>issue[ready]).any():
            raise ValueError("Unreleased short cycle")
        return np.where(ready[:,None],values,np.nan),np.where(ready,eligible,-1),direct,np.where(ready,valid_time,-1),extra


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=5)
    a=p.parse_args()
    collect(a.output,a.jobs)
