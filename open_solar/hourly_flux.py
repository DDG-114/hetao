"""Fill the missing hourly HRRR surface-radiation lead times for Stanford."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DAY
from .irradiance import ARCHIVE, FIELDS, single_field
from .run import file_hash, save_json


def extra_leads(job):
    cycle, folder = job
    date = datetime.fromtimestamp(cycle,timezone.utc).date()
    dest = folder/(date.isoformat()+".csv")
    if not dest.exists():
        temp = dest.with_suffix(".tmp")
        with temp.open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            for h in range(13,32,2):
                writer.writerow(single_field(date,h,cycle))
        temp.replace(dest)
    with dest.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["lead_h"]) for r in rows]!=list(range(13,32,2)) or any(int(r["cycle_utc"])!=cycle for r in rows):
        raise ValueError("Unexpected cached date or lead")
    return rows


def fetch(even, folder, jobs):
    dates = folder/"extra_leads"
    dates.mkdir(parents=True,exist_ok=True)
    old = pd.read_csv(even)
    if old.duplicated(["cycle_utc","lead_h"]).any() or not old.lead_h.isin(range(12,33,2)).all():
        raise ValueError("Expected unique pre-existing two-hourly archive")
    cycles = np.sort(old.cycle_utc.unique())
    out = folder/"stanford_hourly_shortwave.csv"
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        extra = []
        for day,rows in enumerate(pool.map(extra_leads,((int(c),dates) for c in cycles)),1):
            extra.extend(rows)
            if day%40==0:
                print(day,len(cycles),flush=True)
    more = pd.DataFrame(extra).replace("",np.nan)
    tab = pd.concat([old,more],ignore_index=True)
    for name in ("lead_h","cycle_utc"):
        tab[name] = tab[name].astype("int64")
    tab.sort_values(["cycle_utc","lead_h"],inplace=True)
    if not tab.groupby("cycle_utc").size().eq(21).all():
        raise ValueError("Incomplete hourly grid")
    temp = out.with_suffix(".tmp")
    tab.to_csv(temp,index=False)
    temp.replace(out)
    save_json(folder/"source.json",{"archive":ARCHIVE,"cycle_hour_utc":0,"leads":list(range(12,33)),
               "days":len(cycles),"expected":len(tab),"present":int(tab.flux_area_mean.notna().sum()),
               "earlier_archive_sha256":file_hash(even),"sha256":file_hash(out),
               "source_fields":["instantaneous surface DSWRF, W/m2"],"grid_center":[181,586],"grid_radius_cells":4})


class HourlyFlux:
    def __init__(self, file):
        table = pd.read_csv(file)
        if (table.duplicated(["cycle_utc","lead_h"]).any() or (table.cycle_utc%DAY!=0).any() or
                not table.lead_h.isin(range(12,33)).all()):
            raise ValueError("Invalid operational cycle or lead")
        self.cycles,idx = np.unique(table.cycle_utc.to_numpy(np.int64),return_inverse=True)
        self.data = np.full((len(self.cycles),21,3),np.nan)
        self.data[idx,table.lead_h.to_numpy(int)-12,:] = table[["flux_point","flux_area_mean","flux_area_sd"]]

    def lookup(self,issue,target):
        cycle = (issue-4*3600)//DAY*DAY
        row = np.searchsorted(self.cycles,cycle).clip(0,len(self.cycles)-1)
        phase = (target-cycle)/3600.-12.
        valid = (self.cycles[row]==cycle)&(phase>=0)&(phase<=20)
        position = np.clip(phase,0,20)
        low,high = np.floor(position).astype(int),np.ceil(position).astype(int)
        fraction = (position-low)[:,None]
        values = self.data[row,low]*(1-fraction)+self.data[row,high]*fraction
        valid &= np.isfinite(values).all(axis=1)
        return np.where(valid[:,None],values,np.nan),np.where(valid,cycle,-1)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--even",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=5)
    args=p.parse_args()
    fetch(args.even,args.output,args.jobs)
