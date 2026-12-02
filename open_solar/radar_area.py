"""Use only individually timestamped AURA second-sweep statistics from two Australian radars."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date,datetime,timedelta,timezone
import io
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .radar import DATES,HOST,retrieve
from .run import file_hash,save_json

STATIONS=(40,49)
FIELDS=("2nd_tilt_low_refl_area_km","2nd_tilt_high_refl_area_km")


def parse(data,station,day):
    lines=data.decode("utf-8-sig").splitlines()
    header=next((v[1:].strip() for v in lines if v.startswith("#fname,")),None)
    if header is None: raise ValueError("AURA scan table missing its column headers")
    # Reconstruct a CSV from individually dated rows. The daily aggregate is a comment.
    body="\n".join([header,*[v for v in lines if v and not v.startswith("#")]])
    result=[]
    for row in csv.DictReader(io.StringIO(body)):
        expected=rf"{station}_{day:%Y%m%d}_(\d{{6}})\.pvol\.h5"
        match=re.fullmatch(expected,row["fname"].strip())
        if not match or int(row["r_id"])!=station or row["time_utc"].strip().zfill(6)!=match[1]:
            raise ValueError("Inconsistent radar name or volume time")
        if int(row["n_tilts"])<2: continue
        try: area=np.array([float(row[x]) for x in FIELDS],np.float64)
        except (TypeError,ValueError): continue
        if not np.isfinite(area).all() or (area<0).any(): continue
        stamp=datetime.strptime(day.strftime("%Y%m%d")+match[1],"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        result.append((int(stamp.timestamp()),*area))
    return result


def run(folder,jobs):
    folder.mkdir(parents=True,exist_ok=True)
    items=[]
    for station in STATIONS:
        for year in range(DATES[0].year,DATES[1].year+1):
            name=folder/f"catalog_{station}_{year}.xml"
            if not name.exists(): name.write_bytes(retrieve(f"{HOST}/catalog/rq0/{station}/{year}/list/catalog.xml"))
            for el in ElementTree.fromstring(name.read_bytes()).iter():
                url=el.attrib.get("urlPath","")
                m=re.fullmatch(rf"rq0/{station}/{year}/list/{station}_(\d{{8}})_tarlist.txt",url)
                if not m: continue
                day=datetime.strptime(m[1],"%Y%m%d").date()
                if DATES[0]<=day<=DATES[1]:
                    items.append((station,day,HOST+"/fileServer/"+url))
    if len({(s,d) for s,d,u in items})!=len(items): raise ValueError("Duplicate AURA day")
    def download(item):
        station,day,url=item
        dest=folder/url.rsplit("/",1)[-1]
        if not dest.exists():
            temp=dest.with_suffix(".part")
            temp.write_bytes(retrieve(url))
            temp.replace(dest)
        rows=parse(dest.read_bytes(),station,day)
        return station,rows,dict(station=station,date=str(day),url=url,sha256=file_hash(dest),scans=len(rows))
    manifest=[]
    stations={s:[] for s in STATIONS}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k,(station,rows,record) in enumerate(pool.map(download,sorted(items)),1):
            stations[station].extend(rows)
            manifest.append(record)
            if k%200==0: print(k,"of",len(items),flush=True)
    arrays={}
    for code,part in stations.items():
        table=pd.DataFrame(part,columns=["stamp","weak","strong"]).drop_duplicates()
        conflicts=table.duplicated("stamp",keep=False)
        table=table[~conflicts].sort_values("stamp")
        if table.empty: raise ValueError(f"No radar data for {code}")
        arrays[f"stamp_{code}"]=table.stamp.to_numpy(np.int64)
        arrays[f"area_{code}"]=table[["weak","strong"]].to_numpy(np.float32)
    temp=folder/"echo_area.part.npz"
    np.savez_compressed(temp,**arrays)
    temp.replace(folder/"echo_area.npz")
    save_json(folder/"source.json",{"provider":"Australian Bureau of Meteorology, AURA at NCI",
        "doi":"10.25914/508x-9a12","processed_sha256":file_hash(folder/"echo_area.npz"),
        "document":"https://thredds.nci.org.au/thredds/fileServer/licenses/rq0_level1_readme.pdf",
        "time_basis":"volume identifier in UTC plus 20 minutes for acquisition","files":manifest,
        "scans":{str(k):len(arrays[f"stamp_{k}"]) for k in STATIONS}})


class AreaArchive:
    def __init__(self,path):
        with np.load(path) as d:
            self.stations={k:(d[f"stamp_{k}"]+1200,d[f"area_{k}"]) for k in STATIONS}
        if any(np.any(np.diff(t)<=0) for t,a in self.stations.values()): raise ValueError("Unordered radar index")

    def features(self,issue,delay):
        unique,idx=np.unique(issue,return_inverse=True)
        last=np.full(len(unique),-1,np.int64)
        current=last.copy()
        features,shading={},[]
        for code,(end,area) in self.stations.items():
            history=[]
            for back in (0,60,180):
                cutoff=unique-(delay+back)*60
                row=np.searchsorted(end,cutoff,side="right")-1
                safe=np.maximum(0,row)
                ok=(row>=0)&(cutoff-end[safe]<=5400)
                stop=np.where(ok,end[safe],-1)
                last=np.maximum(last,stop)
                if back==0: current=np.maximum(current,stop)
                values=np.where(ok[:,None],np.log1p(area[safe]/np.array([2000.,60.])),np.nan)
                history.append(values)
                for j,key in enumerate(("weak","strong")):
                    features[f"radar_{code}_{key}_{back}"]=values[:,j] if back==0 else history[0][:,j]-values[:,j]
            shading.append(.08*history[0][:,0]+.04*history[0][:,1])
        valid=np.isfinite(shading)
        denom=valid.sum(axis=0)
        features["radar_shading_proxy"]=np.divide(np.nansum(shading,axis=0),denom,
                                            out=np.zeros(len(unique)),where=denom>0)
        features["radar_age_hours"]=np.where(current>=0,(unique-current)/3600.,np.nan)
        if np.any((last>=0)&(last+delay*60>unique)): raise ValueError("Volume statistics used ahead of issue")
        return pd.DataFrame({k:v[idx] for k,v in features.items()},dtype=np.float32),last[idx],current[idx]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    run(a.output,a.jobs)
