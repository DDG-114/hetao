"""Archived original NWS terminal forecasts for the San Francisco Bay and Monterey areas."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
import re
import time
from zipfile import ZipFile

import numpy as np
import requests

from .run import file_hash, save_json

SITES = ("KSFO","KSJC","KOAK","KMRY")
SERVICE = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
QUARTERS = ("2018-12-29","2019-04-01","2019-07-01","2019-10-01","2020-01-02")
FIELDS = ("low","cover","ceiling","clear","wind_e","wind_n","visibility","temporary_low","temporary_chance")
CLOUD = {"FEW":.1875,"SCT":.4375,"BKN":.75,"OVC":1.,"VV":1.}


def collect(folder):
    folder.mkdir(parents=True,exist_ok=True)
    records = []
    with requests.Session() as session:
        for station in SITES:
            for a,b in zip(QUARTERS,QUARTERS[1:]):
                dest = folder/f"{station}_{a}_{b}.zip"
                params = {"limit":9999,"pil":"TAF"+station[1:],"center":"KMTR",
                          "fmt":"zip","sdate":a,"edate":b}
                if not dest.exists():
                    for try_no in range(5):
                        try:
                            response = session.get(SERVICE,params=params,timeout=(10,100))
                            response.raise_for_status()
                            with ZipFile(BytesIO(response.content)) as check:
                                if not 100<=len(check.infolist())<9999 or check.testzip() is not None:
                                    raise ValueError(f"Invalid archive {station} {a}")
                            temp=dest.with_suffix(".part")
                            temp.write_bytes(response.content)
                            temp.replace(dest)
                            break
                        except requests.RequestException:
                            if try_no==4:
                                raise
                            time.sleep(2+2*try_no)
                with ZipFile(dest) as check:
                    count=len(check.infolist())
                records.append({"archive":dest.name,"station":station,"begin":a,"end":b,
                    "messages":count,"sha256":file_hash(dest),"parameters":params})
                print(station,a,count,flush=True)
    save_json(folder/"source.json",{"source":SERVICE,"archives":records})


def clock_token(token, anchor, *, minutes=False):
    day,hour = int(token[:2]),int(token[2:4])
    minute = int(token[4:6]) if minutes else 0
    if not 1<=day<=31 or not 0<=hour<=24 or not 0<=minute<=59 or (hour==24 and minute):
        raise ValueError("Invalid encoded TAF time")
    possibilities = []
    for offset in (-1,0,1):
        month = anchor.year*12+anchor.month-1+offset
        try:
            instant = datetime(month//12,month%12+1,day,tzinfo=timezone.utc)+timedelta(hours=hour,minutes=minute)
            possibilities.append(instant)
        except ValueError:
            pass
    return min(possibilities,key=lambda d:abs(d-anchor))


def conditions(raw):
    layers = re.findall(r"\b(FEW|SCT|BKN|OVC|VV)(\d{3}|///)",raw)
    no_cloud = bool(re.search(r"\b(?:SKC|CLR|NSC|NCD|CAVOK)\b",raw))
    low = [CLOUD[k] for k,h in layers if h!="///" and int(h)<=50]
    ceilings = [int(h)/10 for k,h in layers if h!="///" and k in ("BKN","OVC","VV")]
    has_cloud = bool(layers) or no_cloud
    maximum = max((CLOUD[k] for k,h in layers),default=0.) if has_cloud else np.nan
    wind=re.search(r"\b(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?KT\b",raw)
    e=n=np.nan
    if wind and wind[1]!="VRB":
        bearing=np.deg2rad(int(wind[1]))
        e,n=-int(wind[2])*np.sin(bearing),-int(wind[2])*np.cos(bearing)
    visibility = re.search(r"(?<!\S)([PM]?)(?:(\d+) )?(\d+)(?:/(\d+))?SM\b",raw)
    miles=np.nan
    if visibility:
        miles=float(visibility[3])/(int(visibility[4]) if visibility[4] else 1) + int(visibility[2] or 0)
    return np.asarray([max(low,default=0.) if has_cloud else np.nan,maximum,
                       min(ceilings,default=30.) if has_cloud else np.nan,float(no_cloud) if has_cloud else np.nan,
                       e,n,miles],np.float32)


GROUP = re.compile(r"(?<!\S)(FM\d{6}|(?:PROB(?:30|40)(?:\s+TEMPO)?|TEMPO|BECMG)\s+\d{4}/\d{4})(?=\s|$)")


def parse(station, name, message):
    label=re.search(r"_(\d{12})",name)
    if label is None:
        raise ValueError("Missing archive issuance time")
    arch=datetime.strptime(label[1],"%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    body=" ".join(message.upper().replace("="," ").split())
    wmo=re.search(r"\bFTUS\d{2} KMTR (\d{6})\b",body)
    head=re.search(r"\b"+station+r" (\d{6})Z (?:(\d{4})/(\d{4})|NIL|CNL)\b",body)
    if wmo is None or head is None:
        return int(arch.timestamp()),None
    issued=clock_token(head[1],arch,minutes=True)
    transmission=clock_token(wmo[1],arch,minutes=True)
    release=int(max(arch,issued,transmission).timestamp())
    if abs((issued-arch).total_seconds())>2*3600 or not head[2] or re.search(r"\b(?:CNL|NIL)\b",body):
        return release,None
    start=clock_token(head[2],issued)
    end=clock_token(head[3],start)
    if not start<end<=start+timedelta(hours=36):
        return release,None
    middle=body[head.end():].strip()
    groups=list(GROUP.finditer(middle))
    first=middle[:groups[0].start()] if groups else middle
    base=[(int(start.timestamp()),conditions(first))]
    temps=[]
    for i,group in enumerate(groups):
        key=group[1]
        stop=groups[i+1].start() if i+1<len(groups) else len(middle)
        observed=conditions(middle[group.end():stop])
        if key.startswith("FM"):
            stamp=clock_token(key[2:],start,minutes=True)
            if start<=stamp<end:
                base.append((int(stamp.timestamp()),observed))
        else:
            dates=key.split()[-1].split("/")
            left,right=clock_token(dates[0],start),clock_token(dates[1],start)
            if not left<right or left>=end or right<=start:
                continue
            chance=.3 if key.startswith("PROB30") else (.4 if key.startswith("PROB40") else .5)
            temps.append((int(max(left,start).timestamp()),int(min(right,end).timestamp()),float(observed[0]),chance))
            if key.startswith("BECMG") and right<end:
                carried=np.where(np.isfinite(observed),observed,base[-1][1])
                base.append((int(right.timestamp()),carried))
    base.sort(key=lambda x:x[0])
    return release,{"start":int(start.timestamp()),"end":int(end.timestamp()),
             "from":np.asarray([k for k,v in base]),"weather":np.stack([v for k,v in base]),"temporary":temps}


class TerminalArchive:
    def __init__(self,folder):
        info=json.loads((folder/"source.json").read_text())
        self.stations={}
        self.count={}
        for station in SITES:
            messages={}
            conflicting=set()
            for a in info["archives"]:
                if a["station"]!=station:
                    continue
                f=folder/a["archive"]
                if file_hash(f)!=a["sha256"]:
                    raise ValueError("Archived NWS products changed")
                with ZipFile(f) as z:
                    for obj in z.infolist():
                        raw=z.read(obj).decode("ascii",errors="replace")
                        stamp,record=parse(station,obj.filename,raw)
                        text=" ".join(raw.upper().split()[1:])
                        if stamp in messages and messages[stamp][0]!=text:
                            conflicting.add(stamp)
                        messages[stamp]=(text,record)
            times=np.asarray(sorted(messages),dtype=np.int64)
            if not len(times):
                raise ValueError(f"No original bulletins for {station}")
            rows=[None if t in conflicting else messages[t][1] for t in times]
            self.stations[station]=(times,rows)
            self.count[station]={"transmissions":len(rows),"usable":sum(v is not None for v in rows),
                                 "conflicting":len(conflicting)}

    def lookup(self,issue,target,delay_minutes=20):
        if delay_minutes<1:
            raise ValueError("Forecast availability buffer must be positive")
        latest=np.full(len(issue),-1,dtype=np.int64)
        valid_end=np.full(len(issue),np.iinfo(np.int64).max,dtype=np.int64)
        features={}
        for station,(times,bulletins) in self.stations.items():
            rows=np.searchsorted(times,issue-delay_minutes*60,side="right")-1
            values=np.full((len(issue),len(FIELDS)),np.nan,dtype=np.float32)
            release=np.full(len(issue),-1,dtype=np.int64)
            for idx in np.unique(rows):
                if idx<0 or bulletins[idx] is None:
                    continue
                message=bulletins[idx]
                loc=np.flatnonzero((rows==idx)&(target>=message["start"])&(target<message["end"]))
                if not len(loc):
                    continue
                effective=np.searchsorted(message["from"],target[loc],side="right")-1
                if (effective<0).any():
                    raise ValueError("Forecast applied before base validity")
                values[loc,:7]=message["weather"][effective]
                values[loc,7:]=0.
                for lo,hi,low,chance in message["temporary"]:
                    matching=loc[(target[loc]>=lo)&(target[loc]<hi)]
                    if np.isfinite(low):
                        values[matching,7]=np.maximum(values[matching,7],low)
                    values[matching,8]=np.maximum(values[matching,8],chance)
                release[loc]=times[idx]
                valid_end[loc]=np.minimum(valid_end[loc],message["end"])
            for j,k in enumerate(FIELDS):
                features[station+"_"+k]=values[:,j]
            features[station+"_age"]=np.where(release>=0,(issue-release)/3600.,np.nan)
            latest=np.maximum(latest,release)
        if ((latest>=0)&(latest+delay_minutes*60>issue)).any() or ((latest>=0)&(target>=valid_end)).any():
            raise ValueError("TAF outside issuance or original validity")
        return features,latest,np.where(latest>=0,valid_end,-1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    collect(args.folder)
    parsed=TerminalArchive(args.folder)
    save_json(args.folder/"parse_counts.json",parsed.count)
