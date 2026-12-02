"""Read as-issued three-hour NWS point forecasts at three Bay Area sites."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import pandas as pd
import requests

from .discussion import EDGES, URL
from .run import file_hash, save_json

UTC = timezone.utc
SITES = ("Moffett Field","San Jose Airport","San Francisco Airport")
LOCATIONS = ((37.42,-122.05),(37.36,-121.92),(37.62,-122.38))
FIELDS = ("cloud","temperature_f","dewpoint_f","relative_humidity")
CLOUD = {"CL":.025,"FW":.15,"SC":.375,"B1":.595,"B2":.78,"OV":.935,"BK":.685}
STAMP = re.compile(r"PFMMTR_(20\d{10})\.txt$")
HEADER = re.compile(r"^FOUS56[ \t]+KMTR[ \t]+(\d{6})(?:[ \t]+([A-Z]+))?[ \t]*$",re.M)
PRINTED = re.compile(r"^(\d{1,4})\s+(AM|PM)\s+(PDT|PST)\s+([A-Z]{3} [A-Z]{3}\s+\d{1,2} \d{4})\s*$",re.I|re.M)
COORDS = re.compile(r"([\d.]+)N\s+([\d.]+)W")
MAX_SLOTS = 24


def issue_times(raw, nominal):
    wmo, printed = HEADER.search(raw), PRINTED.search(raw)
    if not wmo or wmo[2] or not printed or "\nPFMMTR\n" not in raw:
        raise ValueError("missing or revised issue header")
    w = wmo[1]
    candidates = [nominal+timedelta(days=j) for j in (-1,0,1)]
    matches = [d.replace(hour=int(w[2:4]),minute=int(w[4:]),second=0) for d in candidates if d.day==int(w[:2])]
    if not matches:
        raise ValueError("WMO date disagrees with archive")
    display = printed[1].zfill(4)
    hour = int(display[:2])%12 + 12*(printed[2].upper()=="PM")
    tz = timezone(timedelta(hours=-7 if printed[3].upper()=="PDT" else -8))
    day = datetime.strptime(printed[4],"%a %b %d %Y").replace(hour=hour,minute=int(display[2:]),tzinfo=tz).astimezone(UTC)
    stamps = tuple(int(d.timestamp()) for d in (nominal,matches[0],day))
    if max(stamps)-min(stamps)>3600:
        raise ValueError("inconsistent header clocks")
    return stamps


def parse_station(lines, start, issued, coords):
    position = COORDS.search(lines[start+1])
    if not position or abs(float(position[1])-coords[0])>.05 or abs(-float(position[2])-coords[1])>.05:
        raise ValueError("unexpected station coordinates")
    block = lines[start+2:start+75]
    h = next((k for k,row in enumerate(block) if re.match(r"UTC\s+3HRLY",row,re.I)),None)
    if h is None or h<2:
        raise ValueError("missing three-hour UTC axis")
    positions = list(re.finditer(r"\b\d{2}\b",block[h]))
    utc_hours = np.asarray([int(m[0]) for m in positions])
    local = block[h-1]
    offset = {"PST":-8,"PDT":-7}.get(local[:3].upper())
    local_hours = np.asarray([int(m) for m in re.findall(r"\b\d{2}\b",local)])
    if (not 16<=len(utc_hours)<=MAX_SLOTS or not np.all(np.diff(utc_hours)%24==3) or offset is None
            or local_hours.shape!=utc_hours.shape or not np.array_equal((utc_hours+offset)%24,local_hours)):
        raise ValueError("inconsistent local and UTC columns")
    origin = datetime.fromtimestamp(issued,UTC)
    base = origin.replace(hour=int(utc_hours[0]),minute=0,second=0)
    first = min((base+timedelta(days=j) for j in (-1,0,1)),key=lambda d:abs((d-origin).total_seconds()))
    dated = re.search(r"\b\d{2}/\d{2}/\d{2}\b",block[h-2])
    local_first = first+timedelta(hours=offset)
    if (abs((first-origin).total_seconds())>10*3600 or not dated
            or dated[0] not in (local_first.strftime("%m/%d/%y"),(local_first+timedelta(days=1)).strftime("%m/%d/%y"))):
        raise ValueError("matrix valid date disagrees with header")
    values = np.full((MAX_SLOTS,len(FIELDS)),np.nan,np.float32)
    names = ("CLOUDS","TEMP","DEWPT","RH")
    for row in block[h+1:]:
        if row.upper().startswith("DATE "):break
        label = row[:12].strip().upper()
        if label not in names:continue
        field = names.index(label)
        for slot,m in enumerate(positions):
            token = row[m.end()-3:m.end()].strip()
            if not token:continue
            if field==0:
                if token not in CLOUD:raise ValueError("unrecognized cloud code")
                values[slot,field]=CLOUD[token]
            elif re.fullmatch(r"-?\d+",token):
                values[slot,field]=int(token)
    if np.isfinite(values[:,0]).sum()<6:
        raise ValueError("insufficient cloud forecast columns")
    return int(first.timestamp()),values


def decode(raw, nominal):
    text = raw.decode("latin-1").replace("\r","")
    clocks = issue_times(text,nominal)
    lines = text.splitlines()
    matrix = []
    for name,coords in zip(SITES,LOCATIONS):
        ix = next((i for i,s in enumerate(lines) if s.lower().startswith(name.lower()+"-")),None)
        if ix is None:raise ValueError("missing registered station")
        matrix.append(parse_station(lines,ix,max(clocks),coords))
    first = matrix[0][0]
    if any(start!=first for start,_ in matrix):raise ValueError("station valid axes differ")
    return clocks, first, np.stack([r for _,r in matrix])


def collect(folder):
    folder.mkdir(parents=True,exist_ok=True)
    records = defaultdict(dict)
    files, skipped = [], Counter()
    for start,end in zip(EDGES,EDGES[1:]):
        path = folder/f"PFMMTR_{start}_{end}.zip"
        params = dict(pil="PFMMTR",center="KMTR",fmt="zip",limit=9999,order="asc",sdate=start+"T00:00Z",edate=end+"T00:00Z")
        url = requests.Request("GET",URL,params=params).prepare().url
        if not path.exists():
            for attempt in range(6):
                try:
                    response = requests.get(url,timeout=(20,180))
                    response.raise_for_status()
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(response.content)
                    with zipfile.ZipFile(tmp):pass
                    tmp.replace(path)
                    break
                except (requests.RequestException,zipfile.BadZipFile):
                    if attempt==5:raise
                    time.sleep(5*(attempt+1))
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if len(members)>=9999:raise ValueError("Source request reached limit")
            for info in members:
                match = STAMP.search(info.filename)
                if not match:raise ValueError("Unexpected point-matrix file name")
                nominal = datetime.strptime(match[1],"%Y%m%d%H%M").replace(tzinfo=UTC)
                if not start<=nominal.strftime("%Y-%m-%d")<end: raise ValueError("Outside requested archive interval")
                body = archive.read(info)
                try: clocks, first, data = decode(body,nominal)
                except ValueError as exc:
                    skipped[str(exc)]+=1
                    continue
                records[max(clocks)][sha256(body).hexdigest()] = (clocks,first,data)
            files.append(dict(file=path.name,url=url,sha256=file_hash(path),bulletins=len(members)))
            print(path.name,len(members),len(records),dict(skipped),flush=True)
    valid = [(stamp,*next(iter(items.items()))) for stamp,items in sorted(records.items()) if len(items)==1]
    if not valid:raise ValueError("No verified point matrices")
    path = folder/"bay_point_forecast.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp,issued=[v[0] for v in valid],sha256=[v[1] for v in valid],
        source_clocks=[v[2][0] for v in valid],first=[v[2][1] for v in valid],
        weather=np.stack([v[2][2] for v in valid]),fields=FIELDS,stations=SITES)
    tmp.replace(path)
    save_json(folder/"source.json",{"files":files,"parsed":len(valid),"skipped":dict(skipped),
        "conflicting_clocks":sum(len(items)>1 for items in records.values()),"sha256":file_hash(path),
        "station_coordinates":dict(zip(SITES,LOCATIONS)),"code_sha256":file_hash(Path(__file__))})


class PointForecast:
    def __init__(self,folder):
        path = folder/"bay_point_forecast.npz"
        source = json.loads((folder/"source.json").read_text())
        if source["sha256"]!=file_hash(path): raise ValueError("Point forecast archive changed")
        with np.load(path) as z:
            self.issued,self.first,self.weather = z["issued"],z["first"],z["weather"]
            if (tuple(z["stations"])!=SITES or tuple(z["fields"])!=FIELDS or not np.all(np.diff(self.issued)>0)
                    or not np.array_equal(self.issued,z["source_clocks"].max(axis=1))):
                raise ValueError("Unverified point-forecast clock or variables")

    def lookup(self,issue,target,delay):
        issue,target = np.asarray(issue),np.asarray(target)
        pointer = np.searchsorted(self.issued,issue-60*delay,side="right")-1
        row = np.maximum(pointer,0)
        slot = (target-self.first[row])/10800.
        left,right = np.floor(slot).astype(int),np.ceil(slot).astype(int)
        ok = (pointer>=0)&(issue-self.issued[row]<=86400)&(left>=0)&(right<MAX_SLOTS)
        l,r = left.clip(0,MAX_SLOTS-1),right.clip(0,MAX_SLOTS-1)
        fraction = (slot-left)[:,None,None].astype(np.float32)
        val = self.weather[row,:,l,:]*(1-fraction)+self.weather[row,:,r,:]*fraction
        usable = ok & np.isfinite(val[:,:,0]).any(axis=1)
        times = np.where(usable,self.issued[row],-1)
        if np.any((times>=0)&(times+60*delay>issue)):raise ValueError("Point forecast issued too late")
        return np.where(usable[:,None,None],val,np.nan),times


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    collect(parser.parse_args().folder)
