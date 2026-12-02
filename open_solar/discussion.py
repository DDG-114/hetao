"""Archive and select as-issued Bay Area NWS forecast discussions."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import requests

from .run import file_hash, save_json

URL="https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
EDGES=("2016-12-29","2018-01-01","2019-01-01","2020-01-01")
TIMESTAMP=re.compile(r"AFDMTR_(20\d{10})\.txt$",re.I)
WMO=re.compile(r"^FXUS66\s+KMTR\s+(\d{6})(?:\s+([A-Z]{3}))?[ \t]*$",re.M)


def clean(text):
    text=text.upper().replace("\r","")
    sections=[]
    for part in re.split(r"(?:\n&&[^\n]*\n|\n\$\$\s*\n)",text):
        matched=re.search(r"(?:^|\n)\.(SYNOPSIS|DISCUSSION|SHORT TERM|SHORT-TERM|AVIATION)\b",part)
        if matched:
            sections.append(part[matched.start():])
    if not sections:
        return ""
    joined=" ".join(sections)
    # Suppress times, numbers and author footers. Keep weather words and recurring meteorological terms.
    return " ".join(re.findall(r"[a-z]{2,}",joined.lower()))


def fetch(folder):
    folder.mkdir(parents=True,exist_ok=True)
    entries=defaultdict(list)
    sources=[]
    head_mismatches=0
    for start,end in zip(EDGES,EDGES[1:]):
        file=folder/f"AFDMTR_{start}_{end}.zip"
        params=dict(pil="AFDMTR",center="KMTR",fmt="zip",limit=9999,order="asc",
                    sdate=start+"T00:00Z",edate=end+"T00:00Z")
        url=requests.Request("GET",URL,params=params).prepare().url
        if not file.exists():
            for attempt in range(6):
                r=requests.get(URL,params=params,timeout=(25,180))
                if r.status_code in (429,502,503,504):
                    time.sleep(max(10*2**attempt,int(r.headers.get("Retry-After","0") or 0)))
                    continue
                r.raise_for_status()
                part=file.with_suffix(".part")
                part.write_bytes(r.content)
                with zipfile.ZipFile(part) as z:
                    if not z.namelist(): raise ValueError("Empty forecast discussion archive")
                part.replace(file)
                break
            else: raise RuntimeError("Discussion archive unavailable")
        with zipfile.ZipFile(file) as z:
            if len(z.infolist())>=9999: raise ValueError("Discussion request truncated")
            count=len(z.infolist())
            for info in z.infolist():
                name=info.filename
                mt=TIMESTAMP.search(name)
                if not mt: raise ValueError("Unexpected IEM product identifier "+name)
                stamp=datetime.strptime(mt[1],"%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                if not start<=stamp.strftime("%Y-%m-%d")<end: raise ValueError("Outside requested discussion interval")
                body=z.read(info)
                raw=body.decode("latin-1").replace("\r","")
                head=WMO.search(raw)
                if head is None or head[1]!=stamp.strftime("%d%H%M") or "\nAFDMTR\n" not in raw:
                    head_mismatches+=1
                    continue
                text=clean(raw)
                entries[int(stamp.timestamp())].append((hashlib.sha256(body).hexdigest(),text,
                    bool(head[2]) or not text,name))
        sources.append(dict(file=file.name,url=url,sha256=file_hash(file),bulletins=count))
    accepted=[]
    rejected=0
    for stamp,records in sorted(entries.items()):
        if len({r[0] for r in records})!=1 or any(row[2] for row in records):
            rejected+=1
            continue
        h,text,_,name=records[0]
        accepted.append(dict(issued=stamp,text=text,sha256=h,member=name))
    if not accepted: raise ValueError("No dated, unambiguous weather discussion")
    save_json(folder/"bulletins.json",accepted)
    save_json(folder/"source.json",{"pil":"AFDMTR","provider":"NWS San Francisco Bay Area, archived by IEM",
        "BULLETIN_sha256":file_hash(folder/"bulletins.json"),"files":sources,"accepted":len(accepted),
        "header_mismatch_bulletins":head_mismatches,"flagged_or_conflicting_timestamps":rejected,"raw_bulletins":sum(x["bulletins"] for x in sources)})


class Discussions:
    def __init__(self,folder):
        source=json.loads((folder/"source.json").read_text())
        if source["BULLETIN_sha256"]!=file_hash(folder/"bulletins.json"):
            raise ValueError("Changed bulletin text")
        row=json.loads((folder/"bulletins.json").read_text())
        self.times=np.array([s["issued"] for s in row],np.int64)
        self.texts=np.array([s["text"] for s in row],dtype=object)
        if np.any(np.diff(self.times)<=0): raise ValueError("Repeated forecast issue")

    def at(self,issue,delay):
        row=np.searchsorted(self.times,issue-60*delay,side="right")-1
        safe=np.maximum(0,row)
        seconds=issue-self.times[safe]
        valid=(row>=0)&(seconds>=delay*60)&(seconds<=86400)
        return np.where(valid,self.texts[safe],""),np.where(valid,self.times[safe],-1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    fetch(p.parse_args().output)
