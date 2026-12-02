"""Verify individual cloud codes and target hours against the original printed forecast matrices."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile
from zoneinfo import ZoneInfo

import numpy as np

from .point_matrix import CLOUD, PointForecast, SITES
from .run import file_hash, save_json


def original_cloud(lines,station,target):
    start = next(i for i,row in enumerate(lines) if row.lower().startswith(station.lower()+"-"))
    utc_index = next(i for i in range(start,start+18) if lines[i].upper().startswith("UTC 3HRLY"))
    date = re.search(r"\d{2}/\d{2}/\d{2}",lines[utc_index-2])[0]
    day = datetime.strptime(date,"%m/%d/%y").date()
    local_line = lines[utc_index-1]
    offset = {"PDT":-7,"PST":-8}[local_line.split()[0].upper()]
    hours = [(m.end(),int(m[0])) for m in re.finditer(r"\b\d{2}\b",local_line)]
    cloud_line = next(row for row in lines[utc_index+1:utc_index+25] if row.upper().startswith("CLOUDS "))
    cells = {m.end():m[0] for m in re.finditer(r"\b(CL|FW|SC|B1|B2|BK|OV)\b",cloud_line)}
    last = -1
    for edge,h in hours:
        if h<last:day += timedelta(days=1)
        local = datetime(day.year,day.month,day.day,h,tzinfo=timezone(timedelta(hours=offset)))
        if local.timestamp()==target:return cells[edge]
        last=h
    raise ValueError("Printed local date and hour do not cover the comparison time")


def run(folder,out):
    raw = PointForecast(folder)
    catalog = json.loads((folder/"source.json").read_text())
    with np.load(folder/"bay_point_forecast.npz") as z: nominal,hashes=z["source_clocks"][:,0],z["sha256"]
    files = [folder/entry["file"] for entry in catalog["files"]]
    if any(file_hash(p)!=entry["sha256"] for p,entry in zip(files,catalog["files"])):
        raise ValueError("Point-matrix ZIP archive changed")
    records = []
    for day in ("2017-02-15","2018-07-18","2019-03-13","2019-09-18","2019-10-22"):
        midnight = datetime.fromisoformat(day).replace(tzinfo=ZoneInfo("America/Los_Angeles"))
        issue = int(midnight.timestamp())-900
        utc_date = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
        targets = np.array([int((utc_date+timedelta(hours=h)).timestamp()) for h in (18,21,24)])
        matrix,stamps = raw.lookup(np.full(3,issue),targets,30)
        if len(set(stamps))!=1 or stamps[0]<0:raise ValueError("No original bulletin for registered source check")
        row = np.searchsorted(raw.issued,stamps[0])
        stamp = datetime.fromtimestamp(int(nominal[row]),timezone.utc)
        member = stamp.strftime("PFMMTR_%Y%m%d%H%M.txt")
        source = next(p for p in files if p.name.split("_")[1]<=stamp.strftime("%Y-%m-%d")<p.name.split("_")[2][:-4])
        with zipfile.ZipFile(source) as archive:
            bodies = [archive.read(info) for info in archive.infolist() if info.filename==member]
        body = next(body for body in bodies if hashlib.sha256(body).hexdigest()==hashes[row])
        lines = body.decode("latin-1").replace("\r","").splitlines()
        for j,site in enumerate(SITES):
            for k,target in enumerate(targets):
                code = original_cloud(lines,site,int(target))
                if not np.isclose(matrix[k,j,0],CLOUD[code],rtol=0,atol=1e-7):raise ValueError("Printed cloud class disagrees")
                records.append(dict(day=day,site=site,member=member,valid_utc=datetime.fromtimestamp(int(target),timezone.utc).isoformat(),
                    original_cloud_code=code,decoded_cover=float(matrix[k,j,0]),issue_lead_minutes=(issue-int(stamps[0]))/60))
    save_json(out,{"source_zips":len(files),"independent_cloud_values":len(records),"checks":records})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    run(a.folder,a.output)
