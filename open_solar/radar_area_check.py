"""Verify per-volume AURA index times against native sweep headers in both radar archives."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np

from .radar import clock,session,string
from .radar_member import original
from .run import file_hash,save_json


def check(folder,native,pilot,output):
    manifest=json.loads((folder/"source.json").read_text())
    records=manifest["files"]
    for r in records:
        if file_hash(folder/r["url"].split("/")[-1])!=r["sha256"]:
            raise ValueError("Changed original radar volume list")
    tasks=[]
    for code in (40,49):
        rows=[r for r in records if r["station"]==code and r["scans"]]
        tasks.extend(rows[i] for i in np.linspace(0,len(rows)-1,10).astype(int))
    def one(r):
        file=folder/r["url"].split("/")[-1]
        lines=file.read_text().splitlines()
        head=next(v[1:] for v in lines if v.startswith("#fname,"))
        data=list(csv.DictReader([head,*[v for v in lines if v and not v.startswith("#")]]))
        candidate=next((v for v in data[len(data)//2:] if int(v["n_tilts"])>=2),None)
        if candidate is None: candidate=next(v for v in data if int(v["n_tilts"])>=2)
        name=candidate["fname"].strip()
        url=r["url"].replace("/list/","/vol/").replace("_tarlist.txt",".pvol.zip")
        local=next((p/url.rsplit("/",1)[-1] for p in (native,pilot) if (p/url.rsplit("/",1)[-1]).is_file()),None)
        if local:
            with zipfile.ZipFile(local) as z:
                raw=z.read(next(k for k in z.namelist() if k.rsplit("/",1)[-1]==name))
        else:
            raw=original(session(),url,name)
        date=r["date"].replace("-","")
        label=clock(date,candidate["time_utc"].zfill(6))
        with h5py.File(io.BytesIO(raw),"r") as h:
            second=h["dataset2/what"].attrs
            end=clock(string(second["enddate"]),string(second["endtime"]))
            if not label-180<=end<=label+1200 or f"AU{r['station']}" not in string(h['what'].attrs['source']):
                raise ValueError("Categorized radar area not available by the registered acquisition allowance")
            return dict(station=r["station"],date=r["date"],volume=name,second_sweep_end_minus_label_seconds=end-label,
                latitude=float(h["where"].attrs["lat"]),longitude=float(h["where"].attrs["lon"]),
                member_sha256=hashlib.sha256(raw).hexdigest(),original_volume_archive=url)
    with ThreadPoolExecutor(4) as pool:
        checked=list(pool.map(one,tasks))
    save_json(output,{"checked_daily_lists":len(records),"sampled_native_volumes":len(checked),
        "acquisition_allowance_seconds":1200,"max_sample_sweep_end_minus_label_seconds":max(
        r["second_sweep_end_minus_label_seconds"] for r in checked),"checks":checked})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("folder","native","pilot","output"): p.add_argument("--"+n,required=True,type=Path)
    a=p.parse_args()
    check(a.folder,a.native,a.pilot,a.output)
