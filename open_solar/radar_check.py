"""Re-read a sample of original radar gates and verify the complete archive inventory."""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np

from .run import file_hash,save_json


def independent(path,output):
    manifest=json.loads((path/"source.json").read_text())
    with np.load(path/"canberra_echo.npz") as compact:
        times,values,names=compact["stop"],compact["echo"],compact["names"].tolist()
    if manifest["processed_sha256"]!=file_hash(path/"canberra_echo.npz"):
        raise ValueError("Radar summary hash differs")
    records=manifest["archives"]
    sample=set(np.linspace(0,len(records)-1,27).astype(int))
    checks=[]
    for idx,r in enumerate(records):
        source=path/r.get("storage","original")/r["url"].split("/")[-1]
        grid=path/"days"/(r["date"].replace("-","")+".npz")
        if file_hash(source)!=r["sha256"] or file_hash(grid)!=r["extracted_sha256"]:
            raise ValueError("Changed source or calculated daily values")
        if r.get("storage")=="selected":
            with zipfile.ZipFile(source) as archive:
                if set(archive.namelist())!=set(r["source_member_sha256"]):
                    raise ValueError("Cached scan names and source ZIP directory differ")
                for name,expected in r["source_member_sha256"].items():
                    if hashlib.sha256(archive.read(name)).hexdigest()!=expected:
                        raise ValueError("Cached native HDF5 bytes differ from the source volume")
        if idx not in sample or not r["scans"]: continue
        with np.load(grid) as small:
            middle=len(small["member"])//2
            fname=small["member"][middle].item()
            expected=int(small["stop"][middle])
        with zipfile.ZipFile(source) as z, h5py.File(io.BytesIO(z.read(fname)),"r") as h:
            d=h["dataset2"]
            c=next(v for k,v in d.items() if k.startswith("data") and v["what"].attrs["quantity"]==b"DBZH")
            attrs=d["what"].attrs
            date=attrs["enddate"].decode()+attrs["endtime"].decode()
            stamp=int(datetime.strptime(date,"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp())
            if stamp!=expected or stamp not in times:
                raise ValueError("Sweep header did not match exported scan completion")
            row=np.searchsorted(times,stamp)
            raw=c["data"][:].astype(float)
            encoding=c["what"].attrs
            noecho=(raw==encoding["nodata"])|(raw==encoding["undetect"])
            dbz=raw*encoding["gain"]+encoding["offset"]
            geo=d["where"].attrs
            near=geo["rstart"]+np.arange(raw.shape[1])*geo["rscale"]/1000.
            far=near+geo["rscale"]/1000.
            mid=(near+far)/2
            # An annular polar gate's area is proportional to outer radius squared minus inner radius squared.
            area=far**2-near**2
            error=[]
            for band,lo,hi in (("inner",20.,70.),("outer",70.,140.)):
                idxr=(mid>=lo)&(mid<hi)
                for threshold in (15,35):
                    count=((dbz[:,idxr]>=threshold)&~noecho[:,idxr]).sum(axis=0)
                    frac=float(np.average(count/raw.shape[0],weights=area[idxr]))
                    error.append(abs(frac-values[row,names.index(f"{band}_{threshold}_all")]))
            if max(error)>2e-6:
                raise ValueError("Original polar gates disagree with archived regional echo coverage")
            checks.append({"date":r["date"],"member":fname,"scan_end_utc":date,"maximum_absolute_fraction_difference":float(max(error))})
    save_json(output,{"checked_zip_files":len(records),"observed_scans":len(times),"sampled_native_volumes":len(checks),
        "max_echo_fraction_difference":max(r["maximum_absolute_fraction_difference"] for r in checks),"checks":checks})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    independent(a.archive,a.output)
