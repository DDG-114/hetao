"""Read original HRRR shortwave messages at the seven registered coastal and inland gridpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd

from . import coastal_weather
from .irradiance import ARCHIVE, fetch
from .run import file_hash, save_json


def indexed(cycle,lead,url):
    index=fetch(url+".idx")
    if index is None:return None
    rows=index.decode("ascii").splitlines()
    matches=[i for i,s in enumerate(rows) if ":DSWRF:surface:" in s]
    if len(matches)!=1 or matches[0]+1>=len(rows):raise ValueError("Surface shortwave index ambiguous")
    pos=matches[0]
    return (int(rows[pos].split(":")[1]),int(rows[pos+1].split(":")[1]),"")


def extract(job):
    cycle,folder,pixels,known=job
    stamp=datetime.fromtimestamp(cycle,timezone.utc)
    out=folder/"cycles"/(stamp.strftime("%Y%m%d_%Hz")+".npz")
    if out.is_file():return out
    data=np.full((36,len(coastal_weather.SITES),2),np.nan,np.float32)
    hashes=np.full(36,"",dtype="U64")
    locations=np.full((36,2),-1,np.int64)
    for h in (range(12,33) if stamp.hour==0 else range(18,37)):
        url=f"{ARCHIVE}/hrrr.{stamp:%Y%m%d}/conus/hrrr.t{stamp:%H}z.wrfsfcf{h:02d}.grib2"
        entry=known.get(h)
        if entry is None:entry=indexed(cycle,h,url)
        if entry is None:continue
        left,right,incumbent=entry
        blob=fetch(url,(left,right))
        if blob is None:continue
        checksum=sha256(blob).hexdigest()
        if (len(blob)!=right-left or blob[:4]!=b"GRIB" or blob[-4:]!=b"7777" or
                (incumbent and incumbent!=checksum)):
            raise ValueError("Original field bytes disagree with the published index or preceding source")
        handle=ec.codes_new_from_message(blob)
        try:
            keys=("dataDate","dataTime","endStep","stepUnits","stepType","units","Nx","Ny",
                  "iScansNegatively","jScansPositively","jPointsAreConsecutive","alternativeRowScanning")
            expected=(int(stamp.strftime("%Y%m%d")),stamp.hour*100,h,1,"instant","W m**-2",1799,1059,0,1,0,0)
            if tuple(ec.codes_get(handle,k) for k in keys)!=expected:raise ValueError("Native HRRR field has different clock, units or geometry")
            cells=np.asarray(ec.codes_get_elements(handle,"values",pixels.ravel().tolist())).reshape(pixels.shape)
            cells[(cells<0)|(cells>1600)]=np.nan
            good=np.isfinite(cells)
            mean=np.divide(np.nansum(cells,axis=1),good.sum(axis=1),out=np.full(len(cells),np.nan),where=good.sum(axis=1)>=5)
            data[h-1,:,0],data[h-1,:,1]=cells[:,4],mean
            hashes[h-1],locations[h-1]=checksum,(left,right)
        finally:
            ec.codes_release(handle)
    tmp=out.with_suffix(".part.npz")
    np.savez_compressed(tmp,cycle=cycle,flux=data,hashes=hashes,offsets=locations)
    tmp.replace(out)
    return out


def run(folder,hourly,jobs):
    (folder/"cycles").mkdir(parents=True,exist_ok=True)
    grid=coastal_weather.positions()
    pixels=np.array([[(p["j"]+y)*1799+p["i"]+x for y in (-1,0,1) for x in (-1,0,1)] for p in grid.values()])
    old=pd.read_csv(hourly)
    if old.duplicated(["cycle_utc","lead_h"]).any():raise ValueError("Duplicate earlier independent GRIB record")
    edges={}
    good=old.dropna(subset=["grib_sha256","offset","bytes","flux_point"])
    for r in good.itertuples():
        edges.setdefault(int(r.cycle_utc),{})[int(r.lead_h)]=(int(r.offset),int(r.offset+r.bytes),r.grib_sha256)
    first=datetime(2018,8,1,tzinfo=timezone.utc)
    last=datetime(2019,12,31,tzinfo=timezone.utc)
    cycles=[int((first+timedelta(days=d,hours=h)).timestamp()) for d in range((last-first).days+1) for h in (0,18)]
    with ProcessPoolExecutor(jobs) as pool:
        files=[]
        for n,f in enumerate(pool.map(extract,[(t,folder,pixels,edges.get(t,{})) for t in cycles]),1):
            files.append(f)
            if n%50==0:print(n,len(cycles),flush=True)
    values,hashes,offsets=[],[],[]
    for t,path in zip(cycles,files):
        with np.load(path) as z:
            if int(z["cycle"])!=t:raise ValueError("Native shortwave cache has an inconsistent origin")
            values.append(z["flux"]);hashes.append(z["hashes"]);offsets.append(z["offsets"])
    values=np.stack(values)
    out=folder/"stanford_coastal_flux.npz"
    tmp=out.with_suffix(".part.npz")
    np.savez_compressed(tmp,cycle=cycles,flux=values,hashes=hashes,offsets=offsets,sites=list(grid),pixels=pixels)
    tmp.replace(out)
    row=np.searchsorted(cycles,good.cycle_utc.to_numpy(np.int64))
    if not np.array_equal(np.asarray(cycles)[row],good.cycle_utc):raise ValueError("Earlier forecast cycle missing")
    compare=values[row,good.lead_h.to_numpy(np.int64)-1,0,0]
    np.testing.assert_allclose(compare,good.flux_point,rtol=0,atol=.001)
    save_json(folder/"source.json",{"source":ARCHIVE,"sha256":file_hash(out),"grid":grid,"cycles":len(cycles),
        "original_00utc_lead_hours":[12,32],"original_18utc_lead_hours":[18,36],"present_grib_messages":int((np.array(hashes)!="").sum()),
        "previous_grib_sha256":file_hash(hourly),"previous_roof_values_verified":len(good),
        "maximum_abs_roof_difference_w_m2":float(np.max(np.abs(compare-good.flux_point.to_numpy()))),"code_sha256":file_hash(Path(__file__))})


def attach(coastal,folder):
    path=folder/"stanford_coastal_flux.npz"
    provenance=json.loads((folder/"source.json").read_text())
    if provenance["sha256"]!=file_hash(path):raise ValueError("Coastal shortwave source changed")
    with np.load(path) as z:
        if tuple(z["sites"])!=tuple(coastal_weather.SITES) or not np.array_equal(z["cycle"],coastal.cycles):
            raise ValueError("Cloud and shortwave forecast clocks or locations differ")
        flux=z["flux"]
    col=list(coastal_weather.VARIABLES).index("flux")
    coastal.data[:,:,:,col,:]=np.where(np.isfinite(flux),flux,coastal.data[:,:,:,col,:])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--hourly",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    run(a.folder,a.hourly,a.jobs)
