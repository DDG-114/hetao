"""Compare the archived Zarr clouds and winds with independent NOAA operational GRIB messages."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import eccodes as ec
import numpy as np

from .coastal_weather import CoastalArchive, SITES, VARIABLES
from .irradiance import ARCHIVE, fetch
from .run import save_json

SAMPLES=(("2018110100",18),("2019081518",24),("2019091800",21))
VARS=(("low","LCDC","low cloud layer",.12),("cloud","TCDC","entire atmosphere",.12),
      ("wind_u","UGRD","10 m above ground",.04),("wind_v","VGRD","10 m above ground",.04))


def check(folder,out):
    archive=CoastalArchive(folder)
    src=json.loads((folder/"source.json").read_text())
    grid=src["grid"]
    cells=[(grid[n]["j"]+j)*1799+grid[n]["i"]+i for n in SITES for j in (-1,0,1) for i in (-1,0,1)]
    records=[]
    for clock,lead in SAMPLES:
        cycle=datetime.strptime(clock,"%Y%m%d%H").replace(tzinfo=timezone.utc)
        row=np.searchsorted(archive.cycles,int(cycle.timestamp()))
        if archive.cycles[row]!=int(cycle.timestamp()):raise ValueError("Original cycle absent from sampled array")
        base=f"{ARCHIVE}/hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.wrfsfcf{lead:02d}.grib2"
        index=fetch(base+".idx")
        if index is None:raise ValueError("Missing independent NOAA index")
        lines=index.decode("ascii").splitlines()
        for field,abbr,level,tol in VARS:
            matches=[i for i,v in enumerate(lines) if f":{abbr}:{level}" in v]
            if len(matches)!=1:raise ValueError(f"GRIB index field or level ambiguous: {level} {abbr}")
            n=matches[0]
            left,right=(int(lines[k].split(":")[1]) for k in (n,n+1))
            data=fetch(base,(left,right))
            if data is None or len(data)!=right-left:raise ValueError("Incomplete NOAA native message")
            handle=ec.codes_new_from_message(data)
            try:
                if tuple(ec.codes_get(handle,k) for k in ("dataDate","dataTime","endStep","Nx","Ny"))!=(
                        int(clock[:8]),int(clock[8:])*100,lead,1799,1059):raise ValueError("Different native clock or grid")
                raw=np.asarray(ec.codes_get_elements(handle,"values",cells)).reshape(len(SITES),9)
            finally:
                ec.codes_release(handle)
            ref=np.column_stack((raw[:,4],raw.mean(axis=1)))
            extracted=archive.data[row,lead-1,:,list(VARIABLES).index(field)]
            if not np.isfinite(extracted).all():raise ValueError("Unexpected missing forecast in independent sample")
            difference=float(np.abs(extracted-ref).max())
            if difference>tol:raise ValueError(f"{field} does not match NOAA original for {clock} F{lead}: {difference}")
            records.append({"cycle_utc":clock,"lead":lead,"variable":field,"decoded_center_and_neighborhood_values":int(ref.size),
                "max_difference":difference,"precision_tolerance":tol,"message_sha256":sha256(data).hexdigest()})
    save_json(out,{"verification":"NOAA GRIB2 and seven independently located HRRR points and neighborhoods",
                   "checked_values":sum(row["decoded_center_and_neighborhood_values"] for row in records),"checks":records})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    check(a.folder,a.output)
