"""Extract forecast surface shortwave flux around Stanford from NOAA's operational HRRR GRIB2 archive."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import statistics
import time

ARCHIVE="https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
LEADS=range(12,33,2)
FIELDS=("cycle_utc","lead_h","flux_point","flux_area_mean","flux_area_sd","offset","bytes","grib_sha256")
I,J=181,586
session=None


def fetch(url, byte_range=None):
    global session
    import requests
    if session is None:
        session=requests.Session()
    for attempt in range(4):
        try:
            headers={} if byte_range is None else {"Range":f"bytes={byte_range[0]}-{byte_range[1]-1}"}
            with session.get(url,headers=headers,timeout=(7,35),stream=True) as res:
                if res.status_code==404:
                    return None
                res.raise_for_status()
                if byte_range and res.status_code!=206:
                    raise ValueError("Archive did not honor a single-field byte range")
                return res.content
        except requests.RequestException:
            if attempt==3:
                raise
            time.sleep(attempt+1)


def single_field(day, lead, cycle):
    import eccodes as ec
    stamp=day.strftime("%Y%m%d")
    url=f"{ARCHIVE}/hrrr.{stamp}/conus/hrrr.t00z.wrfsfcf{lead:02d}.grib2"
    row={"cycle_utc":cycle,"lead_h":lead}
    index=fetch(url+".idx")
    if index is None:
        return row
    lines=index.decode("ascii").splitlines()
    match=[n for n,v in enumerate(lines) if ":DSWRF:surface:" in v]
    if len(match)!=1 or match[0]+1==len(lines):
        raise ValueError(f"Missing or ambiguous shortwave message in {url}")
    n=match[0]
    start,end=(int(lines[k].split(":")[1]) for k in (n,n+1))
    block=fetch(url,(start,end))
    if block is None:
        return row
    if len(block)!=end-start or block[:4]!=b"GRIB" or block[-4:]!=b"7777":
        raise ValueError("Incomplete GRIB message")
    gid=ec.codes_new_from_message(block)
    try:
        keys=("dataDate","dataTime","step","stepUnits","stepType","units","Nx","Ny",
              "iScansNegatively","jScansPositively","jPointsAreConsecutive","alternativeRowScanning")
        expected=(int(stamp),0,lead,1,"instant","W m**-2",1799,1059,0,1,0,0)
        if tuple(ec.codes_get(gid,k) for k in keys)!=expected:
            raise ValueError(f"Unexpected grid, field units or valid time in {url}")
        cells=[(J+y)*1799+I+x for y in range(-4,5) for x in range(-4,5)]
        flux=list(map(float,ec.codes_get_elements(gid,"values",cells)))
        if any(v<0 or v>1600 for v in flux):
            return row
        row.update(flux_point=flux[40],flux_area_mean=statistics.mean(flux),
                   flux_area_sd=statistics.pstdev(flux),offset=start,bytes=end-start,
                   grib_sha256=sha256(block).hexdigest())
        return row
    finally:
        ec.codes_release(gid)


def collect_day(job):
    day,out=job
    saved=out/"days"/(day.isoformat()+".csv")
    if saved.is_file():
        with saved.open(newline="") as f:
            return list(csv.DictReader(f))
    cycle=int(datetime(day.year,day.month,day.day,tzinfo=timezone.utc).timestamp())
    rows=[single_field(day,lead,cycle) for lead in LEADS]
    temp=saved.with_suffix(".tmp")
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    temp.replace(saved)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-date",default="2019-01-01",type=date.fromisoformat)
    p.add_argument("--through",default="2019-12-31",type=date.fromisoformat)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=6)
    args=p.parse_args()
    (args.output/"days").mkdir(parents=True,exist_ok=True)
    days=[args.from_date+timedelta(days=i) for i in range((args.through-args.from_date).days+1)]
    total=present=0
    target=args.output/"stanford_shortwave.csv"
    temp=target.with_suffix(".tmp")
    with temp.open("w",newline="") as f, ProcessPoolExecutor(max_workers=args.jobs) as pool:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        w.writeheader()
        for i,rows in enumerate(pool.map(collect_day,((day,args.output) for day in days)),1):
            w.writerows(rows)
            total+=len(rows)
            present+=sum(r.get("flux_area_mean") not in (None,"") for r in rows)
            if i%25==0:
                print(i,len(days),present,flush=True)
    temp.replace(target)
    record={"archive":ARCHIVE,"field":"instantaneous surface DSWRF, W m-2","cycle_utc_hour":0,
            "leads_hours":list(LEADS),"target":[37.427,-122.174],
            "nearest_grid":[37.420953221205735,-122.18695577532003],"grid_index":[I,J],
            "from":str(args.from_date),"through":str(args.through),"scheduled":total,"found":present,
            "sha256":sha256(target.read_bytes()).hexdigest()}
    (args.output/"source.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    main()
