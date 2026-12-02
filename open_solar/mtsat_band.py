"""Extract the near-infrared MTSAT quicklook band at the three GEFCom sites."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from ftplib import error_perm
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from open_solar.satellite import crop, retrieve
from open_solar.run import file_hash, save_json

LAT = np.arange(-31.5,-39.01,-.15)
LON = np.arange(143.,155.01,.15)


def create_day(job):
    dest, sources, band = job
    if dest.exists():
        return dest
    times = np.array([record["scan"] for record in sources],dtype=np.int64)
    field = np.full((len(times),len(LAT),len(LON)),255,dtype=np.uint8)
    hashes = np.full(len(times),"",dtype="U64")
    lengths = np.zeros(len(times),dtype=np.int64)
    for i,record in enumerate(sources):
        url=record["remote"].replace("-IR1.jpg",f"-{band}.jpg")
        def request(ftp):
            raw = BytesIO()
            ftp.retrbinary("RETR "+url,raw.write,blocksize=262144)
            return raw.getvalue()
        try:
            raw = retrieve(request)
        except error_perm as exc:
            if not str(exc).startswith("550"):
                raise
            continue
        field[i] = crop(raw, LAT, LON)
        hashes[i] = sha256(raw).hexdigest()
        lengths[i] = len(raw)
    output = dest.with_suffix(".part.npz")
    np.savez_compressed(output, scan=times, image=field, sha256=hashes, lengths=lengths)
    output.replace(dest)
    return dest


def main(root, prior, band, jobs):
    (root/"days").mkdir(parents=True,exist_ok=True)
    days={}
    index_digests={}
    for source in sorted((prior/"indexes").glob("*.json")):
        index_digests[source.name]=file_hash(source)
        for record in json.loads(source.read_text()).values():
            day=datetime.fromtimestamp(record["scan"],timezone.utc).date().isoformat()
            if "2012-03-30" <= day <= "2014-06-30":
                days.setdefault(day,[]).append(record)
    order = sorted(days)
    items = [(root/"days"/(key+".npz"), sorted(days[key],key=lambda r:r["scan"]), band) for key in order]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results=[]
        tasks=pool.map(create_day,items)
        for i,path in enumerate(tasks,1):
            if i%25==0 or i==len(items):
                print(i,len(items),flush=True)
            results.append(path)
    stacks={key:[] for key in ("scan","image","sha256","lengths")}
    for path in results:
        with np.load(path) as values:
            for key,entries in stacks.items():
                entries.append(values[key])
    arrays={key:np.concatenate(entries) for key,entries in stacks.items()}
    with np.load(prior/"australia_ir1.npz") as reference:
        np.testing.assert_array_equal(arrays["scan"],reference["scan"])
    if np.any(np.diff(arrays["scan"])<=0) or not np.array_equal(arrays["sha256"]!="",arrays["lengths"]>0):
        raise ValueError("The scan catalogue has invalid dates or digests")
    out = root/"canberra_brightness.npz"
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, **arrays, lat=LAT, lon=LON, band=band)
    tmp.replace(out)
    save_json(root/"source.json", {"sha256":file_hash(out),"band":band,"input_catalogue":index_digests,
              "matching_scans":int((arrays["lengths"]>0).sum()),"planned_reference_scans":len(arrays["scan"]),
              "source_bytes":int(arrays["lengths"].sum()),"file_hashes_in_npz":True,
              "spatial_grid_degrees":.15,"quantity":"grayscale brightness of delivered near-infrared quicklook",
              "source":"ftp://mtsat.cr.chiba-u.ac.jp/pub/MTSAT-2/gridded_V2.0/quicklooks",
              "nominal_minimum_latency_minutes":90,"latency_sensitivity_minutes":180})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--band",choices=("IR2","IR4"),default="IR4")
    parser.add_argument("--jobs",type=int,default=8)
    args=parser.parse_args()
    main(args.current,args.previous,args.band,args.jobs)
