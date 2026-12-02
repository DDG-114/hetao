"""Verify ACTPC using independent native byte retrieval and manual GOES ellipsoid math."""
from datetime import datetime
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np

from .check_goes_cloud import independent_geo, numpy_axis

SAMPLES=(("2019-05-07","45"),("2019-09-18","165"),("2019-10-27","45"))

def native_time(raw,key):
    return datetime.fromisoformat(raw.attrs[key].item().decode().replace("Z","+00:00")).isoformat()


def verify(path, scan, doc):
    b=path.read_bytes()
    if len(b)!=scan["bytes"] or hashlib.sha256(b).hexdigest()!=scan["sha256"]:
        raise ValueError(f"Native bytes differ: {path.name}")
    checks={}
    with h5py.File(path) as native:
        p=native["goes_imager_projection"]
        param=[p.attrs[k].item() for k in ("perspective_point_height","semi_major_axis","semi_minor_axis",
                                            "longitude_of_projection_origin")]
        for native_key, key in (("time_coverage_start","scan_start"),("time_coverage_end","scan_end"),
                                ("date_created","created")):
            if native_time(native,native_key)!=scan[key]:
                raise ValueError(f"Native timestamps differ: {path.name}")
        x,y=numpy_axis(native,"x"),numpy_axis(native,"y")
        phase, dqf=native["Phase"][:],native["DQF"][:]
        for region,(south,north,west,east) in doc["regions"].items():
            cells=[]
            for latitude in np.arange(south,north,.05):
                for longitude in np.arange(west,east,.05):
                    px,py=independent_geo(latitude,longitude,*param)
                    if x.min() <= px <= x.max() and y.min()<=py<=y.max():
                        r,c=np.argmin(abs(y-py)),np.argmin(abs(x-px))
                        cells.append((phase[r,c],dqf[r,c]))
            ph,qual=np.asarray(cells).T
            good=np.asarray([q==0 and k in doc["classes"].values() for k,q in cells])
            valid=int(good.sum())
            enough=valid/len(cells)>=doc["minimum_valid_fraction"]
            old=scan[region]
            counts=lambda field,prefix: {f"{prefix}_{int(k)}":int(v)
                                          for k,v in zip(*np.unique(field,return_counts=True))}
            if (old["valid_count"]!=valid or old["sample_count"]!=len(cells) or
                old["phase_counts"]!=counts(ph,"phase") or old["dqf_counts"]!=counts(qual,"dqf")):
                raise ValueError(f"Quality or phase code counts differ: {region}")
            entries={}
            for label,value in doc["classes"].items():
                ratio=int((ph[good]==value).sum())/valid if enough else None
                if ratio!=old[label]:
                    raise ValueError(f"Regional fraction differs: {region}/{label}")
                entries[label]=ratio
            checks[region]={"sample_count":len(cells),"valid_count":valid,"fractions":entries}
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    folder=args.output
    folder.mkdir(parents=True,exist_ok=True)
    doc=json.loads(args.manifest.read_bytes())
    readings={x["date"]:x for x in doc["days"]}
    receipts=[]
    for day,lag in SAMPLES:
        scan=readings[day]["scans"][lag]
        original=folder/Path(scan["key"]).name
        if not original.exists():
            with urlopen(doc["source"]+scan["key"],timeout=30) as r:
                original.write_bytes(r.read())
        checks=verify(original,scan,doc)
        receipts.append({"date":day,"lag":lag,"sha256":scan["sha256"],"source":doc["source"]+scan["key"],
                         "created":scan["created"],"regions":checks})
    points=sum(r["sample_count"] for x in receipts for r in x["regions"].values())
    (folder/"checks.json").write_text(json.dumps({"originals":len(receipts),"checked_points":points,
                                                 "receipts":receipts},indent=2)+"\n")
    print(f"{len(receipts)} originals with 18 region checks and {points} sampling points match")
if __name__=="__main__":
    main()
