"""Extract preissue NOAA GOES-17 Cloud Top Phase fractions at fixed Stanford regions."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np

from . import goes_cloud as abi

PRODUCT = "ABI-L2-ACTPC"
CUTOFFS = (45, 165)
CLASSES = {"clear": 0, "liquid": 1, "supercooled": 2, "mixed": 3, "ice": 4, "unknown": 5}
FIRST = date(2019, 5, 6)
LAST = date(2019, 12, 31)
MIN_QUALITY = 0.8

BUCKET = abi.BUCKET.format(platform=17)


def parse(raw, key, issue, earliest, cutoff):
    with h5py.File(io.BytesIO(raw), "r") as image:
        if abi.attribute(image, "platform_ID") != b"G17":
            raise ValueError(f"Platform mismatch: {key}")
        if abi.attribute(image, "dataset_name").decode() != key.rsplit("/", 1)[-1]:
            raise ValueError(f"File metadata does not match object key: {key}")
        stamps = tuple(abi.iso(abi.attribute(image, k)) for k in
                       ("time_coverage_start", "time_coverage_end", "date_created"))
        if stamps != abi.parse_key(key) or not (stamps[0] <= stamps[1] <= stamps[2] < issue):
            raise ValueError(f"Native time metadata does not agree: {key}")
        if not earliest <= stamps[2] <= cutoff:
            raise ValueError(f"File not in declared eligibility window: {key}")
        geometry = image["goes_imager_projection"]
        h, a, b, lon, sweep = [abi.attribute(geometry, name) for name in
                               ("perspective_point_height", "semi_major_axis", "semi_minor_axis",
                                "longitude_of_projection_origin", "sweep_angle_axis")]
        if not -140 <= lon <= -130:
            raise ValueError(f"GOES17 did not use West projection: {key}")
        sites = abi.projected_indices(tuple(abi.axis(image, "x")), tuple(abi.axis(image, "y")),
                                      (h, a, b, lon, sweep.decode()))
        phase, flags = image["Phase"], image["DQF"]
        codes = np.asarray(phase.attrs["flag_values"]).tolist()
        meanings = abi.attribute(phase, "flag_meanings").decode()
        if codes != list(CLASSES.values()) or meanings != "clear_sky liquid_water super_cooled_liquid_water mixed_phase ice unknown":
            raise ValueError(f"Unexpected GOES phase code table: {key}")
        native_fill = int(abi.attribute(phase, "_FillValue"))
        quality_fill = int(abi.attribute(flags, "_FillValue"))
        row = dict(key=key, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                   scan_start=stamps[0].isoformat(), scan_end=stamps[1].isoformat(),
                   created=stamps[2].isoformat(), nadir_longitude=float(lon), phase_fill=native_fill,
                   dqf_fill=quality_fill)
        for name, (y,x) in sites.items():
            y0,y1,x0,x1 = y.min(), y.max()+1, x.min(), x.max()+1
            values = phase[y0:y1,x0:x1][y-y0,x-x0]
            quality = flags[y0:y1,x0:x1][y-y0,x-x0]
            good = (quality == 0) & np.isin(values, codes)
            passed = int(good.sum())
            native_counts = {f"phase_{int(k)}": int(v) for k,v in zip(*np.unique(values,return_counts=True))}
            native_quality_counts = {f"dqf_{int(k)}":int(v) for k,v in zip(*np.unique(quality,return_counts=True))}
            sample_count = len(values)
            accepted = passed/sample_count >= MIN_QUALITY
            row[name] = {label: (float(np.mean(values[good] == k)) if accepted else None)
                         for label,k in CLASSES.items()}
            row[name].update(valid_count=passed,sample_count=sample_count, quality_accepted=accepted,
                             phase_counts=native_counts,dqf_counts=native_quality_counts)
        return row


def observe(day, cache):
    issue = abi.issue_for(day)
    path = cache / f"{day.isoformat()}.json"
    if path.is_file():
        x = json.loads(path.read_bytes())
        if x["issue"] != issue.isoformat() or x["extractor_sha256"] != VERSION:
            raise ValueError(f"Unexpected cache version or issue: {path}")
        return x
    hours, chosen = {}, {}
    for lag in CUTOFFS:
        cutoff = issue - timedelta(minutes=lag)
        earliest = cutoff - timedelta(hours=1)
        top = cutoff.replace(minute=0)
        candidates = {}
        for count in range(2):
            hour = top - timedelta(hours=count)
            if hour not in hours:
                hours[hour] = abi.list_hour(hour,platform=17,product=PRODUCT)
            candidates.update({k:v for k,v in hours[hour].items() if earliest <= abi.parse_key(k)[2] <= cutoff})
        if not candidates:
            chosen[str(lag)] = None
            continue
        key = max(candidates, key=lambda k: abi.parse_key(k)[2])
        data = abi.request(BUCKET+key)
        if len(data) != candidates[key]:
            raise ValueError(f"Object length differs from legacy NOAA listing: {key}")
        chosen[str(lag)] = parse(data, key, issue, earliest, cutoff)
    record = dict(date=day.isoformat(),issue=issue.isoformat(),extractor_sha256=VERSION,scans=chosen)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, separators=(",",":"))+"\n")
    tmp.replace(path)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=24)
    p.add_argument("--start",type=date.fromisoformat,default=FIRST)
    p.add_argument("--stop",type=date.fromisoformat,default=LAST)
    options = p.parse_args()
    if not FIRST <= options.start <= options.stop <= LAST:
        p.error(f"Requested dates must fit the registered {FIRST} to {LAST} interval")
    cache = options.output / "days"
    cache.mkdir(parents=True,exist_ok=True)
    clocks = [options.start+timedelta(days=i) for i in range((options.stop-options.start).days+1)]
    records = []
    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        for record in pool.map(lambda day:observe(day,cache),clocks):
            records.append(record)
            if len(records)%30==0:
                print(f"{len(records)}/{len(clocks)}",flush=True)
    raw_path = options.output/"stanford_goes17_phase_daily.json"
    doc = {"source":BUCKET,"product":PRODUCT,"regions":abi.REGIONS,"lags_minutes":CUTOFFS,
           "classes":CLASSES,"minimum_valid_fraction":MIN_QUALITY,"days":records}
    raw_path.write_text(json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n")
    receipt = {"path":raw_path.name,"sha256":hashlib.sha256(raw_path.read_bytes()).hexdigest(),
               "start_target_date":options.start.isoformat(),"end_target_date":options.stop.isoformat(),"days":len(records),
               "completely_valid_days":sum(all(row['scans'][str(lag)] is not None and
                                               all(row['scans'][str(lag)][reg]['quality_accepted'] for reg in abi.REGIONS)
                                               for lag in CUTOFFS) for row in records),
               "per_lag":{}}
    for lag in CUTOFFS:
        present = [r["scans"][str(lag)] for r in records if r["scans"][str(lag)] is not None]
        receipt["per_lag"][str(lag)] = {"original_files":len(present),
             "region_valid_counts":{reg:sum(x[reg]["quality_accepted"] for x in present) for reg in abi.REGIONS}}
    (options.output/"source.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2),flush=True)


VERSION = hashlib.sha256(Path(__file__).read_bytes()+Path(abi.__file__).read_bytes()).hexdigest()
if __name__ == "__main__":
    main()
