"""Measure the native sampling of every power file in the original GEFCom2014 Solar V2 ZIP."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile


@lru_cache(maxsize=48000)
def timestamp(value):
    return datetime.strptime(value,"%Y%m%d %H:%M")


def inspect(file):
    observed=defaultdict(set)
    files=[]
    archive_hash=sha256(file.read_bytes()).hexdigest()
    with ZipFile(file) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".csv"):
                continue
            with archive.open(name) as f:
                reader=csv.DictReader(io.TextIOWrapper(f,encoding="utf-8-sig"))
                if "POWER" not in reader.fieldnames:
                    continue
                counts,minutes=Counter(),Counter()
                for row in reader:
                    counts["rows"]+=1
                    if not row["POWER"].strip() or not math.isfinite(float(row["POWER"])):
                        continue
                    zone=int(row["ZONEID"])
                    stamp=timestamp(row["TIMESTAMP"])
                    observed[zone].add(stamp)
                    minutes[stamp.minute]+=1
                    counts["with_observed_power"]+=1
            files.append({"member":name,**counts,"minutes_with_observed_power":sorted(minutes)})
    # The final task's predictor CSV also repeats historical POWER beside the weather.
    expected={f"Solar/Task {i}/train{i}.csv" for i in range(1,16)}|{
        "Solar/Solution to Task 15/Solution to Task 15.csv","Solar/Task 15/predictors15.csv"}
    if {d["member"] for d in files}!=expected or set(observed)!={1,2,3}:
        raise ValueError("The original published power inventory differs")
    unique={}
    for zone,dates in sorted(observed.items()):
        ordered=sorted(dates)
        delta=Counter(int((b-a).total_seconds()/60) for a,b in zip(ordered,ordered[1:]))
        unique[zone]={"unique_observed_interval_ends":len(ordered),"first_hour_end":ordered[0].isoformat(),
            "last_hour_end":ordered[-1].isoformat(),"minutes_in_hour":sorted({s.minute for s in ordered}),
            "spacing_minutes_histogram":dict(sorted(delta.items()))}
    return {"archive_name":file.name,"archive_sha256":archive_hash,
        "power_files":len(files),"native_interval_minutes":min(min(d["spacing_minutes_histogram"]) for d in unique.values()),
        "zones":unique,"members":files,"source":"https://doi.org/10.1016/j.ijforecast.2016.02.001"}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_text(json.dumps(inspect(args.archive),indent=2,ensure_ascii=False)+"\n")
