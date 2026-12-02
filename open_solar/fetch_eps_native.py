"""Download complete official fields for independent check on sampled EPS dates."""
from __future__ import annotations

import argparse
from datetime import date
from email.utils import parsedate_to_datetime
from pathlib import Path
import json

import numpy as np
import requests

from .check_eps_native import native_check
from .jma_eps import NAMES, VARIABLES, day_cache
from open_solar.run import save_json


def main(output, compact, samples):
    receipts = []
    for stamp in samples:
        packed = day_cache((stamp,compact))
        with np.load(packed) as data:
            urls,times = data["urls"].tolist(),data["available"].tolist()
        if min(times)<0:
            raise ValueError(f"Incomplete point ensemble data on {stamp}")
        originals = output / stamp.isoformat()
        originals.mkdir(parents=True,exist_ok=True)
        for key,url,modified in zip(NAMES,urls,times):
            native = originals / (VARIABLES[key][0]+".full.grib2")
            if native.exists():
                continue
            temp = native.with_suffix(".part")
            with requests.get(url,stream=True,timeout=(8,45)) as response:
                response.raise_for_status()
                if int(parsedate_to_datetime(response.headers["Last-Modified"]).timestamp())!=modified:
                    raise ValueError("Native sample differs from compact version at source")
                with temp.open("wb") as fp:
                    for block in response.iter_content(chunk_size=1_048_576):
                        fp.write(block)
                if temp.stat().st_size!=int(response.headers["Content-Length"]):
                    raise ValueError("Original sampled file was not fully received")
            temp.replace(native)
        report = output / (stamp.isoformat()+".json")
        native_check(stamp.isoformat(),packed,originals,report)
        receipts.append(json.loads(report.read_text()))
    save_json(output/"native_checks.json",{"reports":receipts,"sample_dates":len(receipts),
        "tested_calendar_member_values":sum(item["tested_calendar_member_values"] for item in receipts)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--compact",type=Path,required=True)
    p.add_argument("dates",type=date.fromisoformat,nargs="+")
    a=p.parse_args()
    main(a.output,a.compact,a.dates)
