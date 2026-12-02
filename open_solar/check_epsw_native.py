"""Independently decode selected EPSW regional slices from full native GRIB samples."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import eccodes as ecc
import numpy as np
import requests

from .jma_epsw import CELLS
from open_solar.run import file_hash, save_json


def complete(url, expected_mtime, output):
    if output.is_file():
        return
    temp=output.with_suffix(".part")
    with requests.get(url,timeout=(8,90),stream=True) as r:
        r.raise_for_status()
        if int(parsedate_to_datetime(r.headers["Last-Modified"]).timestamp())!=expected_mtime:
            raise ValueError("Original EPSW sample revision no longer matches transferred range")
        with temp.open("wb") as file:
            for block in r.iter_content(chunk_size=1_048_576):
                file.write(block)
        if temp.stat().st_size!=int(r.headers["Content-Length"]):
            raise ValueError("Incomplete native GRIB sample")
    temp.replace(output)


def sample(cycle, source, output):
    stamp = datetime.fromisoformat(cycle).replace(tzinfo=timezone.utc)
    date_string = stamp.date().isoformat()
    with np.load(source/"days"/(date_string+".npz")) as data:
        index = np.flatnonzero(data["cycle"]==int(stamp.timestamp()))
        if len(index)!=1:
            raise ValueError("Expected the specifically sampled original EPSW cycle")
        where=index[0]
        reference=data["weather"][where]
        selected = {tuple(pair):i for i,pair in enumerate(data["member_ids"][where].tolist())}
        total=int(data["total_members"][where])
        file=output/(stamp.strftime("%Y%m%d%H")+".grib2")
        complete(str(data["url"][where]),int(data["mtime"][where]),file)
    native=np.full_like(reference,np.nan)
    with file.open("rb") as data:
        ecc.codes_grib_multi_support_on()
        while (msg:=ecc.codes_grib_new_from_file(data)) is not None:
            try:
                pair=(ecc.codes_get(msg,"parameterCategory"),ecc.codes_get(msg,"parameterNumber"))
                if pair not in ((6,1),(1,8)):
                    continue
                member=(ecc.codes_get(msg,"typeOfEnsembleForecast"),ecc.codes_get(msg,"perturbationNumber"))
                if member not in selected:
                    continue
                code = 0 if pair==(6,1) else 1
                end = int(ecc.codes_get(msg,"endStep"))
                if end>96:
                    continue
                if end%12 or int(ecc.codes_get(msg,"numberOfForecastsInEnsemble")) != total:
                    raise ValueError("Original EPSW grid disagrees on ensemble count or lead")
                slot=selected[member]
                if np.isfinite(native[code,end//12,slot]).any():
                    raise ValueError("Found duplicate native weather variable for sampled lead")
                native[code,end//12,slot]=ecc.codes_get_elements(msg,"values",CELLS.tolist())
            finally:
                ecc.codes_release(msg)
    if not np.array_equal(native,reference,equal_nan=True):
        raise ValueError("Independent whole GRIB library decoding differs from EPSW ranged regional slices")
    return {"cycle_utc":stamp.isoformat(),"original_full_sha256":file_hash(file),
            "native_members":total,"independent_values_verified":int(np.isfinite(native).sum()),"maximum_abs_difference":0.0}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("samples",nargs="+")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    proofs=[sample(item,a.source,a.output) for item in a.samples]
    save_json(a.output/"native_checks.json",{"decoder":"ecCodes","samples":proofs,
        "verified_values":sum(item["independent_values_verified"] for item in proofs)})
