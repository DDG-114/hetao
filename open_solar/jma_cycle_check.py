"""Cross-check regional fields from both JMA cycles with ECMWF ecCodes on complete GRIB files."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
import time

import eccodes as ec
import numpy as np
import requests

from . import jma, jma_cycles
from .run import file_hash, save_json

CASES = (("2013043000",12),("2013050100",42),("2013050100",84),("2013050112",54),("2014060100",78),("2014060100",90))
ADDITIONAL_CASES = (("2013043006",6),("2013050118",24),("2014060106",48),("2013050100",6))


def run(folder,four=False):
    output = folder/"verification_raw"
    output.mkdir(parents=True,exist_ok=True)
    ec.codes_grib_multi_support_on()
    checks, absent = [], []
    for ymd,lead in (ADDITIONAL_CASES if four else CASES):
        cycle = datetime.strptime(ymd,"%Y%m%d%H").replace(tzinfo=timezone.utc)
        source = folder/("additions" if four else "cycles")/(ymd+".npz")
        if not source.is_file(): raise FileNotFoundError(source)
        with np.load(source) as small:
            idx = list(small["leads"]).index(lead) if four else jma_cycles.LEADS.index(lead)
            regional,received,subset = small["weather"][idx],int(small["available"][idx]),small["hashes"][idx].item()
        url = jma.file_url(cycle,lead)
        if received<0:
            status = requests.head(url,timeout=(20,60),allow_redirects=True).status_code
            if status!=404 or not np.isnan(regional).all() or subset!="":
                raise ValueError("The source's missing file and the regional archive disagree")
            absent.append({"cycle_utc":ymd,"lead":lead,"url":url,"http_status":status})
            continue
        path = output/f"{ymd}_f{lead:03d}.grib2"
        for attempt in range(5):
            try:
                response = requests.get(url,timeout=(20,90))
                response.raise_for_status()
                if response.status_code!=200:raise ValueError("Expected a complete original forecast")
                break
            except requests.RequestException:
                if attempt==4:raise
                time.sleep(3*2**attempt)
        if int(parsedate_to_datetime(response.headers["Last-Modified"]).timestamp())!=received:
            raise ValueError("Complete original and byte-range archive publication times differ")
        path.write_bytes(response.content)
        if path.stat().st_size!=int.from_bytes(response.content[8:16],"big"):
            raise ValueError("Incomplete original GRIB message")
        matrix = {}
        with path.open("rb") as stream:
            while True:
                handle = ec.codes_grib_new_from_file(stream)
                if handle is None:break
                try:
                    param = (ec.codes_get_long(handle,"parameterCategory"),ec.codes_get_long(handle,"parameterNumber"))
                    if param not in jma.PARAMS:continue
                    if (ec.codes_get_long(handle,"dataDate")!=int(ymd[:8])
                            or ec.codes_get_long(handle,"dataTime")!=int(ymd[8:])*100
                            or ec.codes_get_long(handle,"endStep")!=lead):
                        raise ValueError("Forecast cycle or lead in original message differs")
                    j = jma.PARAMS.index(param)
                    level_type = ec.codes_get_long(handle,"typeOfFirstFixedSurface")
                    level = ec.codes_get_long(handle,"scaledValueOfFirstFixedSurface")
                    if j<4 and (level_type!=103 or level!=(10 if j<2 else 2)):continue
                    if j>=4 and level_type!=1:continue
                    if param in matrix:raise ValueError("Ambiguous source GRIB field")
                    lat = ec.codes_get_array(handle,"latitudes")[jma.CELLS]
                    lon = ec.codes_get_array(handle,"longitudes")[jma.CELLS]
                    np.testing.assert_allclose(lat,jma.LAT.ravel(),rtol=0,atol=1e-6)
                    np.testing.assert_allclose(lon,jma.LON.ravel(),rtol=0,atol=1e-6)
                    matrix[param] = ec.codes_get_values(handle)[jma.CELLS]
                finally:
                    ec.codes_release(handle)
        decoded = np.column_stack([matrix[p] for p in jma.PARAMS])
        difference = np.abs(decoded-regional)
        if np.max(difference)>3.2e-5:raise ValueError("Independent GRIB and extracted regional forecasts disagree")
        checks.append({"cycle_utc":ymd,"lead":lead,"url":url,"grid_cells":len(regional),"fields":len(jma.NAMES),
                       "max_abs_difference":float(difference.max()),"original_sha256":file_hash(path),
                       "range_sha256":subset,"archive_publication_utc":datetime.fromtimestamp(received,timezone.utc).isoformat()})
        print(ymd,lead,checks[-1]["max_abs_difference"],flush=True)
    save_json(folder/"decoder_check.json",{"library":"ecCodes","checks":checks,"absent":absent,"variables":jma.NAMES})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--four",action="store_true",help="Check the extra 06/18 cycles and F06 inputs")
    args=p.parse_args()
    run(args.folder,args.four)
