"""Verify compact JMA forecast members using independent native ecCodes decoding."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes as ecc
import numpy as np

from .jma_eps import CELLS, LEAD_DAYS, VARIABLES
from open_solar.run import file_hash, save_json


def native_check(day, compact, originals, report):
    stamp = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    with np.load(compact) as image:
        if int(image["edition"]) != int((stamp+timedelta(hours=12)).timestamp()):
            raise ValueError("Compact edition doesn't correspond to the original day")
        values = image["data"]
        urls = image["urls"].tolist()
        times = image["available"].tolist()
    groups = [int((stamp+timedelta(days=offset)).strftime("%Y%m%d")) for offset in (-1,0)]
    ecc.codes_grib_multi_support_on()
    result = {}
    for offset,(key,(name,*_)) in enumerate(VARIABLES.items()):
        original = originals/(name+".full.grib2")
        count = 0
        found = np.full_like(values[offset],np.nan)
        with original.open("rb") as stream:
            while (msg:=ecc.codes_grib_new_from_file(stream)) is not None:
                try:
                    start = int(ecc.codes_get(msg,"dataDate"))
                    i = groups.index(start)
                    step = int(ecc.codes_get(msg,"forecastTime"))
                    number = int(ecc.codes_get(msg,"perturbationNumber"))
                    kind = int(ecc.codes_get(msg,"typeOfEnsembleForecast"))
                    if step >= LEAD_DAYS:
                        continue
                    stop = datetime.strptime(str(start),"%Y%m%d")+timedelta(days=step)
                    if (int(ecc.codes_get(msg,"validityDate"))!=int(stop.strftime("%Y%m%d")) or
                        int(ecc.codes_get(msg,"dataTime"))!=0 or int(ecc.codes_get(msg,"validityTime"))!=0 or
                        int(ecc.codes_get(msg,"productDefinitionTemplateNumber"))!=11):
                        raise ValueError("Independent native EPS effective day differs from the stored member")
                    member = 0 if kind==1 else 2*(number-12*i)-(kind==3)
                    if np.isfinite(found[i,step,member]).any():
                        raise ValueError("Independent decoder returned duplicate EPS members")
                    found[i,step,member] = ecc.codes_get_elements(msg,"values",CELLS.tolist())
                    count += 1
                finally:
                    ecc.codes_release(msg)
        if not np.array_equal(found,values[offset],equal_nan=True):
            raise ValueError(f"Independent original EPS numeric verification failed: {key}")
        result[key] = {"file":original.name,"full_grib_sha256":file_hash(original),
            "url":urls[offset],"original_last_modified_utc_epoch":times[offset],"members_and_steps_verified":count,
            "gridcells_per_member":len(CELLS),"value_max_abs_difference":0.0}
    save_json(report,{"decoder":"ecCodes","edition_date":day,"tested_calendar_member_values":sum(
        item["members_and_steps_verified"]*item["gridcells_per_member"] for item in result.values()),
        "native_grib_end_time_matches":True,"fields":result})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition",required=True)
    for key in ("compact","originals","report"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    native_check(args.edition,args.compact,args.originals,args.report)
