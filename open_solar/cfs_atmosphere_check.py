"""Check compact thermal forecasts against checksummed original multivariable products."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import eccodes as ec
import numpy as np
import pandas as pd

from .cfs_atmosphere import FIELDS
from .run import file_hash, save_json


def verify(raw_folder, known, archive):
    samples = json.loads(known.read_text())["files"]
    parameters = {item[1]: (i, item[2], item[3]) for i, item in enumerate(FIELDS)}
    compared = []
    with np.load(archive, allow_pickle=False) as source:
        weather = source["weather"]
        region = list(zip(source["lat"], source["lon"]))
        row_map = {value:i for i,value in enumerate(source["cycle"])}
        leads = {value:i for i,value in enumerate(source["leads"])}
        for record in samples:
            filename = raw_folder / record["archive"].rsplit("/",1)[1]
            if file_hash(filename) != record["original_sha256"]:
                raise ValueError(f"Original NOAA forecast changed: {filename.name}")
            stamp = pd.Timestamp(record["cycle_utc"])
            hour = record["lead_hours"]
            valid = stamp + pd.Timedelta(hours=hour)
            row, lead = row_map[int(stamp.timestamp())], leads[hour]
            checks = {}
            indices = None
            with filename.open("rb") as handle:
                while (message := ec.codes_grib_new_from_file(handle)) is not None:
                    try:
                        key = ec.codes_get(message,"shortName")
                        if key not in parameters:
                            continue
                        index, units, level = parameters[key]
                        attrs = ("units","typeOfLevel","dataDate","dataTime","validityDate","validityTime",
                                 "stepType","startStep","endStep")
                        expected = (units,level,int(stamp.strftime("%Y%m%d")),stamp.hour*100,
                                    int(valid.strftime("%Y%m%d")),valid.hour*100,"instant",hour,hour)
                        if tuple(ec.codes_get(message,k) for k in attrs) != expected or key in checks:
                            raise ValueError(f"Original native type, cycle or target is inconsistent for {key}")
                        raw = dict(zip(zip(ec.codes_get_array(message,"latitudes").astype(np.float32),
                                           (ec.codes_get_array(message,"longitudes")%360).astype(np.float32)),
                                       range(ec.codes_get(message,"numberOfPoints"))))
                        points = [raw[point] for point in region]
                        if indices is not None and points != indices:
                            raise ValueError("Inconsistent native coordinate order for the three fields")
                        indices = points
                        values = np.asarray(ec.codes_get_elements(message,"values",points),dtype=float)
                        difference = np.abs(values - weather[row,lead,:,index])
                        if not np.isfinite(difference).all() or difference.max() > .001:
                            raise ValueError(f"Original NOAA and compact regional values differ for {key}")
                        checks[key] = {"cells":len(points),"max_abs_difference":float(difference.max()),
                                       "original_units":units,"original_level":level}
                    finally:
                        ec.codes_release(message)
            if checks.keys() != parameters.keys():
                raise ValueError(f"Original NOAA product did not contain all thermal observations: {filename.name}")
            compared.append({"filename":filename.name,"sha256":record["original_sha256"],
                             "cycle_utc":stamp.isoformat(),"lead_hours":hour,"fields":checks})
    values = [field for item in compared for field in item["fields"].values()]
    return {"compact_sha256":file_hash(archive),"monthly_native_proof_sha256":file_hash(known),
            "compared_cells":sum(field["cells"] for field in values),
            "max_abs_difference":max(field["max_abs_difference"] for field in values),"files":compared}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-folder",type=Path,required=True)
    parser.add_argument("--native-clock-proof",type=Path,required=True)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    save_json(args.output, verify(args.raw_folder,args.native_clock_proof,args.archive))
