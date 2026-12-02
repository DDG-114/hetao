"""Cross-check Utah HRRRv3 front predictors against independent NOAA native GRIB messages."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import eccodes as ec
import numpy as np

from .hrrr_front import SITES, VARIABLES
from open_solar.irradiance import ARCHIVE, fetch

SAMPLES = (("20180815", 21), ("20190918", 21), ("20190918", 23), ("20191015", 21))


def native_indices(metadata, root):
    desired = {}
    for name, (latitude, longitude) in SITES.items():
        expected = metadata["grid"][name]
        nearest = ec.codes_grib_find_nearest(root, latitude, longitude+360)[0]
        y, x = divmod(int(nearest["index"]), 1799)
        if (x, y) != (expected["i"], expected["j"]):
            raise ValueError(f"Native NOAA nearest grid disagrees at {name}")
        desired[name] = [(y+j)*1799+x+i for j in range(-2,3) for i in range(-2,3)]
    return np.array(list(desired.values()))


def verify(folder, output):
    metadata = json.loads((folder/"source.json").read_text())
    if metadata["sha256"] != sha256((folder/"stanford_hrrr_front.npz").read_bytes()).hexdigest():
        raise ValueError("Source has changed since retrieval")
    with np.load(folder/"stanford_hrrr_front.npz") as f:
        values = f["weather"]
        times = f["cycle"]
    receipt = []
    for day, lead in SAMPLES:
        number = int(datetime.strptime(day,"%Y%m%d").replace(tzinfo=timezone.utc).timestamp())
        position = int(np.searchsorted(times, number))
        if times[position] != number:
            raise ValueError("Archive is missing a registered independent check cycle")
        url = f"{ARCHIVE}/hrrr.{day}/conus/hrrr.t00z.wrfsfcf{lead:02d}.grib2"
        index = fetch(url+".idx").decode("ascii").splitlines()
        labels = (f":APCP:surface:{lead-1}-{lead} hour acc fcst:",
                  ":REFC:entire atmosphere:", ":MCDC:middle cloud layer:",
                  ":HCDC:high cloud layer:", ":DPT:2 m above ground:")
        for k, (name, settings) in enumerate(VARIABLES.items()):
            _, _, low, high, threshold, _ = settings
            matches = [i for i,v in enumerate(index) if labels[k] in v]
            if len(matches) != 1 or matches[0] + 1 >= len(index):
                raise ValueError("Native NOAA index does not identify exactly one message")
            pos = matches[0]
            offsets = tuple(int(index[i].split(":")[1]) for i in (pos, pos+1))
            native = fetch(url, offsets)
            if len(native)!=offsets[1]-offsets[0] or native[:4]!=b"GRIB" or native[-4:]!=b"7777":
                raise ValueError("Incomplete NOAA GRIB message")
            msg = ec.codes_new_from_message(native)
            try:
                clock = tuple(ec.codes_get(msg,key) for key in ("dataDate","dataTime","startStep","endStep","stepUnits",
                              "stepType","Nx","Ny","iScansNegatively","jScansPositively",
                              "jPointsAreConsecutive","alternativeRowScanning"))
                expected = (int(day),0,lead-1 if k==0 else lead,lead,1,"accum" if k==0 else "instant",1799,1059,0,1,0,0)
                if clock != expected:
                    raise ValueError(f"Unexpected native forecast metadata for {day} F{lead} {name}: {clock}")
                pixels = native_indices(metadata,msg)
                original = np.asarray(ec.codes_get_elements(msg,"values",pixels.ravel().tolist())).reshape(pixels.shape)
                units = ec.codes_get(msg,"units")
            finally:
                ec.codes_release(msg)
            quantized = original.astype(np.float16).astype(np.float32)
            quantized[(quantized<low)|(quantized>high)] = np.nan
            ref = []
            for row in quantized:
                good = row[np.isfinite(row)]
                ref.append([row[12], float(np.mean(good)) if len(good)>=15 else np.nan,
                            float(np.mean(good >= threshold)) if len(good)>=15 else np.nan])
            compare = values[position,lead-1,:,k,:]
            np.testing.assert_allclose(compare,ref,rtol=0,atol=5e-5,equal_nan=True)
            rec = dict(cycle=day+"T00Z", lead=lead, variable=name, picked_units=units, native_url=url,
                       byte_offsets=offsets, sha256=sha256(native).hexdigest(), pixel_count=int(pixels.size),
                       statistics_compared=int(compare.size), max_float16_rounding_error=float(np.max(abs(original-quantized))),
                       roof_and_box_verification=list(map(float,compare[0])))
            receipt.append(rec)
    output.write_text(json.dumps({"checks":receipt,"original_fields":len(receipt),
                                  "pixels_checked":sum(r["pixel_count"] for r in receipt),
                                  "stats_checked":sum(r["statistics_compared"] for r in receipt)},indent=2)+"\n")
    print(len(receipt),"original fields verified independently",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    verify(a.folder,a.output)
