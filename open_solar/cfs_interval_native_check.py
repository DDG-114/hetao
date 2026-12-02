"""Verify CFSv2 original flux metadata and archived spatial values."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import eccodes as ec
import numpy as np
import requests

from .run import file_hash

DEST = Path(sys.argv[1])
ARCHIVE = Path(sys.argv[2])
DEST.mkdir(parents=True, exist_ok=True)
with np.load(ARCHIVE, allow_pickle=False) as compact:
    days, leads, coords = compact["cycle"], compact["leads"], np.column_stack([compact["lat"], compact["lon"]])
    fields = compact["weather"]

def verify(job):
    day, lead = job
    cycle = datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    target = cycle + timedelta(hours=lead)
    cycle_key = cycle.strftime('%Y%m%d%H')
    head = "https://www.ncei.noaa.gov/oa/prod-cfs-operational-forecast/6-hourly-flux"
    name = f"flxf{target:%Y%m%d%H}.01.{cycle_key}.grb2"
    url = f"{head}/{cycle:%Y/%Y%m/%Y%m%d}/{cycle_key}/{name}"
    local = DEST / name
    if local.is_file():
        payload=local.read_bytes()
    else:
        response = requests.get(url, timeout=(12,45))
        response.raise_for_status()
        payload = response.content
        if len(payload) != int(response.headers.get("Content-Length", len(payload))):
            raise ValueError("Original FLX response size disagrees with header")
        local.write_bytes(payload)
    if not payload.endswith(b"7777"):
        raise ValueError("Original FLX response is incomplete")
    seen = {}
    with local.open("rb") as raw:
        while (key := ec.codes_grib_new_from_file(raw)) is not None:
            try:
                label = ec.codes_get(key, "shortName")
                if label not in {"sdswrf", "csdsf"} or ec.codes_get(key,"typeOfLevel") != "surface":
                    continue
                if label in seen:
                    raise ValueError("Unexpected duplicate official shortwave fields")
                attributes = {k:(ec.codes_get(key,k) if ec.codes_is_defined(key,k) else None) for k in
                    ("dataDate","dataTime","validityDate","validityTime","startStep","endStep","stepType",
                     "productDefinitionTemplateNumber","typeOfStatisticalProcessing","lengthOfTimeRange")}
                ids=np.array([ec.codes_grib_find_nearest(key,y,x,npoints=1)[0]["index"] for y,x in coords])
                exact=np.array(ec.codes_get_elements(key,"values",ids.tolist()))
                i=np.searchsorted(days, int(cycle.timestamp()))
                j=np.searchsorted(leads, lead)
                value=fields[i,j,:,int(label=="csdsf")]
                if days[i] != int(cycle.timestamp()) or leads[j]!=lead:
                    raise ValueError("Original and compact cycle or lead differ")
                attributes["verified_grid_cells"] = len(exact)
                attributes["maximum_cache_delta_wm2"] = float(np.max(abs(exact-value)))
                attributes["example_wm2"] = float(exact[0])
                if attributes["maximum_cache_delta_wm2"] > .00013:
                    raise ValueError("CFS native and time-series values differ")
                seen[label]=attributes
            finally:
                ec.codes_release(key)
    if set(seen) != {"sdswrf","csdsf"}:
        raise ValueError("Unavailable original fields")
    return {"cycle_utc": cycle.isoformat(), "lead_hours": lead, "archive": url,
            "file_bytes": len(payload), "original_sha256": sha256(payload).hexdigest(), "fields": seen}

candidates = [(day,lead) for day in ("2012-04-01T00:00","2012-06-14T06:00","2012-10-07T12:00",
                                      "2013-04-01T00:00") for lead in (6,12,24,36)]
with ThreadPoolExecutor(8) as pool:
    results = list(pool.map(verify,candidates))
out = {"compact_sha256": file_hash(ARCHIVE), "files": results}
(DEST/"native_interval_clocks.json").write_text(json.dumps(out,indent=2)+"\n")
for item in results:
    print(item["cycle_utc"],item["lead_hours"],[
        (name,values["stepType"],values["startStep"],values["endStep"],values["lengthOfTimeRange"],values["maximum_cache_delta_wm2"])
        for name,values in item["fields"].items()],flush=True)
