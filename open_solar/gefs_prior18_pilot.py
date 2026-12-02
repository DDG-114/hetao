"""Check original NOAA GEFS forecast issuance, field semantics, and availability at Stanford."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import itertools
import argparse
import json
from pathlib import Path
from threading import local
from zoneinfo import ZoneInfo

import eccodes as ec
import requests

SOURCE = "https://noaa-gefs-pds.s3.amazonaws.com/"
DATES = ("20180803","20180815","20190515","20190815","20190918","20191015")
LEADS = (18,24,30,36)
MEMBERS = ("c00","p01","p08","p15")
SITES = ((37.427,-122.174),(38.5,-124.5),(40.0,-125.0))
HTTP = local()


def get(url, **parameters):
    if not hasattr(HTTP,"client"):
        HTTP.client = requests.Session()
    for attempt in range(3):
        try:
            r = HTTP.client.get(url, timeout=(10,18), **parameters)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt==2: raise


def read(task):
    day, lead, member = task
    target = datetime.strptime(day, "%Y%m%d").date()
    issue = datetime.combine(target-timedelta(days=1),time(23,45),ZoneInfo("America/Los_Angeles"))
    previous = (target-timedelta(days=1)).strftime("%Y%m%d")
    endpoint = f"{SOURCE}gefs.{previous}/18/pgrb2a/ge{member}.t18z.pgrb2af{lead:02}"
    row = {"cycle":previous+"T18Z", "target_cycle":day+"T00Z", "lead":lead, "member":member, "issue_utc":issue.astimezone(timezone.utc).isoformat(),
           "endpoint":endpoint}
    response = get(endpoint+".idx")
    if response is None:
        return {**row,"status":"INDEX_ABSENT"}
    index = response.text.splitlines()
    fields = {"precipitation":"APCP:surface:", "cloud":"TCDC:entire atmosphere:",
              "shortwave":"DSWRF:surface:"}
    positions = {}
    for label, signature in fields.items():
        matches = [i for i,line in enumerate(index) if f":{signature}{lead-6}-{lead} hour " in line]
        if len(matches)!=1:
            raise ValueError(f"Wrong field count: {endpoint}, {signature}, {matches}")
        p, = matches
        positions[label] = tuple(int(index[i].split(":")[1]) for i in (p,p+1))
    first = min(r[0] for r in positions.values())
    last = max(r[1] for r in positions.values())
    response = get(endpoint, headers={"Range":f"bytes={first}-{last-1}"})
    if response is None:
        return {**row,"status":"RAW_ABSENT"}
    whole = response.content
    if response.status_code!=206 or len(whole)!=last-first:
        raise ValueError(f"Original range length was not honored: {endpoint}")
    receipt = parsedate_to_datetime(response.headers["Last-Modified"]).astimezone(timezone.utc)
    row["received_utc"] = receipt.isoformat()
    row["available_at_issue"] = receipt <= issue
    row["etag"] = response.headers["ETag"]
    records = {}
    for label, (start, stop) in positions.items():
        message = whole[start-first:stop-first]
        if message[:4]!=b"GRIB" or message[-4:]!=b"7777":
            raise ValueError("Detached native message does not have GRIB start/end")
        handle = ec.codes_new_from_message(message)
        try:
            clocks = tuple(ec.codes_get(handle,k) for k in ("dataDate","dataTime","startStep","endStep","stepUnits","stepType"))
            if clocks != (int(previous),1800,lead-6,lead,1,"accum" if label=="precipitation" else "avg"):
                raise ValueError(f"Wrong valid window {endpoint} {label} {clocks}")
            samples = []
            for lat, lon in SITES:
                point = ec.codes_grib_find_nearest(handle,lat,(lon+360)%360)[0]
                samples.append([float(point[k]) for k in ("lat","lon","value")])
            records[label] = {"grib_key":ec.codes_get(handle,"shortName"), "units":ec.codes_get(handle,"units"),
                              "nx":ec.codes_get(handle,"Ni"), "ny":ec.codes_get(handle,"Nj"),
                              "byte_offsets":[start,stop],"sha256":sha256(message).hexdigest(),
                              "values":samples}
        finally:
            ec.codes_release(handle)
    return {**row,"status":"OK", "fields":records}


def run(path):
    with ThreadPoolExecutor(max_workers=14) as ex:
        rows=list(ex.map(read,itertools.product(DATES,LEADS,MEMBERS)))
    receipt={"source":SOURCE, "sample_sites":SITES, "leads":LEADS, "members":MEMBERS,
             "dates":DATES, "rows":rows}
    path.write_text(json.dumps(receipt,indent=2)+"\n")
    print("records",len(rows),"ok",sum(r["status"]=="OK" for r in rows),
          "available",sum(r.get("available_at_issue",False) for r in rows),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
