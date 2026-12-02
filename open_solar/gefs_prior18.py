"""Retrieve Stanford GEFS forecasts from the 18 UTC cycle preceding the target UTC date."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import itertools
import json
from pathlib import Path
from threading import local
from time import sleep
from zoneinfo import ZoneInfo

import eccodes as ec
import numpy as np
import requests

SOURCE = "https://noaa-gefs-pds.s3.amazonaws.com/"
LOCAL_TIME = ZoneInfo("America/Los_Angeles")
LEADS = (18, 24, 30, 36)
TARGET_LEADS = (12, 18, 24, 30)
MEMBERS = ("c00", "p01", "p08", "p15")
SITES = {"roof": (37.427, -122.174), "west_offshore": (38.5, -124.5), "northwest": (40.0, -125.0)}
FIELDS = {
    "precipitation": ("APCP:surface:", "tp", "kg m**-2", "accum", 0, 500),
    "cloud": ("TCDC:entire atmosphere:", "tcc", "%", "avg", 0, 100),
    "shortwave": ("DSWRF:surface:", "sdswrf", "W m**-2", "avg", 0, 1600),
}
STATUS = ("available", "index_absent", "raw_absent", "after_issue")
HTTP = local()


def get(url: str, **kwargs):
    if not hasattr(HTTP, "service"):
        HTTP.service = requests.Session()
    for attempt in range(4):
        try:
            r = HTTP.service.get(url, timeout=(10, 35), **kwargs)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt==3:
                raise
            sleep(1+attempt)


def issues(day):
    return datetime.combine(day-timedelta(days=1), time(23,45), LOCAL_TIME).astimezone(timezone.utc)


def select(index, lead):
    result = {}
    for name, (text, _, _, _, _, _) in FIELDS.items():
        candidates = [i for i, line in enumerate(index) if f":{text}{lead-6}-{lead} hour " in line]
        if len(candidates) != 1 or candidates[0]+1 >= len(index):
            raise ValueError(f"GEFS index does not have exactly one six-hour {name} field")
        p = candidates[0]
        result[name] = tuple(int(index[i].split(":")[1]) for i in (p,p+1))
    return result


def decode(message, previous, lead, name):
    if message[:4] != b"GRIB" or message[-4:] != b"7777":
        raise ValueError(f"Native GEFS message boundaries differ for {name}")
    _, key, unit, process, low, high = FIELDS[name]
    handle = ec.codes_new_from_message(message)
    try:
        fields = ("dataDate","dataTime","startStep","endStep","stepUnits","stepType","shortName","units","Ni","Nj")
        actual = tuple(ec.codes_get(handle, x) for x in fields)
        if actual != (int(previous.strftime("%Y%m%d")),1800,lead-6,lead,1,process,key,unit,360,181):
            raise ValueError(f"Native GEFS grid, units or forecast clock changed: {actual}")
        values, locations = [], []
        for la, lo in SITES.values():
            pixel = ec.codes_grib_find_nearest(handle, la, lo+360)[0]
            lat, lon, val = map(float, (pixel["lat"], pixel["lon"], pixel["value"]))
            lon = (lon+180)%360-180
            if abs(lat-la) > .7 or abs(lon-lo) > .7 or not low <= val <= high:
                raise ValueError(f"Unexpected GEFS grid location, fill value or field range: {(lat,lon,val)}")
            values.append(val)
            locations.append([lat,lon])
        return values, locations
    finally:
        ec.codes_release(handle)


def record(day, lead, member):
    previous = day-timedelta(days=1)
    initialized = datetime.combine(previous, time(18), timezone.utc)
    endpoint = f"gefs.{previous:%Y%m%d}/18/pgrb2a/ge{member}.t18z.pgrb2af{lead:02}"
    index = get(SOURCE+endpoint+".idx")
    row = {"lead":lead, "member":member, "object_path":endpoint, "received_utc":-1}
    if index is None:
        return {**row, "status":"index_absent"}
    spans = select(index.text.splitlines(), lead)
    left = min(start for start,_ in spans.values())
    right = max(stop for _,stop in spans.values())
    request = get(SOURCE+endpoint, headers={"Range":f"bytes={left}-{right-1}"})
    if request is None:
        return {**row, "status":"raw_absent"}
    if request.status_code != 206 or len(request.content) != right-left:
        raise ValueError(f"Original GEFS archive did not honor byte range for {endpoint}")
    location = request.headers.get("Content-Range","")
    if not location.startswith(f"bytes {left}-{right-1}/"):
        raise ValueError(f"Original GEFS byte range changed for {endpoint}")
    received = parsedate_to_datetime(request.headers["Last-Modified"]).astimezone(timezone.utc)
    if received < initialized:
        raise ValueError("Native object receipt predates original forecast cycle")
    row.update(received_utc=int(received.timestamp()), etag=request.headers["ETag"],
               index_sha256=sha256(index.content).hexdigest())
    if received > issues(day):
        return {**row, "status":"after_issue"}
    readings, locations, objects = {}, {}, {}
    for name, (start,stop) in spans.items():
        blob = request.content[start-left:stop-left]
        readings[name], locations[name] = decode(blob,previous,lead,name)
        objects[name] = {"start":start,"stop":stop,"sha256":sha256(blob).hexdigest()}
    return {**row,"status":"available","values":readings,"grid":locations,"messages":objects}


def forecast(day, members, dest):
    target = dest/"days"/f"{day}.json"
    issued = issues(day)
    if target.exists():
        row = json.loads(target.read_text())
        if row["script_sha256"] != CODE_HASH or row["issued"] != int(issued.timestamp()) or row["members"] != list(members):
            raise ValueError(f"Inconsistent cached original records for {day}")
        return target
    products = [record(day,h,m) for h,m in itertools.product(LEADS,members)]
    blob = dict(date=day.isoformat(), issued=int(issued.timestamp()), members=members,
                script_sha256=CODE_HASH, products=products)
    part = target.with_suffix(".part")
    part.write_text(json.dumps(blob,separators=(",",":"),allow_nan=False)+"\n")
    part.replace(target)
    return target


def prepare(first, last, members, out, jobs):
    days = [first+timedelta(days=i) for i in range((last-first).days+1)]
    (out/"days").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(jobs) as executor:
        paths = []
        for count, path in enumerate(executor.map(lambda d:forecast(d,members,out),days),1):
            paths.append(path)
            if count % 30 == 0 or count == len(days):
                print(f"{count}/{len(days)} days fetched",flush=True)
    weather = np.full((len(days),len(LEADS),len(members),len(SITES),len(FIELDS)),np.nan,np.float32)
    received = np.full(weather.shape[:3],-1,np.int64)
    statuses = np.zeros(weather.shape[:3],np.int8)
    target_cycles = [int(datetime.combine(d,time(0),timezone.utc).timestamp()) for d in days]
    cycles = [t-6*3600 for t in target_cycles]
    issued = [int(issues(d).timestamp()) for d in days]
    inventory = out/"inventory.jsonl"
    with inventory.open("w") as f:
        for i,path in enumerate(paths):
            daily = json.loads(path.read_text())
            for row in daily["products"]:
                h,m = LEADS.index(row["lead"]),members.index(row["member"])
                statuses[i,h,m] = STATUS.index(row["status"])
                received[i,h,m] = row["received_utc"]
                if row["status"] == "available":
                    weather[i,h,m] = np.asarray([row["values"][n] for n in FIELDS]).T
                f.write(json.dumps({"cycle":cycles[i],"target_cycle":target_cycles[i],"issue":issued[i],**row},separators=(",",":"))+"\n")
    valid = statuses == STATUS.index("available")
    if not np.array_equal(valid,np.isfinite(weather).all(axis=(3,4))):
        raise ValueError("Extracted valid GEFS flags and complete predictor arrays differ")
    before = (received>=0)&(received<=np.asarray(issued)[:,None,None])
    if not np.array_equal(valid,before):
        raise ValueError("Availability flags conflict with original publication times")
    path = out/"stanford_gefs_front.npz"
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part,cycle=cycles,target_cycle=target_cycles,issue_utc=issued,leads=LEADS,target_leads=TARGET_LEADS,
                        members=members,sites=list(SITES),variables=list(FIELDS),
                        weather=weather,received_utc=received,status=statuses,status_labels=STATUS)
    part.replace(path)
    facts = {"source":SOURCE, "sha256":sha256(path.read_bytes()).hexdigest(),
             "inventory_sha256":sha256(inventory.read_bytes()).hexdigest(),"code_sha256":CODE_HASH,
             "requested_first":first.isoformat(),"requested_last":last.isoformat(),"cycle_hour":18,"hours_before_target_cycle":6,
             "sites":SITES,"members":members,"leads":LEADS,"target_leads":TARGET_LEADS,"window_hours":6,
             "variables":FIELDS,"shape":list(weather.shape),
             "statuses":{key:int(np.count_nonzero(statuses==i)) for i,key in enumerate(STATUS)},
             "dates_all_records":int(np.count_nonzero(valid.all(axis=(1,2)))),
             "dates_at_least_one_record":int(np.count_nonzero(valid.any(axis=(1,2)))),
             "dates_at_least_one_control":int(np.count_nonzero(valid[:,:,0].any(axis=1))),
             "original_upload_buffer_min_seconds":int(np.min((np.asarray(issued)[:,None,None]-received)[valid]))
                 if np.any(valid) else None}
    (out/"source.json").write_text(json.dumps(facts,indent=2)+"\n")
    print(json.dumps(facts),flush=True)


CODE_HASH = sha256(Path(__file__).read_bytes()).hexdigest()
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--from-date", type=date.fromisoformat,default=date(2018,8,1))
    parser.add_argument("--through", type=date.fromisoformat,default=date(2019,12,31))
    parser.add_argument("--control-and-member-eight",action="store_true")
    parser.add_argument("--jobs",type=int,default=30)
    args = parser.parse_args()
    prepare(args.from_date,args.through,("c00","p08") if args.control_and_member_eight else MEMBERS,args.output,args.jobs)
