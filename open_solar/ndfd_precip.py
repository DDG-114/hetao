"""Extract original KWBN precipitation fields without interpolating accumulation windows."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date, datetime, time as civil, timedelta, timezone
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import sleep
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import eccodes as ec
import numpy as np
import requests

SERVER = "https://www.ncei.noaa.gov/thredds"
COLLECTION = "model-ndfd-file_kwbn-old"
PACIFIC = ZoneInfo("America/Los_Angeles")
UTC = timezone.utc
GRIDS = ("pacific_sw_5km", "conus_2p5km")
SITES = {"roof": (37.427,-122.174), "halfmoon": (37.50,-122.48), "foothills": (37.36,-122.29),
         "moffett": (37.42,-122.05), "sfo": (37.62,-122.38), "sanjose": (37.36,-121.92),
         "hayward": (37.66,-122.12)}
LEADS = {"pop": (12,24,36), "qpf": (6,12,18,24,30,36)}
HOURS = {"pop": 12, "qpf": 6}
DELAYS = (45,105)
BULLETINS = {
    ("pacific_sw_5km", "pop"): ("YDQZ98","YDQB12"),
    ("pacific_sw_5km", "qpf"): ("YIQZ98","YIQB06"),
    ("conus_2p5km", "pop"): ("YDUZ98","YDUB12"),
    ("conus_2p5km", "qpf"): ("YIUZ98","YIUB06"),
}
GEOMETRIES = {"pacific_sw_5km": (312,252,5079.406), "conus_2p5km": (2145,1377,2539.703)}
GEOMETRY_KEYS = ("gridType","Nx","Ny","DxInMetres","DyInMetres",
                 "latitudeOfFirstGridPointInDegrees","longitudeOfFirstGridPointInDegrees",
                 "LoVInDegrees","Latin1InDegrees","Latin2InDegrees",
                 "iScansNegatively","jScansPositively","jPointsAreConsecutive","alternativeRowScanning")
MESSAGE = re.compile(rb"(Y[DI][QU][A-Z]\d\d) KWBN (\d{6})(?: ([A-Z]{3}))?[\r\n]+$")
NAME = re.compile(r"([A-Z0-9]{6})_KWBN_(\d{12})$")
CLOCKS = ("object_utc","wmo_utc","reference_utc","available_utc")
DIGESTS = ("message_sha256","object_sha256","grid_sha256")
VERSION = sha256(Path(__file__).read_bytes()).hexdigest()
COMPATIBLE_CACHE = {VERSION,"23f9165d52860ec1531bd30d9256b266159cec226f6cbfd55af66045b1a267a2"}
SESSION = None
POINTS = {}


def write_json(path, obj, compressed=False):
    blob = json.dumps(obj, allow_nan=False, separators=(",",":"), sort_keys=True).encode()+b"\n"
    atomic(path, gzip.compress(blob, compresslevel=5, mtime=0) if compressed else blob)


def atomic(path, blob):
    temp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temp.write_bytes(blob)
    temp.replace(path)


def digest(blob):
    return sha256(blob).hexdigest()


def date_epoch(day):
    return int(datetime.combine(day,civil(),UTC).timestamp())


def issue_epoch(day):
    return date_epoch(day) + int((datetime.combine(day,civil(),PACIFIC).utcoffset()*-1).total_seconds()) - 900


def stamp_epoch(stamp):
    return int(datetime.strptime(stamp,"%Y%m%d%H%M").replace(tzinfo=UTC).timestamp())


def request(url, allow_empty=False):
    global SESSION
    if SESSION is None:
        SESSION = requests.Session()
    for attempt in range(4):
        try:
            response = SESSION.get(url, timeout=(9,65))
            if response.status_code == 404:
                return None, {}
            response.raise_for_status()
            data = response.content
            if not data and not allow_empty:
                raise ValueError(f"Empty origin response for {url}")
            if not data:
                with SESSION.get(url, headers={"Range":"bytes=0-0"}, timeout=(9,35)) as check:
                    confirmed = check.status_code in (206,416) and check.headers.get("Content-Range","").endswith("/0")
                    if not confirmed:
                        raise ValueError(f"Unconfirmed zero-length origin object for {url}")
            response_headers = {key: response.headers[key] for key in ("ETag","Last-Modified","Content-Length") if key in response.headers}
            return data, response_headers
        except (requests.RequestException,ValueError):
            if attempt == 3:
                raise
            sleep(2**attempt)


def catalog(day, existing, dest, lookup):
    if day in lookup:
        return lookup[day]
    tag = day.strftime("%Y%m%d")
    rel = f"{COLLECTION}/{tag[:6]}/{tag}"
    url = f"{SERVER}/catalog/{rel}/catalog.xml"
    original_cache = existing/f"{tag}.xml.gz"
    new_cache = dest/"catalog"/f"{tag}.xml.gz"
    if original_cache.is_file():
        raw = gzip.decompress(original_cache.read_bytes())
    elif new_cache.is_file():
        raw = gzip.decompress(new_cache.read_bytes())
    else:
        raw, _ = request(url)
        if raw is not None:
            ElementTree.fromstring(raw)
            atomic(new_cache,gzip.compress(raw,compresslevel=2,mtime=0))
    paths = {prefix: [] for prefix, _ in BULLETINS.values()}
    if raw is not None:
        for element in ElementTree.fromstring(raw).iter():
            path = element.get("urlPath","")
            match = NAME.fullmatch(path.rsplit("/",1)[-1])
            if match and match[1] in paths and path.startswith(rel+"/"):
                paths[match[1]].append((stamp_epoch(match[2]),path))
    provenance = dict(url=url, xml_sha256=digest(raw) if raw is not None else None)
    lookup[day] = paths,provenance
    return paths,provenance


def wmo_epoch(token, outer):
    mid = datetime.fromtimestamp(outer,UTC).date()
    possible = [mid+timedelta(days=d) for d in (-1,0,1) if (mid+timedelta(days=d)).day==int(token[:2])]
    if len(possible) != 1:
        raise ValueError("WMO issue day differs from original catalog timestamp")
    return stamp_epoch(possible[0].strftime("%Y%m%d")+token[2:])


def ec_keys(handle, keys):
    return tuple(ec.codes_get(handle,key) for key in keys)


def section4_end(handle, kind):
    nominal = ec_keys(handle, ("centre","discipline","parameterCategory","parameterNumber","typeOfLevel","stepType",
                               "productDefinitionTemplateNumber","numberOfTimeRange","indicatorOfUnitForTimeRange",
                               "lengthOfTimeRange","typeOfStatisticalProcessing"))
    expected = ("8",0,1,8,"surface","accum",9 if kind=="pop" else 8,1,1,HOURS[kind],1)
    if nominal != expected:
        raise ValueError(f"Native {kind} identity differs: {nominal}")
    if kind=="pop" and ec_keys(handle,("probabilityType","scaleFactorOfUpperLimit","scaledValueOfUpperLimit")) != (1,3,254):
        raise ValueError("PoP does not use the native threshold above 0.254 mm")
    keys = [key+"OfEndOfOverallTimeInterval" for key in ("year","month","day","hour","minute","second")]
    end = int(datetime(*ec_keys(handle,keys),tzinfo=UTC).timestamp())
    day, hhmm = ec_keys(handle,("validityDate","validityTime"))
    if end != stamp_epoch(f"{day:08d}{hhmm:04d}"):
        raise ValueError("Native valid end differs from decoded forecast validity")
    return end


def cell_samples(handle, grid):
    g = ec_keys(handle,GEOMETRY_KEYS)
    if g not in POINTS:
        nx,ny,dx = GEOMETRIES[grid]
        if g[:3] != ("lambert",nx,ny) or abs(g[3]-dx)>0.1 or abs(g[4]-dx)>0.1 or g[-4:-1] != (0,1,0):
            raise ValueError(f"Unexpected original {grid} geometry and scan bits: {g}")
        points = {}
        for name,(lat,lon) in SITES.items():
            point = ec.codes_grib_find_nearest(handle,lat,lon)[0]
            idx = int(point["index"])
            row,col = divmod(idx,nx)
            packed = row*nx + (nx-1-col if g[-1] and row%2 else col)
            if float(point["distance"]) > 5 or abs(ec.codes_get_elements(handle,"values",[packed])[0]-point["value"])>1e-6:
                raise ValueError(f"Native nearest coordinate and its packed value disagree at {name}")
            points[name] = dict(latitude=float(point["lat"]),longitude=(float(point["lon"])+180)%360-180,
                                distance_km=float(point["distance"]),index=idx,packed_index=packed)
        cell = dict(grid=grid,geometry=dict(zip(GEOMETRY_KEYS,g)),points=points)
        POINTS[g] = digest(json.dumps(cell,sort_keys=True).encode()),cell,[p["packed_index"] for p in points.values()]
    grid_hash,cell,indices = POINTS[g]
    return grid_hash,cell,ec.codes_get_elements(handle,"values",indices)


def decode_raw(raw, outer, cycle, grid, kind):
    expected = BULLETINS[(grid,kind)][1][:3].encode()
    wanted = {cycle+lead*3600:lead for lead in LEADS[kind]}
    fields, grids, conflicts = {}, {}, set()
    offset = records = corrections = different_WMO_slot_codes = 0
    while (point:=raw.find(b"GRIB",offset))>=0:
        header = MESSAGE.search(raw[offset:point])
        length = int.from_bytes(raw[point+8:point+16],"big")
        block = raw[point:point+length]
        if not header or header[1][:3] != expected or length < 20 or len(block) != length or block[-4:] != b"7777":
            raise ValueError(f"Invalid original {grid} {kind} WMO/GRIB packet")
        offset = point+length
        records += 1
        if header[3]:
            corrections += 1
            continue
        printed = wmo_epoch(header[2].decode(),outer)
        h = ec.codes_new_from_message(block)
        try:
            end = section4_end(h,kind)
            different_WMO_slot_codes += int(datetime.fromtimestamp(end,UTC).hour != int(header[1][-2:]))
            if end not in wanted:
                continue
            d,t = ec_keys(h,("dataDate","dataTime"))
            reference = stamp_epoch(f"{d:08d}{t:04d}")
            if reference > end:
                raise ValueError("Native forecast reference after the valid end")
            lead = wanted[end]
            key = (lead,printed,reference)
            msg_hash = digest(block)
            if key in fields:
                if fields[key]["message_sha256"] != msg_hash:
                    conflicts.add(key)
                continue
            grid_hash, cell, values = cell_samples(h,grid)
            grids[grid_hash] = cell
            maximum = 100 if kind=="pop" else 1000
            vals = [float(v) if 0<=v<=maximum else None for v in values]
            fields[key] = dict(object_utc=outer,wmo_utc=printed,reference_utc=reference,
                               available_utc=max(outer,printed,reference),native_wmo=header[0].decode().strip(),
                               interval_start_utc=end-HOURS[kind]*3600,interval_end_utc=end,native_interval_h=HOURS[kind],
                               message_sha256=msg_hash,grid_sha256=grid_hash,values=vals)
        finally:
            ec.codes_release(h)
    if not records or (raw[offset:].strip() and not re.fullmatch(rb"[\x03\x04\r\n ]+",raw[offset:])):
        raise ValueError("Unexpected end of native archive object")
    eligible = [(key[0],row) for key,row in fields.items() if key not in conflicts and row["values"][0] is not None]
    return eligible,grids,dict(native_messages=records,revision_messages=corrections,conflicting_messages=len(conflicts),
                                different_wmo_slot_codes=different_WMO_slot_codes)


def run_day(job):
    root, previous, day, grid, keep_raw = job
    key = day.strftime("%Y%m%d")
    p = root/"days"/f"{grid}-{key}.json"
    if p.is_file():
        stored = json.loads(p.read_text())
        if stored["code_sha256"] in COMPATIBLE_CACHE:
            return day,grid
    issue,cycle = issue_epoch(day),date_epoch(day)
    lookup,spatial = {},{}
    slots = {str(delay):{f:{} for f in LEADS} for delay in DELAYS}
    receipts = []
    for kind, leads in LEADS.items():
        prefix,_ = BULLETINS[(grid,kind)]
        for archive_day in (day,day-timedelta(days=1)):
            listed,_ = catalog(archive_day,previous,root,lookup)
            paths = sorted({(outer,path) for outer,path in listed[prefix]
                            if issue-86400<=outer<=issue-min(DELAYS)*60},reverse=True)
            for outer,path in paths:
                retry = [d for d in DELAYS if outer<=issue-d*60 and len(slots[str(d)][kind])<len(leads)]
                if not retry:
                    continue
                url = f"{SERVER}/fileServer/{path}"
                local = root/"raw"/Path(path).name
                metadata = local.with_suffix(".http.json")
                if local.is_file():
                    blob = local.read_bytes()
                    headers = json.loads(metadata.read_text()) if metadata.is_file() else {}
                else:
                    blob,headers = request(url,allow_empty=True)
                    if blob and keep_raw:
                        write_json(metadata,headers)
                        atomic(local,blob)
                if not blob:
                    receipts.append(dict(url=url,object_utc=outer,reason="HTTP 404" if blob is None else "confirmed empty"))
                    continue
                object_hash = digest(blob)
                fields,grids,stats = decode_raw(blob,outer,cycle,grid,kind)
                spatial.update(grids)
                receipt = dict(url=url,object_utc=outer,sha256=object_hash,bytes=len(blob),http_headers=headers,**stats)
                receipts.append(receipt)
                for lead, row in sorted(fields,key=lambda x:(x[1]["reference_utc"],x[1]["wmo_utc"]),reverse=True):
                    row["object_sha256"] = object_hash
                    for delay in retry:
                        if row["available_utc"] <= issue-delay*60:
                            slots[str(delay)][kind].setdefault(str(lead),row)
            if all(len(slots[str(delay)][kind])==len(leads) for delay in DELAYS):
                break
    record = dict(date=str(day),grid=grid,cycle=cycle,issue_utc=issue,code_sha256=VERSION,
                  catalogues=[entry for _,entry in lookup.values()],grid_cells=spatial,objects=receipts,slots=slots)
    write_json(p,record)
    return day,grid


def publish(root, days, grids, dest):
    dest.mkdir(parents=True,exist_ok=True)
    data = {}
    for g in grids:
        for day in days:
            source = root/"days"/f"{g}-{day:%Y%m%d}.json"
            record = json.loads(source.read_text())
            if record["grid"] != g or record["code_sha256"] not in COMPATIBLE_CACHE or record["date"]!=str(day):
                raise ValueError(f"Daily cache no longer matches extractor: {source}")
            data[(day,g)] = record
    inv = dest/"inventory.json.gz"
    write_json(inv,list(data.values()),compressed=True)
    outputs = {}
    for delay in DELAYS:
        arrays = dict(cycle=np.array([date_epoch(day) for day in days],np.int64),
                      issue_utc=np.array([issue_epoch(day) for day in days],np.int64),sites=np.array(list(SITES)),
                      grids=np.array(grids),publication_safety_minutes=np.array(delay,dtype=np.int16))
        coverage = {}
        for kind, leads in LEADS.items():
            shape = (len(days),len(grids),len(leads))
            axes = np.asarray(leads,dtype=np.int16)
            label = kind+("_pct" if kind=="pop" else "_mm")
            arrays[label] = np.full((*shape,len(SITES)),np.nan,np.float32)
            arrays[kind+"_end_lead_h"] = axes
            arrays[kind+"_start_lead_h"] = axes-HOURS[kind]
            for name in (*CLOCKS,"interval_start_utc","interval_end_utc","native_interval_h"):
                arrays[kind+"_"+name] = np.full(shape,-1,dtype=np.int64)
            for name in DIGESTS:
                arrays[kind+"_"+name] = np.full(shape,"",dtype="U64")
            for i,day in enumerate(days):
                for j,g in enumerate(grids):
                    for k,lead in enumerate(leads):
                        v = data[(day,g)]["slots"][str(delay)][kind].get(str(lead))
                        if v is None:
                            continue
                        if v["available_utc"]+60*delay>arrays["issue_utc"][i] or v["native_interval_h"]!=HOURS[kind]:
                            raise ValueError("Published slot violates frozen issue gate or length")
                        arrays[label][i,j,k] = np.asarray(v["values"],np.float32)
                        for name in (*CLOCKS,"interval_start_utc","interval_end_utc","native_interval_h",*DIGESTS):
                            arrays[kind+"_"+name][i,j,k] = v[name]
            coverage[kind] = {g:dict(by_lead=np.isfinite(arrays[label][:,j,:,0]).sum(axis=0).tolist(),
                                     full_days=int(np.isfinite(arrays[label][:,j,:,0]).all(axis=1).sum()))
                              for j,g in enumerate(grids)}
        fn = "stanford_ndfd_precip.npz" if delay==45 else "stanford_ndfd_precip_delay105.npz"
        path = dest/fn
        tmp = path.with_suffix(".part.npz")
        np.savez_compressed(tmp,**arrays)
        tmp.replace(path)
        outputs[fn] = dict(sha256=digest(path.read_bytes()),date_coverage=coverage,safety_minutes=delay)
    manifest = dict(start=str(days[0]),end=str(days[-1]),days=len(days),grids=list(grids),sites=SITES,
                    source=SERVER,collection=COLLECTION,extractor_sha256=VERSION,outputs=outputs,
                    daily_extractors=sorted({item["code_sha256"] for item in data.values()}),
                    inventory_sha256=digest(inv.read_bytes()),strict_original=True,lookback_hours=24,
                    availability="max of catalog outer object clock, native WMO header clock, and GRIB2 Section 1 reference time",
                    native_quantity={"pop":"percent above 0.254 mm, 12h","qpf":"kg/m2 liquid-equivalent mm, 6h"},
                    original_objects=len({obj["sha256"] for item in data.values() for obj in item["objects"] if "sha256" in obj}))
    write_json(dest/"source.json",manifest)
    print(json.dumps(manifest,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True,type=Path)
    p.add_argument("--existing-catalog",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--start",required=True,type=date.fromisoformat)
    p.add_argument("--end",required=True,type=date.fromisoformat)
    p.add_argument("--grid",choices=(*GRIDS,"all"),default="all")
    p.add_argument("--jobs",type=int,default=6)
    p.add_argument("--keep-raw",action="store_true")
    p.add_argument("--publish-only",action="store_true")
    args=p.parse_args()
    for folder in ("days","catalog","raw"):
        (args.folder/folder).mkdir(parents=True,exist_ok=True)
    days=[args.start+timedelta(days=n) for n in range((args.end-args.start).days+1)]
    grids=GRIDS if args.grid=="all" else (args.grid,)
    if not args.publish_only:
        batch=[(args.folder,args.existing_catalog,day,g,args.keep_raw) for day in days for g in grids]
        failed=[]
        with ProcessPoolExecutor(args.jobs) as pool:
            futures={pool.submit(run_day,item):item for item in batch}
            for i,future in enumerate(as_completed(futures),1):
                try:
                    day,grid=future.result()
                except Exception as exc:
                    _,_,day,grid,_=futures[future]
                    failed.append((str(day),grid,str(exc)))
                    print(f"FAILED {day} {grid}: {exc}",flush=True)
                if i%10==0 or i==len(batch):
                    print(f"COMPLETE {i-len(failed)} / {i} finished / {len(batch)} scheduled",flush=True)
        if failed:
            write_json(args.output.parent/f"errors-{args.grid}-{args.start}-{args.end}.json",failed)
            raise SystemExit(f"{len(failed)} daily records are pending; reissue the same command to retry")
    publish(args.folder,days,grids,args.output)


if __name__ == "__main__":
    main()
