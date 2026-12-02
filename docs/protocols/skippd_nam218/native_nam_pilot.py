"""Audit exact NCEI historical NAM218 original GRIB2 outlook messages."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

import eccodes as ec
import requests

SERVER="https://www.ncei.noaa.gov/thredds/fileServer/model-nam218-old"
SITES={"roof":(37.427,-122.174),"halfmoon":(37.50,-122.48),"foothills":(37.36,-122.29),
       "moffett":(37.42,-122.05),"sfo":(37.62,-122.38),"sanjose":(37.36,-121.92),
       "hayward":(37.66,-122.12)}
KEYS=("shortName","name","units","discipline","parameterCategory","parameterNumber",
      "typeOfLevel","level","stepType","forecastTime","startStep","endStep","stepUnits",
      "numberOfTimeRange","indicatorOfUnitForTimeRange","lengthOfTimeRange","typeOfStatisticalProcessing",
      "dataDate","dataTime","validityDate","validityTime","generatingProcessIdentifier","typeOfGeneratingProcess",
      "significanceOfReferenceTime","gridType","Nx","Ny","DxInMetres","DyInMetres","alternativeRowScanning")


def selected(meta):
    c,n,l=meta["parameterCategory"],meta["parameterNumber"],meta["typeOfLevel"]
    if meta["discipline"] != 0:
        return False
    if c==4 and l=="surface":
        return n in (0,7,192,193)
    if c==6:
        return n in (1,3,4,5) and l!="isobaricInhPa"
    if c==1 and n in (7,8) and l=="surface":
        return True
    if c==1 and n==1:
        return (l=="heightAboveGround" and meta["level"]==2) or (l=="isobaricInhPa" and meta["level"] in (925,950))
    return False


def original(day,lead,root):
    name=f"nam_218_{day}_0000_{lead:03}.grb2"
    url=f"{SERVER}/{day[:6]}/{day}/{name}"
    r=requests.get(url,timeout=(12,110))
    if r.status_code==206:
        r=requests.get(url+"?raw_message_pilot=1",timeout=(12,110))
    r.raise_for_status()
    raw=r.content
    assert r.status_code==200 and raw[:4]==b"GRIB" and raw[-4:]==b"7777" and len(raw)>20_000_000
    assert int(r.headers.get("Content-Length",len(raw)))==len(raw)
    hash_=sha256(raw).hexdigest()
    date=int(day)
    cycle=int(datetime.strptime(day,"%Y%m%d").replace(tzinfo=timezone.utc).timestamp())
    hits=[]
    num=pos=0
    while pos<len(raw):
        assert raw[pos:pos+4]==b"GRIB" and raw[pos+7]==2
        size=int.from_bytes(raw[pos+8:pos+16],"big")
        block=raw[pos:pos+size]
        pos+=size
        num+=1
        assert len(block)==size and block[-4:]==b"7777"
        h=ec.codes_new_from_message(block)
        try:
            a={k:ec.codes_get(h,k) for k in KEYS if ec.codes_is_defined(h,k)}
            if not selected(a):continue
            assert (a["dataDate"],a["dataTime"])==(date,0)
            assert abs(a["DxInMetres"]-12191)<2 and abs(a["DyInMetres"]-12191)<2
            mm=a["validityTime"]
            valid=int(datetime.strptime(f"{a['validityDate']:08}{mm:04}","%Y%m%d%H%M").replace(tzinfo=timezone.utc).timestamp())
            assert valid==cycle+3600*lead
            coords=list(SITES.values())
            geo=ec.codes_grib_find_nearest_multiple(h,False,*zip(*coords))
            samples={}
            for site,p in zip(SITES,geo):
                assert p["distance"]<10.
                packed=int(p["index"])
                y,x=divmod(packed,int(a["Nx"]))
                if a["alternativeRowScanning"] and y%2:
                    packed=y*int(a["Nx"])+int(a["Nx"])-1-x
                assert abs(ec.codes_get_elements(h,"values",[packed])[0]-p["value"])<1e-6
                samples[site]=dict(value=float(p["value"]),distance_km=float(p["distance"]),lat=float(p["lat"]),
                                   lon=(float(p["lon"])+180)%360-180)
            msg=sha256(block).hexdigest()
            receipt=dict(meta=a,message_sha256=msg,byte_offset=pos-size,byte_count=size,samples=samples)
            (root/f"{day}_{lead:02}_{msg[:10]}.grib2").write_bytes(block)
            hits.append(receipt)
        finally:
            ec.codes_release(h)
    summary=dict(name=name,url=url,actual_url=r.url,sha256=hash_,byte_count=len(raw),message_count=num,
                 last_modified=r.headers.get("Last-Modified"),etag=r.headers.get("ETag"),
                 cycle_utc=cycle,forecast_hour=lead,records=hits)
    print(name,len(raw),num,[(a["meta"]["shortName"],a["meta"]["typeOfLevel"],a["meta"]["level"],
                            a["meta"]["stepType"],a["meta"]["startStep"],a["meta"]["endStep"],
                            a["samples"]["roof"]["value"],a["samples"]["halfmoon"]["value"]) for a in hits],flush=True)
    return summary


if __name__=="__main__":
    p=Path(__file__).parent
    selected_days=((sys.argv[1],int(sys.argv[2])),) if len(sys.argv)==3 else (("20190815",21),("20190815",24))
    with ThreadPoolExecutor(min(3,len(selected_days))) as pool:
        out=list(pool.map(lambda x:original(*x,p),selected_days))
    fn=p/("native_sample_"+sys.argv[1]+"_"+sys.argv[2]+".json" if len(sys.argv)==3 else "native_nam_pilot.json")
    fn.write_text(json.dumps(out,indent=2)+"\n")
