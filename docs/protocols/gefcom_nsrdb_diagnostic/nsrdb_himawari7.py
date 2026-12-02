"""Read station slices from the public NSRDB Himawari 7 HDF5 archive by HTTPS range."""

from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from hashlib import sha256
import io
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests

BASE = "https://nrel-pds-nsrdb.s3.us-west-2.amazonaws.com/himawari"
FIELDS = ("ghi", "dni", "dhi", "fill_flag")
# Golestaneh et al., Applied Energy, 2016, Table I.
SITES = {1: (-35.275, 149.1136111111111), 2: (-35.39222222222222, 149.06694444444446), 3: (-35.53333333333333, 149.15)}


class RangeFile(io.RawIOBase):
    """HDF5 uses uncompressed chunks here. Cache small metadata pages, read each large block once."""
    page_bytes = 65536

    def __init__(self, url):
        super().__init__()
        self.url=url
        self.session=requests.Session()
        r=self.session.head(url, timeout=(8,20))
        r.raise_for_status()
        self.etag=r.headers["ETag"]
        self.length=int(r.headers["Content-Length"])
        self.last_modified=r.headers["Last-Modified"]
        self.receipts=[]
        self.at=0
        self.page_cache=OrderedDict()
        self.requests=Counter()

    def seek(self, offset, whence=io.SEEK_SET):
        starts={io.SEEK_SET:0,io.SEEK_CUR:self.at,io.SEEK_END:self.length}
        self.at=starts[whence]+offset
        return self.at

    def tell(self):
        return self.at

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, size=-1):
        start=self.at
        if size<0:
            raise ValueError("Unbounded HDF5 source reads are disabled")
        end=min(start+size,self.length)
        self.at=end
        if start>=end:
            return b""
        if size>=self.page_bytes:
            block=self.fetch(start,end)
            self.receipts.append({"offset":start,"bytes":end-start,"sha256":sha256(block).hexdigest()})
            return block
        base=start//self.page_bytes*self.page_bytes
        page=self.page(base)
        cut=start-base
        output=page[cut:cut+size]
        if len(output)<end-start:
            output+=self.page(base+self.page_bytes)[:end-start-len(output)]
        return output

    def readinto(self, buffer):
        data=self.read(len(buffer))
        buffer[:len(data)]=data
        return len(data)

    def page(self, offset):
        if offset not in self.page_cache:
            self.page_cache[offset]=self.fetch(offset,min(offset+self.page_bytes,self.length))
            if len(self.page_cache)>192:
                self.page_cache.popitem(last=False)
        self.page_cache.move_to_end(offset)
        return self.page_cache[offset]

    def fetch(self, start, stop):
        self.requests['block' if stop-start>self.page_bytes else 'page']+=1
        expected=f"bytes {start}-{stop-1}/{self.length}"
        headers={"Range":f"bytes={start}-{stop-1}","If-Match":self.etag,"Accept-Encoding":"identity"}
        with self.session.get(self.url,headers=headers,timeout=(8,25),stream=True) as r:
            r.raise_for_status()
            if r.status_code!=206 or r.headers.get("Content-Range")!=expected or r.headers.get("ETag")!=self.etag:
                raise ValueError("Native object version or file byte range differs")
            raw=r.content
        if len(raw)!=stop-start:
            raise ValueError("Incomplete range")
        return raw

    def close(self):
        self.session.close()
        super().close()


def grid_bound(meta, lon):
    lower, upper = 0, len(meta)
    while lower < upper:
        middle = (lower + upper) // 2
        if float(meta[middle]["longitude"]) < lon:
            lower = middle + 1
        else:
            upper = middle
    return lower


def selected_grid(meta):
    west, east = grid_bound(meta,148.95), grid_bound(meta,149.25)
    field = meta.fields(("latitude","longitude","elevation","timezone"))
    coords = field[west:east]
    if len(coords) < 400 or np.any(np.diff(coords["longitude"]) < 0):
        raise ValueError("Unexpected longitude order or local NSRDB grid")
    result = {}
    for site, (lat, lon) in SITES.items():
        distance = np.hypot(coords["latitude"]-lat, (coords["longitude"]-lon)*np.cos(np.deg2rad(lat))) * 111.195
        best = int(np.argmin(distance))
        if distance[best] > 4.:
            raise ValueError("No NSRDB cell within 4 km of the published location")
        match = coords[best]
        result[site] = {"h5_column": west+best, "latitude": float(match["latitude"]), "longitude": float(match["longitude"]),
                        "distance_km": float(distance[best]), "elevation_m": int(match["elevation"]),
                        "archive_timezone_hours": int(match["timezone"])}
    return result

def capture(year, start, stop, output):
    url = f"{BASE}/himawari7_irradiance_{year}.h5"
    arrays,checks,units = {}, [], {}
    with RangeFile(url) as response:
        with h5py.File(response, "r", rdcc_nbytes=96*1024**2, rdcc_nslots=1009) as h:
            if h.attrs["version"] != "3.1.1":
                raise ValueError("Unexpected NSRDB physical solar model product version")
            time = pd.to_datetime(np.char.decode(h["time_index"][:].astype("S20")), utc=True)
            calendar = pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="30min",inclusive="left",tz="UTC")
            if not time.equals(calendar):
                raise ValueError("NSRDB native UTC index is irregular or partial")
            begin, end = time.searchsorted([start,stop])
            time = time[begin:end]
            grid = selected_grid(h["meta"])
            by_column = sorted(grid.items(),key=lambda entry:entry[1]["h5_column"])
            columns = [entry["h5_column"] for _,entry in by_column]
            station_order = np.argsort([site for site,_ in by_column])
            print(year, "original grid", grid, len(time),flush=True)
            for field in FIELDS:
                data = h[field]
                units[field] = str(data.attrs["units"])
                if (data.ndim != 2 or data.compression or int(data.attrs["scale_factor"]) != 1
                        or (field != "fill_flag" and units[field] != "W/m2")):
                    raise ValueError("Unexpected HDF5 encoding, native scale or units")
                values = data[begin:end,columns][:,station_order]
                maximum = 12 if field == "fill_flag" else 1450
                if values.shape != (len(time),len(SITES)) or np.any(values>maximum):
                    raise ValueError(f"Invalid native {field} station slice")
                for row in (0,len(time)//2,len(time)-1):
                    if int(data[begin+row,grid[1]["h5_column"]]) != int(values[row,0]):
                        raise ValueError(f"Independent HDF5 single-station lookup differs for {field}")
                    checks.append({"field":field,"site":1,"utc":str(time[row]),"value":int(values[row,0])})
                arrays[field] = values
                print(year, field, "rows",len(values),"range_requests",dict(response.requests), flush=True)
        info={"url":url, "etag":response.etag, "last_modified":response.last_modified, "length":response.length,
              "source_read_ranges":response.receipts, "selected_grid":grid, "units":units,
              "rows":len(time), "time_first":str(time[0]),"time_last":str(time[-1]),
              "independent_hdf5_check":checks}
    frame = pd.DataFrame({key:values.reshape(-1) for key,values in arrays.items()})
    frame.insert(0,"station",np.tile(list(SITES),len(time)))
    frame.insert(0,"utc",time.repeat(len(SITES)))
    path=output/f"nsrdb_{year}.csv.gz"
    frame.to_csv(path,index=False,compression={"method":"gzip","mtime":0})
    info["output_sha256"]=sha256(path.read_bytes()).hexdigest()
    path.with_name(f"nsrdb_{year}.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--year",type=int,required=True,choices=(2012,2013,2014))
    p.add_argument("--start",default="2012-03-29")
    p.add_argument("--stop",default="2014-07-02")
    a=p.parse_args()
    start=max(pd.Timestamp(a.start,tz="UTC"),pd.Timestamp(f"{a.year}-01-01",tz="UTC"))
    stop=min(pd.Timestamp(a.stop,tz="UTC"),pd.Timestamp(f"{a.year+1}-01-01",tz="UTC"))
    if stop<=start:
        p.error("Requested interval does not intersect the selected file year")
    a.output.mkdir(parents=True,exist_ok=True)
    capture(a.year,start,stop,a.output)


if __name__=="__main__":
    main()
