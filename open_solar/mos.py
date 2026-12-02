"""Station MOS and NBM forecasts with same-cycle interpolation and explicit release buffers."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .data import utc_seconds
from .mos_fetch import MODELS, STATIONS, boundaries
from .run import file_hash, save_json

FIELDS = ("cover","low_ceiling","dew_spread_f","pop6","wind_kt")
MAX_LEAD = 84
CLOUD = dict(CL=0.,FW=.1875,SC=.4375,BK=.75,OV=1.)


def bounded(frame,key,low,high):
    x = pd.to_numeric(frame[key],errors="coerce")
    return x.where(x.between(low,high))


def decode(table, model):
    spread = bounded(table,"tmp",-90,140) - bounded(table,"dpt",-110,110)
    if model=="NBS":
        cover = bounded(table,"sky",0,100)/100.
        ceiling = bounded(table,"cig",0,888)
        low = (ceiling<=20).astype(float).where(ceiling.notna())
    else:
        cover = table.cld.str.strip().map(CLOUD)
        ceiling = bounded(table,"cig",1,8)
        low = (ceiling<=4).astype(float).where(ceiling.notna())
    return np.column_stack((cover,low,spread.where(spread.between(0,100)),
                            bounded(table,"p06",0,100)/100.,bounded(table,"wsp",0,85))).astype("float32")


def prepare(folder):
    manifest = json.loads((folder/"inventory.json").read_text())
    expected = {(m,s,str(a),str(b)) for m in MODELS for s in STATIONS
                for a,b in zip(boundaries(m),boundaries(m)[1:])}
    actual = [(r["model"],r["station"],r["start_inclusive"],r["end_exclusive"]) for r in manifest["requests"]]
    if len(actual)!=len(expected) or set(actual)!=expected:
        raise ValueError("Incomplete set of MOS station and date requests")
    arrays, counts = {}, {}
    for model in MODELS:
        for station in STATIONS:
            key = model+"_"+station
            parts = []
            for r in manifest["requests"]:
                if (r["model"],r["station"])!=(model,station):
                    continue
                body = gzip.decompress((folder/r["file"]).read_bytes())
                if hashlib.sha256(body).hexdigest()!=r["csv_sha256"]:
                    raise ValueError(f"Unexpected original station forecast {r['file']}")
                frame = pd.read_csv(io.BytesIO(body),low_memory=False)
                if frame.empty:
                    continue
                if not (frame.station.eq(station)&frame.model.eq(model)).all():
                    raise ValueError(f"Station or forecast model mismatch {key}")
                for name in ("runtime","ftime"):
                    frame[name] = pd.to_datetime(frame[name],format="mixed",utc=True)
                start,stop = (pd.Timestamp(r[k],tz="UTC") for k in ("start_inclusive","end_exclusive"))
                if ((frame.runtime<start)|(frame.runtime>stop)).any():
                    raise ValueError("Forecast run outside IEM query dates")
                parts.append(frame[frame.runtime<stop])
            if not parts:
                counts[key] = {"cycles":0,"forecast_rows":0,"conflict_rows":0}
                continue
            data = pd.concat(parts,ignore_index=True).drop_duplicates()
            repeated = data.duplicated(["runtime","ftime"],keep=False)
            conflict = int(repeated.sum())
            data = data[~repeated].copy()
            runtime,valid = (utc_seconds(data[k]) for k in ("runtime","ftime"))
            dh = (valid-runtime)//3600
            if np.any((valid-runtime)%3600) or np.any(dh<0):
                raise ValueError("Unexpected station forecast endpoints")
            keep = dh<=MAX_LEAD
            cycles, row = np.unique(runtime[keep],return_inverse=True)
            values = np.full((len(cycles),MAX_LEAD+1,len(FIELDS)),np.nan,np.float32)
            values[row,dh[keep]] = decode(data[keep],model)
            # The archived PoP applies to the preceding six-hour period of this same forecast run.
            pop = pd.DataFrame(values[:,:,3]).bfill(axis=1,limit=5).to_numpy()
            values[:,:,3] = pop
            valid_cycle = np.isfinite(values[:,:,0]).any(axis=1)
            arrays[key+"_cycles"] = cycles[valid_cycle]
            arrays[key+"_values"] = values[valid_cycle]
            counts[key] = {"cycles":int(valid_cycle.sum()),"forecast_rows":int(keep.sum()),"conflict_rows":conflict}
    temp = folder/"station_guidance.part.npz"
    np.savez_compressed(temp,**arrays)
    temp.replace(folder/"station_guidance.npz")
    save_json(folder/"source.json",{"inventory_sha256":file_hash(folder/"inventory.json"),
        "npz_sha256":file_hash(folder/"station_guidance.npz"),"fields":list(FIELDS),"counts":counts})


class Series:
    def __init__(self,cycles,values):
        self.cycles,self.values = cycles,values
        leads = np.arange(MAX_LEAD+1)
        obs = np.isfinite(values[:,:,0])
        self.left = np.maximum.accumulate(np.where(obs,leads,-1000),axis=1)
        self.right = np.minimum.accumulate(np.where(obs,leads,1000)[:,::-1],axis=1)[:,::-1]

    def lookup(self,issue,when,delay):
        result = np.full((len(issue),len(FIELDS)),np.nan,np.float32)
        vintage = np.full(len(issue),-1,np.int64)
        span = np.full(len(issue),-1,np.int16)
        most_recent = np.searchsorted(self.cycles,issue-delay*3600,side="right")-1
        pending = np.flatnonzero(most_recent>=0)
        back = 0
        while pending.size:
            rid = most_recent[pending]-back
            safe = np.maximum(0,rid)
            lead = (when[pending]-self.cycles[safe])/3600.
            plausible = (rid>=0)&(lead<=MAX_LEAD)
            pending,safe,lead = pending[plausible],safe[plausible],lead[plausible]
            if not pending.size:
                break
            left = self.left[safe,np.floor(lead).astype(int).clip(0,MAX_LEAD)]
            right = self.right[safe,np.ceil(lead).astype(int).clip(0,MAX_LEAD)]
            ok = (left>=0)&(right<=MAX_LEAD)&(lead>=left)&(lead<=right)&(right-left<=3)
            dest,rows,l,r = pending[ok],safe[ok],left[ok],right[ok]
            a,b = self.values[rows,l], self.values[rows,r]
            f = ((lead[ok]-l)/np.maximum(1,r-l))[:,None]
            result[dest] = a*(1-f)+b*f
            vintage[dest] = self.cycles[rows]
            span[dest] = r-l
            pending = pending[~ok]
            back += 1
        return result,vintage,span


class Archive:
    def __init__(self,folder):
        source = json.loads((folder/"source.json").read_text())
        if (source["npz_sha256"]!=file_hash(folder/"station_guidance.npz") or
                source["inventory_sha256"]!=file_hash(folder/"inventory.json")):
            raise ValueError("Station archive differs from its verified inventory")
        self.series = {}
        with np.load(folder/"station_guidance.npz") as a:
            for key,n in source["counts"].items():
                if n["cycles"]:
                    self.series[key] = Series(a[key+"_cycles"],a[key+"_values"])

    def features(self,issue,when,delay):
        latest = np.full(len(issue),-1,np.int64)
        width = np.full(len(issue),-1,np.int16)
        info, products, solar = {}, {}, []
        for model in MODELS:
            group = []
            for station in STATIONS:
                key = model+"_"+station
                if key not in self.series:
                    continue
                value,cycle,span = self.series[key].lookup(issue,when,delay)
                latest = np.maximum(latest,cycle)
                width = np.maximum(width,span)
                for j,k in enumerate(FIELDS):
                    info[key+"_"+k] = value[:,j]
                group.append(value)
                solar.append(value[:,0])
            if not group:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                mean = np.nanmean(group,axis=0)
                products[model] = mean[:,0]
                info[model+"_cover_range"] = np.nanmax(np.stack(group)[:,:,0],axis=0)-np.nanmin(np.stack(group)[:,:,0],axis=0)
                for j,k in enumerate(FIELDS):
                    info[model+"_"+k] = mean[:,j]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            center = np.nanmedian(np.stack(solar),axis=0)
            info["forecast_cloud_spread"] = np.nanstd(np.stack(list(products.values())),axis=0)
        info["mos_cover"] = center
        info["guidance_channels"] = np.isfinite(solar).sum(axis=0)
        if np.any((latest>=0)&(latest+delay*3600>issue)) or np.any(width>3):
            raise ValueError("Weather outside the issue or interpolation restrictions")
        return pd.DataFrame(info,dtype=np.float32),latest,width


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",required=True,type=Path)
    prepare(p.parse_args().folder)
