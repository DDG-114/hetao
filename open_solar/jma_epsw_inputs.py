"""Site-level probabilistic clouds and precipitation from original EPSW cycles."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from open_solar.features import windows
from open_solar.run import file_hash


STEP = 12*3600
CLOCKS = ("epsw_cycle_utc","epsw_file_utc","epsw_target_lower_utc","epsw_target_upper_utc")


class EnsembleArchive:
    def __init__(self, archive, manifest):
        self.hash=file_hash(archive)
        declared=json.loads(manifest.read_text())
        with np.load(archive) as data:
            if declared["sha256"]!=self.hash or tuple(data["field_names"])!=("total_cloud","total_precipitation"):
                raise ValueError("Unexpected original JMA EPSW archived source")
            self.versions=data["cycle"]
            self.available=data["mtime"]
            self.forecasts=data["weather"]
            self.members=data["total_members"]
            self.cells=np.column_stack((data["latitude"],data["longitude"]))
        if (np.any(np.diff(self.versions)<=0) or np.any(self.available<self.versions) or
            self.forecasts.shape!=(declared["forecast_cycles"],2,9,11,9) or not np.isfinite(self.forecasts[:, :, 1:]).all()):
            raise ValueError("The EPSW native archive is inconsistent with its release metadata")

    def station(self, coordinate):
        latitude,longitude=coordinate
        delta=self.cells-[latitude,longitude]
        squared=delta[:,0]**2+(delta[:,1]*np.cos(np.deg2rad(latitude)))**2
        index=np.argsort(squared)[:4]
        weights=1/np.maximum(squared[index],1e-8)
        return np.einsum("...j,j->...",self.forecasts[...,index],weights/weights.sum())

    def locate(self, origin, target, latency_hours):
        guess=np.searchsorted(self.versions,origin-latency_hours*3600,side="right")-1
        selected=np.full(len(origin),-1,dtype=int)
        for lookback in range(self.forecasts.shape[2]):
            candidate=guess-lookback
            safe=candidate.clip(0,len(self.versions)-1)
            horizon=target-self.versions[safe]
            usable=(selected<0)&(candidate>=0)&(self.available[safe]<=origin)
            usable &= (horizon>=0)&(horizon<=(self.forecasts.shape[2]-1)*STEP)
            selected[usable]=candidate[usable]
        index=selected.clip(0,len(self.versions)-1)
        exact=(target-self.versions[index])/STEP
        lower=np.floor(exact).astype(int).clip(0,self.forecasts.shape[2]-1)
        upper=np.ceil(exact).astype(int).clip(0,self.forecasts.shape[2]-1)
        return index,lower,upper,exact,selected>=0


class EnsembleInputs:
    def __init__(self, original, archive, location, latency):
        self.original,self.archive,self.latency=original,archive,latency
        self.base=original.base
        self.fields=archive.station(location)

    def build(self, name, split, mode):
        meta,x,refs=self.original.build(name,split,mode)
        issue,target,_=windows(self.base.s,name,split,mode)
        origin,midpoint=self.base.unix[issue],self.base.unix[target]+1800
        index,lo,hi,step,available=self.archive.locate(origin,midpoint,self.latency)
        cloud_native=self.fields[:,0]
        fraction=np.clip(step-lo,0.,1.)[:,None]
        lo_cloud,hi_cloud=cloud_native[index,lo],cloud_native[index,hi]
        cloud=(1-fraction)*lo_cloud+fraction*hi_cloud

        p=self.fields[:,1]
        previous=np.maximum(hi-1,0)
        rainfall=np.maximum(p[index,hi]-np.where(previous[:,None]>0,p[index,previous],0),0)
        change=hi_cloud-lo_cloud
        fields={
            "eps_cloud_control":cloud[:,0],
            "eps_cloud_mean":cloud.mean(axis=1),
            "eps_cloud_spread":cloud.std(axis=1),
            "eps_overcast_probability":(cloud>=90).mean(axis=1),
            "eps_clear_probability":(cloud<=20).mean(axis=1),
            "eps_cloud_change":change.mean(axis=1),
            "eps_rain_mean":rainfall.mean(axis=1),
            "eps_rain_spread":rainfall.std(axis=1),
            "eps_rain_probability":(rainfall>0.5).mean(axis=1),
            "eps_lead_hours":step*12,
            "eps_age_hours":(origin-self.archive.versions[index])/3600.,
            "eps_operational_members":self.archive.members[index],
        }
        stamps = (self.archive.versions[index],self.archive.available[index],
                   self.archive.versions[index]+lo*STEP,self.archive.versions[index]+hi*STEP)
        for key,clock in zip(CLOCKS,stamps):
            meta[key]=pd.to_datetime(clock,unit="s",utc=True).where(available)
        added={key:np.where(available,value,np.nan) for key,value in fields.items()}
        return meta,pd.concat([x,pd.DataFrame(added,index=x.index,dtype=np.float32)],axis=1),refs


def verify_eps(frame, archive, latency):
    def parse(key):
        return pd.to_datetime(frame[key],format="mixed",utc=True).astype("datetime64[ns, UTC]")

    issue=parse("issue_utc")
    target=parse("target_start_utc")+pd.Timedelta(minutes=30)
    cycle,mtime,lo,hi=[parse(key) for key in CLOCKS]
    complete=cycle.notna()
    if (not all(c.notna().equals(complete) for c in (mtime,lo,hi)) or
        (mtime>issue).any() or (cycle+pd.Timedelta(hours=latency)>issue).any() or (mtime<cycle).any() or
        (target<lo).any() or (target>hi).any() or (hi-lo>pd.Timedelta(hours=12)).any()):
        raise ValueError("EPSW forecast release or bracket crossed the recorded prediction clocks")
    origin=issue.astype("int64").to_numpy()//10**9
    midpoint=target.astype("int64").to_numpy()//10**9
    location,left,right,_,expected=archive.locate(origin,midpoint,latency)
    availability=(archive.versions[location],archive.available[location],archive.versions[location]+left*STEP,
        archive.versions[location]+right*STEP)
    if (not np.array_equal(expected,complete.to_numpy()) or
        any(not np.array_equal(actual.astype("int64").to_numpy()[expected]//10**9,record[expected])
            for actual,record in zip((cycle,mtime,lo,hi),availability))):
        raise ValueError("EPSW output audit differs from newest eligible native forecasts")
    audited=frame.scored & frame.observed.notna()
    age=(issue-mtime).dt.total_seconds()/3600
    return {"scored_observed":int(audited.sum()),"scored_with_eps":int((audited&complete).sum()),
        "minimum_buffer_hours":latency,"available_cycles":int(cycle[audited].nunique()),"sampled_members":11,
        "forecast_age_hours_quantiles":[float(x) for x in age[audited].dropna().quantile([0,.5,.95,1])]}


def scored_reference_coverage(archive, stamps, midpoints, latency):
    index,_,_,_,ok=archive.locate(stamps,midpoints,latency)
    return index,ok
