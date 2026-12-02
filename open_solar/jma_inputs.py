"""As-issued JMA global forecasts and validation-only spatial selection for anonymous PV sites."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from .data import DAY, utc_seconds
from .features import finite_or, windows
from .jma import LEADS, NAMES
from .panel import PanelInputs


def cloud_transmission(weather):
    low,middle,high = np.moveaxis(np.clip(weather[...,4:7]/100.,0,1),-1,0)
    opaque = 1-(1-.92*low)*(1-.68*middle)*(1-.37*high)
    return 1-.82*opaque**1.45


class JapanForecast:
    def __init__(self,path):
        with np.load(path) as data:
            self.values,self.cycles,self.available = data["weather"],data["cycle"],data["available"]
            self.lat,self.lon = data["lat"],data["lon"]
            if tuple(data["names"])!=NAMES or tuple(data["leads"])!=LEADS:
                raise ValueError("Unexpected JMA fields or lead hours")
        if (not np.all(np.diff(self.cycles)>0) or np.any(self.cycles%DAY!=12*3600) or
                self.available.shape!=self.values.shape[:2] or
                self.values.shape[2:]!=(len(self.lat),len(NAMES))):
            raise ValueError("Unexpected JMA dates or grid shape")

    def lookup(self,issue,midpoint,values):
        day = midpoint//DAY*DAY
        cycle = day-12*3600
        row = np.searchsorted(self.cycles,cycle).clip(0,len(self.cycles)-1)
        phase = (midpoint-day)/(6*3600.)
        a,b = np.floor(phase).astype(int),np.ceil(phase).astype(int)
        left,right = self.available[row,a],self.available[row,b]
        received = np.maximum(left,right)
        ready = (self.cycles[row]==cycle)&(cycle+6*3600<=issue)&(left>=cycle)&(right>=cycle)&(received<=issue)
        frac = (phase-a)[:,None,None]
        result = (values[row,a]*(1-frac)+values[row,b]*frac).astype(np.float32)
        return np.where(ready[:,None,None],result,np.nan),np.where(ready,cycle,-1),np.where(ready,received,-1)

    def selection(self,site):
        stamps = utc_seconds(site.time)
        ids = np.arange(0,site.cuts[0],3)
        ids = ids[(site.solar[ids,4]>.16)&np.isfinite(site.power[ids])]
        weather,_,_ = self.lookup(stamps[ids],stamps[ids]+site.step//2,self.values)
        transmission = cloud_transmission(weather)
        y = np.clip(site.power[ids]/site.solar[ids,4],0.,1.45)
        valid = np.isfinite(transmission)
        counts = valid.sum(axis=0)
        mu = np.nansum(transmission,axis=0)/np.maximum(counts,1)
        target_mu = np.sum(np.where(valid,y[:,None],0.),axis=0)/np.maximum(counts,1)
        x = np.where(valid,transmission-mu,0.)
        yy = np.where(valid,y[:,None]-target_mu,0.)
        scale = np.sqrt((x*x).sum(axis=0)*(yy*yy).sum(axis=0))
        corr = np.divide((x*yy).sum(axis=0),scale,out=np.full(len(mu),-np.inf),where=(scale>0)&(counts>=100))
        selected = []
        for k in np.argsort(-corr,kind="stable"):
            if not np.isfinite(corr[k]):
                break
            if all((self.lat[k]-self.lat[j])**2+(self.lon[k]-self.lon[j])**2>=.5 for j in selected):
                selected.append(int(k))
                if len(selected)==5:
                    break
        if len(selected)!=5:
            raise ValueError("Insufficient historical observations for spatial selection")
        return selected


class JapanInputs(PanelInputs):
    def __init__(self,site,sites,cfs,cfs_cells,airport,archive,cells):
        super().__init__(site,sites,cfs,cfs_cells,airport,60)
        self.jma = archive
        self.weather = np.take(archive.values,cells,axis=2)

    def build(self,name,split,mode):
        meta,x,refs = super().build(name,split,mode)
        issue,target,_ = windows(self.s,name,split,mode)
        ix,tx = self.unix[issue],self.unix[target]+self.s.step//2
        values,cycle,received = self.jma.lookup(ix,tx,self.weather)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            means = np.nanmean(values,axis=1)
            tr = cloud_transmission(values)
            average,spread = np.nanmean(tr,axis=1),np.nanstd(tr,axis=1)
        new = {"jma_transmission":average,"jma_transmission_sd":spread}
        for j,field in enumerate(NAMES):
            new["jma_mean_"+field],new["jma_central_"+field] = means[:,j],values[:,0,j]
        clear = self.clear_panel[target]
        climate = refs.tilted_cfs.to_numpy()
        physical = np.clip(finite_or(clear*average,climate),-.02,1.1)
        new["jma_physical"] = physical
        refs["jma_cloud"] = physical
        lookback = (target-issue)//self.s.day+1
        shifts = []
        for k in (0,1,2):
            days = lookback+k
            prev = target-days*self.s.day
            if np.any(prev>=issue):
                raise ValueError("Historical matching slot overlaps the forecast")
            historic,past_cycle,past_received = self.jma.lookup(ix-days*DAY,tx-days*DAY,self.weather)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                history = np.nanmean(cloud_transmission(historic),axis=1)
            old_q = self.s.power[prev]/np.maximum(self.clear_panel[prev],.05)
            shifts.append(clear*np.clip(old_q+average-history,-.02,1.35))
            received = np.maximum(received,past_received)
            cycle = np.maximum(cycle,past_cycle)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            plus = np.nanmedian(shifts,axis=0)
        refs["jma_change"] = np.clip(finite_or(plus,physical),-.02,1.1)
        new["jma_change"] = refs.jma_change
        new["jma_observed_change"] = new["jma_change"]-physical
        new["jma_cfs_difference"] = average-x.wx_cfs_ratio.to_numpy()
        meta["jma_target_weather_present"] = np.isfinite(average)
        meta["jma_cycle_utc"] = pd.to_datetime(cycle,unit="s",utc=True).where(cycle>=0)
        meta["jma_file_available_utc"] = pd.to_datetime(received,unit="s",utc=True).where(received>=0)
        return meta,pd.concat([x,pd.DataFrame(new,index=x.index,dtype=np.float32)],axis=1),refs
