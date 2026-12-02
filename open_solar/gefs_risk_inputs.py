"""Load only the GEFS members whose original object receipt precedes the origin."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import sun_position


class EnsembleWeather:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as z:
            self.cycles, self.leads, self.weather, self.received = (
                z[k] for k in ("cycle","leads","weather","received_utc"))
            names = tuple(z["variables"])
            members, sites = tuple(z["members"]),tuple(z["sites"])
        dims = (len(self.cycles),len(self.leads),len(members))
        fields = (*dims,len(sites),len(names))
        if (self.weather.shape!=fields or self.received.shape!=dims or names!=("precipitation","cloud","shortwave")
                or not np.array_equal(self.leads,[12,18,24,30]) or not np.all(np.diff(self.cycles)>0)
                or not np.all(self.cycles%86400==0) or len(members)<2
                or sites!=("roof","west_offshore","northwest")):
            raise ValueError("Unexpected GEFS archived forecast dimensions")
        invalid = (self.received>=0)&(self.received<self.cycles[:,None,None])
        if np.any(invalid):
            raise ValueError("A GEFS source receipt predates its model cycle")

    def eligible_members(self,issue,midpoint,buffer_minutes):
        i = np.searchsorted(self.cycles,issue,side="right")-1
        j = np.searchsorted(self.leads,(midpoint-self.cycles[i.clip(0)]).astype(float)/3600,side="left")
        valid = (i>=0)&(j<len(self.leads))&(midpoint-self.cycles[i.clip(0)]>21600)
        i,j = i.clip(0,len(self.cycles)-1),j.clip(0,len(self.leads)-1)
        published = self.received[i,j]
        on_time = valid[:,None]&(published>=0)&(published+buffer_minutes*60<=issue[:,None])
        return self.weather[i,j],np.where(on_time,published,-1)

    def lookup(self,issue,midpoint,buffer_minutes):
        data,published = self.eligible_members(issue,midpoint,buffer_minutes)
        present = (published>=0)[:,:,None,None]&np.isfinite(data)
        count = present.sum(axis=1)
        den = np.maximum(1,count)
        mean = np.where(present,data,0).sum(axis=1)/den
        var = np.where(present,np.square(data-mean[:,None,:,:]),0).sum(axis=1)/den
        summary = np.concatenate([np.where(count>0,mean,np.nan),np.where(count>=2,np.sqrt(var),np.nan)],axis=2)
        selected = np.where(present.any(axis=(2,3)),published,-1)
        used = selected.max(axis=1)
        if np.any((used>=0)&(used+buffer_minutes*60>issue)):
            raise ValueError("A future GEFS member was admitted")
        return summary.reshape(len(issue),-1),used


def clear_sky_flux(midpoints, latitude, longitude):
    """Integrate the original six-hour weather interval at the supplied location."""
    bins = (midpoints+21599)//21600*21600
    endings,inverse = np.unique(bins,return_inverse=True)
    start = (endings[:,None]-21600+900*np.arange(24)).ravel()
    _,_,sun,earth = sun_position(pd.to_datetime(start,unit="s",utc=True),900,latitude,longitude)
    up = np.maximum(sun,0)
    return (1361*earth*up*np.exp(-.14/np.maximum(up,.025))).reshape(-1,24).mean(axis=1)[inverse]


def relative_shortwave(midpoints, features):
    """Compute a six-hour clear-sky normalization at the actual forecast interval."""
    clear = clear_sky_flux(midpoints,37.427,-122.174)
    roof = features[:,2]
    usable = np.isfinite(roof)&(clear>=35)
    ratio = np.divide(roof,clear,out=np.full(len(roof),np.nan),where=usable)
    spread = np.divide(features[:,5],clear,out=np.full(len(roof),np.nan),where=usable)
    return np.clip(ratio,0.,1.25),spread
