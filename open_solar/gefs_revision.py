"""Compare original GEFS runs over identical six-hour target intervals."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import front_risk
from .gefs_member_model import fraction
from .gefs_risk_inputs import EnsembleWeather
from .run import file_hash


class RevisionWeather(EnsembleWeather):
    def __init__(self, path, previous):
        super().__init__(path)
        with np.load(path,allow_pickle=False) as new:
            forecast_members = tuple(new["members"])
        with np.load(previous,allow_pickle=False) as z:
            self.older_cycle, self.older_target = z["cycle"],z["target_cycle"]
            self.older, self.arrivals = z["weather"],z["received_utc"]
            ordered = (tuple(z["members"])==forecast_members and
                       tuple(z["sites"])==("roof","west_offshore","northwest") and
                       tuple(z["variables"])==("precipitation","cloud","shortwave"))
            leads = z["leads"]
            same_time = np.array_equal(leads,[18,24,30,36]) and np.array_equal(z["target_leads"],self.leads)
        if (not ordered or not same_time or not np.array_equal(self.older_target,self.cycles)
                or not np.all(self.older_cycle == self.cycles-6*3600)
                or self.older.shape!=self.weather.shape or self.arrivals.shape!=self.received.shape
                or len(forecast_members)!=4):
            raise ValueError("Prior and latest GEFS periods cannot be paired")
        if np.any((self.arrivals>=0)&(self.arrivals<self.older_cycle[:,None,None])):
            raise ValueError("Previous weather archive arrives before its original issue")

    def lookup(self, issue, midpoint, buffer_minutes):
        moments,latest = super().lookup(issue,midpoint,buffer_minutes)
        current,published = self.eligible_members(issue,midpoint,buffer_minutes)
        row = np.searchsorted(self.cycles,issue,side="right")-1
        row = row.clip(0,len(self.cycles)-1)
        j = np.searchsorted(self.leads,(midpoint-self.cycles[row])/3600,side="left")
        j = j.clip(0,len(self.leads)-1)
        old = self.older[row,j]
        old_time = self.arrivals[row,j]
        available = (published>=0)&(old_time>=0)&(old_time+buffer_minutes*60<=issue[:,None])
        common = available[:,:,None,None]&np.isfinite(old)&np.isfinite(current)
        diff = current-old
        count = common.sum(axis=1)
        total = np.where(common,diff,0).sum(axis=1)
        mean = np.divide(total,count,out=np.full(total.shape,np.nan),where=count>=2)
        mse = np.where(common,(diff-mean[:,None])**2,0).sum(axis=1)
        std = np.sqrt(np.divide(mse,count,out=np.full(total.shape,np.nan),where=count>=2))
        joined = np.column_stack([moments,
                                 mean.reshape(len(issue),-1),std.reshape(len(issue),-1),
                                 fraction(common[:,:,:,0],diff[:,:,:,0]>=.5),
                                 fraction(common[:,:,:,1],diff[:,:,:,1]>=10),
                                 fraction(common[:,:,:,2],diff[:,:,:,2]<=-35)])
        prior = np.where(common.any(axis=(2,3)),old_time,-1).max(axis=1)
        used = np.maximum(prior,latest)
        if np.any((used>=0)&(used+buffer_minutes*60>issue)):
            raise ValueError("A prior forecast source arrived after its cutoff")
        return joined,used


def main():
    p = front_risk.parser(__doc__)
    p.add_argument("--prior-gefs",type=Path,required=True)
    p.add_argument("--prior-source",type=Path,required=True)
    a = front_risk.arguments(p)
    if not a.gefs or not a.calibrate_risk_effect or a.frontal:
        p.error("Run cycle revisions on the fixed four-member calibrated experiment")
    digest = file_hash(a.prior_gefs)
    if json.loads(a.prior_source.read_text())["sha256"]!=digest:
        raise ValueError("Prior cycle dataset and archived source record differ")
    fingerprints = {"gefs_prior_cycle":digest,"gefs_prior_source":file_hash(a.prior_source),
                    "revision_code":file_hash(Path(__file__))}
    build = partial(RevisionWeather, previous=a.prior_gefs)
    with threadpool_limits(limits=a.threads):
        front_risk.run(a,ensemble_loader=build,extra_signatures=fingerprints)


if __name__=="__main__":
    main()
