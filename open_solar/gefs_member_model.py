"""Build member-level precipitation, cloud and radiation predictors from original GEFS."""
from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import front_risk
from .gefs_risk_inputs import EnsembleWeather, clear_sky_flux
from .run import file_hash


COORDINATES = ((37.427,-122.174),(37.8,-124.2),(41.6,-124.4))


def fraction(observed, event):
    n = observed.sum(axis=1)
    votes = (observed&event).sum(axis=1)
    return np.divide(votes,n,out=np.full(n.shape,np.nan),where=n>=2)


class MemberWeather(EnsembleWeather):
    def __init__(self, path, events=False, member_count=21):
        super().__init__(path)
        if self.weather.shape[2]!=member_count:
            raise ValueError("GEFS member count differs from its registered comparator")
        self.events = events

    def lookup(self, issue, midpoint, buffer_minutes):
        moments, current_end = super().lookup(issue,midpoint,buffer_minutes)
        if not self.events:
            return moments,current_end
        data, stamp = self.eligible_members(issue,midpoint,buffer_minutes)
        before, earlier = self.eligible_members(issue,midpoint-6*3600,buffer_minutes)
        valid = (stamp>=0)[:,:,None,None]&np.isfinite(data)
        rain, cloud, sw = (data[...,j] for j in range(3))
        rain_ok, cloud_ok, sw_ok = (valid[...,j] for j in range(3))
        clear = np.stack([clear_sky_flux(midpoint,*site) for site in COORDINATES],axis=-1)
        transmission = np.divide(sw,clear[:,None,:],out=np.full_like(sw,np.nan),where=clear[:,None,:]>=35)
        low_radiation = fraction(sw_ok & np.isfinite(transmission),transmission<.5)
        wet_upwind = before[:,:,2,0] >= .5
        paired_upwind = ((earlier>=0)&np.isfinite(before[:,:,2,0])&rain_ok[:,:,0])
        arrival = fraction(paired_upwind,wet_upwind&(rain[:,:,0]>=.5))
        passing_north = fraction(paired_upwind,wet_upwind&(rain[:,:,0]<.1))
        paired_receipts = np.where(paired_upwind,earlier,-1).max(axis=1)
        latest = np.maximum(current_end,paired_receipts)
        if np.any((latest>=0)&(latest+buffer_minutes*60>issue)):
            raise ValueError("A member's earlier lead crossed the cutoff")
        features = np.column_stack([moments,
                     fraction(rain_ok,rain>=.5),fraction(rain_ok,rain>=2.),fraction(cloud_ok,cloud>=75),
                     low_radiation,arrival,passing_north])
        return features,latest


SEASON_ANCHORS = np.array([46,137,228,320])


def season_similarity(dates):
    dist = np.abs(np.asarray(dates)[:,None]-SEASON_ANCHORS)
    return np.exp(-.5*(np.minimum(dist,365.25-dist)/55.)**2)


def train_seasons(features, library):
    standard = front_risk.goes.design(library["weather"],library["day"])
    weights = .35+.65*season_similarity(library["day"])
    return {"seasonal_models":[(front_risk.train(features,library["labels"],w),
                                 front_risk.train(standard,library["labels"],w)) for w in weights.T]}


def seasonal_candidates(models, data, ref, prior):
    forecasts,low,dim = front_risk.candidates(models,data,ref,prior)
    standard = front_risk.goes.design(ref["weather"],ref["day"])
    weights = season_similarity(ref["day"])
    weights /= weights.sum(axis=1,keepdims=True)
    low_difference = np.zeros(prior.shape)
    dim_difference = np.zeros(prior.shape)
    for j,(weather,normal) in enumerate(models["seasonal_models"]):
        cold,cloudy = front_risk.probabilities(weather,data,ref["hour"])
        normal_cold,normal_cloudy = front_risk.probabilities(normal,standard,ref["hour"])
        low_difference += weights[:,j,None]*(normal_cold-cold)
        dim_difference += weights[:,j,None]*(normal_cloudy-cloudy)
    means = models["class_means"]
    low_gap = np.stack([np.interp(t,front_risk.day.CENTERS,means[:,1]-means[:,0]) for t in ref["hour"]])
    dim_gap = np.stack([np.interp(t,front_risk.day.CENTERS,means[:,2]-means[:,1]) for t in ref["hour"]])
    amp = ref["amplitude"]
    shift = np.where(amp>.065,amp*(low_gap*low_difference+dim_gap*dim_difference),0.)
    season = np.clip(prior.ravel()+shift.ravel(),-.02,1.1)
    forecasts["seasonal_risk"] = season
    forecasts["seasonal_pool"] = .5*(forecasts.class_mean_adjustment+season)
    return forecasts,low,dim


def main():
    p = front_risk.parser(__doc__)
    p.add_argument("--member-count",type=int,choices=(4,21),required=True)
    p.add_argument("--member-events",action="store_true")
    p.add_argument("--seasonal-risk",action="store_true")
    a = front_risk.arguments(p)
    if not a.gefs or not a.calibrate_risk_effect:
        p.error("Member comparisons require the archive and the historically calibrated risk method")
    extensions = {"member_features":file_hash(Path(__file__)),
                  "member_count":a.member_count,"member_events":a.member_events,"seasonal_risk":a.seasonal_risk}
    factory = partial(MemberWeather,events=a.member_events,member_count=a.member_count)
    with threadpool_limits(limits=a.threads):
        train = train_seasons if a.seasonal_risk else None
        predict = seasonal_candidates if a.seasonal_risk else front_risk.candidates
        front_risk.run(a,ensemble_loader=factory,extra_signatures=extensions,extend_training=train,forecasts=predict)


if __name__=="__main__":
    main()
