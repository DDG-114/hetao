"""GEFCom-specific tilt, irradiance and causal cloud observations."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cfs_model import CFSInputs
from .features import finite_or, windows

# Azimuth clockwise from north; tilt from horizontal. GEFCom track installation metadata.
GEOMETRY = {1: (38., 36.), 2: (327., 35.), 3: (31., 21.)}


def panel_irradiance(solar, day, zone, ghi, temperature, wind):
    east, north, up = solar[:, :3].T
    azimuth, tilt = np.deg2rad(GEOMETRY[zone])
    incidence = (up*np.cos(tilt) + (east*np.sin(azimuth)+north*np.cos(azimuth))*np.sin(tilt))
    cosine = np.maximum(up, 0.)
    extraterrestrial = 1361.*(1+.033*np.cos(2*np.pi*day/365.))
    kt = np.clip(ghi/np.maximum(extraterrestrial*cosine, 30.), 0., 1.15)
    # Erbs hourly clearness index decomposition and isotropic diffuse transposition.
    diffuse_fraction = np.where(kt<=.22, 1.-.09*kt,
        np.where(kt<=.8, .9511-.1604*kt+4.388*kt**2-16.638*kt**3+12.336*kt**4, .165))
    diffuse = np.maximum(ghi,0.)*np.clip(diffuse_fraction,0.,1.)
    dni = np.where(up>.065, np.clip((ghi-diffuse)/np.maximum(up,.065),0.,extraterrestrial), 0.)
    plane = np.where(up>0, dni*np.maximum(incidence,0.)+
                     diffuse*(1+np.cos(tilt))/2+.2*ghi*(1-np.cos(tilt))/2, 0.)
    # Regional air temperature in kelvin and 10 m wind in m/s.
    cell_c = temperature-273.15 + plane/(25+6.84*np.maximum(0.,wind))
    response = plane/1000.*np.clip(1.-.004*(cell_c-25),.7,1.15)
    return response, plane, diffuse, incidence, kt


class PanelInputs(CFSInputs):
    def __init__(self, site, peers, archive, cells, airport, delay_minutes):
        super().__init__(site, peers, archive, cells)
        self.airport, self.delay = airport, delay_minutes
        # The clear curve contains no measured meteorology from the target day.
        self.day = np.asarray(site.time.dayofyear)
        up = np.maximum(site.solar[:,2],0.)
        irradiance = 1361.*(1+.033*np.cos(2*np.pi*self.day/365.))*up*np.exp(-.14/np.maximum(up,.03))
        potential = panel_irradiance(site.solar,self.day,site.zone,irradiance,298.15,2.)[0]
        training = (np.arange(len(up))<site.cuts[0]) & (potential>.09) & np.isfinite(site.power)
        ratio = site.power / np.maximum(potential,.04)
        if training.sum()<48:
            raise ValueError("Too few training measurements to calibrate array response")
        self.scale = np.quantile(ratio[training],.89)
        # Smooth morning/evening-specific ratios. Every spline value is calibrated on training power only.
        self.clear_panel = np.zeros(len(up),dtype=float)
        for morning in (True,False):
            side = (site.solar[:,0]>0) == morning
            knots = np.arange(.08,1.01,.08)
            gains = []
            for knot in knots:
                group = training & side & (np.abs(up-knot)<.085)
                gains.append(np.quantile(ratio[group],.89) if group.sum()>=28 else self.scale)
            self.clear_panel[side] = potential[side]*np.interp(up[side],knots,gains)
        self.clear_panel = np.clip(self.clear_panel,0.,1.10)
        denom = np.maximum(self.clear_panel,.04)
        self.sky_index = np.where(self.clear_panel>.07, np.clip(site.power/denom,-.02,1.55),np.nan)
        self.cloud_history = {}
        for span in (2,4,8,24,72):
            hist = pd.Series(self.sky_index).rolling(span,min_periods=1)
            self.cloud_history[span] = (hist.mean().to_numpy(),hist.std(ddof=0).to_numpy())

    def build(self,name,split,mode):
        meta, x, refs = super().build(name,split,mode)
        issue, target, _ = windows(self.s,name,split,mode)
        last = issue-1
        wind = np.hypot(x.wx_VAR165.to_numpy(),x.wx_VAR166.to_numpy())
        # All regional weather columns here already reflect the issue-time archive policy.
        response, poa, dhi, angle, kt = panel_irradiance(
            self.s.solar[target],self.day[target],self.s.zone,x.wx_VAR169.to_numpy(),
            x.wx_VAR167.to_numpy(),wind)
        clear = self.clear_panel[target]
        physics = np.clip(finite_or(response*self.scale,refs.weather_physics),-.02,1.1)
        trans = x.wx_cfs_ratio.to_numpy()
        cfs_clear = np.clip(clear*np.clip(trans,0.,1.35),0.,1.1)
        refs["tilted_physics"] = physics
        refs["tilted_cfs"] = finite_or(cfs_clear,physics)
        recent = finite_or(self.sky_index[last], self.cloud_history[8][0][last])
        projected = finite_or(clear*np.clip(recent,0.,1.45),refs.recent_profile)
        refs["tilted_persistence"] = np.clip(projected,-.02,1.1)
        features = {"array_physics":physics,"array_cfs":refs.tilted_cfs,
                    "array_persistence":refs.tilted_persistence,"array_clear":clear,
                    "array_irradiance":poa,"array_diffuse":dhi,"array_incidence":angle,
                    "array_clearness":kt,"array_latest_sky":self.sky_index[last],
                    "array_sky_change":self.sky_index[last]-self.sky_index[last-1]}
        for span,(avg,sd) in self.cloud_history.items():
            features[f"array_sky_mean{span}"] = avg[last]
            features[f"array_sky_sd{span}"] = sd[last]
        # Only old measurements that have already ended are compared between zones.
        for peer in self.peers:
            denom = np.maximum(peer.solar[:,4],.055)
            peer_index = np.where(peer.solar[:,4]>.08,peer.power/denom,np.nan)
            for lag in (0,1,3):
                features[f"array_peer{peer.zone}_gap{lag}"] = peer_index[last-lag]-self.sky_index[last-lag]
        observations, latest = self.airport.lookup(self.unix[issue],self.delay)
        features.update(observations)
        meta["airport_observation_utc"] = pd.to_datetime(latest,unit="s",utc=True).where(latest>=0)
        meta["airport_buffer_minutes"] = self.delay
        return meta, pd.concat([x,pd.DataFrame(features,index=x.index,dtype=np.float32)],axis=1), refs
