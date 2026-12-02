"""Causal MTSAT station and cloud-motion features for GEFCom."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from open_solar.cloud_motion import TILES
from open_solar.data import sun_position
from open_solar.features import windows
from open_solar.run import file_hash
from open_solar.satellite import LAT, LON


class BandArchive:
    def __init__(self, archive, manifest, reference, band="IR4"):
        self.hash = file_hash(archive)
        self.band = band
        signed = json.loads(manifest.read_text())
        if signed["sha256"]!=self.hash or signed["band"] != band:
            raise ValueError("The original MTSAT scenes differ from the archived manifest")
        with np.load(archive) as data:
            if str(data["band"]) != band or not np.array_equal(data["scan"], reference.times):
                raise ValueError("MTSAT records do not match the reference IR1 scan clocks")
            images = data["image"]
            ok = (data["lengths"]>0) & (images.reshape(len(reference.times),-1).min(axis=1)!=255)
            self.digests = data["sha256"][ok]
            self.source_rows = np.flatnonzero(ok)
            self.epochs = data["scan"][ok]
            self.images, self.latitude, self.longitude = images[ok],data["lat"],data["lon"]
        self.reference = reference
        self.degree_step = (float(self.latitude[0]-self.latitude[1]),float(self.longitude[1]-self.longitude[0]))
        if np.any(np.diff(self.epochs)<=0) or len(self.epochs)!=signed["matching_scans"]:
            raise ValueError("MTSAT coverage does not match the archived scenes")
        times = pd.to_datetime(self.epochs,unit="s",utc=True)
        self.sun = sun_position(times, 0, -35.39,149.10)[2]

    def locate(self, origin, latency, age_limit):
        index = np.searchsorted(self.epochs, origin-latency*60, side="right")-1
        safe = index.clip(0,len(self.epochs)-1)
        age = (origin-self.epochs[safe])/60.
        valid = (index>=0)&(age>=latency)&(age<=latency+age_limit)
        return safe, valid

    def sample(self, idx, cols, rows):
        data = self.images[idx, rows, cols]
        brightness = data / 254. if self.band == "VIS" else 300. - data * 100. / 254.
        return np.where(data == 255, np.nan, brightness)

    def features(self, origin, target, coordinate, latency, day_ahead=False):
        latitude, longitude = coordinate
        r1, c1 = int(np.argmin(abs(LAT-latitude))), int(np.argmin(abs(LON-longitude)))
        tile = int(np.argmin(np.sum((TILES-[r1,c1])**2,axis=1)))
        row = int(np.rint((self.latitude[0]-latitude)/self.degree_step[0]))
        col = int(np.rint((longitude-self.longitude[0])/self.degree_step[1]))
        age_limit = 28 * 60 if self.band == "VIS" and day_ahead else 240
        idx, valid = self.locate(origin, latency, age_limit)
        prior, valid_prior = self.locate(origin - 3600, latency, age_limit)
        valid_prior &= valid & (prior<idx) & (self.epochs[idx]-self.epochs[prior]<=3*3600)
        stamp = np.where(valid,self.epochs[idx],-1)
        previous = np.where(valid_prior,self.epochs[prior],-1)

        local = self.sample(idx,col,row)
        last = self.sample(prior,col,row)
        old = self.reference.raw[self.source_rows[idx],r1,c1]
        ir1 = np.where(old==255,np.nan,300.-old*100./254.)
        values = {"band_hour_change":np.where(valid_prior,local-last,np.nan),
                  "band_scan_sun":self.sun[idx],"band_age_minutes":(origin-self.epochs[idx])/60.}
        if self.band == "VIS":
            values["band_visible_brightness"] = local
            values["band_visible_warm_cloud"] = np.maximum(0., local - .30) * np.clip((ir1 - 240.) / 50., 0., 1.)
        else:
            values = {"band_kelvin":local, "band_minus_ir1_kelvin":local-ir1, **values}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            for distance in (1,3):
                offs=np.array([-distance,0,distance])
                dy,dx=np.meshgrid(offs,offs)
                grid=self.sample(idx[:,None],col+dx.ravel(),row+dy.ravel())
                values[f"band_mean_{distance}"]=np.nanmean(grid,axis=1)
                values[f"band_sd_{distance}"]=np.nanstd(grid,axis=1)
        dy, dx, trust = self.reference.flow[self.source_rows[idx],tile].T
        hours = (target-self.epochs[idx])/3600.
        motion = np.isfinite(dy)&np.isfinite(dx)&(hours<=7)&(hours>=0)
        forward_r = np.rint(row - np.where(motion, dy*hours*.25/self.degree_step[0], 0)).astype(int)
        forward_c = np.rint(col - np.where(motion, dx*hours*.25/self.degree_step[1], 0)).astype(int)
        valid_cell = motion & (forward_r>=0) & (forward_r<len(self.latitude)) & (forward_c>=0) & (forward_c<len(self.longitude))
        upstream = self.sample(idx, forward_c.clip(0,len(self.longitude)-1),forward_r.clip(0,len(self.latitude)-1))
        advected_name = "band_advected_brightness" if self.band == "VIS" else "band_advected_kelvin"
        values[advected_name] = np.where(valid_cell,upstream,np.nan)
        values["band_flow_quality"]=np.where(valid_cell,trust,np.nan)
        if np.any((stamp>=0)&(stamp+latency*60>origin)) or np.any((previous>=0)&(previous+latency*60+3600>origin)):
            raise ValueError("MTSAT scan crossed the publication or change cutoff")
        return {key:np.where(valid,item,np.nan) for key,item in values.items()}, stamp, previous


class BandInputs:
    def __init__(self, original, archive, location, latency):
        self.original, self.archive, self.latency = original,archive,latency
        self.base = original.base
        self.location = location

    def build(self, name, split, mode):
        meta, x, refs = self.original.build(name, split, mode)
        issue, target, _ = windows(self.base.s,name,split,mode)
        origin, midpoint = self.base.unix[issue],self.base.unix[target]+1800
        added, scan, previous = self.archive.features(origin, midpoint, self.location, self.latency, name == "d1")
        channel = self.archive.band.lower()
        for key, stamps in ((f"{channel}_scene_utc",scan), (f"{channel}_previous_scene_utc",previous)):
            meta[key] = pd.to_datetime(stamps,unit="s",utc=True).where(stamps>=0)
        return meta, pd.concat([x,pd.DataFrame(added,index=x.index,dtype=np.float32)],axis=1), refs
