"""Features from operational JMA daily ensemble forecasts at GEFCom stations."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from open_solar.features import windows
from open_solar.run import file_hash


DAY = 24 * 3600
NAMES = ("rh850", "rh700", "precipitation")
CLOCKS = (
    "eps_edition_utc",
    "eps_last_file_utc",
    "eps_new_initialization_utc",
    "eps_old_initialization_utc",
    "eps_interval_start_utc",
    "eps_interval_end_utc",
)


class EnsembleArchive:
    def __init__(self, archive, manifest):
        self.hash = file_hash(archive)
        signed = json.loads(manifest.read_text())
        with np.load(archive) as data:
            if tuple(data["names"]) != NAMES or signed["sha256"] != self.hash:
                raise ValueError("The JMA ensemble forecast differs from its original extraction manifest")
            received = data["available"]
            complete = (received >= 0).all(axis=1)
            self.versions = data["edition"][complete]
            self.available = received[complete].max(axis=1)
            self.initialized = self.versions // DAY * DAY
            self.data = data["data"][complete]
            self.cells = np.column_stack((data["lat"], data["lon"]))
        if len(self.versions) != signed["complete_editions"] or np.any(np.diff(self.versions) <= 0):
            raise ValueError("Unexpected JMA ensemble editions")
        if np.any(self.available < self.versions) or not np.isfinite(self.data[:, :, :, 1:]).all():
            raise ValueError("The forecast stamps or source members are incomplete")

    def station_features(self, coordinate):
        latitude, longitude = coordinate
        delta = self.cells - [latitude, longitude]
        distance = delta[:, 0] ** 2 + (delta[:, 1] * np.cos(np.deg2rad(latitude))) ** 2
        indices = np.argsort(distance)[:4]
        weights = 1 / np.maximum(distance[indices], 1e-8)
        weights /= weights.sum()
        values = np.einsum("...j,j->...", self.data[..., indices], weights)
        result = {}
        for lead in range(1, values.shape[3] - 1):
            aligned = np.concatenate((values[:, :, 0, lead + 1], values[:, :, 1, lead]), axis=-1)
            for offset, key in enumerate(NAMES):
                members = aligned[:, offset]
                stats = {
                    f"{key}_mean": members.mean(axis=1),
                    f"{key}_spread": members.std(axis=1),
                }
                if key == "precipitation":
                    stats.update(rain_light=(members > 0.5).mean(axis=1), rain_heavy=(members > 3.0).mean(axis=1))
                else:
                    stats[f"{key}_high"] = (members > 80).mean(axis=1)
                for key, value in stats.items():
                    result.setdefault("eps_" + key, np.full((len(self.versions), values.shape[3]), np.nan))
                    result["eps_" + key][:, lead] = value
            compound = (aligned[:, 0] > 75) & (aligned[:, 1] > 75) & (aligned[:, 2] > 0.5)
            result.setdefault("eps_compound_moisture", np.full((len(self.versions), values.shape[3]), np.nan))
            result["eps_compound_moisture"][:, lead] = compound.mean(axis=1)
        return result

    def locate(self, origin, target, latency_hours):
        index = np.searchsorted(self.versions, origin-latency_hours*3600, side="right")-1
        selected = np.full(len(origin), -1, dtype=int)
        valid_end = (target // DAY + 1) * DAY
        for offset in range(self.data.shape[3]):
            candidate = index - offset
            safe = candidate.clip(0, len(self.versions)-1)
            lead = (valid_end-self.initialized[safe]) // DAY
            possible = (selected<0) & (candidate>=0) & (lead>=1) & (lead+1<self.data.shape[3])
            possible &= self.available[safe] <= origin
            selected[possible] = candidate[possible]
        safe = selected.clip(0, len(self.versions)-1)
        lead = (valid_end-self.initialized[safe]) // DAY
        return safe, lead, valid_end, selected>=0


class EnsembleInputs:
    def __init__(self, original, archive, location, latency):
        self.original, self.archive, self.latency = original, archive, latency
        self.base = original.base
        self.fields = archive.station_features(location)

    def build(self, name, split, mode):
        meta, x, refs = self.original.build(name, split, mode)
        issue, target, _ = windows(self.base.s, name, split, mode)
        origin, midpoint = self.base.unix[issue], self.base.unix[target]+1800
        eps = self.archive
        index, lead, end, available = eps.locate(origin, midpoint, self.latency)
        lookup = lead.clip(0, eps.data.shape[3]-1)
        added = {key:np.where(available, values[index,lookup],np.nan) for key,values in self.fields.items()}
        added["eps_edition_age_hours"] = np.where(available,(origin-eps.versions[index])/3600.,np.nan)
        added["eps_weather_lead_days"] = np.where(available,lead,np.nan)
        times = (eps.versions[index],eps.available[index],eps.initialized[index],eps.initialized[index]-DAY,end-DAY,end)
        for key, stamps in zip(CLOCKS,times):
            meta[key] = pd.to_datetime(stamps,unit="s",utc=True).where(available)
        return meta, pd.concat([x,pd.DataFrame(added,index=x.index,dtype=np.float32)],axis=1), refs


def verify_eps(frame, archive, latency):
    clock = lambda key:pd.to_datetime(frame[key],format="mixed",utc=True)
    issue = clock("issue_utc")
    target = clock("target_start_utc") + pd.Timedelta(minutes=30)
    cols = [clock(key) for key in CLOCKS]
    publication, latest, new, old, start, end = cols
    if any(not col.isna().equals(publication.isna()) for col in cols[1:]):
        raise ValueError("Incomplete ensemble provenance on a prediction")
    if (
        (latest>issue).any()
        or (publication+pd.Timedelta(hours=latency)>issue).any()
        or (latest<publication).any()
        or (new!=old+pd.Timedelta(days=1))[new.notna()].any()
        or (new>publication).any()
        or (target<start).any()
        or (target>=end).any()
        or (end!=start+pd.Timedelta(days=1))[end.notna()].any()
    ):
        raise ValueError("An ensemble forecast or its validity window crossed the recorded clock")
    origin = issue.astype("int64").to_numpy()//10**9
    middle = target.astype("int64").to_numpy()//10**9
    index, lead, _, eligible = archive.locate(origin,middle,latency)
    raw_new = publication.astype("int64").to_numpy()//10**9
    available = publication.notna().to_numpy()
    if not np.array_equal(available,eligible) or not np.array_equal(raw_new[eligible],archive.versions[index[eligible]]):
        raise ValueError("The archived predictions did not use the newest eligible edition")
    used = frame.scored & frame.observed.notna()
    lag = (issue-latest).dt.total_seconds()/3600
    return {
        "scored_observed":int(used.sum()),
        "scored_with_eps":int((used & available).sum()),
        "distinct_editions":int(publication[used].nunique()),
        "forecast_age_hours_quantiles":[float(x) for x in lag[used].dropna().quantile([0,.5,.95,1])],
        "new_group_day_leads_scored":{str(i):int((used & available & (lead==i)).sum()) for i in range(1,archive.data.shape[3]-1)},
        "minimum_buffer_hours":latency,
        "ensemble_members":50,
    }
