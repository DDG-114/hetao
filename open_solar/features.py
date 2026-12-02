"""Features indexed by forecast issue and the start of the target interval."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from .data import DAY, ECMWF_COLS, GFS_COLS, utc_seconds


def product(site, name):
    if name == "near":
        return 1, 0, 1
    if name == "4h":
        return 4*3600//site.step, 3*3600//site.step, 4*3600//site.step
    if name == "d1":
        return 3*site.day, 0, site.day
    raise ValueError(name)


def windows(site, name, split, mode):
    tr, va, n = site.cuts
    lo, hi = {"train": (0, tr), "val": (tr, va), "test": (va, n)}[split]
    horizon, first, stop = product(site, name)
    # The first target interval starts at the issue boundary for near/4h, or next midnight for D+1.
    starts = np.arange(max(lo, site.day*7+1), hi-stop+1)
    if name == "d1":
        clock = site.time[starts]
        starts = starts[(clock.hour == 0) & (clock.minute == 0)]
    elif mode == "train" and name == "4h" and site.step == 900:
        starts = starts[::2]
    if mode == "score":
        steps = np.arange(first, stop)
    elif mode == "train" and name == "d1":
        # Include later product days as well, keeping every first-day label.
        steps = np.r_[np.arange(stop), np.arange(stop, horizon, 4)]
    else:
        steps = np.arange(horizon)
    start = np.repeat(starts, len(steps))
    offset = np.tile(steps, len(starts))
    target = start + offset
    issue = start - int(name == "d1")
    if mode == "train":
        good = (target < hi) & np.isfinite(site.power[target])
        issue, target, offset = issue[good], target[good], offset[good]
    return issue, target, offset


def finite_or(a, fallback):
    return np.where(np.isfinite(a), a, fallback)


class Inputs:
    def __init__(self, site, peers=()):
        self.s = site
        self.peers = tuple(p for p in peers if p.zone != site.zone)
        self.unix = utc_seconds(site.time)
        self.p = site.power
        self.clear = site.solar[:, 4]
        self.annual = 2*np.pi*(np.asarray(site.time.dayofyear)-1)/365.25
        self.clock = 2*np.pi*(np.asarray(site.time.hour)+np.asarray(site.time.minute)/60)/24
        self.rolling = {}
        floor = site.day//24
        for span in sorted(set([2, 4, floor, 2*floor, 4*floor, 8*floor, site.day, 3*site.day])):
            denom = pd.Series(self.clear).rolling(span, min_periods=1).sum().to_numpy()
            numerator = pd.Series(self.p).rolling(span, min_periods=span).sum().to_numpy()
            self.rolling[span] = (numerator / span, np.divide(numerator, denom, out=np.full_like(denom, np.nan), where=denom>.045*span))

    def build(self, name, split, mode):
        site = self.s
        issue, target, offsets = windows(site, name, split, mode)
        last = issue-1
        clear = self.clear[target]
        lead = target-issue+1
        p = self.p
        tx = self.unix[target]
        ix = self.unix[issue]
        f = {"zone": np.full(len(last), site.zone), "lead_hours": lead*site.step/3600,
             "clock_sin": np.sin(self.clock[target]), "clock_cos": np.cos(self.clock[target]),
             "year_sin": np.sin(self.annual[target]), "year_cos": np.cos(self.annual[target])}
        for i, key in enumerate(("sun_east", "sun_north", "sun_up", "plane", "clear")):
            f[key] = site.solar[target, i]
        for lag in (0, 1, 2, 3, 7):
            z = last-lag
            f[f"p_lag{lag}"] = p[z]
            f[f"clear_lag{lag}"] = self.clear[z]
        f["p_change"] = p[last]-p[last-1]
        for span, (mean, ratio) in self.rolling.items():
            f[f"mean{span}"] = mean[last]
            f[f"clear_ratio{span}"] = ratio[last]
        # All reference slots are at least one full interval behind the issue boundary,
        # including leads on days 2 and 3 of a D+1 product.
        lookback = (target-issue)//site.day + 1
        prev = target-lookback*site.day
        if (prev >= issue).any():
            raise AssertionError("History overlaps forecast")
        hist = np.stack([prev-k*site.day for k in range(7)], axis=1)
        hist_p = p[hist]
        hist_clear = self.clear[hist]
        scaled = np.where(hist_clear>.045, hist_p * np.clip(clear[:, None]/np.maximum(hist_clear,.035),.25, 3),
                          hist_p+clear[:, None]-hist_clear)
        for k in (0, 1, 2, 6):
            f[f"slot{k+1}"] = hist_p[:, k]
            f[f"scaled_slot{k+1}"] = scaled[:, k]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            profile = np.nanmedian(scaled, axis=1)
            f["recent3"] = np.nanmean(scaled[:, :3], axis=1)
            f["slot_std"] = np.nanstd(scaled, axis=1)
            ordered = np.sort(scaled, axis=1)
            quantile = .8*np.maximum(np.isfinite(scaled).sum(axis=1)-1, 0)
            lower = np.floor(quantile).astype(int)
            upper = np.ceil(quantile).astype(int)
            rows = np.arange(len(quantile))
            f["slot_q80"] = ordered[rows,lower] + (quantile-lower)*(ordered[rows,upper]-ordered[rows,lower])
        reference = finite_or(profile, clear)
        recent = finite_or(f["recent3"], reference)
        ratio_now = p[last]/np.maximum(self.clear[last], .04)
        ratio_1h = self.rolling[site.day//24][1][last]
        # Correct the contemporaneous clear-sky residual for the sun's changing elevation.
        smart = np.where(self.clear[last]>.085, clear*np.clip(ratio_now, -.03, 1.45),
                         np.where(np.isfinite(ratio_1h), clear*np.clip(ratio_1h, -.03, 1.35), recent))
        smart = finite_or(smart, recent)
        f["smart"] = smart
        f["profile"] = reference
        f["recent"] = recent
        if site.minute_features is not None:
            for j, k in enumerate(("final_min", "final_3min", "final_5min", "minute_ramp", "minute_sd", "minute_range")):
                f[k] = site.minute_features[last, j]
            f["smart_minute"] = np.where(self.clear[last]>.085, clear*np.clip(
                f["final_3min"]/np.maximum(self.clear[last], .04), -.03, 1.45), smart)
        baseline = {
            "persistence": finite_or(p[last], reference),
            "previous_day": finite_or(scaled[:, 0], reference),
            "recent_profile": .55*recent + .45*reference,
            "clear_sky": clear, "smart_persistence": smart,
        }
        if site.minute_features is not None:
            baseline["minute_persistence"] = finite_or(f["smart_minute"], smart)
        vintage = np.full(len(ix), -1, dtype=np.int64)
        regional_vintage = np.full(len(ix), -1, dtype=np.int64)
        if site.ecmwf is not None:
            target_cycle = tx//DAY
            cycle = np.minimum(target_cycle, ix//DAY)
            wrow = target-(target_cycle-cycle)*site.day
            w = site.ecmwf[wrow]
            for j, k in enumerate(ECMWF_COLS):
                f["wx_"+k] = w[:, j]
            f["wx_reused_days"] = target_cycle-cycle
            vintage = np.where(np.isfinite(w[:, 8]), cycle*DAY, -1)
            fraction = np.clip(w[:, 8]/np.maximum(w[:, 10], 20), 0, 1.1)
            f["wx_transmission"] = fraction
            expected = clear*np.clip(fraction/.76, .02, 1.20)
            baseline["weather_physics"] = finite_or(expected, recent)
            # Neighbouring forecasts come from the same available midnight run.
            for delta in (-2, -1, 1, 2):
                adj = wrow + delta
                same_cycle = (self.unix[wrow]//DAY == self.unix[np.clip(adj, 0, len(p)-1)]//DAY)
                nearby = site.ecmwf[np.clip(adj, 0, len(p)-1)]
                f[f"wx_cloud_{delta}"] = np.where(same_cycle, nearby[:, 4], np.nan)
                f[f"wx_solar_{delta}"] = np.where(same_cycle, nearby[:, 8], np.nan)
            last_w = site.ecmwf[last]
            past_fraction = np.clip(last_w[:, 8]/np.maximum(last_w[:, 10], 20), 0, 1.1)
            bias = p[last]-self.clear[last]*np.clip(past_fraction/.76, .02, 1.20)
            f["wx_last_pv_error"] = bias
            baseline["weather_bias"] = finite_or(expected + bias*np.exp(-lead/3), recent)
            for peer in self.peers:
                prefix = f"peer{peer.zone}_"
                f[prefix+"latest"] = peer.power[last]
                f[prefix+"ramp"] = peer.power[last]-peer.power[last-1]
                f[prefix+"clear_ratio"] = peer.power[last]/np.maximum(peer.solar[last, 4],.04)
                f["wx_"+prefix+"flux"] = peer.ecmwf[wrow, 8]
                f["wx_"+prefix+"cloud"] = peer.ecmwf[wrow, 4]
        elif site.gfs is not None:
            w, vintage = site.gfs.lookup(ix, tx)
            for j, k in enumerate(GFS_COLS):
                f["wx_"+k] = w[:, j]
            f["wx_cycle_age_hours"] = np.where(vintage>=0, (ix-vintage)/3600, np.nan)
            fraction = np.clip(w[:, 0]/np.maximum(1361*site.solar[target, 2], 80), 0, 1.1)
            f["wx_transmission"] = fraction
            # Global-radiation intervals often have different averaging windows at sunrise.
            cloud = np.clip(w[:, 1]/100, 0, 1)
            expected = clear*(.60*np.clip(fraction/.76,.05,1.15) + .40*(1-.73*cloud**2))
            baseline["weather_physics"] = finite_or(expected, recent)
        if site.hrrr is not None:
            local, regional_vintage = site.hrrr.interpolated(ix, tx, site.step)
            for j, k in enumerate(site.hrrr.columns):
                f["wx_regional_"+k] = local[:, j]
            for hours in (-2, -1, 1, 2):
                adjacent, _ = site.hrrr.interpolated(ix, tx+hours*3600, site.step)
                f[f"wx_adj_cloud{hours}"] = adjacent[:, 1]
                f[f"wx_adj_low{hours}"] = adjacent[:, 4]
            fraction = np.clip(local[:, 1]/100, 0, 1)
            transmission = 1-.75*fraction**2.4
            f["wx_regional_transmission"] = transmission
            f["wx_regional_age_h"] = np.where(regional_vintage>=0, (ix-regional_vintage)/3600, np.nan)
            ref = finite_or(f["slot_q80"], recent)
            baseline["regional_cloud"] = finite_or(ref*transmission, recent)
            # Compare the same lead and slot on previous days, using those days' own archived cycles.
            change = []
            for back in range(3):
                days = lookback+back
                past, _ = site.hrrr.interpolated(ix-days*DAY, tx-days*DAY, site.step)
                past_fraction = np.clip(past[:,1]/100, 0, 1)
                change.append(scaled[:,back] + ref*(transmission-(1-.75*past_fraction**2.4)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                baseline["regional_change"] = finite_or(np.nanmedian(change, axis=0), recent)
            f["wx_regional_change"] = baseline["regional_change"]
        if np.any(vintage>ix):
            raise AssertionError("Forecast vintage after issue")
        if "weather_physics" in baseline:
            f["wx_physics"] = baseline["weather_physics"]
        meta = pd.DataFrame({"zone": site.zone, "issue_utc": ix, "target_start_utc": tx,
                             "history_end_utc": ix, "weather_cycle_utc": vintage,
                             "regional_cycle_utc": regional_vintage, "step": offsets+1,
                             "month": np.asarray(site.time.year)[target]*100+np.asarray(site.time.month)[target],
                             "truth": p[target]})
        predictors = pd.DataFrame(f, dtype=np.float32)
        predictions = pd.DataFrame(baseline, dtype=np.float32).clip(-.02, 1.1)
        return meta, predictors, predictions
