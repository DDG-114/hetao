"""Read the published observations and construct point-in-time weather inputs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares


GFS_COLS = [
    "downward_shortwave_radiation_flux_nn1", "total_cloud_cover_entire_atmosphere_nn1",
    "temperature_2m_above_ground_nn1", "relative_humidity_2m_above_ground_nn1",
    "precipitable_water_entire_atmosphere_nn1", "total_precipitation_surface_nn1",
    "specific_humidity_2m_above_ground_nn1", "u_component_of_wind_10m_above_ground_nn1",
    "v_component_of_wind_10m_above_ground_nn1",
]
ECMWF_COLS = [f"VAR{n}" for n in (78, 79, 134, 157, 164, 165, 166, 167, 169, 175, 178, 228)]
DAY = 86400


def utc_seconds(index):
    return pd.DatetimeIndex(index).tz_convert("UTC").tz_localize(None).to_numpy("datetime64[s]").astype("int64")


class GFS:
    """The archive contains multiple forecasts for a valid hour. Keep the cycle dimension."""
    def __init__(self, directory, latency_hours=6):
        parts = [pd.read_parquet(directory / f"{split}-00000-of-00001.parquet")
                 for split in ("train", "test")]
        df = pd.concat(parts, ignore_index=True)
        issued = utc_seconds(df["creation_time"])
        valid = utc_seconds(df["forecast_time"])
        leads = df["forecast_hours"].to_numpy(dtype=int)
        if not np.array_equal(valid, issued + 3600 * leads):
            raise ValueError("GFS valid time differs from cycle plus lead")
        if df.duplicated(["creation_time", "forecast_hours"]).any():
            raise ValueError("Duplicate forecast vintage")
        self.cycles, rows = np.unique(issued, return_inverse=True)
        self.data = np.full((len(self.cycles), int(leads.max()) + 1, len(GFS_COLS)), np.nan, np.float32)
        self.data[rows, leads] = df[GFS_COLS].to_numpy(np.float32)
        self.latency = int(latency_hours * 3600)

    def lookup(self, issue_time, target_start):
        valid_hour_end = (target_start // 3600 + 1) * 3600
        last = np.searchsorted(self.cycles, issue_time - self.latency, side="right") - 1
        out = np.full((len(last), self.data.shape[2]), np.nan, np.float32)
        vintage = np.full(len(last), -1, np.int64)
        # An older cycle can fill an isolated missing forecast from a newer cycle.
        for back in range(6):
            rows = last - back
            safe = np.maximum(rows, 0)
            lead = (valid_hour_end - self.cycles[safe]) // 3600
            within = (rows >= 0) & (vintage < 0) & (lead >= 1) & (lead < self.data.shape[1])
            idx = np.flatnonzero(within)
            values = self.data[safe[idx], lead[idx]]
            good = np.isfinite(values[:, 0])
            ids = idx[good]
            out[ids] = values[good]
            vintage[ids] = self.cycles[safe[ids]]
        if np.any((vintage >= 0) & (vintage + self.latency > issue_time)):
            raise AssertionError("Weather cycle availability violation")
        return out, vintage


class HRRR(GFS):
    """Regional forecast cycles. Reserve four hours from initialization for model delivery."""
    def __init__(self, file, latency_hours=4):
        d = pd.read_csv(file)
        self.columns = [f"{v}_{s}" for v in ("tcdc", "lcdc", "hcdc", "temperature")
                        for s in ("point", "area_mean", "area_sd")]
        if d.duplicated(["cycle_utc", "lead_h"]).any():
            raise ValueError("Duplicate HRRR vintage")
        self.cycles, rows = np.unique(d.cycle_utc.to_numpy(np.int64), return_inverse=True)
        leads = d.lead_h.to_numpy(int)
        self.data = np.full((len(self.cycles), int(leads.max())+1, len(self.columns)), np.nan, np.float32)
        self.data[rows, leads] = d[self.columns].to_numpy(np.float32)
        self.latency = latency_hours*3600

    def interpolated(self, issue_time, target_start, step):
        right, vintage = self.lookup(issue_time, target_start)
        left, previous = self.lookup(issue_time, target_start-3600)
        fraction = ((target_start%3600 + step/2)/3600)[:, None]
        both = ((previous==vintage) & (vintage>=0))[:, None] & np.isfinite(left)
        return np.where(both, left*(1-fraction)+right*fraction, right), vintage


def sun_position(index, step, latitude, longitude):
    # Solar position at interval midpoint, in UTC. Longitude is positive east.
    mid = index.tz_convert("UTC") + pd.Timedelta(seconds=step / 2)
    hour = np.asarray(mid.hour + mid.minute / 60 + mid.second / 3600)
    phase = 2 * np.pi / 365 * (np.asarray(mid.dayofyear) - 1 + (hour - 12) / 24)
    eq = 229.18 * (.000075 + .001868*np.cos(phase) - .032077*np.sin(phase)
                   - .014615*np.cos(2*phase) - .040849*np.sin(2*phase))
    declination = (.006918 - .399912*np.cos(phase) + .070257*np.sin(phase)
                   - .006758*np.cos(2*phase) + .000907*np.sin(2*phase)
                   - .002697*np.cos(3*phase) + .00148*np.sin(3*phase))
    angle = np.deg2rad((hour * 60 + 4 * longitude + eq) / 4 - 180)
    lat = np.deg2rad(latitude)
    east = -np.cos(declination) * np.sin(angle)
    north = np.cos(lat)*np.sin(declination) - np.sin(lat)*np.cos(declination)*np.cos(angle)
    up = np.sin(lat)*np.sin(declination) + np.cos(lat)*np.cos(declination)*np.cos(angle)
    distance = 1 + .033*np.cos(2*np.pi * np.asarray(mid.dayofyear) / 365)
    return east, north, up, distance


def ecmwf_increment(frame):
    wx = frame[ECMWF_COLS].copy()
    # Source labels are hour endings. The caller has already shifted to interval starts.
    reset = np.asarray(frame.index.hour == 0)
    for col in ("VAR169", "VAR175", "VAR178", "VAR228"):
        orig = wx[col].to_numpy()
        increments = np.diff(orig, prepend=np.nan)
        increments[reset] = orig[reset]
        wx[col] = np.maximum(increments, 0) / (1 if col == "VAR228" else 3600)
    return wx.to_numpy(dtype=np.float32)


def geometry(index, step, power, train_end, weather):
    if weather is None:
        lat, lon, tilt, azimuth = 37.427, -122.174, 22.5, 195.
    else:
        # Fit the solar clock to training-period ECMWF top-of-atmosphere net shortwave radiation.
        # The returned parameters are proxies for anonymised stations.
        locs = np.arange(0, train_end, 3)
        toa = weather[locs, ECMWF_COLS.index("VAR178")]
        ok = np.isfinite(toa)
        subset = index[locs[ok]]
        def residual(params):
            _, _, z, distance = sun_position(subset, step, params[0], params[1])
            return params[2] * np.maximum(z, 0) * distance - toa[ok]
        fit = least_squares(residual, [-32, 145, 1350], bounds=([-49, 110, 1000], [-10, 157, 1550]))
        lat, lon = fit.x[:2]
        tilt, azimuth = abs(lat)*.7, 0.
    east, north, up, distance = sun_position(index, step, lat, lon)
    beta, az = np.deg2rad([tilt, azimuth])
    incidence = up*np.cos(beta) + (east*np.sin(az)+north*np.cos(az))*np.sin(beta)
    poa = np.where(up > 0, distance*(.12*np.maximum(up, 0) +
                   np.maximum(incidence, 0)*np.exp(-.14 / np.maximum(up, .03))), 0)
    # Calibrate the upper PV envelope from training data only, including morning/evening asymmetry.
    mask = (np.arange(len(power)) < train_end) & np.isfinite(power) & (poa > .08)
    ratio = np.divide(power, np.maximum(poa, .03))
    scale = np.quantile(ratio[mask], .85)
    bins = (east > 0).astype(int)*6 + np.minimum(5, np.floor(np.maximum(up, 0)*6).astype(int))
    factors = np.full(12, scale)
    for group in range(len(factors)):
        values = ratio[mask & (bins == group)]
        if len(values) >= 30:
            factors[group] = np.quantile(values, .85)
    clear = np.clip(poa*factors[bins], 0, 1.1)
    return np.column_stack((east, north, up, poa, clear)).astype(np.float32)


@dataclass
class Site:
    dataset: str
    zone: int
    capacity: float
    time: pd.DatetimeIndex
    power: np.ndarray
    n: int
    step: int
    solar: np.ndarray
    ecmwf: np.ndarray | None = None
    gfs: GFS | None = None
    minute_features: np.ndarray | None = None
    hrrr: HRRR | None = None

    @property
    def day(self):
        return DAY // self.step

    @property
    def cuts(self):
        return int(self.n*.6), int(self.n*.7), self.n


def _padded(index):
    return index.append(pd.date_range(start=index[-1]+index.freq, periods=3*DAY//int((index[1]-index[0]).total_seconds())+2, freq=index.freq))


def load_sites(root, dataset, task=1, weather_dir=None, regional=None, coverage="calendar"):
    root = Path(root)
    if dataset == "skippd":
        raw = pd.read_csv(root / "skippd/raw_pv/2019_pv_raw.csv", parse_dates=["Date"]).set_index("Date")
        # The original meter uses local civil time and each timestamp starts a one-minute average.
        raw.index = raw.index.tz_localize("America/Los_Angeles", ambiguous="infer", nonexistent="raise")
        if raw.index.has_duplicates or not raw.index.is_monotonic_increasing:
            raise ValueError("Duplicate or out-of-order minute reading")
        pv = raw["Huang_E4102_kW"].astype(float) / 30.
        minute_grid = pd.date_range("2019-01-01", "2020-01-01", freq="min", inclusive="left", tz=raw.index.tz)
        minute = pv.reindex(minute_grid).to_numpy().reshape(-1, 15)
        idx = pd.date_range("2019-01-01", "2020-01-01", freq="15min", inclusive="left", tz=raw.index.tz)
        # Missing any minute invalidates this quarter's label; retain observed standby consumption.
        p = minute.mean(axis=1)
        extra = np.column_stack((minute[:, -1], minute[:, -3:].mean(axis=1), minute[:, -5:].mean(axis=1),
                                 minute[:, -1]-minute[:, -5], minute.std(axis=1), minute.max(axis=1)-minute.min(axis=1)))
        if coverage == "available":
            end = np.flatnonzero(np.isfinite(p))[-1]+1
            idx, p, extra = idx[:end], p[:end], extra[:end]
        idx_all = _padded(idx)
        y = np.pad(p, (0, len(idx_all)-len(idx)), constant_values=np.nan)
        extra = np.pad(extra, ((0, len(y)-len(p)), (0, 0)), constant_values=np.nan)
        gfs = GFS(Path(weather_dir)) if weather_dir else None
        return [Site(dataset, 1, 30., idx_all, y, len(idx), 900,
                     geometry(idx_all, 900, y, int(len(idx)*.6), None), gfs=gfs, minute_features=extra,
                     hrrr=HRRR(regional) if regional else None)]

    if dataset != "gefcom" or not 1 <= task <= 15:
        raise ValueError("Expected skippd or a GEFCom2014 task number 1–15")
    folder = root / f"gefcom2014_solar/Solar/Task {task}"
    tr = pd.read_csv(folder / f"train{task}.csv", usecols=["ZONEID", "TIMESTAMP", "POWER"])
    # In task 15 the predictors CSV also contains POWER. Only the published weather fields are read.
    wx = pd.read_csv(folder / f"predictors{task}.csv", usecols=["ZONEID", "TIMESTAMP", *ECMWF_COLS])
    for frame in (tr, wx):
        frame["TIMESTAMP"] = pd.to_datetime(frame["TIMESTAMP"], format="%Y%m%d %H:%M", utc=True)-pd.Timedelta(hours=1)
        if frame.duplicated(["ZONEID", "TIMESTAMP"]).any():
            raise ValueError("Duplicate zone/time record")
    idx = pd.date_range(tr.TIMESTAMP.min(), tr.TIMESTAMP.max(), freq="h")
    idx_all = _padded(idx)
    sites = []
    for zone, data in tr.groupby("ZONEID", sort=True):
        y = data.set_index("TIMESTAMP").POWER.reindex(idx_all).to_numpy()
        wx_frame = wx[wx.ZONEID == zone].set_index("TIMESTAMP").reindex(idx_all)
        met = ecmwf_increment(wx_frame)
        sites.append(Site(dataset, int(zone), 1., idx_all, y, len(idx), 3600,
                          geometry(idx_all, 3600, y, int(len(idx)*.6), met), ecmwf=met))
    if len(sites) != 3:
        raise ValueError("Expected three GEFCom2014 solar zones")
    return sites
