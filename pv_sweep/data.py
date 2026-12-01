from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

TIME = "Time(year-month-day h:m:s)"
POWER = "Power (MW)"
MET = (
    "Total solar irradiance (W/m2)", "Direct normal irradiance (W/m2)",
    "Global horizontal irradiance (W/m2)", "Air temperature (°C)",
    "Atmosphere (hpa)", "Relative humidity (%)",
)
SITE = re.compile(r"solar station site (\d+) \(nominal capacity-([\d.]+)mw\)", re.I)
TASKS = {"15min": (1, 0, 1), "4h": (16, 12, 16), "d1": (288, 0, 96)}
CADENCE = pd.Timedelta(minutes=15)


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    frame.columns = [" ".join(str(x).strip().split()) for x in frame.columns]
    if TIME not in frame or POWER not in frame:
        raise ValueError(f"Missing {TIME} or {POWER}")
    ticks = pd.DatetimeIndex(pd.to_datetime(frame.pop(TIME), errors="coerce"))
    if ticks.tz is not None:
        ticks = ticks.tz_convert("Asia/Shanghai").tz_localize(None)
    frame.index = ticks
    frame = frame[~frame.index.isna()]
    # A repeated timestamp is ambiguous. Exclude all copies of that measurement.
    frame = frame[~frame.index.duplicated(keep=False)].sort_index()
    columns = (POWER,) + MET
    frame = frame.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    return frame.where(np.isfinite(frame) & frame.ne(-99))


def _station_frames(data: Path, raw: Path | None, allow_cleaned: bool):
    def read_station(name, csv_file, raw_xlsx):
        match = SITE.search(name)
        if not match:
            return None
        site, capacity = int(match[1]), float(match[2])
        if capacity <= 0:
            raise ValueError(f"Bad station capacity: {name}")
        clean = _clean(pd.read_csv(csv_file))
        if clean.empty:
            raise ValueError(f"Empty station: {name}")
        grid = pd.date_range(clean.index[0], clean.index[-1], freq=CADENCE)
        if not clean.index.isin(grid).all():
            raise ValueError(f"Timestamp is off the 15-minute grid: {name}")
        if raw_xlsx is None:
            if not allow_cleaned:
                raise FileNotFoundError(f"Original workbook missing for {name}; provide the archive or --raw")
            observed = clean
        else:
            observed = _clean(pd.read_excel(raw_xlsx, engine="openpyxl"))
        return site, capacity, observed.reindex(grid), raw_xlsx is not None

    rows = []
    if data.is_file():
        with ZipFile(data) as archive:
            items = archive.namelist()
            original = {
                PurePosixPath(name).stem.casefold(): name for name in items
                if "/data_original/solar_stations/" in "/" + name and name.lower().endswith(".xlsx")
            }
            final = [name for name in items if "/data_final/" in "/" + name and name.lower().endswith(".csv")]
            for name in sorted(final):
                stem = PurePosixPath(name).stem.casefold()
                book = BytesIO(archive.read(original[stem])) if stem in original else None
                with archive.open(name) as stream:
                    row = read_station(name, stream, book)
                if row:
                    rows.append(row)
    else:
        dirs = (data / "data/data_final", data / "data_final", data)
        final = next((p for p in dirs if p.is_dir() and any(p.glob("*.csv"))), None)
        if final is None:
            raise FileNotFoundError(f"No station CSV in {data}")
        raw_dir = raw or final.parent / "data_original/solar_stations"
        original = {p.stem.casefold(): p for p in raw_dir.glob("*.xlsx")}
        for p in sorted(final.glob("*.csv")):
            row = read_station(p.name, p, original.get(p.stem.casefold()))
            if row:
                rows.append(row)
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Expected one CSV per photovoltaic station with the site number and capacity in its name")
    return sorted(rows, key=lambda row: row[0])


def _seasons(index: pd.DatetimeIndex):
    slot = np.asarray(index.hour * 4 + index.minute // 15)
    season = np.asarray(index.dayofyear + ((index.month > 2) & ~index.is_leap_year))
    clock = 2 * np.pi * slot / 96
    year = 2 * np.pi * (season - 1) / 366
    calendar = np.stack([np.sin(clock), np.cos(clock), np.sin(year), np.cos(year)], axis=-1)
    return slot, season, calendar


def _climate(power, observed, slot, season, stop):
    means, clear = np.zeros((366, 96)), np.zeros((366, 96))
    train = np.arange(len(power)) < stop
    for q in range(96):
        mask = observed & train & (slot == q)
        p, s = np.clip(power[mask], 0, 1.25), season[mask]
        if not len(p):
            continue
        for day in range(1, 367):
            dist = np.abs(s - day)
            near = p[np.minimum(dist, 366 - dist) <= 21]
            values = near if len(near) >= 4 else p
            means[day - 1, q] = np.mean(values)
            clear[day - 1, q] = np.quantile(values, .95)
    return means[season - 1, slot], clear[season - 1, slot]


def prepare(data: Path, cache: Path, raw: Path | None = None, split="common", allow_cleaned=False):
    stations = _station_frames(data, raw, allow_cleaned)
    indexes = [row[2].index for row in stations]
    common = pd.date_range(max(x[0] for x in indexes), min(x[-1] for x in indexes), freq=CADENCE)
    if split == "common" and len(common) < 1000:
        raise ValueError("Common chronological span is too short")
    month_keys = sorted({x for idx in indexes for x in idx.to_period("M").astype(str)})
    len_max = max(map(len, indexes))
    shape = (len(stations), len_max)
    values = np.zeros((*shape, 7), np.float32)
    calendar = np.zeros((*shape, 4), np.float32)
    climate = np.zeros((*shape, 2), np.float32)
    target = np.zeros(shape, np.float32)
    valid = np.zeros(shape, bool)
    months = np.zeros(shape, np.int16)
    slots = np.zeros(shape, np.int16)
    times = np.zeros(shape, np.int64)
    limits = []
    for k, (site, cap, frame, has_raw) in enumerate(stations):
        size = len(frame)
        if split == "common":
            tr, va = (int(frame.index.searchsorted(common[int(len(common) * fraction)])) for fraction in (.6, .7))
        else:
            tr, va = (int(size * fraction) for fraction in (.6, .7))
        time_slot, season, cal = _seasons(frame.index)
        truth = frame[POWER].to_numpy() / cap
        good = np.isfinite(truth)
        target[k, :size] = np.nan_to_num(truth)
        valid[k, :size] = good
        # Fill historical covariates using preceding measurements only.
        inputs = frame.ffill().fillna(0).to_numpy(dtype=np.float32)
        inputs /= np.array([cap, 1000, 1000, 1000, 50, 1000, 100], np.float32)
        values[k, :size] = np.clip(inputs, -3, 3)
        calendar[k, :size] = cal
        climate[k, :size] = np.stack(_climate(truth, good, time_slot, season, tr), axis=-1)
        months[k, :size] = np.searchsorted(month_keys, frame.index.to_period("M").astype(str))
        slots[k, :size] = time_slot
        times[k, :size] = frame.index.to_numpy(dtype="datetime64[m]").astype("int64")
        limits.append((tr, va, size))
        print(f"site={site:02d} cap_mw={cap:g} rows={size} observed_targets={good.sum()} raw={has_raw}", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    staged = cache.with_name(cache.name + ".tmp")
    with staged.open("wb") as stream:
        np.savez_compressed(stream, values=values, calendar=calendar, climate=climate, target=target,
                            valid=valid, months=months, slots=slots, times=times, limits=np.array(limits),
                            site_ids=np.array([s[0] for s in stations]), caps=np.array([s[1] for s in stations]),
                            has_raw=np.array([s[3] for s in stations]), month_keys=np.array(month_keys), split=np.array(split))
    staged.replace(cache)


def window_index(arrays, task, split, history, stride, lag=0, midnight_train=False, only_site=None):
    horizon, first, stop = TASKS[task]
    rows = []
    for k, (tr, va, size) in enumerate(arrays["limits"]):
        if only_site is not None and only_site != arrays["site_ids"][k]:
            continue
        low, high = {"train": (0, tr), "val": (tr, va), "test": (va, size)}[split]
        starts = np.arange(max(low, history + lag), high - horizon + 1, stride if split == "train" else 1)
        if task == "d1" and (split != "train" or midnight_train):
            # Scan candidate midnights before subsampling to avoid losing every midnight on a non-aligned stride.
            starts = np.arange(max(low, history + lag), high - horizon + 1)
            starts = starts[arrays["slots"][k, starts] == 0]
        prefix = np.r_[0, np.cumsum(arrays["valid"][k])]
        history_end = starts - lag
        complete_past = prefix[history_end] - prefix[history_end - history] == history
        complete_score = prefix[starts + stop] - prefix[starts + first] == stop - first
        starts = starts[complete_past & complete_score]
        rows.append(np.column_stack((np.full(len(starts), k), starts)))
    if not rows or not any(len(row) for row in rows):
        raise ValueError(f"No eligible samples: {task}/{split}, lookback={history}, issue_lag={lag}, site={only_site}")
    return np.concatenate(rows).astype(np.int32, copy=False)


@dataclass(frozen=True)
class Batch:
    past: object
    future: object
    baseline: object
    target: object
    observed: object
    site: object
    month: object


class DeviceData:
    """Keep the small underlying series on device and construct each batch by indexed gather."""

    def __init__(self, arrays, device):
        import torch
        self.device = device
        self.torch = torch
        self.fields = {k: torch.as_tensor(arrays[k], device=device) for k in
                       ("values", "calendar", "climate", "target", "valid", "months")}

    def batch(self, windows, history, horizon, lag, features, ref):
        torch, a = self.torch, self.fields
        s, start = windows.to(torch.long).unbind(1)
        cutoff = start - lag
        delays = torch.arange(history, device=self.device)
        inp = cutoff[:, None] - history + delays
        future_idx = start[:, None] + torch.arange(horizon, device=self.device)
        v = a["values"][s[:, None], inp]
        cal = a["calendar"][s[:, None], inp]
        if features == "power":
            v = v[..., :1]
        elif features in {"dedup", "ramps"}:
            v = torch.cat((v[..., :2], v[..., 4:]), -1)
            if features == "ramps":
                ramp = torch.diff(v[..., :2], dim=1, prepend=v[:, :1, :2])
                v = torch.cat((v, ramp), -1)
        past = torch.cat((v, cal), -1)
        pooled, clear = a["climate"][s[:, None], future_idx].unbind(-1)
        previous = future_idx - 96 * ((future_idx - cutoff[:, None]) // 96 + 1)
        previous = previous[..., None] - 96 * torch.arange(3, device=self.device)
        available = previous >= 0
        previous = previous.clamp_min(0)
        available = available & a["valid"][s[:, None, None], previous]
        candidates = a["values"][s[:, None, None], previous, 0]
        yesterday = torch.where(available[..., 0], candidates[..., 0], pooled)
        counts = available.sum(-1)
        last_three = torch.where(counts > 0, (candidates * available).sum(-1) / counts.clamp_min(1), pooled)
        recent = min(history, 96 if horizon == 288 else 4)
        envelope = a["climate"][s[:, None], inp[:, -recent:], 1].clamp_min(0).sum(1)
        ratio = past[:, -recent:, 0].clamp(0, 1.3).sum(1) / envelope.clamp_min(.001)
        smart = torch.where(envelope[:, None] >= (.18 if horizon < 288 else 1.2),
                            clear * ratio.clamp(0, 1.25)[:, None], last_three)
        blended = (.6 * pooled + .4 * smart) if horizon == 288 else (.2 * pooled + .8 * smart)
        refs = {"direct": torch.zeros_like(pooled), "yesterday": yesterday, "climate": pooled,
                "smart": smart, "blend": blended}
        future = torch.cat((a["calendar"][s[:, None], future_idx],
                            torch.stack((pooled, clear, yesterday, last_three, smart), -1)), -1)
        return Batch(past, future, refs[ref].clamp(0, 1), a["target"][s[:, None], future_idx],
                     a["valid"][s[:, None], future_idx], s, a["months"][s[:, None], future_idx])
