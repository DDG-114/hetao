"""Fetch and look up contemporaneous Australian METARs from the IEM archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

STATIONS = ("YSCB", "YSWG", "YSSY")
ARCHIVE = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
LAYERS = re.compile(r"\b(FEW|SCT|BKN|OVC|VV)(\d{3}|///)")
AMENDMENT = re.compile(r"\b(?:COR|CC[A-Z]|AMD)\b")
ISSUED = re.compile(r"\b(\d{2})(\d{2})(\d{2})Z\b")
COVER = {"FEW": .1875, "SCT": .4375, "BKN": .75, "OVC": 1., "VV": 1.}
FIELDS = ("low", "middle", "high", "reported_cover", "ceiling_kft", "cavok",
          "visibility_km", "temperature", "dew_spread", "wind_east", "wind_north", "rain")


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    # One batched query avoids concurrent requests to this archive.
    params = [("station", name) for name in STATIONS] + [
        ("network", "AU__ASOS"), ("year1", "2012"), ("month1", "3"), ("day1", "31"),
        ("year2", "2014"), ("month2", "7"), ("day2", "3"), ("tz", "Etc/UTC"),
        ("format", "onlycomma"), ("report_type", "3"), ("report_type", "4"),
        ("latlon", "no"), ("elev", "no"), ("missing", "M"), ("trace", "T"),
        ("direct", "no")] + [("data", k) for k in ("metar", "tmpc", "dwpc", "drct", "sknt", "vsby")]
    for attempt in range(7):
        with requests.get(ARCHIVE, params=params, timeout=(15, 200)) as response:
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 6:
                    response.raise_for_status()
                time.sleep(min(90, 12 * (attempt+1)))
                continue
            response.raise_for_status()
            data = response.content
            url = response.url
        records = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        counts = {code: sum(r.get("station") == code for r in records) for code in STATIONS}
        if min(counts.values()) < 1000:
            raise ValueError(f"Incomplete airport archive {counts}")
        dest = folder/"australia_metar.csv"
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        provenance = {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "reports": counts}
        (folder/"source.json").write_text(json.dumps(provenance, indent=2)+"\n")
        print(json.dumps(provenance), flush=True)
        return


def cloud_fields(report):
    layers = [(COVER[code], float(height)/10 if height != "///" else np.nan, code)
              for code, height in LAYERS.findall(report)]
    # CAVOK concerns visibility and significant low cloud. High cloud remains unobserved.
    cavok = "CAVOK" in report.split()
    no_low = cavok or bool(re.search(r"\b(?:NSC|NCD|SKC|CLR)\b", report))
    amounts = []
    for lower, upper in ((0., 6.5), (6.5, 20.), (20., np.inf)):
        in_band = [cover for cover,h,_ in layers if lower <= h < upper]
        amounts.append(max(in_band) if in_band else (0. if lower == 0 and no_low else np.nan))
    ceiling = [h for _,h,k in layers if k in ("BKN", "OVC", "VV") and np.isfinite(h)]
    return (*amounts, max((c for c,_,_ in layers), default=np.nan), min(ceiling,default=np.nan), float(cavok))


class AirportReports:
    def __init__(self, file):
        frame = pd.read_csv(file, na_values=["M"], low_memory=False)
        frame["valid"] = pd.to_datetime(frame.valid, utc=True)
        self.series = {}
        for station in STATIONS:
            data = frame.loc[frame.station == station].copy()
            raw = data.metar.fillna("").str.upper()
            stamps = raw.str.extract(ISSUED)
            valid = (stamps[0].astype(float).eq(data.valid.dt.day) &
                     stamps[1].astype(float).eq(data.valid.dt.hour) &
                     stamps[2].astype(float).eq(data.valid.dt.minute))
            # Archived corrections can be published after the nominal observation time.
            valid &= ~raw.str.contains(AMENDMENT) & raw.str.contains(r"\b"+station+r"\b")
            data = data.loc[valid].sort_values("valid").drop_duplicates(["valid","metar"])
            # Conflicting reports with the same timestamp have an unknown reception order.
            data = data.loc[~data.valid.duplicated(keep=False)]
            if data.empty:
                raise ValueError(f"No original {station} reports")
            rows = [cloud_fields(str(raw)) for raw in data.metar]
            cloud = np.asarray(rows, dtype=np.float32)
            wind = np.deg2rad(data.drct.to_numpy(dtype=float))
            rain = data.metar.str.contains(r"\b[-+]?(?:SH|TS|FZ)?(?:RA|DZ|SN)").to_numpy(dtype=float)
            values = np.column_stack((cloud, data.vsby*1.609344, data.tmpc, data.tmpc-data.dwpc,
                                      -data.sknt*np.sin(wind), -data.sknt*np.cos(wind), rain))
            self.series[station] = (pd.DatetimeIndex(data.valid).as_unit("s").asi8, values.astype(np.float32))

    def lookup(self, issue, delay_minutes=60):
        if delay_minutes < 1:
            raise ValueError("The issue buffer must be positive")
        features, latest = {}, np.full(len(issue), -1, dtype=np.int64)
        for code, (times, table) in self.series.items():
            def previous(cutoff):
                indices = np.searchsorted(times, cutoff, side="right")-1
                stamp = times[np.maximum(indices,0)]
                usable = (indices >= 0) & (cutoff-stamp <= 3*3600)
                return np.where(usable[:,None],table[np.maximum(indices,0)],np.nan), np.where(usable,stamp,-1)
            cutoff = issue-delay_minutes*60
            current, stamp = previous(cutoff)
            older, _ = previous(cutoff-3*3600)
            prefix = "airport_"+code+"_"
            for j,field in enumerate(FIELDS):
                features[prefix+field] = current[:,j]
                if field in ("low","reported_cover","temperature","dew_spread"):
                    features[prefix+field+"_change3h"] = current[:,j]-older[:,j]
            features[prefix+"age_h"] = np.where(stamp>=0,(issue-stamp)/3600,np.nan)
            latest = np.maximum(latest,stamp)
        if np.any((latest>=0) & (latest+delay_minutes*60>issue)):
            raise ValueError("Airport report after its configured availability cutoff")
        return features, latest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    fetch(parser.parse_args().folder)
