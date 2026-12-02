"""Retrieve the historical NWS station forecasts held by the Iowa Environmental Mesonet."""
from __future__ import annotations

import argparse
from datetime import date
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import json
from pathlib import Path
import time

import requests

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
STATIONS = ("KPAO", "KNUQ", "KSJC")
MODELS = ("NAM", "GFS", "NBS")


def boundaries(model):
    if model == "NBS":
        return [date(2018, 11, 7), date(2019, 1, 1), date(2019, 4, 1),
                date(2019, 7, 1), date(2019, 10, 1), date(2020, 1, 1)]
    return [date(2016, 12, 29), date(2017, 7, 1), date(2018, 1, 1),
            date(2018, 7, 1), date(2019, 1, 1), date(2019, 7, 1), date(2020, 1, 1)]


def retry_seconds(value, default):
    if not value:
        return default
    try:
        return max(default, float(value))
    except ValueError:
        return max(default, parsedate_to_datetime(value).timestamp() - time.time())


def fetch(session, params):
    for attempt in range(8):
        try:
            response = session.get(URL, params=params, timeout=(25, 180))
            if response.status_code in (429, 500, 502, 503, 504):
                wait = retry_seconds(response.headers.get("Retry-After"), min(120, 5 * 2**attempt))
                print("retry", response.status_code, params, wait, flush=True)
                time.sleep(wait)
                continue
            response.raise_for_status()
            body = response.content
            if not body.startswith(b"runtime,ftime,model,"):
                if body.strip() in (b"", b"No data was found", b"No data found"):
                    body = b"runtime,ftime,model,station\n"
                else:
                    raise ValueError("Unexpected MOS response " + repr(body[:180]))
            return response.url, body
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 7:
                raise
            time.sleep(min(90, 5 * 2**attempt))
    raise RuntimeError("MOS service remains unavailable")


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    with requests.Session() as session:
        for model in MODELS:
            edges = boundaries(model)
            for station in STATIONS:
                for start, stop in zip(edges, edges[1:]):
                    params = dict(station=station, model=model, format="csv",
                                  sts=f"{start}T00:00Z", ets=f"{stop}T00:00Z")
                    url = requests.Request("GET", URL, params=params).prepare().url
                    name = f"{model}_{station}_{start}_{stop}.csv.gz"
                    path = folder/name
                    if path.exists():
                        body = gzip.decompress(path.read_bytes())
                    else:
                        url, body = fetch(session, params)
                        temp = path.with_suffix(".part")
                        temp.write_bytes(gzip.compress(body, compresslevel=4, mtime=0))
                        temp.replace(path)
                        print(name, len(body), flush=True)
                        time.sleep(2.5)
                    manifest.append(dict(file=name, station=station, model=model, url=url,
                                         start_inclusive=str(start), end_exclusive=str(stop),
                                         csv_sha256=hashlib.sha256(body).hexdigest(),
                                         csv_bytes=len(body), data_rows=max(0,len(body.splitlines())-1)))
    doc = {"provider":"Iowa Environmental Mesonet NWS MOS archive", "requests":manifest}
    temp = folder/"inventory.tmp"
    temp.write_text(json.dumps(doc, indent=2)+"\n")
    temp.replace(folder/"inventory.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args().output)
