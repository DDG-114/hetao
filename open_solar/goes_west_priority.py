"""Select eligible GOES-West originals while keeping a complete East fallback."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd

from .goes_day_model import CloudArchive, REGIONS
from .run import file_hash, save_json


PROVISIONAL = pd.Timestamp("2019-05-06T00:00:00Z")
LAGS = ("45","90","165")


def sources(east, west):
    for p in (east, west):
        CloudArchive(p)
    first, second = (json.loads(f.read_text()) for f in (east,west))
    if first["regions"]!=second["regions"] or first["lags_minutes"]!=second["lags_minutes"]:
        raise ValueError("The two satellite region definitions or observed times differ")
    a,b = (x["days"] for x in (first,second))
    west_days = {s["date"]:s for s in b}
    if len(west_days)!=len(b) or len({s["date"] for s in a})!=len(a):
        raise ValueError("Repeated satellite date")
    return first,west_days


def west_qualified(day):
    if not day:
        return False
    for delay in LAGS:
        item = day["scans"].get(delay)
        if (item is None or pd.Timestamp(item["scan_start"])<PROVISIONAL
                or not all(item[key]["fraction"] is not None for key in REGIONS)):
            return False
    return True


def merge(east, west, output):
    original, alternatives = sources(east, west)
    choices = []
    counts = Counter()
    selected = []
    for current in original["days"]:
        date = current["date"]
        alternate = alternatives.get(date)
        use_west = west_qualified(alternate)
        if use_west and pd.Timestamp(current["issue"])!=pd.Timestamp(alternate["issue"]):
            raise ValueError("A satellite product crosses the paired forecast clock")
        chosen = alternate if use_west else current
        selected.append(chosen)
        counts["west" if use_west else "east"] += 1
        choices.append({"date":date,"selected":"GOES-17" if use_west else "GOES-16"})
    output.mkdir(parents=True,exist_ok=True)
    p = output/"stanford_goes_west_priority.json"
    catalog = {**original,"source":"GOES-17 eligible provisional cloud mask with GOES-16 fallback","days":selected}
    save_json(p,catalog)
    CloudArchive(p)
    save_json(output/"selection.json",{"earliest_west_scan":PROVISIONAL.isoformat(),"east_sha256":file_hash(east),
              "west_sha256":file_hash(west),"merged_sha256":file_hash(p),"counts":counts,"dates":choices})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("east","west","output"):
        p.add_argument("--"+key,type=Path,required=True)
    options = p.parse_args()
    merge(options.east,options.west,options.output)
