"""Check ensemble release coverage against the unchanged scored reference clocks."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .jma_epsw_inputs import EnsembleArchive, scored_reference_coverage
from open_solar.run import save_json


CASES = (("utc","4h"),("utc","d1"),("local","d1"))


def utc_seconds(series):
    parsed = pd.to_datetime(series,format="mixed",utc=True).astype("datetime64[ns, UTC]")
    return parsed.astype("int64").to_numpy() // 10**9


def coverage(args):
    archive = EnsembleArchive(args.source/"canberra_epsw.npz",args.source/"source.json")
    rows = []
    for timezone,period in CASES:
        score_rows = []
        epochs = []
        stages = []
        for task in range(1,16):
            key = args.reference / timezone / "official_rolling" / f"gefcom_task_{task:02d}" / period
            frame = pd.read_csv(key/"test_predictions.csv.gz",usecols=["issue_utc","target_start_utc","scored","observed"])
            chosen = frame.loc[frame.scored & frame.observed.notna(),["issue_utc","target_start_utc"]]
            origins = pd.to_datetime(chosen.issue_utc,format="mixed",utc=True)
            hours = origins.dt.tz_convert("Australia/Sydney" if timezone=="local" else "UTC").dt.hour
            if period=="d1" and not (hours==23).all():
                raise ValueError("Day-ahead reference target uses an unexpected issue clock")
            stamps = utc_seconds(chosen.issue_utc)
            midpoints = utc_seconds(chosen.target_start_utc) + 1800
            for latency in (6,24):
                where,ok = scored_reference_coverage(archive,stamps,midpoints,latency)
                age = (stamps[ok]-archive.available[where[ok]])/3600
                same_utc_day = ok & (stamps//86400 == archive.versions[where]//86400)
                row = {"clock":timezone,"product":period,"monthly_task":task,"buffer_hours":latency,
                    "scored_observed":len(chosen),"scored_with_eps":int(ok.sum()),
                    "scored_with_same_utc_day_edition":int(same_utc_day.sum()),"edition_count":len(np.unique(where[ok])),
                    "recorded_release_age_hours_quantiles":np.quantile(age,[0,.10,.50,.90,1]).tolist() if len(age) else []}
                score_rows.append((latency,len(chosen),int(ok.sum()),int(same_utc_day.sum())))
                epochs.append((latency,age))
                stages.append(row)
        score_rows = np.asarray(score_rows)
        for latency in (6,24):
            total,valid,same = score_rows[score_rows[:,0]==latency,1:].sum(axis=0).tolist()
            ages = np.concatenate([a for minutes,a in epochs if minutes==latency])
            rows.append({"clock":timezone,"product":period,"buffer_hours":latency,"scored_observed":total,
                "scored_with_eps":valid,"scored_with_same_utc_day_edition":same,
                "recorded_release_age_hours_quantiles":np.quantile(ages,[0,.10,.50,.90,1]).tolist() if len(ages) else [],
                "tasks":[r for r in stages if r["buffer_hours"]==latency]})
    save_json(args.output,rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","output"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    coverage(a)
