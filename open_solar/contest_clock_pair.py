"""Pair all emitted hours in the forecast-release experiment, including observations and training cutoffs."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .run import file_hash, save_json


def check(root, output):
    pairs = []
    keys = ["zone", "step", "target_start_utc", "target_end_utc"]
    cols = [*keys, "issue_utc", "weather_cycle_utc", "history_end_utc", "capacity", "observed", "scored"]
    for branch in ("", "official_rolling"):
        for task in range(1,16):
            rel = Path(branch)/f"gefcom_task_{task:02d}"/"d1"/"test_predictions.csv.gz"
            files = [root/clock/rel for clock in ("previous","midnight")]
            old, new = (pd.read_csv(p, usecols=cols).set_index(keys).sort_index() for p in files)
            if (not old.index.is_unique or not old.index.equals(new.index)
                    or not old[["observed","scored","capacity","history_end_utc"]].equals(
                        new[["observed","scored","capacity","history_end_utc"]])):
                raise ValueError(f"The two information sets differ in more than their release time at {rel}")
            for col, hours in (("issue_utc",1),("weather_cycle_utc",24)):
                clocks = [pd.to_datetime(d[col],utc=True,format="mixed") for d in (old,new)]
                if not (clocks[1]-clocks[0]).eq(pd.Timedelta(hours=hours)).all():
                    raise ValueError("Unexpected difference in forecast issue or station weather cycle")
            pairs.append({"split":branch or "main","task":task,"issued_rows":len(old),"observed_first_day":int(
                (old.scored & old.observed.notna()).sum()),"previous_sha256":file_hash(files[0]),"midnight_sha256":file_hash(files[1])})
    save_json(output,{"paired_forecast_products":len(pairs),"identical_targets_meter_and_calibration_cutoff":True,
                      "power_issue_difference_hours":1,"native_weather_difference_hours":24,"pairs":pairs})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    check(a.run,a.output)
