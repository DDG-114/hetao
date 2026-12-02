"""Assess paired IR1 transport on the sunlit subset of the precontest pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import sun_position
from .run import file_hash

ERROR_COLUMNS = ("stationary_mse","image_motion_mse","native_motion_mse")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    rows=pd.read_csv(args.pairs)
    issued=pd.to_datetime(rows.issue_utc,utc=True)
    target=issued+pd.to_timedelta(rows.lead_hours,unit="h")
    rows["solar_up"]=sun_position(pd.DatetimeIndex(target),0,-35.3106,149.197)[2]
    rows["utc_hour"]=issued.dt.hour
    findings=[]
    for (lag,lead,method),group in rows.groupby(["delay_hours","lead_hours","method"]):
        subsets={"daylight":group.solar_up>=.15,"low_sun_or_dark":group.solar_up<.15,
                 "common_issue_hours":group.utc_hour>=12}
        for name,eligible in subsets.items():
            support=group[eligible & group.points.gt(0)]
            per_date=support.groupby("date")[list(ERROR_COLUMNS)].mean()
            if not len(per_date):
                continue
            findings.append({"delay_hours":int(lag),"lead_hours":int(lead),"method":method,"scope":name,
                             "observed_dates":len(per_date),"issue_pairs":len(support),"points":int(support.points.sum()),
                             "brightness_rmse":{key:float(value) for key,value in np.sqrt(per_date.mean()).items()}})
    report={"retrospective_subset_of_precontest_image_comparison":True,"daylight_sine_elevation_floor":.15,
            "issue_pairs_sha256":file_hash(args.pairs),"results":findings}
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps([row for row in findings if row["method"]=="all_ir_vis" and row["lead_hours"]==4]),flush=True)


if __name__=="__main__":
    main()
