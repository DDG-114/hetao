"""Retrospective GEFCom decomposition of same-target regional and station forecast errors."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .gefcom_issue_blend import BASELINES, CASES, freeze_inputs, manifest
from .run import Scoring, file_hash, save_json

NAMES = ("incumbent", "ideal_additive_region", "ideal_transmission_region",
         "ideal_untuned_member", "ideal_convex_range")


def one(job):
    release, frozen, clock, horizon, task = job
    scored, geo, predictions, sources = freeze_inputs(release,frozen,clock,horizon,task,"formal")
    qualified = scored.observed.notna().to_numpy()
    actual = scored.observed.to_numpy()[qualified]
    estimates = predictions[qualified]
    base = estimates[:,0]
    residual = actual-base
    index = scored.loc[qualified].index
    key = index.droplevel("zone")
    station = index.get_level_values("zone")
    target = pd.DatetimeIndex(index.get_level_values("target_start_utc"))
    time = target.tz_convert("Australia/Sydney" if clock=="local" else "UTC")
    month = time.year*100+time.month
    matches = pd.DataFrame({"r":residual, "clear":geo.point_clear.to_numpy()[qualified],
                            "group":pd.factorize(key)[0],"station":station})
    groups = matches.groupby("group",sort=False)
    n = groups.station.transform("nunique").to_numpy()
    complete = n==3
    avg = groups.r.transform("mean").to_numpy()
    common = np.where(complete,avg,0.)
    daylight = complete & matches.clear.ge(.12).to_numpy()
    clear = matches.clear.to_numpy()
    dot = matches.assign(dot=clear*residual, energy=clear**2).groupby("group",sort=False)
    numerator = dot["dot"].transform("sum").to_numpy()
    denominator = dot["energy"].transform("sum").to_numpy()
    conditioned = dot.clear.transform("min").to_numpy()>=.12
    can_shift = daylight & conditioned
    coefficient = np.divide(numerator,denominator,out=np.zeros_like(numerator),where=can_shift)
    transfer = coefficient*clear
    deltas = np.abs(actual[:,None]-estimates)
    row = np.arange(len(actual))
    member = estimates[row,np.argmin(deltas,axis=1)]
    convex = np.clip(actual,estimates.min(axis=1),estimates.max(axis=1))
    forecasts = {"incumbent":base,"ideal_additive_region":base+common,"ideal_transmission_region":base+transfer,
                 "ideal_untuned_member":member,"ideal_convex_range":convex}
    output = pd.DataFrame({"zone":station,"month":month,"truth":actual})
    accuracy = {name:Scoring(output).metrics(forecasts[name])["rmse_accuracy"] for name in NAMES}
    sse = {name:float(((curve-actual)**2).sum()) for name,curve in forecasts.items()}
    day = pd.Index(target.tz_convert("Australia/Sydney").date,name="local_day")
    # Contribution by local target date, using the same scoring rows and carried truth.
    sq = pd.Series(residual**2,index=day,dtype=float)
    large = sq.groupby(level=0).sum().nlargest(5)
    details = []
    groups2 = output.groupby(["zone","month"],sort=True).indices
    for (zone,period),where in groups2.items():
        totals = {"clock":clock,"horizon":horizon,"task":task,"zone":int(zone),"month":str(period),
                  "points":len(where),"all_three_station_points":int(complete[where].sum()),
                  "radiation_weighted_complete_daylight":int(can_shift[where].sum())}
        for name,curve in forecasts.items():
            score = ((curve[where]-actual[where])**2).mean()
            totals[name] = 100*(1-float(np.sqrt(score)))
        details.append(totals)
    result = {"clock":clock,"horizon":horizon,"task":task,"observed":len(actual),"three_site_points":int(complete.sum()),
              "all_three_daylight_points":int(can_shift.sum()),"accuracy_pct":accuracy,"sum_squared_errors":sse,
              "fraction_sse_common_3_station_additive":(sse["incumbent"]-sse["ideal_additive_region"])/sse["incumbent"],
              "fraction_sse_common_clear_sky_proportional":(sse["incumbent"]-sse["ideal_transmission_region"])/sse["incumbent"],
              "five_largest_error_dates_shares":{str(day):float(value/sse["incumbent"]) for day,value in large.items()},
              "input_digests":sources}
    return result,details


def main():
    a=argparse.ArgumentParser(description=__doc__)
    for name in ("release","snapshot","output"):
        a.add_argument("--"+name,type=Path,required=True)
    a.add_argument("--jobs",type=int,default=12)
    args=a.parse_args()
    frozen = manifest(args.snapshot)
    work = [(args.release,frozen,c,h,i) for i in range(1,16) for c,h in CASES]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        parts = list(pool.map(one,work,chunksize=3))
    per_task=[case for case,_ in parts]
    per_station_month=[row for _,months in parts for row in months]
    averages=[]
    for clock,horizon in CASES:
        items=[x for x in per_task if (x["clock"],x["horizon"])==(clock,horizon)]
        assert len(items)==15
        error=sum(x["sum_squared_errors"]["incumbent"] for x in items)
        averages.append({"clock":clock,"horizon":horizon,"months":len(items),
            "mean_rmse_accuracy_pct":{k:float(np.mean([x["accuracy_pct"][k] for x in items])) for k in NAMES},
            "months_at_95":{k:sum(x["accuracy_pct"][k]>=95 for x in items) for k in NAMES},
            "shared_additive_fraction_of_sse":1-sum(x["sum_squared_errors"]["ideal_additive_region"] for x in items)/error,
            "shared_clear_sky_fraction_of_sse":1-sum(x["sum_squared_errors"]["ideal_transmission_region"] for x in items)/error})
    args.output.mkdir(parents=True,exist_ok=True)
    scores=args.output/"station_months.csv"
    pd.DataFrame(per_station_month).to_csv(scores,index=False,float_format="%.10f")
    report={"retrospective_use_of_original_target_power":True,"measurements_used_to_compute_hypothetical_error_corrections":True,
            "valid_as_issued_forecast":False,"signed_snapshot_sha256":file_hash(args.snapshot),
            "matched_forecast_models":list(BASELINES),"station_month_table_sha256":file_hash(scores),
            "summary":averages,"tasks":per_task}
    save_json(args.output/"diagnosis.json",report)
    print(json.dumps(averages,indent=2),flush=True)


if __name__=="__main__":
    main()
