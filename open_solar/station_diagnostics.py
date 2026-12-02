"""Compare issued D+1 forecasts to later Bay Area cloud reports, for error attribution only."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import utc_seconds
from .mos import Archive
from .run import file_hash, save_json


def summarize(previous,current,archive,observations,folder):
    folder.mkdir(parents=True,exist_ok=True)
    prev,new = [pd.read_csv(p,low_memory=False) for p in (previous,current)]
    for k in ("issue_utc","target_start_utc","zone","step","scored"):
        np.testing.assert_array_equal(prev[k],new[k])
    np.testing.assert_allclose(prev.observed,new.observed,rtol=0,atol=1e-7,equal_nan=True)
    keep = prev.scored & prev.observed.notna()
    issue, target = (pd.DatetimeIndex(pd.to_datetime(prev.loc[keep,k],format="mixed",utc=True)) for k in
                     ("issue_utc","target_start_utc"))
    when = target.tz_convert("America/Los_Angeles")
    issued,_,_ = Archive(archive).features(utc_seconds(issue),utc_seconds(target)+450,6)
    y = prev.loc[keep,"observed"].to_numpy()
    p0,p1 = prev.loc[keep,"prediction"].to_numpy(),new.loc[keep,"prediction"].to_numpy()
    q = pd.DataFrame(dict(day=when.strftime("%Y-%m-%d"),month=when.strftime("%Y-%m"),hour=when.hour,
        measured_kw=y,previous_kw=p0,mos_kw=p1,issued_cloud=issued.mos_cover.to_numpy(),
        previous_sse=(p0-y)**2,mos_sse=(p1-y)**2))
    daily = q.groupby(["month","day"]).agg(quarter_hours=("measured_kw","size"),
        previous_sse=("previous_sse","sum"),mos_sse=("mos_sse","sum")).reset_index()
    for key in ("previous","mos"):
        daily[key+"_pct_month_sse"] = 100*daily[key+"_sse"]/daily.groupby("month")[key+"_sse"].transform("sum")
    q = q[q.hour.between(9,15)].copy()
    hourly = q.groupby(["day","hour"]).agg(measured_kw=("measured_kw","mean"),previous_kw=("previous_kw","mean"),
        mos_kw=("mos_kw","mean"),issued_cloud=("issued_cloud","mean")).reset_index()
    metar = pd.read_csv(observations,low_memory=False)
    if not set(metar.station.unique())<={"PAO","NUQ"}:
        raise ValueError("Unexpected observation station")
    stamps = pd.to_datetime(metar.valid,utc=True).dt.tz_convert("America/Los_Angeles")
    metar["day"],metar["hour"] = stamps.dt.strftime("%Y-%m-%d"),stamps.dt.hour
    layers = metar[[f"skyc{i}" for i in range(1,5)]]
    recognized = layers.isin(["SKC","CLR","FEW","SCT","BKN","OVC","VV"]).any(axis=1)
    broken = layers.isin(["BKN","OVC","VV"])
    heights = metar[[f"skyl{i}" for i in range(1,5)]].apply(pd.to_numeric,errors="coerce").to_numpy()
    metar["broken"] = broken.any(axis=1)
    metar["ceiling_ft"] = pd.DataFrame(np.where(broken,heights,np.nan)).min(axis=1)
    for code in ("PAO","NUQ"):
        local = metar[recognized & metar.station.eq(code)]
        grouped = local.groupby(["day","hour"]).agg(reports=("broken","size"),
                       broken_or_overcast=("broken","sum"),mean_ceiling_ft=("ceiling_ft","mean"))
        hourly = hourly.merge(grouped.add_prefix(code+"_"),on=["day","hour"],how="left",validate="one_to_one")
    hourly.to_csv(folder/"hourly_cloud_diagnostics.csv",index=False,float_format="%.6f")
    daily.to_csv(folder/"daily_cloud_diagnostics.csv",index=False,float_format="%.6f")
    save_json(folder/"sources.json",{p.name+("_old" if p==previous else "_new" if p==current else ""):file_hash(p)
        for p in (previous,current,observations,archive/"source.json")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("previous","current","archive","observations","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    summarize(a.previous,a.current,a.archive,a.observations,a.output)
