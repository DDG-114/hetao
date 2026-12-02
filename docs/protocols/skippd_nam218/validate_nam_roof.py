"""Fit one native NAM irradiance gain and compare fixed pretest-only blend weights."""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
from io import StringIO
from itertools import takewhile
import json
from pathlib import Path

import numpy as np
import pandas as pd

from open_solar.data import sun_position
from open_solar.run import Scoring

TIMEZONE = "America/Los_Angeles"
TRAIN_START = pd.Timestamp("2019-06-18", tz=TIMEZONE)
VAL_START = pd.Timestamp("2019-08-09", tz=TIMEZONE)
VAL_LAST = pd.Timestamp("2019-09-12", tz=TIMEZONE)
BASELINE_SHA256 = "5d5c9e680e710044b42f13a94e7420070506e2192bf0addd4363dbdaed01bf9d"
BLENDS = (0., .25, .50)
NAMEPLATE = 30.
CLEAR_FLOOR = 35.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stamps(times):
    return times.tz_convert("UTC").asi8 // 10**9


def roof(starts):
    idx = pd.to_datetime(starts,utc=True,unit="s")
    east,north,up,exchange = sun_position(idx,900,37.427,-122.174)
    tilt,azimuth = np.deg2rad([22.5,195.])
    projected = up*np.cos(tilt)+(east*np.sin(azimuth)+north*np.cos(azimuth))*np.sin(tilt)
    return .92 * exchange * np.where(up>0,.12*np.maximum(up,0)+np.maximum(projected,0)*np.exp(-.14/np.maximum(up,.03)),0)


def modeled_fraction(cycle, lead_hours, dswrf, latitude, longitude, target_starts):
    original_valid = cycle + lead_hours.astype(np.int64)*3600
    at = pd.to_datetime(original_valid,utc=True,unit="s")
    _,_,up,orbit = sun_position(at,0,latitude,longitude)
    clear = 1361 * orbit * np.maximum(up,0.) * np.exp(-.14 / np.maximum(up,.025))
    eligible = clear>=CLEAR_FLOOR
    normalized = np.divide(dswrf, clear, out=np.full(len(clear),np.nan), where=eligible)
    normalized = np.clip(normalized,0,1.25)
    midpoints = target_starts + 450
    if eligible.sum()<2:
        return np.full(len(target_starts),np.nan)
    transfer=np.full(len(target_starts),np.nan)
    for j in np.flatnonzero(eligible[:-1] & eligible[1:]):
        lo,hi=original_valid[j:j+2]
        use=(midpoints>=lo)&(midpoints<=hi)
        time_offset=(midpoints[use]-lo)/(hi-lo)
        transfer[use]=(1-time_offset)*normalized[j]+time_offset*normalized[j+1]
    return transfer


def native_shape(folder):
    metadata = json.loads((folder/"source.json").read_text())
    archive=folder/"stanford_nam218.npz"
    inventory=folder/"inventory.json.gz"
    if digest(archive)!=metadata["sha256"] or digest(inventory)!=metadata["inventory_sha256"]:
        raise ValueError("Weather archive differs from frozen NAM source receipt")
    with np.load(archive,allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    with gzip.open(inventory,"rt") as f:
        docs=json.load(f)
    coordinates={ (grid["points"]["roof"]["lat"],grid["points"]["roof"]["lon"])
                  for d in docs for grid in d["grid_cells"].values()}
    if len(coordinates)!=1:
        raise ValueError("NAM nearest native roof cell shifts across dates")
    latitude,longitude=coordinates.pop()
    if not np.array_equal(a["lead_h"],[15,18,21,24,27,30]):
        raise ValueError("The registered six three-hourly NAM slots changed")
    if np.any(a["estimated_available_utc"]>a["issue_utc"]):
        raise ValueError("NAM estimated availability crosses the modeled issue")
    complete=np.isfinite(a["values"]).all(axis=(1,2,3))
    i=list(a["sites"]).index("roof")
    j=list(a["variables"]).index("dswrf_wm2")
    if np.any(a["message_sha256"][complete,:,j]=="") or not np.array_equal(a["native_bounds_h"][complete,:,j,0],a["native_bounds_h"][complete,:,j,1]):
        raise ValueError("An instantaneous NAM DSWRF message does not have its native point timing")
    grid = a["issue_utc"][:,None]+900*np.arange(1,97,dtype=np.int64)
    curve=np.full(grid.shape,np.nan)
    for k in np.flatnonzero(complete):
        ratio=modeled_fraction(int(a["cycle"][k]),a["lead_h"],a["values"][k,:,i,j],latitude,longitude,grid[k])
        curve[k]=roof(grid[k])*ratio
    return a,grid,curve,complete,(latitude,longitude),metadata


def original_training(path, cutoff, target):
    with path.open(encoding="utf-8") as stream:
        header=stream.readline()
        last=cutoff.strftime("%Y-%m-%d")
        first=TRAIN_START.strftime("%Y-%m-%d")
        subset=[line for line in takewhile(lambda line:line[:10]<last,stream) if line[:10]>=first]
    raw=pd.read_csv(StringIO(header+"".join(subset)),usecols=["Date","Huang_E4102_kW"],parse_dates=["Date"])
    dates=pd.DatetimeIndex(raw["Date"]).tz_localize(TIMEZONE)
    if not dates.is_unique or not dates.is_monotonic_increasing or dates.max()>=cutoff:
        raise ValueError("Unusable chronological historic PV observations")
    power=pd.Series(raw["Huang_E4102_kW"].to_numpy()/NAMEPLATE,index=dates)
    minute = target[:,None]+np.arange(15,dtype=np.int64)[None,:]*60
    obs=power.reindex(pd.to_datetime(minute.ravel(),unit="s",utc=True)).to_numpy().reshape(-1,15)
    return obs.mean(axis=1)


def block_deltas(index, errors, count=5000):
    local=index.tz_convert(TIMEZONE)
    work=pd.DataFrame(dict(day=local.normalize(),month=local.strftime("%Y-%m"),errors0=errors[:,0]**2,errors1=errors[:,1]**2))
    groups=work.groupby(["month","day"],sort=True).agg(
        sse0=("errors0","sum"),sse1=("errors1","sum"),n=("errors0","count"))
    rng=np.random.default_rng(114)
    boot=[]
    for month in groups.index.unique("month"):
        sample=groups.loc[month].to_numpy()
        n=len(sample)
        draw=rng.integers(0,n,(count,(n+2)//3))
        contiguous=(draw[:,:,None]+np.arange(3))%n
        picked=sample[contiguous.reshape(count,-1)[:,:n]].sum(axis=1)
        boot.append(100*(np.sqrt(picked[:,0]/picked[:,2])-np.sqrt(picked[:,1]/picked[:,2])))
    return np.quantile(np.mean(boot,axis=0),[.025,.975]).tolist()


def compare(args):
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    configure=json.loads(args.frozen.read_text())
    cutoff=pd.to_datetime(configure["training_last_interval_end_utc"],unit="s",utc=True).tz_convert(TIMEZONE)
    if cutoff != pd.Timestamp("2019-08-08",tz=TIMEZONE):
        raise ValueError(f"The incumbent training cutoff changed to {cutoff}")
    if digest(args.baseline)!=BASELINE_SHA256:
        raise ValueError("The independent frozen revision_west pretest replay digest changed")
    use=("target_start_utc","issue_utc","zone","month","truth","prediction_kw","amp_kw")
    baseline=pd.read_csv(args.baseline,usecols=use)
    dt=pd.DatetimeIndex(pd.to_datetime(baseline.target_start_utc,unit="s",utc=True)).tz_convert(TIMEZONE)
    if (len(baseline)!=35*96 or dt.min()!=VAL_START or dt.max()!=VAL_LAST+pd.Timedelta(hours=23,minutes=45)
        or not np.all(np.diff(baseline.target_start_utc)==900)):
        raise ValueError("Official pretest point horizon differs, or a held-out date entered")
    np.testing.assert_allclose(roof(baseline.target_start_utc.to_numpy())*NAMEPLATE,baseline.amp_kw.to_numpy(),rtol=2e-6,atol=1e-5)
    columns=baseline.loc[:,["truth","zone","month"]]
    scorer=Scoring(columns)
    original=baseline.prediction_kw.to_numpy()/NAMEPLATE
    zero=scorer.metrics(original)
    for key in ("mae_accuracy","rmse_accuracy"):
        np.testing.assert_allclose(zero[key],configure[key],rtol=0,atol=2e-8)
    weather,grid,curve,complete,coordinate,source=native_shape(args.nam)
    origin_local=pd.DatetimeIndex(pd.to_datetime(grid[:,0],utc=True,unit="s")).tz_convert(TIMEZONE)
    active=(origin_local>=TRAIN_START)&(origin_local<cutoff)
    selected_grid=grid[active].ravel()
    if selected_grid.max()+900>cutoff.timestamp():
        raise ValueError("Calibration admitted a PV averaging period after the incumbent cutoff")
    prior=original_training(args.meter,cutoff,selected_grid)
    clear_adjusted=curve[active].ravel()
    clean=np.isfinite(prior)&np.isfinite(clear_adjusted)&(clear_adjusted>0)
    predictor=clear_adjusted[clean]
    gain=float(predictor @ prior[clean] / (predictor @ predictor))
    if not 0<gain<2:
        raise ValueError("Fitted PV gain does not plausibly scale the known physical envelope")
    available_days=np.flatnonzero((origin_local>=VAL_START)&(origin_local<=VAL_LAST))
    np.testing.assert_array_equal(grid[available_days].ravel(),baseline.target_start_utc.to_numpy())
    np.testing.assert_array_equal(np.repeat(weather["issue_utc"][available_days],96),baseline.issue_utc.to_numpy())
    source_prediction=np.clip(gain*curve[available_days].ravel(),0,1.10)
    eligible=np.isfinite(source_prediction)
    y=baseline.truth.to_numpy()
    correct=np.isfinite(y)
    score=[]
    for share in BLENDS:
        pred=original.copy()
        pred[eligible]=(1-share)*original[eligible]+share*source_prediction[eligible]
        agg=scorer.metrics(pred)
        got=scorer.metrics(pred,details=True).to_dict(orient="records")
        gains=block_deltas(dt[correct],np.column_stack([original[correct]-y[correct],pred[correct]-y[correct]]))
        point_level=(pred-y)**2
        orig_level=(original-y)**2
        per_day=pd.DataFrame(dict(day=dt.normalize(),se=point_level,original_se=orig_level)).groupby("day").mean()
        score.append(dict(nam_share=share,**agg,month_scores=got,block_bootstrap_95pct_avg_rmse_accuracy_delta=gains,
                          days_improved=int((per_day.se<per_day.original_se).sum()),
                          delta_rmse_accuracy=agg["rmse_accuracy"]-zero["rmse_accuracy"]))
        baseline[f"blend_{int(share*100)}_kw"]=NAMEPLATE*pred
    baseline["nam_supported"]=eligible
    baseline["nam_only_kw"]=source_prediction*NAMEPLATE
    data=output/"validation_only_curves.csv.gz"
    baseline.to_csv(data,index=False,compression={"method":"gzip","mtime":0})
    eligible_days=(eligible.reshape(-1,96).sum(axis=1)>0)
    months=tuple(x["rmse_accuracy"] for x in score[0]["month_scores"])
    robust=[x["nam_share"] for x in score[1:] if min(x["block_bootstrap_95pct_avg_rmse_accuracy_delta"])>0
             and all(m["rmse_accuracy"]>ref for m,ref in zip(x["month_scores"],months))]
    fit_rows=clean.reshape(-1,96).any(axis=1)
    answer=dict(rule="native clear-sky ratio for instantaneous DSWRF >=35 W/m2 denominator, clip to [0,1.25], linearly interpolate only between consecutive daylight native slots, multiply roof envelope then one least-squares gain; fallback on unsupported quarters",
                nam_sha256=source["sha256"],baseline_sha256=BASELINE_SHA256,frozen_sha256=digest(args.frozen),
                timing_status=source["availability_status"],native_roof_coordinates=coordinate,
                gain=gain,training_days=int(fit_rows.sum()),training_quarters=int(clean.sum()),
                train_start=str(TRAIN_START),training_stop_exclusive=str(cutoff),
                validation_days=35,validation_observed_quarters=int(correct.sum()),
                validation_days_complete_native=int(complete[available_days].sum()),validation_days_blended=int(eligible_days.sum()),
                validation_supported_quarters=int(eligible.sum()),validation_curve_sha256=digest(data),
                passed_criterion="each calendar month improves and paired three-day circular block bootstrap 95% lower bound for aggregate accuracy gain is above zero",
                robust_improving_weights=robust,scores=score)
    (output/"summary.json").write_text(json.dumps(answer,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps(answer,indent=2,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("nam","baseline","frozen","meter","output"):
        p.add_argument("--"+name,type=Path,required=True)
    compare(p.parse_args())
