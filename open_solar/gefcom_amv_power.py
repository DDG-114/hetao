"""Replay pre-issue GDAS satellite-wind advection against original GEFCom meters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .amv_transport_check import DATES, estimate, image_velocity, native_amv
from .audit import audit
from .cloud_motion import CloudArchive
from .gefcom_cloud_context import IR_PATH, epoch, require_signed, signed_case
from .gefcom_issue_blend import manifest, read_json, read_original, score
from .gefcom_point_weather import LOCATION
from .gefcom_selection_headroom import KEYS
from .run import file_hash, save_json
from .satellite import LAT, LON

SPLIT = int(pd.Timestamp("2013-02-21T00:00:00Z").timestamp())
STOP = int(pd.Timestamp("2013-03-30T12:00:00Z").timestamp())
MULTIPLIERS = (0.,.5,1.,1.5)
TIMES = ["cycle_utc","observed_utc","available_7h_utc","available_12h_utc"]
STAGES = {
    "official_rolling": ("formal",7,120),
    "amv_delay_sensitivity": ("formal",12,120),
    "delay_sensitivity": ("delay",12,210),
}
LAG_LIMIT_HOURS = 15
WIND_COLUMNS = ("amv_cycle_utc","amv_last_observation_utc","amv_observation_count","amv_scan_utc",
                "amv_previous_scan_utc","amv_feature","amv_supported")


def development_dates():
    thursdays = pd.date_range("2013-01-03","2013-03-28",freq="W-THU").strftime("%Y-%m-%d")
    pilot = pd.to_datetime(list(DATES),format="%Y%m%d").strftime("%Y-%m-%d")
    return sorted(set(pilot).union(thursdays))


def contest_dates():
    tuesdays = pd.date_range("2013-04-01","2014-06-30",freq="W-TUE")
    return tuesdays[tuesdays.day<=21].strftime("%Y-%m-%d").tolist()


def load_winds(path, checksum, dates):
    if file_hash(path)!=checksum:
        raise ValueError("Satellite wind table is no longer the independently checked input")
    winds=pd.read_csv(path,parse_dates=TIMES)
    stamp=winds.cycle_utc
    present=set(stamp.dt.strftime("%Y-%m-%d"))
    if (not present or not present.issubset(dates) or not stamp.dt.hour.eq(12).all()
            or not stamp.dt.minute.eq(0).all() or not winds.wqm.between(0,2).all()
            or not (abs(winds.observed_utc-stamp)<=pd.Timedelta(hours=3)).all()
            or not (winds.available_7h_utc-stamp).eq(pd.Timedelta(hours=7)).all()
            or not (winds.available_12h_utc-stamp).eq(pd.Timedelta(hours=12)).all()):
        raise ValueError("Satellite wind table has unexpected dates, quality or arrival times")
    return {int(ts.timestamp()):p for ts,p in winds.groupby("cycle_utc")}


def footprint(latitude,longitude):
    centre=np.array([(LAT[0]-latitude)/.25,(longitude-LON[0])/.25])
    north,east=np.meshgrid(np.arange(-2,3),np.arange(-2,3),indexing="ij")
    return np.column_stack((north.ravel(),east.ravel()))+centre


FOOTPRINT = {zone:footprint(*point) for zone,point in LOCATION.items()}


def feature(panel, geometry, wind, archive, lag, buffer):
    n = len(panel)
    origin = epoch(panel.index,"issue_utc")
    target = epoch(panel.index,"target_start_utc")+1800
    zone = panel.index.get_level_values("zone").to_numpy(dtype=int)
    age_seconds = lag*3600
    cycle = ((origin-age_seconds-43200)//86400)*86400+43200
    near = (origin-cycle>=age_seconds)&(origin-cycle<=LAG_LIMIT_HOURS*3600)
    frame,available = archive.frame(origin,buffer)
    actual_scan = archive.times[frame]
    prev=archive.times[(frame-1).clip(0)]
    ready=available&(frame>0)&(actual_scan-prev<=11880)&(actual_scan+buffer*60<=origin)
    elapsed=(target-actual_scan)/3600.
    clear=geometry.point_clear.to_numpy()
    keep=near&ready&(elapsed>0)&(elapsed<=10)&(clear>=.12)&(geometry.point_elevation.to_numpy()>=.15)
    keys=np.flatnonzero(keep)
    raw_feature=np.full(n,np.nan)
    matched_cycle,last,scans,previous=[np.full(n,-1,dtype=np.int64) for _ in range(4)]
    reports=np.zeros(n,dtype=np.int32)
    for i in keys:
        history=wind.get(cycle[i])
        if history is None:
            continue
        when=pd.Timestamp(origin[i],unit="s",tz="UTC")
        measured,count,latest=native_amv(history,when,lag,0)
        velocity=image_velocity(archive,frame[i])
        if measured is None or velocity is None:
            continue
        if latest>when or cycle[i]+age_seconds>origin[i]:
            raise ValueError("Satellite wind was released after the scoring issue")
        points=FOOTPRINT[zone[i]]
        past_image=estimate(archive,frame[i],points-velocity*elapsed[i])
        past_native=estimate(archive,frame[i],points-measured*elapsed[i])
        paired=np.isfinite(past_image)&np.isfinite(past_native)
        if paired.sum()<15:
            continue
        raw_feature[i]=clear[i]*float(np.mean((past_image-past_native)[paired]))/100
        matched_cycle[i]=cycle[i]
        last[i]=int(latest.timestamp())
        scans[i], previous[i]=actual_scan[i],prev[i]
        reports[i]=count
    return pd.DataFrame(dict(zip(WIND_COLUMNS,(matched_cycle,last,reports,scans,previous,raw_feature,
                                                np.isfinite(raw_feature)))),index=panel.index)


def adjusted(base, feature_values, beta):
    output=base.copy()
    if beta!=0.:
        valid=np.isfinite(feature_values)
        output[valid]=np.clip(base[valid]+np.clip(beta*feature_values[valid],-.14,.14),-.02,1.1)
    return output


def daily_slope(feature_values, residuals, dt):
    days=dt//86400
    _,inv,counts=np.unique(days,return_inverse=True,return_counts=True)
    weights=1/counts[inv]/len(counts)
    coef=np.dot(weights,feature_values*residuals)/(np.dot(weights,feature_values**2)+.001)
    return float(np.clip(coef,0.,2.))


def fit(args,snapshot,archive):
    winds=load_winds(args.winds,args.wind_sha,set(development_dates()))
    panel,geometry,bindings,_=signed_case(args,snapshot,"utc","4h",1,"history")
    weather=feature(panel,geometry,winds,archive,7,120)
    base=panel.prediction.to_numpy()
    y=panel.observed.to_numpy()
    x=weather.amv_feature.to_numpy()
    issue,end=epoch(panel.index,"issue_utc"),epoch(panel.index,"target_end_utc")
    valid=np.isfinite(y)&np.isfinite(x)
    train=valid&(end<=SPLIT)
    val=valid&(issue>=SPLIT)&(end<=STOP)
    if (train&val).any():
        raise ValueError("Coincident training and selection windows")
    days_train=len(np.unique(issue[train]//86400))
    days_val=len(np.unique(issue[val]//86400))
    enough_train=days_train>=8 and train.sum()>=50
    enough_val=days_val>=5 and val.sum()>=45
    slope=daily_slope(x[train],(y-base)[train],issue[train]) if enough_train else 0.
    rows=[]
    for multiplier in MULTIPLIERS:
        beta=float(np.clip(slope*multiplier,0.,2.))
        metrics=score(panel.iloc[val],adjusted(base[val],x[val],beta),"utc") if val.any() else {}
        rows.append({"multiplier":multiplier,"coefficient":beta,**metrics})
    winner=rows[0]
    if enough_train and enough_val:
        candidate=max(rows,key=lambda row:row["rmse_accuracy"])
        if candidate["rmse_accuracy"]-winner["rmse_accuracy"]>=.03:
            winner=candidate
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    score_path=out/"development_candidates.csv"
    pd.DataFrame(rows).to_csv(score_path,index=False)
    trace=out/"development_trace.csv.gz"
    pd.concat([panel[["prediction","observed"]],weather.assign(fit_mask=train,selection_mask=val)],axis=1).to_csv(
        trace,float_format="%.10f",compression={"method":"gzip","compresslevel":2,"mtime":0})
    save_json(out/"freeze.json",{
        "coefficient":winner["coefficient"],"fitted_slope":slope,"chosen_multiplier":winner["multiplier"],
        "train_points":int(train.sum()),"selection_points":int(val.sum()),"train_days":days_train,"selection_days":days_val,
        "latest_train_meter":int(end[train].max()) if train.any() else None,
        "earliest_selection_issue":int(issue[val].min()) if val.any() else None,
        "latest_selection_meter":int(end[val].max()) if val.any() else None,
        "split_epoch":SPLIT,"terminal_selection_boundary":STOP,
        "development_winds_sha256":args.wind_sha,"development_trace_sha256":file_hash(trace),
        "candidate_sha256":file_hash(score_path),"registration_sha256":file_hash(args.registration),
        "source_sha256":file_hash(Path(__file__)),"upstream_history":bindings,
        "image_sha256":snapshot[str(IR_PATH)],"registered_training_cycles":len(development_dates()),
        "decoded_training_cycles":len(winds),"phases":STAGES,
    })
    print(rows, winner, f"training={int(train.sum())}/{days_train} days validation={int(val.sum())}/{days_val} days",flush=True)


def replay(task,snapshot,archive,winds,args):
    lock=args.output/"freeze.json"
    lock_digest=file_hash(lock)
    cfg=read_json(lock)
    if (cfg["registration_sha256"]!=file_hash(args.registration) or cfg["source_sha256"]!=file_hash(Path(__file__))
            or cfg["candidate_sha256"]!=file_hash(args.output/"development_candidates.csv")
            or cfg["development_trace_sha256"]!=file_hash(args.output/"development_trace.csv.gz")
            or cfg["image_sha256"]!=snapshot[str(IR_PATH)]
            or not all(snapshot[name]==digest for name,digest in cfg["upstream_history"].items())):
        raise ValueError("Frozen coefficient or input history has changed")
    for label,(parent_stage,lag,buffer) in STAGES.items():
        panel,geometry,inputs,parent=signed_case(args,snapshot,"utc","4h",task,parent_stage)
        first_issue=int(epoch(panel.index,"issue_utc").min())
        if cfg["latest_selection_meter"] is not None and cfg["latest_selection_meter"]>first_issue:
            raise ValueError("A selection meter interval occurred after formal issuance")
        details=feature(panel,geometry,winds,archive,lag,buffer)
        x=details.amv_feature.to_numpy()
        base=panel.prediction.to_numpy()
        prediction=adjusted(base,x,cfg["coefficient"])
        unit=adjusted(base,x,1.)
        frame=read_original(parent)
        scored=frame.scored
        ordered=frame.loc[scored].set_index(list(KEYS)).index
        if not ordered.sort_values().equals(panel.index):
            raise ValueError("Native wind scored index differs from original export")
        details["amv_unit_prediction"]=unit
        details["wind_power_prediction"]=prediction
        data=details.reindex(ordered)
        frame["amv_parent_prediction"]=frame.prediction
        frame.loc[scored,"prediction"]=data.wind_power_prediction.to_numpy()
        for col in (*WIND_COLUMNS[:-1],"amv_unit_prediction"):
            frame[col]=np.nan
            frame.loc[scored,col]=data[col].to_numpy()
        frame["amv_supported"]=False
        frame.loc[scored,"amv_supported"]=data.amv_supported.to_numpy()
        target=args.output/"utc"/label/f"gefcom_task_{task:02d}"/"4h"
        target.mkdir(parents=True,exist_ok=True)
        export=target/"test_predictions.csv.gz"
        frame.to_csv(export,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2,"mtime":0})
        original=args.data/"gefcom2014_solar/Solar"
        raw=original/(f"Task {task+1}/train{task+1}.csv" if task<15 else "Solution to Task 15/Solution to Task 15.csv")
        phase=args.output/"utc"/label
        save_json(target/"test.json",{**score(panel,prediction,"utc"),"selection_sha256":lock_digest,
                                     "registration_sha256":file_hash(args.registration)})
        grade=audit(phase,args.data,"gefcom",task,"4h",truth_csv=raw)
        save_json(target/"wind_audit.json",{"scanned_scored_rows":int(np.isfinite(x).sum()),"source_lag_hours":lag,
                    "minimum_image_age_minutes":buffer,"first_formal_issue_utc":first_issue,
                    "wind_sha256":args.wind_sha,"image_sha256":snapshot[str(IR_PATH)],
                    "selection_sha256":lock_digest,"signed_inputs":inputs,
                    "raw_meter_sha256":file_hash(raw),"parent_sha256":file_hash(parent),
                    "output_sha256":file_hash(export),"coefficient":cfg["coefficient"],
                    "original_power_available":grade["raw_truth_verified"]})
        print(task,label,grade["rmse_accuracy"],int(np.isfinite(x).sum()),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("release","snapshot","data","winds","registration","output"):
        p.add_argument("--"+item,type=Path,required=True)
    p.add_argument("--wind-sha",required=True)
    p.add_argument("--phase",choices=("fit","replay"),required=True)
    p.add_argument("--jobs",type=int,default=6)
    a=p.parse_args()
    signature=manifest(a.snapshot)
    image=a.release/IR_PATH
    require_signed(a.release,signature,image)
    archive=CloudArchive(image)
    if a.phase=="fit":
        fit(a,signature,archive)
    else:
        data=load_winds(a.winds,a.wind_sha,set(contest_dates()))
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(lambda task:replay(task,signature,archive,data,a),range(1,16)))


if __name__=="__main__":
    main()
