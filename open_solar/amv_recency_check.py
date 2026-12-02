"""Compare older and newer native cloud-motion cycles on matched daylight image forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .amv_transport_check import AREA, DATES, LATITUDE, LONGITUDE, WIND_SHA, estimate, image_velocity, native_amv
from .cloud_motion import CloudArchive
from .data import sun_position
from .run import file_hash

METHODS = ("stationary","image_motion","native_00utc","native_12utc")


def load_native(path, checksum, hour):
    if file_hash(path)!=checksum:
        raise ValueError("Native-wind table differs from its source receipt")
    table=pd.read_csv(path,parse_dates=["cycle_utc","available_7h_utc","available_12h_utc","observed_utc"])
    clock=table.cycle_utc
    dates=tuple(clock.dt.strftime("%Y%m%d").drop_duplicates())
    if (not clock.dt.hour.eq(hour).all() or not set(dates).issubset(DATES)
            or len(dates)<8 or not table.wqm.between(0,2).all()
            or not (abs(table.observed_utc-clock)<=pd.Timedelta(hours=3)).all()
            or not (table.available_7h_utc-clock).eq(pd.Timedelta(hours=7)).all()
            or not (table.available_12h_utc-clock).eq(pd.Timedelta(hours=12)).all()):
        raise ValueError("Unexpected source calendar, wind quality or historical availability clock")
    return {key:rows for key,rows in table.groupby(clock.dt.strftime("%Y%m%d"))}


def cases(data_00,data_12,archive):
    for day in sorted(data_00.keys()&data_12.keys()):
        date=pd.Timestamp(day,tz="UTC")
        older,newer = data_00[day],data_12[day]
        for hour in (19,20,21,22,23):
            issue=date+pd.Timedelta(hours=hour)
            ts=int(issue.timestamp())
            frames,available=archive.frame(np.array([ts]),120)
            frame=int(frames[0])
            if not available[0] or frame==0 or archive.times[frame]-archive.times[frame-1]>11880:
                continue
            image_motion=image_velocity(archive,frame)
            old_motion,old_count,old_last=native_amv(older,issue,7,0)
            new_motion,new_count,new_last=native_amv(newer,issue,7,0)
            delayed,_,_=native_amv(newer,issue,12,0)
            fallback,_,_=native_amv(older,issue,12,0)
            if delayed is not None or (old_motion is not None and not np.array_equal(old_motion,fallback)):
                raise ValueError("12-hour replay failed to use the earlier eligible observation cycle")
            for lead in (1,3,4):
                target=ts+lead*3600
                sun_up=sun_position(pd.to_datetime([target],unit="s",utc=True),0,LATITUDE,LONGITUDE)[2][0]
                if sun_up<.15:
                    continue
                i=archive.times.searchsorted(target)
                picks=np.arange(max(i-1,0),min(i+1,len(archive.times)))
                verify=int(picks[np.argmin(abs(archive.times[picks]-target))])
                elapsed=(target-archive.times[frame])/3600
                if (abs(archive.times[verify]-target)>2100 or archive.times[verify]<=ts
                        or not 0<elapsed<=10 or image_motion is None):
                    continue
                row={"date":day,"issue_utc":str(issue),"lead_hours":lead,
                     "target_utc":target,"solar_elevation_sine":float(sun_up),"available_scan_utc":int(archive.times[frame]),
                     "verify_scan_utc":int(archive.times[verify]),"old_reports":old_count,"new_reports":new_count,
                     "latest_old_observation_utc":str(old_last) if old_last is not None else "",
                     "latest_new_observation_utc":str(new_last) if new_last is not None else "",
                     "old_cycle_age_hours":hour,"new_cycle_age_hours":hour-12,
                     "native_12h_fallback":"native_00utc" if fallback is not None else "unavailable","common_pixels":0}
                if old_motion is not None and new_motion is not None:
                    source=np.column_stack([estimate(archive,frame,AREA-v*elapsed)
                                             for v in (np.zeros(2),image_motion,old_motion,new_motion)])
                    y=estimate(archive,verify,AREA)
                    retained=np.isfinite(y)&np.isfinite(source).all(axis=1)
                    if retained.any():
                        losses=(source[retained]-y[retained,None])**2
                        row["common_pixels"]=int(retained.sum())
                        row.update(dict(zip(METHODS,losses.mean(axis=0))))
                yield row


def bootstrap(table,new,base):
    data=table[[new,base]].to_numpy()
    rng=np.random.default_rng(123781)
    ix=rng.integers(0,len(data),size=(5000,len(data)))
    rms=np.sqrt(data[ix].mean(axis=1))
    return np.quantile(rms[:,0]-rms[:,1],[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("winds-00","winds-12","image","registration","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--sha12",required=True)
    a=p.parse_args()
    old=load_native(a.winds_00,WIND_SHA,0)
    new=load_native(a.winds_12,a.sha12,12)
    archive=CloudArchive(a.image)
    pairs=pd.DataFrame(cases(old,new,archive))
    a.output.mkdir(parents=True,exist_ok=True)
    table=a.output/"daylight_pairs.csv"
    pairs.to_csv(table,float_format="%.8f",index=False)
    results=[]
    for lead,group in pairs.groupby("lead_hours"):
        matched=group[group.common_pixels.gt(0)]
        if matched.empty:
            results.append({"lead_hours":int(lead),"available_pairs":len(group),"matched_date_count":0})
            continue
        day=matched.groupby("date")[list(METHODS)].mean()
        rmse=np.sqrt(day.mean())
        results.append({"lead_hours":int(lead),"available_pairs":len(group),"matched_pair_count":len(matched),
                        "matched_date_count":len(day),"matched_pixels":int(matched.common_pixels.sum()),
                        "brightness_rmse":rmse.to_dict(),
                        "delta_vs_image_motion_95_k":bootstrap(day,"native_12utc","image_motion"),
                        "delta_vs_old_cycle_95_k":bootstrap(day,"native_12utc","native_00utc")})
    report={"registered_dates":DATES,"received_12utc_dates":list(new),"winds_00_sha256":WIND_SHA,
            "winds_12_sha256":a.sha12,"image_sha256":file_hash(a.image),
            "registration_sha256":file_hash(a.registration),
            "daylight_pairs_sha256":file_hash(table),"pairs":len(pairs),"results":results}
    (a.output/"summary.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps(results),flush=True)


if __name__=="__main__":
    main()
