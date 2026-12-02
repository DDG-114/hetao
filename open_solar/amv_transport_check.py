"""Test precontest displacement against later scans with source-side availability fixed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cloud_motion import CloudArchive, TILES
from .gefcom_cloud_context import sample
from .run import file_hash
from .satellite import LAT,LON

DATES = ("20121106","20121113","20121120","20121127","20130108","20130115","20130122","20130129",
         "20130205","20130212","20130219","20130226","20130305","20130312","20130319","20130326")
DIRECTIONS = ("all_ir_vis","low_ir_vis")
HOURS=(7,9,12,15,23)
LEADS=(1,3,4)
LAGS=(7,12)
LATITUDE,LONGITUDE=-35.3106,149.197
DELTA_Y=.25*111.195
DELTA_X=DELTA_Y*np.cos(np.deg2rad(LATITUDE))
CENTER=np.array([(LAT[0]-LATITUDE)/.25,(LONGITUDE-LON[0])/.25])
AREA=np.stack(np.meshgrid(np.arange(-2,3),np.arange(-2,3),indexing="ij"),axis=-1).reshape(-1,2)+CENTER
DISTANCE=np.hypot((TILES[:,0]-CENTER[0])*DELTA_Y,(TILES[:,1]-CENTER[1])*DELTA_X)
WIND_SHA="77852f49ffefd39c03370859d63992807bed24cb64745e7e4b527cddd7ba22cc"


def native_amv(rows,issue,delay,pressure):
    available=rows[f"available_{delay}h_utc"].le(issue) & rows.observed_utc.le(issue)
    eligible=rows.loc[available & rows.pressure_hpa.ge(pressure) & rows.band.isin(("IR","VIS"))
                      & rows.distance_km.le(500)]
    if len(eligible)<4:
        return None,len(eligible),None
    weight=np.exp(-.5*(eligible.distance_km.to_numpy()/250.)**2)
    east,north=np.average(eligible[["u_mps","v_mps"]],axis=0,weights=weight)
    motion=np.array([-north*3.6/DELTA_Y,east*3.6/DELTA_X])
    return motion,len(eligible),eligible.observed_utc.max()


def image_velocity(archive, frame):
    dynamics=archive.flow[frame]
    good=np.isfinite(dynamics).all(axis=1)&(dynamics[:,2]>=.35)
    if not good.any():
        return None
    weight=np.exp(-.5*(DISTANCE[good]/210.)**2)*dynamics[good,2]**2
    return np.average(dynamics[good,:2],axis=0,weights=weight)


def estimate(archive,frame,points):
    indices=np.full(len(points),frame,dtype=int)
    return 100*sample(archive.anomaly,indices,points[:,0],points[:,1])


def evaluate(winds,archive):
    rows=[]
    for day, reports in winds.groupby("cycle_utc"):
        for delay in LAGS:
            for hour in HOURS:
                if hour<delay:
                    continue
                issue=day+pd.Timedelta(hours=hour)
                ts=int(issue.timestamp())
                frame,available=archive.frame(np.array([ts]),120)
                if not available[0]:
                    continue
                frame=int(frame[0])
                prev=max(0,frame-1)
                if frame==0 or archive.times[frame]-archive.times[prev]>11880:
                    continue
                if archive.times[frame]+7200>ts:
                    raise ValueError("Original satellite scan exceeds issue time")
                optical=image_velocity(archive,frame)
                if optical is None:
                    continue
                for lead in LEADS:
                    target=ts+lead*3600
                    i=archive.times.searchsorted(target)
                    picks=np.arange(max(i-1,0),min(i+1,len(archive.times)))
                    verify=int(picks[np.argmin(abs(archive.times[picks]-target))])
                    if abs(archive.times[verify]-target)>2100 or archive.times[verify]<=ts:
                        continue
                    elapsed=(target-archive.times[frame])/3600
                    if not 0<elapsed<=10:
                        continue
                    y=estimate(archive,verify,AREA)
                    stationary=estimate(archive,frame,AREA)
                    optics=estimate(archive,frame,AREA-optical*elapsed)
                    for name,pressure in zip(DIRECTIONS,(0,700)):
                        motion,count,last=native_amv(reports,issue,delay,pressure)
                        if motion is None:
                            rows.append(dict(date=str(day.date()),issue_utc=str(issue),delay_hours=delay,lead_hours=lead,
                                             method=name,native_reports=count,points=0))
                            continue
                        predicted=estimate(archive,frame,AREA-motion*elapsed)
                        stack=np.column_stack((y,stationary,optics,predicted))
                        mask=np.isfinite(stack).all(axis=1)
                        if not mask.any():
                            continue
                        difference=stack[mask,1:]-stack[mask,:1]
                        errors=(difference**2).mean(axis=0)
                        rows.append(dict(date=str(day.date()),issue_utc=str(issue),delay_hours=delay,lead_hours=lead,
                                   method=name,native_reports=count,points=int(mask.sum()),last_native_report_utc=str(last),
                                   available_scan_utc=int(archive.times[frame]),verify_scan_utc=int(archive.times[verify]),
                                   stationary_mse=errors[0],image_motion_mse=errors[1],native_motion_mse=errors[2]))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("winds","image","registration","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    if file_hash(a.winds)!=WIND_SHA:
        raise ValueError("Different frozen original wind rows")
    winds=pd.read_csv(a.winds,parse_dates=["cycle_utc","available_7h_utc","available_12h_utc","observed_utc"])
    dates=tuple(winds.cycle_utc.dt.strftime("%Y%m%d").drop_duplicates())
    if (dates!=DATES or not winds.wqm.between(0,2).all()
            or not (winds.available_7h_utc-winds.cycle_utc).eq(pd.Timedelta(hours=7)).all()
            or not (winds.available_12h_utc-winds.cycle_utc).eq(pd.Timedelta(hours=12)).all()
            or not (abs(winds.observed_utc-winds.cycle_utc)<=pd.Timedelta(hours=3)).all()):
        raise ValueError("Original cycles, weather arrival or measurement clocks differ")
    archive=CloudArchive(a.image)
    result=evaluate(winds,archive)
    a.output.mkdir(parents=True,exist_ok=True)
    table=a.output/"issue_pairs.csv"
    result.to_csv(table,float_format="%.8f",index=False)
    summary=[]
    for (delay,lead,method), group in result.groupby(["delay_hours","lead_hours","method"]):
        use=group[group.points.gt(0)]
        scores=use.groupby("date")[["stationary_mse","image_motion_mse","native_motion_mse"]].mean()
        summary.append(dict(delay_hours=int(delay),lead_hours=int(lead),method=method,scans_compared=len(use),
                            eligible_image_pairs=len(group),dates_matched=len(scores),points=int(use.points.sum()),
                            brightness_rmse={key:float(value) for key,value in np.sqrt(scores.mean()).items()}))
    report={"cycle_dates":DATES,"wind_sha256":WIND_SHA,"image_sha256":file_hash(a.image),
            "registration_sha256":file_hash(a.registration),"point_comparisons_sha256":file_hash(table),
            "summary":summary,"metric":"date-equal-weighted IR1 quicklook temperature-anomaly RMSE in display kelvin"}
    (a.output/"summary.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
