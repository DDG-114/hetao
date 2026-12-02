"""Chronological GEFCom residual correction from the spatial context of available IR scans."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .audit import audit
from .civil_day import verify as verify_civil
from .cloud_motion import CloudArchive, TILES
from .gefcom_issue_blend import CASES, PHASES, manifest, quantile_weights, read_json, read_original, score
from .gefcom_point_weather import LOCATION
from .gefcom_selection_headroom import KEYS, loaded
from .run import file_hash, save_json
from .satellite import LAT, LON

CANDIDATES = ("incumbent", "near_image", "regional_image", "directional_image")
SCENE_DELAY = {"history": 120, "formal": 120, "delay": 210}
IR_PATH = Path("inputs/weather/MTSAT/australia_motion.npz")
TIME_FIELDS = ("context_scan_utc", "context_previous_scan_utc")
REGRESSION = dict(max_iter=105, max_leaf_nodes=11, learning_rate=.048, min_samples_leaf=75,
                  l2_regularization=9., max_bins=63, early_stopping=False, random_state=114)


def require_signed(root, snapshot, path):
    checksum = file_hash(path)
    if snapshot.get(str(path.relative_to(root))) != checksum:
        raise ValueError(f"Unexpected signed input {path}")
    return checksum


def epoch(index, key):
    return index.get_level_values(key).to_numpy(dtype="datetime64[s]").astype(np.int64)


def local_brightness(image, mask):
    """Return 0–1 brightness in the supported pixels of a fixed ground footprint."""
    points = image[:, mask]
    good = points != 255
    counts = good.sum(axis=1)
    sums = np.where(good, points, 0).sum(axis=1)
    return np.divide(sums, counts*254, out=np.full(len(points), np.nan), where=counts >= mask.sum()*.60)


def sample(array, frames, y, x):
    valid = (y>=0)&(x>=0)&(y<len(LAT)-1)&(x<len(LON)-1)
    row = y.clip(0., len(LAT)-1.01).astype(np.int32)
    col = x.clip(0., len(LON)-1.01).astype(np.int32)
    a, b = (y-row).clip(0.,1.), (x-col).clip(0.,1.)
    num, denom = np.zeros(len(frames)), np.zeros(len(frames))
    for dy,dx,weight in ((0,0,(1-a)*(1-b)), (1,0,a*(1-b)), (0,1,(1-a)*b), (1,1,a*b)):
        pix = array[frames,row+dy,col+dx]
        good = pix!=255
        num += np.where(good,pix,0)*weight
        denom += good*weight
    return np.divide(num,denom*254,out=np.full(len(frames),np.nan),where=valid&(denom>=.6))


class Context:
    def __init__(self, path):
        self.ir = CloudArchive(path)
        step = .25*111.195
        self.stations = {}
        for zone, (lat,lon) in LOCATION.items():
            dy = (np.asarray(LAT)[:,None]-lat)*111.195
            dx = (np.asarray(LON)[None,:]-lon)*111.195*np.cos(np.deg2rad(lat))
            radius = np.hypot(dy,dx)
            local = radius<=65
            centre = local_brightness(self.ir.anomaly,local)
            temperature = local_brightness(self.ir.raw,local)
            sectors = [radius<=180, (radius>180)&(radius<=360), (radius>360)&(radius<=600)]
            sectors[0] &= ~local
            annulus = (radius>65)&(radius<=360)
            sectors.extend(annulus & (major > abs(other)) for major,other in ((dx,dy),(-dx,dy),(dy,dx),(-dy,dx)))
            regional = np.column_stack([local_brightness(self.ir.anomaly,mask) for mask in sectors])
            row, col = (LAT[0]-lat)/.25, (lon-LON[0])/.25
            kx = step*np.cos(np.deg2rad(lat))
            distance = np.hypot((TILES[:,0]-row)*step, (TILES[:,1]-col)*kx)
            flow = self.ir.flow
            speed = flow[:,:,:2]
            weights = np.where(np.isfinite(speed).all(axis=2)&(flow[:,:,2]>=.35),
                               flow[:,:,2]**2*np.exp(-.5*(distance/210.)**2),0.)
            mass = weights.sum(axis=1)
            total = (np.nan_to_num(speed)*weights[:,:,None]).sum(axis=1)
            mean_flow = np.divide(total,mass[:,None],out=np.zeros_like(total),where=mass[:,None]>0)
            self.stations[zone] = (row,col,kx,step,centre,temperature,regional,mean_flow,mass)

    def matrices(self, panel, geometry, minutes):
        index = panel.index
        issue, target = epoch(index,"issue_utc"), epoch(index,"target_start_utc")+1800
        zone = index.get_level_values("zone").to_numpy(dtype=int)
        frames, available = self.ir.frame(issue,minutes)
        scan = self.ir.times[frames]
        prev = (frames-1).clip(0)
        former = self.ir.times[prev]
        paired = available&(frames>0)&(scan-former<=3.3*3600)&((former+minutes*60)<=issue)
        scans = np.where(available,scan,-1)
        previous = np.where(paired,former,-1)
        if ((scans>=0)&(scans+minutes*60>issue)).any() or ((previous>=0)&(previous>=scans)).any():
            raise ValueError("An unfinished scan or its predecessor reached a forecast")
        clear = geometry.point_clear.to_numpy()
        anchor = panel.prediction.to_numpy()
        phase = ((target % 86400)/86400.) * (2*np.pi)
        season = pd.DatetimeIndex(index.get_level_values("target_start_utc")).dayofyear.to_numpy()*2*np.pi/365.25
        base = np.column_stack((zone, clear, geometry.point_elevation, anchor,
                                anchor/np.maximum(clear,.12), np.sin(phase), np.cos(phase),
                                np.sin(season), np.cos(season), (target-issue)/3600,
                                np.where(available,(issue-scan)/3600,np.nan)))
        local = np.full((len(panel),3), np.nan)
        context = np.full((len(panel),7),np.nan)
        dynamic = np.full((len(panel),8),np.nan)
        for z,station in self.stations.items():
            row,col,kx,ky,centre,temp,region,flow,mass = station
            choose = np.flatnonzero((zone==z)&available)
            f = frames[choose]
            local[choose] = np.column_stack((centre[f],temp[f],
                         np.where(paired[choose],centre[f]-centre[prev[choose]],np.nan)))
            context[choose] = region[f]
            dy, dx = flow[f].T
            ykh, xkh = dy*ky, dx*kx
            speed = np.hypot(ykh,xkh)
            supported = paired[choose]&(mass[f]>0)&(speed>=7.2)
            ykm = np.divide(ykh,speed,out=np.zeros_like(speed),where=supported)
            xkm = np.divide(xkh,speed,out=np.zeros_like(speed),where=supported)
            differences = []
            for distance in (120.,240.,360.):
                upwind = sample(self.ir.wide,f,row-ykm*distance/ky,col-xkm*distance/kx)
                downwind = sample(self.ir.wide,f,row+ykm*distance/ky,col+xkm*distance/kx)
                differences.append(upwind-downwind)
            elapsed = (target[choose]-scan[choose])/3600.
            y, x = row-dy*elapsed,col-dx*elapsed
            footprint = np.column_stack([sample(self.ir.wide,f,y+offset_y,x+offset_x)
                                         for offset_y,offset_x in ((0,0),(-1,0),(1,0),(0,-1),(0,1))])
            count = np.isfinite(footprint).sum(axis=1)
            estimate = np.divide(np.nansum(footprint,axis=1),count,
                                 out=np.full(len(choose),np.nan),where=count>=3)
            advected = np.where((elapsed>=0)&(elapsed<=8),estimate,np.nan)
            values = np.column_stack((ykh/3.6,xkh/3.6,speed/3.6,*differences,
                                      advected-centre[f],np.where(elapsed<=8,count/5.,np.nan)))
            dynamic[choose] = np.where(supported[:,None],values,np.nan)
        near = np.column_stack((base,local))
        broad = np.column_stack((near,context))
        usable = (clear>=.12)&np.isfinite(local[:,0])
        return (near,broad,np.column_stack((broad,dynamic))),usable,(scans,previous)


def signed_case(args, snap, clock, horizon, task, stage):
    relative = Path(f"gefcom_task_{task:02d}",horizon)
    branch = PHASES.get(stage,"")
    parent = args.release/"evidence"/"online_bias"/clock/branch/relative/"test_predictions.csv.gz"
    files = {}
    panel = loaded(parent,horizon,snap,args.release,files)
    trace = args.release/"references"/"online_bias"/"trace"/clock/relative
    label = "official" if stage=="formal" else stage
    data,check = trace/f"{label}.csv.gz",trace/f"{label}.json"
    for path in (data,check):
        files[str(path.relative_to(args.release))] = require_signed(args.release,snap,path)
    receipt = read_json(check)
    if receipt["trace_predictions_sha256"]!=file_hash(data) or not receipt["original_time_and_value_match"]:
        raise ValueError("Cloud context geometry differs from signed archive")
    geometry = pd.read_csv(data,usecols=[*KEYS,"point_clear","point_elevation"])
    for key in KEYS[:3]:
        geometry[key] = pd.to_datetime(geometry[key],unit="s",utc=True)
    geo = geometry.set_index(list(KEYS)).sort_index()
    if not panel.index.equals(geo.index) or not np.isfinite(geo.to_numpy()).all():
        raise ValueError("Cloud context score keys or geometry changed")
    return panel, geo, files, parent


def metrics_table(panel, stack, matrices, usable, clock):
    base = panel.prediction.to_numpy()
    estimates = [base]
    for features, model in zip(matrices,stack):
        correction = np.where(usable, np.clip(model.predict(features),-.14,.14), 0.)
        estimates.append(np.clip(base+correction,-.02,1.1))
    return estimates, [{"candidate":key,**score(panel, pred,clock)} for key,pred in zip(CANDIDATES,estimates)]


def fit(args, snap, cloud, clock, horizon, task):
    panel,geometry,files,_ = signed_case(args,snap,clock,horizon,task,"history")
    end = epoch(panel.index,"target_end_utc")
    scope = end<=end.max()-36*3600
    panel,geometry = panel.loc[scope],geometry.loc[scope]
    end, origin = epoch(panel.index,"target_end_utc"),epoch(panel.index,"issue_utc")
    days = np.unique(origin//86400)
    split = int(days[int(len(days)*.60)]*86400)
    matrices, usable, _ = cloud.matrices(panel,geometry,SCENE_DELAY["history"])
    truth = panel.observed.to_numpy()
    train = (end<=split)&usable&np.isfinite(truth)
    valid = origin>=split
    if not valid.any() or train.sum()<400 or (train&valid).any():
        raise ValueError("Insufficient clean chronological training and selection")
    target = truth[train]-panel.prediction.to_numpy()[train]
    weights = quantile_weights(panel.iloc[train],clock)
    models = [HistGradientBoostingRegressor(**REGRESSION).fit(x[train],target,sample_weight=weights*train.sum())
              for x in matrices]
    _, rows = metrics_table(panel.iloc[valid],models,[x[valid] for x in matrices],usable[valid],clock)
    chosen = rows[0]
    for row in rows[1:]:
        if row["rmse_accuracy"]-chosen["rmse_accuracy"]>=.025:
            chosen = row
    folder = args.output/clock/f"gefcom_task_{task:02d}"/horizon
    folder.mkdir(parents=True,exist_ok=True)
    stack, table = folder/"image.joblib",folder/"validation_candidates.csv"
    joblib.dump(models,stack,compress=2)
    pd.DataFrame(rows).to_csv(table,index=False)
    save_json(folder/"frozen.json",{
        **chosen,"model_sha256":file_hash(stack),"validation_sha256":file_hash(table),
        "history_inputs":files,"last_history_meter":int(end[np.isfinite(truth)].max()),
        "last_training_meter":int(end[train].max()),"first_selection_issue":int(origin[valid].min()),
        "train_rows":int(train.sum()),"validation_rows":int(valid.sum()),
        "registration_sha256":file_hash(args.registration),"source_sha256":file_hash(Path(__file__)),
        "image_sha256":snap[str(IR_PATH)],
    })
    print("fit",clock,horizon,task,chosen["candidate"],chosen["rmse_accuracy"],flush=True)


def replay(args, snap, cloud, clock, horizon, task):
    relative = Path(f"gefcom_task_{task:02d}",horizon)
    prior = args.output/clock/relative
    selection = args.output/"selection.json"
    signature, seal = file_hash(selection),read_json(selection)
    chosen = read_json(prior/"frozen.json")
    if (seal[str((prior/"frozen.json").relative_to(args.output))]!=file_hash(prior/"frozen.json")
            or chosen["source_sha256"]!=file_hash(Path(__file__))
            or chosen["registration_sha256"]!=file_hash(args.registration)
            or chosen["image_sha256"]!=snap[str(IR_PATH)]
            or chosen["model_sha256"]!=file_hash(prior/"image.joblib")
            or chosen["validation_sha256"]!=file_hash(prior/"validation_candidates.csv")
            or not all(snap[name]==check for name,check in chosen["history_inputs"].items())):
        raise ValueError("Cloud context validation or model changed after freeze")
    models = joblib.load(prior/"image.joblib")
    for stage,branch in PHASES.items():
        panel,geometry,inputs,parent = signed_case(args,snap,clock,horizon,task,stage)
        first = int(epoch(panel.index,"issue_utc").min())
        if chosen["last_history_meter"]>first:
            raise ValueError("Fitting or selection used unfinished contest observations")
        matrices,usable,stamps = cloud.matrices(panel,geometry,SCENE_DELAY[stage])
        predictions, rows = metrics_table(panel,models,matrices,usable,clock)
        winner = CANDIDATES.index(chosen["candidate"])
        output = read_original(parent)
        score_mask = output.scored
        key = output.loc[score_mask].set_index(list(KEYS)).index
        if not key.sort_values().equals(panel.index):
            raise ValueError("The forecast grid differs from the signed score file")
        checks = pd.DataFrame(dict(zip(CANDIDATES,predictions)),index=panel.index)
        checks["context_supported"] = usable
        for name,value in zip(TIME_FIELDS,stamps):
            checks[name] = value
        checks = checks.reindex(key)
        output["context_incumbent_prediction"] = output.prediction
        output.loc[score_mask,"prediction"] = checks[chosen["candidate"]].to_numpy()
        for name in (CANDIDATES[1:]+TIME_FIELDS):
            output[name] = np.nan
            output.loc[score_mask,name] = checks[name].to_numpy()
        output["context_supported"] = False
        output.loc[score_mask,"context_supported"] = checks.context_supported.to_numpy()
        folder = args.output/clock/branch/relative
        folder.mkdir(parents=True,exist_ok=True)
        file = folder/"test_predictions.csv.gz"
        output.to_csv(file,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2,"mtime":0})
        original = args.data/"gefcom2014_solar/Solar"
        meter = (original/f"Task {task+1}/train{task+1}.csv" if task<15 else
                 original/"Solution to Task 15/Solution to Task 15.csv")
        save_json(folder/"test.json",{**rows[winner],"arms":rows,"selection_sha256":signature,
                                       "registration_sha256":file_hash(args.registration)})
        if clock=="local":
            qc = verify_civil(folder,meter,signature,file_hash(args.registration))
        else:
            qc = audit(args.output/clock/branch,args.data,"gefcom",task,horizon,truth_csv=meter)
        save_json(folder/"cloud_context_audit.json",{
            "first_issue_utc":first,"last_history_meter":chosen["last_history_meter"],
            "original_mask_preserved":True,"scan_delay_minutes_including_completion":SCENE_DELAY[stage],
            "image_sha256":snap[str(IR_PATH)],"selection_sha256":signature,"inputs":inputs,
            "prediction_sha256":file_hash(file),"parent_prediction_sha256":file_hash(parent),
            "supported_observed":int((usable&panel.observed.notna().to_numpy()).sum()),
            "rows_scored_with_available_scan":int((stamps[0]>=0).sum()),
        })
        print("replay",clock,horizon,task,stage,qc["rmse_accuracy"],flush=True)


def work(item):
    args, snapshot, clock, horizon, task = item
    fn = fit if args.phase=="fit" else replay
    fn(args,snapshot,ARCHIVE,clock,horizon,task)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("release","snapshot","registration","data","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","replay"),required=True)
    p.add_argument("--jobs",type=int,default=12)
    args=p.parse_args()
    jobs = [(clock,horizon,task) for task in range(1,16) for clock,horizon in CASES]
    if args.phase=="seal":
        keys=[f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json" for clock,horizon,task in jobs]
        save_json(args.output/"selection.json",{key:file_hash(args.output/key) for key in keys})
        return
    snapshot=manifest(args.snapshot)
    active=("evidence/online_bias/","references/online_bias/trace/","inputs/weather/MTSAT/")
    allowed={path:sha for path,sha in snapshot.items() if path.startswith(active)}
    require_signed(args.release,allowed,args.release/IR_PATH)
    global ARCHIVE
    ARCHIVE=Context(args.release/IR_PATH)
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(work,((args,allowed,*job) for job in jobs),chunksize=3))


if __name__=="__main__":
    main()
