"""Replay the native Canberra GFS forecast cloud layers with original GEFCom scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import audit
from .civil_day import verify as verify_civil
from .gefcom_amv_power import development_dates, contest_dates, SPLIT, STOP
from .gefcom_cloud_context import epoch, signed_case
from .gefcom_issue_blend import CASES, PHASES, manifest, read_json, read_original, score
from .gefcom_selection_headroom import KEYS
from .run import file_hash, save_json

STATION="949260"
FIELD_NAMES=("LCLD","MCLD","HCLD","T2MS","TD2M","P03M")
OUTPUT_NAMES=("gfs_low","gfs_middle","gfs_high","gfs_temp","gfs_dew","gfs_rain")
TIME_NAMES=("gfs_cycle_utc","gfs_mtime_utc","gfs_ready_utc","gfs_left_valid_utc","gfs_right_valid_utc")
ARMS=("incumbent","optical15","optical30","geometry_half","geometry_full","cloud_half","cloud_full")


def native_profile(path):
    buffer=path.read_text(encoding="ascii").replace("\r\n","\n")
    stamps=re.findall(r"(?m)^STID\s*=.*?STNM\s*=\s*(\d+)\s+TIME\s*=\s*(\d{6}/\d{4})\s*$",buffer)
    steps=np.array(re.findall(r"(?m)^STIM\s*=\s*(\d+)\s*$",buffer),dtype=int)
    grid=re.findall(r"(?m)^SLAT\s*=\s*(-?\d+(?:\.\d+)?)\s+SLON\s*=\s*(-?\d+(?:\.\d+)?)\s+SELV\s*=\s*(-?\d+(?:\.\d+)?)\s*$",buffer)
    if (not stamps or len(stamps)!=len(steps) or len(grid)!=len(stamps)
            or any(code!=STATION for code,_ in stamps) or len(set(grid))!=1
            or not np.array_equal(steps,np.arange(0,181,3))):
        raise ValueError(f"Irregular or mismatched forecast profile in {path}")
    nominal=pd.to_datetime([clock for _,clock in stamps],format="%y%m%d/%H%M",utc=True)
    valid=nominal.to_numpy(dtype="datetime64[s]").astype(np.int64)
    if not np.array_equal(valid,valid[0]+steps*3600):
        raise ValueError(f"Incorrect issue or valid times in {path}")
    header=re.search(r"(?m)^STN\s+YYMMDD/HHMM\s+.*$",buffer)
    if header is None:
        raise ValueError(f"No native surface rows in {path}")
    remainder=buffer[header.start():]
    records=list(re.finditer(r"(?m)^(\d{6})\s+(\d{6}/\d{4})\s+",remainder))
    columns=remainder[:records[0].start()].split()[2:] if records else []
    if tuple(m.group(2) for m in records)!=tuple(clock for _,clock in stamps) or any(code not in columns for code in FIELD_NAMES):
        raise ValueError(f"Native surface labels differ from the pressure-level profile in {path}")
    features=[]
    for index,m in enumerate(records):
        end=records[index+1].start() if index+1<len(records) else len(remainder)
        values=remainder[m.end():end].split()
        if m.group(1)!=STATION or len(values)!=len(columns):
            raise ValueError(f"Native surface parameter count changed in {path}")
        features.append([float(values[columns.index(name)]) for name in FIELD_NAMES])
    result=np.array(features)
    result[result<=-999.]=np.nan
    result[:,:3]/=100
    if np.any(np.isfinite(result[:,:3])&((result[:,:3]<0)|(result[:,:3]>1))):
        raise ValueError(f"Invalid original cloud percentage in {path}")
    lat,lon,elev=map(float,grid[0])
    if abs(lat+35.40)>1e-6 or abs(lon-148.98)>1e-6:
        raise ValueError(f"GFS site grid changed in {path}")
    return valid,result,(lat,lon,elev)


class CloudForecasts:
    def __init__(self,index,root,proof_digest,calendar):
        if file_hash(index)!=proof_digest:
            raise ValueError("Native GFS issue manifest changed")
        sources=pd.read_csv(index,dtype=str,keep_default_na=False)
        records=[]
        for row in sources.itertuples(index=False):
            cycle=pd.Timestamp(row.cycle_utc)
            if cycle.strftime("%Y-%m-%d") not in calendar or cycle.hour not in (0,12) or cycle.minute!=0:
                raise ValueError("GFS source calendar differs from the fixed GEFCom experiment")
            if row.status!="available" or row.same_day_mtime_verified.lower()!="true":
                continue
            modified=pd.Timestamp(row.archive_mtime_utc)
            if not pd.Timedelta(0)<=modified-cycle<=pd.Timedelta(hours=24):
                raise ValueError("Invalid historical archive receipt clock")
            path=(root/row.native_path).resolve()
            if not path.is_relative_to(root.resolve()) or file_hash(path)!=row.raw_sha256 or path.stat().st_size!=int(row.raw_bytes):
                raise ValueError("Native GFS files do not match acquisition evidence")
            valid,table,grid=native_profile(path)
            epoch=int(cycle.timestamp())
            if (valid[0]!=epoch or grid!=(float(row.grid_lat),float(row.grid_lon),float(row.grid_elevation_m))
                    or valid[-1]-valid[0]!=int(row.max_lead_h)*3600):
                raise ValueError("Embedded GFS metadata and the file receipt disagree")
            records.append((epoch,int(modified.timestamp()),valid,table))
        self.runs=sorted(records,key=lambda row:row[0])
        self.cycles=np.array([row[0] for row in self.runs],dtype=np.int64)
        self.modified=np.array([row[1] for row in self.runs],dtype=np.int64)
        if not len(self.runs) or len(np.unique(self.cycles))!=len(self.runs):
            raise ValueError("GFS manifest is empty or overlaps nominal cycles")

    def inputs(self,panel,delay):
        origin=epoch(panel.index,"issue_utc")
        target=epoch(panel.index,"target_start_utc")+1800
        ready=np.maximum(self.cycles+delay*3600,self.modified)
        features=np.full((len(panel),len(FIELD_NAMES)),np.nan)
        clocks=np.full((len(panel),len(TIME_NAMES)),-1,dtype=np.int64)
        order=np.argsort(origin,kind="stable")
        steps=np.r_[0,np.flatnonzero(np.diff(origin[order]))+1,len(order)]
        for part,next_part in zip(steps[:-1],steps[1:]):
            rows=order[part:next_part]
            issued=origin[rows[0]]
            options=np.flatnonzero((ready<=issued)&(issued-self.cycles<=86400))
            if not len(options):
                continue
            i=options[-1]
            cycle,modified,valid,table=self.runs[i]
            latest=ready[i]
            mid=target[rows]
            hi=np.searchsorted(valid,mid)
            possible=(hi>0)&(hi<len(valid))
            if not possible.any():
                continue
            indices=rows[possible]
            hi=hi[possible]
            lo=hi-1
            fraction=(target[indices]-valid[lo])/(valid[hi]-valid[lo])
            fields=(1-fraction[:,None])*table[lo]+fraction[:,None]*table[hi]
            features[indices]=fields
            clocks[indices]=np.column_stack((np.full(len(indices),cycle),np.full(len(indices),modified),
                                            np.full(len(indices),latest),valid[lo],valid[hi]))
        result=pd.DataFrame(features,index=panel.index,columns=OUTPUT_NAMES)
        for col,values in zip(TIME_NAMES,clocks.T):
            result[col]=values
        return result


def matrices(panel,geom,weather):
    power=panel.prediction.to_numpy()
    clear=geom.point_clear.to_numpy()
    feat=weather[list(OUTPUT_NAMES)].to_numpy()
    q=(clear>=.12)&(geom.point_elevation.to_numpy()>0)&np.isfinite(feat).all(axis=1)
    low,mid,high,temp,dew,rain=feat.T
    cloud=clear*np.exp(-.90*low-.60*mid-.23*high)
    difference=cloud-power
    lead=(epoch(panel.index,"target_start_utc")-epoch(panel.index,"issue_utc")+1800)/86400
    space=np.column_stack((np.ones(len(power)),clear,power,geom.point_elevation.to_numpy(),lead))
    layers=np.column_stack((space,difference,clear*low,clear*mid,clear*high,
                            clear*np.clip((temp-dew)/15,0,2),clear*np.log1p(np.maximum(rain,0))/5))
    return q,difference,space,layers


def ridge(matrix,observed,issue):
    _,seq,count=np.unique(issue//86400,return_inverse=True,return_counts=True)
    daily=1/count[seq]/len(count)
    pair=matrix.T*daily
    return np.linalg.solve(pair @ matrix+np.eye(matrix.shape[1])*.025,pair @ observed)


def alternatives(base,eligible,difference,geometry,layers,coefficients):
    if coefficients is None:
        z=np.zeros(len(base))
        geometry_delta=weather_delta=z
    else:
        geometry_delta=geometry @ np.array(coefficients["geometry"])
        weather_delta=layers @ np.array(coefficients["weather"])
    members=[base]
    for delta in (.15*difference,.30*difference,.5*geometry_delta,geometry_delta,.5*weather_delta,weather_delta):
        adjusted=base.copy()
        adjusted[eligible]=np.clip(base[eligible]+np.clip(delta[eligible],-.16,.16),-.02,1.1)
        members.append(adjusted)
    return dict(zip(ARMS,members))


def fit(args,snapshot,archive):
    freezes={}
    for clock,horizon in CASES:
        panel,geom,inputs,_=signed_case(args,snapshot,clock,horizon,1,"history")
        feature=archive.inputs(panel,6)
        good,d,shape,weather=matrices(panel,geom,feature)
        origin,end=epoch(panel.index,"issue_utc"),epoch(panel.index,"target_end_utc")
        with_meter=good&panel.observed.notna().to_numpy()
        training=with_meter&(end<=SPLIT)
        selection=with_meter&(origin>=SPLIT)&(end<=STOP)
        n,m=int(training.sum()),int(selection.sum())
        days_train=len(np.unique(origin[training]//86400))
        days_selection=len(np.unique(origin[selection]//86400))
        valid_train=(n>=120 and days_train>=8)
        valid_selection=(m>=90 and days_selection>=5)
        y=panel.observed.to_numpy()-panel.prediction.to_numpy()
        coefficients={"geometry":ridge(shape[training],y[training],origin[training]).tolist(),
                      "weather":ridge(weather[training],y[training],origin[training]).tolist()} if valid_train else None
        values=alternatives(panel.prediction.to_numpy(),good,d,shape,weather,coefficients)
        rows=[{"candidate":name,**(score(panel.loc[selection],p[selection],clock) if m else {})}
              for name,p in values.items()]
        saved=rows[0]
        if valid_train and valid_selection:
            best=max(rows,key=lambda row:row["rmse_accuracy"])
            if best["rmse_accuracy"]-saved["rmse_accuracy"]>=.025:
                saved=best
        key=f"{clock}_{horizon}"
        folder=args.output/"development"/key
        folder.mkdir(parents=True,exist_ok=True)
        table=folder/"selection.csv"
        pd.DataFrame(rows).to_csv(table,index=False)
        dev=folder/"supported_trace.csv.gz"
        feature.join(panel[["prediction","observed"]]).assign(train_mask=training,val_mask=selection).to_csv(
            dev,float_format="%.10f",compression={"method":"gzip","compresslevel":2,"mtime":0})
        freezes[key]={"choice":saved,"coefficients":coefficients,"history_inputs":inputs,
                      "last_training_meter":int(end[training].max()) if n else None,
                      "last_selection_meter":int(end[selection].max()) if m else None,
                      "training_points":n,"selection_points":m,"training_days":days_train,"selection_days":days_selection,
                      "selection_sha256":file_hash(table),"trace_sha256":file_hash(dev)}
        print(key,rows, saved, n, m, days_train, days_selection,flush=True)
    save_json(args.output/"freeze.json",{"source_sha256":file_hash(Path(__file__)),
              "registration_sha256":file_hash(args.registration),"development_index_sha256":args.index_sha,
              "decoded_development_cycles":len(archive.runs),"configurations":freezes})


def replay(args,snapshot,archive,job,freeze):
    clock,horizon,task=job
    cfg=freeze["configurations"][f"{clock}_{horizon}"]
    locked=args.output/"freeze.json"
    sign=file_hash(locked)
    rel=Path(f"gefcom_task_{task:02d}",horizon)
    for phase,branch in PHASES.items():
        panel,geom,inputs,parent=signed_case(args,snapshot,clock,horizon,task,phase)
        first=int(epoch(panel.index,"issue_utc").min())
        if cfg["last_selection_meter"] is not None and cfg["last_selection_meter"]>=first:
            raise ValueError("GFS tuning touches the formal forecast period")
        delay=6 if phase=="formal" else 12
        fields=archive.inputs(panel,delay)
        q,d,shape,layers=matrices(panel,geom,fields)
        candidates=alternatives(panel.prediction.to_numpy(),q,d,shape,layers,cfg["coefficients"])
        selected=candidates[cfg["choice"]["candidate"]]
        full=read_original(parent)
        scored=full.scored
        active_key=full.loc[scored].set_index(list(KEYS)).index
        if not active_key.sort_values().equals(panel.index):
            raise ValueError("GFS replay changed official output rows")
        supplementary=fields.assign(gfs_supported=q).join(pd.DataFrame(candidates,index=panel.index))
        supported=supplementary.reindex(active_key)
        full.loc[scored,"prediction"]=supported[cfg["choice"]["candidate"]].to_numpy()
        for col in (*TIME_NAMES,*OUTPUT_NAMES,"gfs_supported"):
            full[col]=False if col=="gfs_supported" else np.nan
            full.loc[scored,col]=supported[col].to_numpy()
        for name in ARMS:
            full[f"gfs_{name}_prediction"]=np.nan
            full.loc[scored,f"gfs_{name}_prediction"]=supported[name].to_numpy()
        stage=args.output/clock/branch
        destination=stage/rel
        destination.mkdir(parents=True,exist_ok=True)
        file=destination/"test_predictions.csv.gz"
        full.to_csv(file,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2,"mtime":0})
        original=args.data/"gefcom2014_solar/Solar"
        raw=original/(f"Task {task+1}/train{task+1}.csv" if task<15 else "Solution to Task 15/Solution to Task 15.csv")
        results=score(panel,selected,clock)
        save_json(destination/"test.json",{**results,"selection_sha256":sign,"registration_sha256":file_hash(args.registration)})
        if clock=="local":
            verify_civil(destination,raw,sign,file_hash(args.registration))
        else:
            audit(stage,args.data,"gefcom",task,horizon,truth_csv=raw)
        save_json(destination/"gfs_cloud_audit.json",{"signature":sign,"primary_weather_delay":delay,
                    "index_sha256":args.index_sha,"raw_inputs":inputs,"first_issue":first,
                    "power_labels_verified":read_json(destination/"audit.json")["raw_truth_verified"],
                    "supported_obs":int((q&panel.observed.notna().to_numpy()).sum()),
                    "parent_sha256":file_hash(parent),"prediction_sha256":file_hash(file)})
        print(clock,horizon,task,phase,int(q.sum()),results["rmse_accuracy"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for item in ("release","snapshot","data","weather","index","registration","output"):
        p.add_argument("--"+item,type=Path,required=True)
    p.add_argument("--index-sha",required=True)
    p.add_argument("--phase",choices=("fit","replay"),required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    snapshot=manifest(a.snapshot)
    if a.phase=="fit":
        source=CloudForecasts(a.index,a.weather,a.index_sha,set(development_dates()))
        fit(a,snapshot,source)
    else:
        source=CloudForecasts(a.index,a.weather,a.index_sha,set(contest_dates()))
        lock=read_json(a.output/"freeze.json")
        if lock["source_sha256"]!=file_hash(Path(__file__)) or lock["registration_sha256"]!=file_hash(a.registration):
            raise ValueError("Frozen GFS model or protocol changed")
        for key,spec in lock["configurations"].items():
            if (spec["selection_sha256"]!=file_hash(a.output/"development"/key/"selection.csv")
                    or spec["trace_sha256"]!=file_hash(a.output/"development"/key/"supported_trace.csv.gz")
                    or any(snapshot.get(path)!=value for path,value in spec["history_inputs"].items())):
                raise ValueError(f"GFS model development evidence differs for {key}")
        work=[(clock,horizon,t) for clock,horizon in CASES for t in range(1,16)]
        with ThreadPoolExecutor(a.jobs) as pool:
            list(pool.map(lambda job:replay(a,snapshot,source,job,lock),work))


if __name__=="__main__":
    main()
