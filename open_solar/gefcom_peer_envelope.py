"""Forecast persistent relative station output using only completed peer meter intervals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import audit
from .civil_day import verify as verify_civil
from .gefcom_cloud_context import epoch, signed_case
from .gefcom_issue_blend import CASES, PHASES, manifest, read_json, read_original, score
from .gefcom_selection_headroom import KEYS, loaded
from .run import file_hash, save_json

WINDOWS = (("short",3,2),("long",10,4))
CANDIDATES = (("incumbent","short",0.),("half_short","short",.5),("short","short",1.),
              ("half_long","long",.5),("long","long",1.))
EVIDENCE = ("days","reference_days","latest_meter_utc","factor")
SYDNEY = "Australia/Sydney"


def civil_ordinal(seconds):
    days=pd.to_datetime(seconds,unit="s",utc=True).tz_convert(SYDNEY)
    return days.tz_localize(None).normalize().to_numpy(dtype="datetime64[D]").astype(int)


def matched_meters(panel, geometry):
    return pd.DataFrame({"end":epoch(panel.index,"target_end_utc"),"issue":epoch(panel.index,"issue_utc"),
                         "zone":panel.index.get_level_values("zone").to_numpy(dtype=int),
                         "actual":panel.observed.to_numpy(),"clear":geometry.point_clear.to_numpy()})


class SiteDays:
    def __init__(self,end,relative):
        self.end=end
        self.relative=relative
        self.day,self.start,count=np.unique(civil_ordinal(end-1800),return_index=True,return_counts=True)
        self.boundary=self.start+count
        self.last=end[self.boundary-1]
        self.median=np.array([np.median(relative[a:b]) if b-a>=3 else np.nan
                              for a,b in zip(self.start,self.boundary)])

    def as_of(self,origin,delay):
        local_day=civil_ordinal(origin)
        cutoff=origin-delay
        first=np.searchsorted(self.day,local_day-44)
        know=np.searchsorted(self.last,cutoff,side="right")
        intervals=np.searchsorted(self.end,cutoff,side="right")
        arrays={name:np.zeros((len(origin),4)) for name,_,_ in WINDOWS}
        for i,(d,lo,hi,limit) in enumerate(zip(local_day,first,know,intervals)):
            days,values,meter=self.day[lo:hi],self.median[lo:hi],self.last[lo:hi]
            if hi<len(self.day) and self.day[hi]>=d-44 and limit-self.start[hi]>=3:
                partial=self.relative[self.start[hi]:limit]
                days=np.r_[days,self.day[hi]]
                values=np.r_[values,np.median(partial)]
                meter=np.r_[meter,self.end[limit-1]]
            good=np.isfinite(values)
            for name,window,minimum in WINDOWS:
                recent=(days>=d-window+1)&good
                reference=~(days>=d-window+1)&good
                n,ref=int(recent.sum()),int(reference.sum())
                factor,used=0.,-1
                if n>=minimum and ref>=8:
                    movement=float(np.expm1(np.median(values[recent])-np.median(values[reference])))
                    factor=np.clip(movement,-.25,.18) if abs(movement)>=.06 else 0.
                    used=int(meter[recent|reference].max())
                    if used>cutoff[i]:
                        raise ValueError("Peer comparison included a power interval still in progress")
                arrays[name][i]=(n,ref,used,factor)
        return arrays


def available_states(meter,panel,delay):
    unique=meter.sort_values(["end","zone","issue"],kind="stable").drop_duplicates(["end","zone"],keep="last")
    actual=unique.pivot(index="end",columns="zone",values="actual").reindex(columns=[1,2,3])
    clear=unique.pivot(index="end",columns="zone",values="clear").reindex(columns=[1,2,3])
    when=actual.index.to_numpy(dtype=np.int64)
    all_sites=(clear.to_numpy()>=.20).all(axis=1)&np.isfinite(actual.to_numpy()).all(axis=1)
    ratio=actual.to_numpy()/np.maximum(clear.to_numpy(),.2)
    log=np.log(np.maximum(ratio,.08))
    zones=panel.index.get_level_values("zone").to_numpy(dtype=int)
    origins=epoch(panel.index,"issue_utc")
    fields={f"{arm}_{name}":np.zeros(len(panel),dtype=float if name=="factor" else np.int64)
            for arm,_,_ in WINDOWS for name in EVIDENCE}
    for arm,_,_ in WINDOWS:
        fields[f"{arm}_latest_meter_utc"].fill(-1)
    for pos,zone in enumerate((1,2,3)):
        peer=[i for i in range(3) if i!=pos]
        others=ratio[:,peer]
        keep=all_sites&(others.min(axis=1)>=.55)&(np.ptp(others,axis=1)<=.30)
        relative=log[:,pos]-log[:,peer].mean(axis=1)
        belongs=np.flatnonzero(zones==zone)
        origin,index=np.unique(origins[belongs],return_inverse=True)
        daily=SiteDays(when[keep],relative[keep]).as_of(origin,delay)
        for arm,values in daily.items():
            for j,name in enumerate(EVIDENCE):
                fields[f"{arm}_{name}"][belongs]=values[index,j]
    return pd.DataFrame(fields,index=panel.index)


def updated(base, geometry, state, arm, weight):
    available=(geometry.point_clear.to_numpy()>=.15)&(geometry.point_elevation.to_numpy()>0)
    change=np.where(available,base*state[f"{arm}_factor"].to_numpy()*weight,0.)
    changed=change!=0
    forecast=base.copy()
    forecast[changed]=np.clip(base[changed]+np.clip(change[changed],-.12,.12),-.02,1.1)
    return forecast


def fit_case(args,snapshot,clock,horizon,task):
    panel,geometry,inputs,_=signed_case(args,snapshot,clock,horizon,task,"history")
    origins=epoch(panel.index,"issue_utc")
    ends=epoch(panel.index,"target_end_utc")
    closed=ends<=ends.max()-36*3600
    days=np.unique(origins[closed]//86400)
    cut=int(days[int(.6*len(days))]*86400)
    test=closed&(origins>=cut)
    if not test.any() or not (origins[closed]<cut).any():
        raise ValueError("Missing independent historical selection period")
    states=available_states(matched_meters(panel.loc[closed],geometry.loc[closed]),panel.loc[test],0)
    val,geom=panel.loc[test],geometry.loc[test]
    values=val.prediction.to_numpy()
    rows=[{"candidate":name,"window":arm,"weight":weight,
           **score(val,updated(values,geom,states,arm,weight),clock)} for name,arm,weight in CANDIDATES]
    winner=max(rows,key=lambda row:row["rmse_accuracy"])
    if winner["rmse_accuracy"]-rows[0]["rmse_accuracy"]<.015:
        winner=rows[0]
    folder=args.output/clock/f"gefcom_task_{task:02d}"/horizon
    folder.mkdir(parents=True,exist_ok=True)
    table=folder/"validation_candidates.csv"
    pd.DataFrame(rows).to_csv(table,index=False)
    audit_trace=folder/"validation_states.csv.gz"
    states.join(val[["prediction","observed"]]).to_csv(audit_trace,index=True,float_format="%.10f",
                          compression={"method":"gzip","compresslevel":2,"mtime":0})
    freeze={"choice":winner,"registration_sha256":file_hash(args.registration),"source_sha256":file_hash(Path(__file__)),
            "validation_sha256":file_hash(table),"validation_states_sha256":file_hash(audit_trace),
            "history_input_sha256":inputs,"validation_split_epoch":cut,"last_history_meter":int(ends[closed].max()),
            "scored_validation":int(val.observed.notna().sum()),
            "short_nonzero_validation":int(states.short_factor.ne(0).sum()),
            "long_nonzero_validation":int(states.long_factor.ne(0).sum())}
    save_json(folder/"frozen.json",freeze)
    print("fit",clock,horizon,task,winner["candidate"],winner["rmse_accuracy"],flush=True)


def replay_case(args,snapshot,clock,horizon,task):
    rel=Path(f"gefcom_task_{task:02d}",horizon)
    fit=args.output/clock/rel
    seal=args.output/"selection.json"
    signature=file_hash(seal)
    locked=fit/"frozen.json"
    config=read_json(locked)
    if (read_json(seal)[str(locked.relative_to(args.output))]!=file_hash(locked)
            or config["registration_sha256"]!=file_hash(args.registration)
            or config["source_sha256"]!=file_hash(Path(__file__))
            or config["validation_sha256"]!=file_hash(fit/"validation_candidates.csv")
            or config["validation_states_sha256"]!=file_hash(fit/"validation_states.csv.gz")
            or any(snapshot[k]!=v for k,v in config["history_input_sha256"].items())):
        raise ValueError("Peer state selection or archive has changed")
    historical,history_geometry,_,_=signed_case(args,snapshot,clock,horizon,task,"history")
    before=matched_meters(historical,history_geometry)
    choice=config["choice"]
    for stage,branch in PHASES.items():
        panel,geometry,inputs,parent=signed_case(args,snapshot,clock,horizon,task,stage)
        first_issue=int(epoch(panel.index,"issue_utc").min())
        if config["last_history_meter"]>first_issue:
            raise ValueError("Historical selection extends beyond the first formal forecast")
        delay=3600 if stage=="delay" else 0
        archive=pd.concat([before,matched_meters(panel,geometry)],ignore_index=True)
        states=available_states(archive,panel,delay)
        base=panel.prediction.to_numpy()
        selected=updated(base,geometry,states,choice["window"],choice["weight"])
        comparison=None
        if horizon=="d1":
            comparison=args.release/"evidence/prequential_tail"/clock/branch/rel/"test_predictions.csv.gz"
            signed=loaded(comparison,horizon,snapshot,args.release,inputs)
            if not signed.index.equals(panel.index) or not signed.observed.equals(panel.observed):
                raise ValueError("The two day-ahead parents are evaluated on different power data")
            raw=signed.prediction.to_numpy()
            states["prequential_parent_prediction"]=raw
            states["peer_on_prequential_prediction"]=updated(raw,geometry,states,choice["window"],choice["weight"])
        states["peer_parent_prediction"]=base
        states["peer_selected_prediction"]=selected
        for name,_,_ in WINDOWS:
            states[f"peer_unit_{name}_prediction"]=updated(base,geometry,states,name,1.)
        full=read_original(parent)
        active=full.scored
        key=full.loc[active].set_index(list(KEYS)).index
        if not key.sort_values().equals(panel.index):
            raise ValueError("Mismatch between frozen pair and raw forecast grid")
        states=states.reindex(key)
        full.loc[active,"prediction"]=states.peer_selected_prediction.to_numpy()
        for col in states:
            if col=="peer_selected_prediction":
                continue
            full[col]=np.nan
            full.loc[active,col]=states[col].to_numpy()
        location=args.output/clock/branch/rel
        location.mkdir(parents=True,exist_ok=True)
        forecast=location/"test_predictions.csv.gz"
        full.to_csv(forecast,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2,"mtime":0})
        grade=score(panel,selected,clock)
        save_json(location/"test.json",{**grade,"selection_sha256":signature,"registration_sha256":file_hash(args.registration)})
        original=args.data/"gefcom2014_solar/Solar"
        meter=(original/f"Task {task+1}/train{task+1}.csv" if task<15 else
               original/"Solution to Task 15/Solution to Task 15.csv")
        if clock=="local":
            checked=verify_civil(location,meter,signature,file_hash(args.registration))
        else:
            checked=audit(args.output/clock/branch,args.data,"gefcom",task,horizon,truth_csv=meter)
        save_json(location/"peer_audit.json",{"selection_sha256":signature,"inputs":inputs,
                    "first_formal_issue_utc":first_issue,"last_selection_meter":config["last_history_meter"],
                    "power_delay_seconds":delay,"prior_sha256":file_hash(parent),
                    "prequential_prior_sha256":file_hash(comparison) if comparison is not None else None,
                    "output_sha256":file_hash(forecast),
                    "original_power_available":read_json(location/"audit.json")["raw_truth_verified"]})
        print("replay",clock,horizon,task,branch,checked["rmse_accuracy"],flush=True)


def work(item):
    args,snapshot,clock,horizon,task=item
    runner=fit_case if args.phase=="fit" else replay_case
    runner(args,snapshot,clock,horizon,task)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("release","snapshot","registration","data","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","replay"),required=True)
    p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    jobs=[(clock,horizon,t) for t in range(1,16) for clock,horizon in CASES]
    if a.phase=="seal":
        keys=[f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json" for clock,horizon,task in jobs]
        save_json(a.output/"selection.json",{key:file_hash(a.output/key) for key in keys})
        return
    snapshot=manifest(a.snapshot)
    eligible=("evidence/online_bias/","evidence/prequential_tail/","references/online_bias/trace/")
    source={key:value for key,value in snapshot.items() if key.startswith(eligible)}
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(work,((a,source,*job) for job in jobs),chunksize=3))


if __name__=="__main__":
    main()
