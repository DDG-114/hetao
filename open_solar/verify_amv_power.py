"""Independently check GDAS availability and raw-power pairing for the AMV experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from .amv_transport_check import LATITUDE,LONGITUDE,DELTA_X,DELTA_Y
from .cloud_motion import TILES
from .gefcom_point_weather import LOCATION
from .run import file_hash

TIMES = ["issue_utc","target_start_utc","target_end_utc"]
KEY = [*TIMES,"zone","step"]
INPUTS = {"official_rolling":("official_rolling",7,120),
          "amv_delay_sensitivity":("official_rolling",12,120),
          "delay_sensitivity":("delay_sensitivity",12,210)}


def read(path):
    return json.loads(path.read_text())


def csv(path):
    src=pd.read_csv(path,low_memory=False)
    for col in TIMES:
        src[col]=pd.to_datetime(src[col],utc=True,format="mixed")
    return src


def normalized_score(frame, prediction):
    error=prediction-frame.observed.to_numpy()
    grouped=pd.DataFrame({"zone":frame.zone,"month":frame.target_start_utc.dt.strftime("%Y-%m"),
                          "error":error,"square":error**2,"absolute":abs(error)})
    sums=grouped.groupby(["zone","month"])[["absolute","square"]].mean()
    return float(100*(1-sums.absolute.mean())),float(100*(1-np.sqrt(sums.square).mean()))


def receipt_gate(root, manifest, developed, result, registration):
    lock=result/"freeze.json"
    cfg=read(lock)
    assert cfg["registration_sha256"]==file_hash(registration)
    assert cfg["development_winds_sha256"]==file_hash(developed)
    assert cfg["development_trace_sha256"]==file_hash(result/"development_trace.csv.gz")
    assert cfg["candidate_sha256"]==file_hash(result/"development_candidates.csv")
    for rel,digest in cfg["upstream_history"].items():
        assert manifest[rel]==digest==file_hash(root/rel)
    x=csv(result/"development_trace.csv.gz")
    # Audit source calibration labels against the signed issued-prediction file.
    base=csv(root/"evidence/online_bias/utc/gefcom_task_01/4h/test_predictions.csv.gz").loc[lambda r:r.scored]
    lhs=x.set_index(KEY).sort_index()
    rhs=base.set_index(KEY).sort_index()
    assert lhs.index.equals(rhs.index)
    np.testing.assert_allclose(lhs.prediction,rhs.prediction,rtol=0,atol=5e-10)
    np.testing.assert_allclose(lhs.observed,rhs.observed,rtol=0,atol=5e-10,equal_nan=True)
    orig=x.issue_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
    ended=x.target_end_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
    observed=x.observed.notna()&x.amv_feature.notna()
    train=observed&(ended<=cfg["split_epoch"])
    valid=observed&(orig>=cfg["split_epoch"])&(ended<=cfg["terminal_selection_boundary"])
    assert train.equals(x.fit_mask) and valid.equals(x.selection_mask)
    assert int(train.sum())==cfg["train_points"] and int(valid.sum())==cfg["selection_points"]
    assert not (train&valid).any()
    support=x.amv_supported
    assert (x.loc[support,"amv_scan_utc"]+7200<=orig[support]).all()
    assert (x.loc[support,"amv_cycle_utc"]+7*3600<=orig[support]).all()
    assert (x.loc[support,"amv_last_observation_utc"]<=orig[support]).all()
    assert int(ended[valid].max())==cfg["latest_selection_meter"]
    source=x[train]
    n_days=len(np.unique(orig[train]//86400))
    assert n_days==cfg["train_days"]
    val_days=len(np.unique(orig[valid]//86400))
    assert val_days==cfg["selection_days"]
    numerator=source.amv_feature*(source.observed-source.prediction)
    denominator=source.amv_feature**2
    stamp=source.issue_utc.dt.floor("D")
    slope=float(np.clip(numerator.groupby(stamp).mean().mean()/(denominator.groupby(stamp).mean().mean()+.001),0,2))
    if n_days<8 or train.sum()<50:
        slope=0.
    assert abs(slope-cfg["fitted_slope"])<1e-6
    candidates=pd.read_csv(result/"development_candidates.csv")
    choice=candidates.iloc[0]
    for row in candidates.itertuples(index=False):
        v=x[valid]
        amended=np.clip(v.prediction+np.clip(row.coefficient*v.amv_feature,-.14,.14),-.02,1.1)
        before,rmse=normalized_score(v,amended)
        assert abs(row.rmse_accuracy-rmse)<1e-6 and abs(row.mae_accuracy-before)<1e-6
    if n_days>=8 and val_days>=5 and train.sum()>=50 and valid.sum()>=45:
        best=candidates.loc[candidates.rmse_accuracy.idxmax()]
        if best.rmse_accuracy-choice.rmse_accuracy>=.03:
            choice=best
    assert float(choice.coefficient)==cfg["coefficient"]
    return cfg


def brightness(cells, coord):
    numer=map_coordinates(np.where(cells!=255,cells,0).astype(float),coord.T,order=1,mode="constant")
    denom=map_coordinates((cells!=255).astype(float),coord.T,order=1,mode="constant")
    inside=(coord[:,0]>=0)&(coord[:,0]<cells.shape[0]-1)&(coord[:,1]>=0)&(coord[:,1]<cells.shape[1]-1)
    return np.divide(numer,denom*254,out=np.full(len(coord),np.nan),where=inside&(denom>=.6))


def native_options(rows):
    collected={}
    accept = rows.wqm.le(2)&rows.distance_km.le(500)&rows.band.isin(("IR","VIS"))
    for cycle, nearby in rows.loc[accept].groupby("cycle_utc"):
        if len(nearby)<4:
            continue
        tau=np.exp(-nearby.distance_km.to_numpy()**2/(2*250**2))
        east,north=np.sum(nearby[["u_mps","v_mps"]].to_numpy()*tau[:,None],axis=0)/tau.sum()
        collected[int(cycle.timestamp())]=(len(nearby),int(nearby.observed_utc.max().timestamp()),
                                         np.array([-north*3.6/DELTA_Y,east*3.6/DELTA_X]))
    return collected


def calculation(idx, zone, horizon, data, wind_report, xy_by_zone, tile_distances):
    flow=data["flow"][idx]
    suitable=np.isfinite(flow).all(axis=1)&(flow[:,2]>=.35)
    if not suitable.any():
        return np.nan
    recent=flow[suitable]
    weights=recent[:,2]**2*np.exp(-tile_distances[suitable]**2/(2*210**2))
    image_vector=(recent[:,:2]*weights[:,None]).sum(axis=0)/weights.sum()
    cells=data["anomaly"][idx]
    points=xy_by_zone[zone]
    moved=brightness(cells,points-image_vector*horizon)
    native=brightness(cells,points-wind_report[2]*horizon)
    valid=np.isfinite(moved)&np.isfinite(native)
    return float((moved-native)[valid].mean()) if valid.sum()>=15 else np.nan


def compare(params):
    args,signature,cfg,image,wind,xy,tile_distance,task=params
    rel=Path(f"gefcom_task_{task:02d}","4h")
    scans=image["scan"]
    traces=[]
    cases=[]
    for stage,(prior,lag,delay) in INPUTS.items():
        dest=args.result/"utc"/stage/rel
        parent=args.release/"evidence/online_bias/utc"/prior/rel/"test_predictions.csv.gz"
        file=dest/"test_predictions.csv.gz"
        audited=read(dest/"wind_audit.json")
        assert audited["parent_sha256"]==file_hash(parent)==signature[str(parent.relative_to(args.release))]
        assert audited["output_sha256"]==file_hash(file)
        assert audited["selection_sha256"]==file_hash(args.result/"freeze.json")
        assert audited["source_lag_hours"]==lag and audited["minimum_image_age_minutes"]==delay
        assert audited["wind_sha256"]==file_hash(args.winds)
        assert audited["image_sha256"]==signature["inputs/weather/MTSAT/australia_motion.npz"]
        for path,check in audited["signed_inputs"].items():
            assert signature[path]==check==file_hash(args.release/path)
        old,new=csv(parent),csv(file)
        for col in (*KEY,"capacity","scored","observed"):
            assert old[col].equals(new[col]),(stage,task,col)
        fitmask=old.scored
        np.testing.assert_allclose(new.amv_parent_prediction,old.prediction,rtol=0,atol=1e-8)
        np.testing.assert_allclose(new.loc[~fitmask,"prediction"],old.loc[~fitmask,"prediction"],rtol=0,atol=1e-8)
        samples=new.loc[fitmask].copy().sort_values(KEY)
        assert not samples.duplicated(KEY).any()
        origins=samples.issue_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
        assert origins.min()>cfg["latest_selection_meter"]
        target=samples.target_start_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)+1800
        choose_clock=pd.DatetimeIndex(samples.issue_utc)-pd.Timedelta(hours=lag+12)
        cycle=(choose_clock.floor("D")+pd.Timedelta(hours=12)).to_numpy(dtype="datetime64[s]").astype(np.int64)
        pick=np.searchsorted(scans,origins-delay*60,side="right")-1
        scan=scans[pick.clip(0)]
        prev=scans[(pick-1).clip(0)]
        purpose="delay" if prior=="delay_sensitivity" else "official"
        source=args.release/"references/online_bias/trace/utc"/rel/f"{purpose}.csv.gz"
        panel=pd.read_csv(source,usecols=[*KEY,"point_clear","point_elevation"])
        for k in TIMES:
            panel[k]=pd.to_datetime(panel[k],utc=True,unit="s")
        panel=panel.sort_values(KEY)
        assert pd.MultiIndex.from_frame(panel[KEY]).equals(pd.MultiIndex.from_frame(samples[KEY]))
        assert audited["original_power_available"]
        features=np.full(len(samples),np.nan)
        support=(pick>0)&(origins-delay*60-scan<=14400)&(scan-prev<=11880)&(origins-cycle<=54000)
        support &= panel.point_clear.ge(.12).to_numpy()&panel.point_elevation.ge(.15).to_numpy()
        staged=np.flatnonzero(support&(target-scan>0)&(target-scan<=36000))
        for i in staged:
            raw=wind.get(cycle[i])
            if raw is None:
                continue
            assert raw[1]<=origins[i] and cycle[i]+lag*3600<=origins[i]
            zon=int(samples.zone.iloc[i])
            features[i]=panel.point_clear.iloc[i]*calculation(pick[i],zon,(target[i]-scan[i])/3600,image,raw,xy,tile_distance)
            if np.isfinite(features[i]):
                row=samples.iloc[i]
                assert row.amv_cycle_utc==cycle[i] and row.amv_scan_utc==scan[i]
                assert row.amv_previous_scan_utc==prev[i] and row.amv_last_observation_utc==raw[1]
                assert row.amv_observation_count==raw[0]
        valid=np.isfinite(features)
        np.testing.assert_array_equal(samples.amv_supported.to_numpy(dtype=bool),valid)
        np.testing.assert_allclose(samples.amv_feature,features,rtol=3e-7,atol=2e-8,equal_nan=True)
        for coef,col in ((cfg["coefficient"],"prediction"),(1.,"amv_unit_prediction")):
            base=samples.amv_parent_prediction.to_numpy()
            rule=np.where(valid,np.clip(base+np.clip(features*coef,-.14,.14),-.02,1.1),base)
            np.testing.assert_allclose(samples[col],rule,rtol=0,atol=3e-8,equal_nan=False)
        assert valid.sum()==audited["scanned_scored_rows"]
        obs=samples.observed.notna()
        scope=samples.loc[obs].assign(supported=valid[obs])
        scope["task"]=task
        scope["stage"]=stage
        out=scope[["task","stage","issue_utc","target_start_utc","zone","observed","prediction",
                   "amv_parent_prediction","amv_unit_prediction","supported"]]
        traces.append(out)
        cases.append({"task":task,"stage":stage,"prediction_sha256":audited["output_sha256"],
                      "parent_sha256":audited["parent_sha256"],"scored":len(samples),
                      "observed":int(obs.sum()),"supported_observed":int((valid&obs).sum()),
                      "first_issue":audited["first_formal_issue_utc"]})
        audited_score=read(dest/"audit.json")
        for measure, score in zip(("mae_accuracy","rmse_accuracy"),normalized_score(scope,scope.prediction)):
            assert abs(score-audited_score[measure])<1e-6 and audited_score["raw_truth_verified"]
    return cases,traces


def results(rows):
    summary=[]
    tables=[]
    for stage, group in rows.groupby("stage"):
        for scope, data in (("all",group),("supported",group.loc[group.supported])):
            if data.empty:
                continue
            score_table={}
            for method,col in (("incumbent","amv_parent_prediction"),("frozen","prediction"),("unit","amv_unit_prediction")):
                per_task=np.array([normalized_score(d,d[col])[1] for _,d in data.groupby("task")])
                score_table[method]={"accuracy":float(per_task.mean()),"at_95":int((per_task>=95).sum())}
            targets=data.target_start_utc.dt.strftime("%Y%m").rename("month")
            detail=[]
            for (month,zone),p in data.groupby([targets,"zone"]):
                old,new=normalized_score(p,p.amv_parent_prediction)[1],normalized_score(p,p.prediction)[1]
                row={"month":month,"zone":int(zone),"stage":stage,"scope":scope,"points":len(p),
                     "incumbent":old,"frozen":new,"unit":normalized_score(p,p.amv_unit_prediction)[1]}
                detail.append(row)
            clock=data.issue_utc.dt.floor("D")
            e=data[["amv_parent_prediction","prediction","amv_unit_prediction"]].sub(data.observed,axis=0).pow(2)
            days=e.groupby(clock).mean().to_numpy()
            n=len(days)
            boots=np.random.default_rng(65537).integers(0,n,size=(5000,n))
            diff=100*(np.sqrt(days[boots].mean(axis=1)[:,:1])-np.sqrt(days[boots].mean(axis=1)[:,1:]))
            ci=np.quantile(diff,[.025,.975],axis=0)
            row=dict(stage=stage,scope=scope,points=len(data),months=len(set(data.task)),days=n,
                     scores=score_table,paired_day_95_pp_frozen=ci[:,0].tolist(),paired_day_95_pp_unit=ci[:,1].tolist())
            if scope=="all":
                limit=[normalized_score(task,np.where(task.supported,task.observed,task.amv_parent_prediction))[1]
                       for _,task in data.groupby("task")]
                row["retrospective_zero_error_on_supported_points"]={
                    "uses_test_meter":True,"mean_accuracy":float(np.mean(limit)),
                    "tasks_at_95":int((np.array(limit)>=95).sum()),
                }
            summary.append(row)
            tables.extend(detail)
    return summary,pd.DataFrame(tables)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("release","snapshot","result","winds","development","registration","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    manifest=dict(line.split("  ",1)[::-1] for line in a.snapshot.read_text().splitlines())
    cfg=receipt_gate(a.release,manifest,a.development,a.result,a.registration)
    path=a.release/"inputs/weather/MTSAT/australia_motion.npz"
    assert manifest[str(path.relative_to(a.release))]==file_hash(path)
    with np.load(path) as f:
        image={k:f[k] for k in ("scan","anomaly","flow","lat","lon")}
    sat=pd.read_csv(a.winds,parse_dates=["cycle_utc","observed_utc","available_7h_utc","available_12h_utc"])
    assert (sat.available_7h_utc-sat.cycle_utc).eq(pd.Timedelta(hours=7)).all()
    assert (sat.available_12h_utc-sat.cycle_utc).eq(pd.Timedelta(hours=12)).all()
    assert abs(sat.observed_utc-sat.cycle_utc).le(pd.Timedelta(hours=3)).all()
    wind=native_options(sat)
    offsets=np.array([(y,x) for y in range(-2,3) for x in range(-2,3)])
    xy={z:offsets+np.array([(image["lat"][0]-lat)/.25,(lon-image["lon"][0])/.25])
        for z,(lat,lon) in LOCATION.items()}
    d=np.array([(image["lat"][0]-LATITUDE)/.25,(LONGITUDE-image["lon"][0])/.25])
    tile_distances=np.hypot((TILES[:,0]-d[0])*DELTA_Y,(TILES[:,1]-d[1])*DELTA_X)
    with ThreadPoolExecutor(max_workers=6) as workers:
        copies=list(workers.map(compare,((a,manifest,cfg,image,wind,xy,tile_distances,task) for task in range(1,16))))
    receipts=[case for cases,_ in copies for case in cases]
    assert len(receipts)==45
    summary,by_station=results(pd.concat([r for _,data in copies for r in data],ignore_index=True))
    a.output.mkdir(parents=True,exist_ok=True)
    table=a.output/"station_months.csv"
    by_station.to_csv(table,index=False,float_format="%.10f")
    (a.output/"paired.json").write_text(json.dumps({"validated_products":len(receipts),"coefficient":cfg["coefficient"],
              "freeze_sha256":file_hash(a.result/"freeze.json"),"scoring_winds_sha256":file_hash(a.winds),
              "station_month_sha256":file_hash(table),"comparisons":summary,"receipts":receipts},allow_nan=False,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
