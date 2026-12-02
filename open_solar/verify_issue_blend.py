"""Independently check the signed GEFCom blend clocks and full forecast replay."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .run import file_hash, save_json

KEY = ("zone","issue_utc","target_start_utc","target_end_utc","step")
HORIZONS = (("utc","4h"), ("utc","d1"), ("local","d1"))
BRANCHES = (("formal","official_rolling"),("delay","delay_sensitivity"))
METHODS = ("incumbent","convex","conditional_convex","bounded_residual")
SCORE_TOLERANCE = 5.0002e-9


def signed_series(path):
    cols = [*KEY,"prediction","observed","scored","capacity"]
    data = pd.read_csv(path,usecols=cols)
    for col in KEY[1:4]:
        data[col] = pd.to_datetime(data[col],format="mixed",utc=True)
    scored = data.scored
    assert data.capacity.eq(1.).all()
    assert not data.duplicated(list(KEY)).any()
    return data.loc[scored].set_index(list(KEY))


def predictions(part, holder, banks):
    latitudes = holder["point_elevation"].to_numpy(dtype=float)
    clear = holder["point_clear"].to_numpy(dtype=float)
    ratios = np.clip(banks/np.maximum(.12,clear[:,None]),0.,1.5)
    cand_center = np.median(ratios,axis=1)
    lo = np.quantile(ratios,.1,axis=1)
    hi = np.quantile(ratios,.9,axis=1)
    width = hi-lo
    place = pd.DataFrame({"spread":width,"center":cand_center},index=part.index)
    start = pd.DatetimeIndex(place.index.get_level_values("target_start_utc"))
    issue = pd.DatetimeIndex(place.index.get_level_values("issue_utc"))
    by_start = place.groupby([issue,start],sort=False).center
    site_spread = (by_start.transform("max")-by_start.transform("min")).to_numpy()
    daily_disagreement = place.groupby(issue,sort=False).spread.transform("mean").to_numpy()
    state = np.select([clear<.12,width>.11,cand_center<.52],["dark","disagreeing","thick_cloud"],default="steady")
    return clear, latitudes, cand_center, width, site_spread, daily_disagreement, state


def apply(part, geo, banks, frozen):
    clear, elev, center, width, space, lead, states = predictions(part,geo,banks)
    base = banks[:,0]
    global_weights = frozen["convex_weights"]
    for w in [global_weights,*frozen["state_weights"].values()]:
        assert min(w)>=0 and abs(sum(w)-1)<1e-10
    pooled = banks @ global_weights
    by_state = np.einsum("ij,ij->i",banks,np.stack([frozen["state_weights"][key] for key in states]))
    stamp = pd.DatetimeIndex(part.index.get_level_values("target_start_utc"))
    phase = 2*np.pi*(stamp.hour.to_numpy(dtype=float)+.5)/24
    season = 2*np.pi*stamp.dayofyear.to_numpy(dtype=float)/365.25
    mat = np.column_stack((np.sin(phase),np.cos(phase),elev,np.sin(season),np.cos(season),clear,
                           center,width,space,lead,base,np.clip(banks[:,1:]-base[:,None],-.28,.28)))
    nonlinear = base+np.clip(frozen["residual"].predict(mat),-.12,.12)
    result = np.column_stack((base,pooled,by_state,nonlinear))
    result[states=="dark"] = base[states=="dark",None]
    return result.clip(-.02,1.1),states


def check(job):
    args, clock, horizon, task = job
    relative = Path(clock)/f"gefcom_task_{task:02d}"/horizon
    folder = args.result/relative
    spec = json.loads((folder/"frozen.json").read_text())
    lock = json.loads((args.result/"selection.json").read_text())
    assert lock[str(relative/"frozen.json")]==file_hash(folder/"frozen.json")
    assert spec["model_sha256"]==file_hash(folder/"stack.joblib")
    weight = joblib.load(folder/"stack.joblib")
    names = spec["training_members"]
    sources = args.release/"evidence"
    traces = args.release/"references/online_bias/trace"/relative
    validation = pd.read_csv(folder/"inner_validation.csv")
    assert list(validation.candidate)==list(METHODS)
    base=validation.loc[validation.candidate.eq("incumbent"),"rmse_accuracy"].iloc[0]
    chosen=validation.loc[validation.candidate.eq(spec["candidate"]),"rmse_accuracy"].iloc[0]
    assert spec["candidate"]=="incumbent" or chosen-base>=.025
    assert abs(chosen-spec["rmse_accuracy"])<1e-9
    out=[]
    scores=[]
    for phase, branch in BRANCHES:
        scope = args.result/clock/branch/relative.parent.name/horizon
        path = scope/"test_predictions.csv.gz"
        anchor_path = sources/names[0]/clock/branch/relative.parent.name/horizon/"test_predictions.csv.gz"
        anchor = pd.read_csv(anchor_path,low_memory=False)
        candidate = pd.read_csv(path,low_memory=False)
        retained = list(anchor.columns.difference(["prediction"]))
        pd.testing.assert_frame_equal(candidate[retained],anchor[retained],check_dtype=False,check_exact=True)
        np.testing.assert_array_equal(candidate.current_incumbent_prediction,anchor.prediction)
        assert candidate.loc[~candidate.scored,"prediction"].equals(anchor.loc[~anchor.scored,"prediction"])
        lookup = signed_series(anchor_path)
        signature = file_hash(args.result/"selection.json")
        proof = json.loads((scope/"combination_audit.json").read_text())
        assert proof["selection_sha256"]==signature and proof["prediction_sha256"]==file_hash(path)
        assert proof["parent_prediction_sha256"]==file_hash(anchor_path) and proof["stage"]==phase
        earliest = lookup.index.get_level_values("issue_utc").min()
        assert pd.Timestamp(spec["history_last_meter_utc"])<=earliest
        forecasts=[]
        for name in names:
            upstream=sources/name/clock/branch/relative.parent.name/horizon/"test_predictions.csv.gz"
            framework=signed_series(upstream).reindex(lookup.index)
            np.testing.assert_array_equal(framework.observed,lookup.observed)
            forecasts.append(framework.prediction.to_numpy())
            assert proof["sources"][str(upstream.relative_to(args.release))]==file_hash(upstream)
        trace_file=traces/("official.csv.gz" if phase=="formal" else "delay.csv.gz")
        geometry = pd.read_csv(trace_file,usecols=[*KEY,"point_clear","point_elevation"])
        for k in KEY[1:4]:
            geometry[k]=pd.to_datetime(geometry[k],unit="s",utc=True)
        geo = geometry.set_index(list(KEY)).reindex(lookup.index)
        values,labels = apply(lookup,geo,np.column_stack(forecasts),weight)
        predicted = values[:,METHODS.index(spec["candidate"])]
        new = signed_series(path).reindex(lookup.index)
        np.testing.assert_allclose(new.prediction,predicted,rtol=0,atol=SCORE_TOLERANCE,
                                   err_msg=f"{clock} {horizon} task {task} {phase} {spec['candidate']}")
        np.testing.assert_array_equal(candidate.loc[candidate.scored,"combination_regime"],labels)
        time = pd.DatetimeIndex(lookup.index.get_level_values("target_start_utc"))
        if clock=="local":
            time = time.tz_convert("Australia/Sydney")
        for (station,month),rows in lookup.groupby([lookup.index.get_level_values("zone"),time.strftime("%Y-%m")]):
            original=rows.dropna(subset=["observed"])
            raw=original.observed.to_numpy()
            before=100*(1-np.sqrt(np.mean((original.prediction.to_numpy()-raw)**2)))
            after=100*(1-np.sqrt(np.mean((new.loc[original.index].prediction.to_numpy()-raw)**2)))
            scores.append({"clock":clock,"horizon":horizon,"phase":phase,"task":task,"zone":station,
                           "month":month,"measured":len(original),"before":before,"after":after})
        out.append({"clock":clock,"horizon":horizon,"phase":phase,"task":task,"rows":len(lookup),
                    "full_rows":len(candidate),"changed_scored_rows":int((new.prediction!=lookup.prediction).sum()),
                    "earliest_issue_utc":str(earliest),"all_inputs_available_under_signed_parent_assumptions":True,
                    "digest":file_hash(path),"parent_sha256":file_hash(anchor_path)})
    return out,scores


def ci(values):
    rng=np.random.default_rng(65537)
    starts=rng.integers(0,len(values),size=(5000,(len(values)+2)//3))
    chosen=(starts[:,:,None]+np.arange(3))%len(values)
    means=values[chosen.reshape(5000,-1)[:,:len(values)]].mean(axis=1)
    return np.quantile(means,[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("release","result","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--jobs",type=int,default=8)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    receipts,errors=[],[]
    jobs=[(a,clock,horizon,task) for task in range(1,16) for clock,horizon in HORIZONS]
    with threadpool_limits(limits=1), ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for checked,rows in pool.map(check,jobs,chunksize=3):
            receipts.extend(checked)
            errors.extend(rows)
    raw=pd.DataFrame(errors)
    path=a.output/"station_months.csv"
    raw.to_csv(path,index=False,float_format="%.10f")
    comparisons=[]
    for (clock,horizon,phase),group in raw.groupby(["clock","horizon","phase"]):
        case=group.groupby("task")[["before","after"]].mean().sort_index()
        assert len(case)==15 and len(group)==45
        difference=case.after-case.before
        comparisons.append({"clock":clock,"horizon":horizon,"phase":phase,
                            "observed_scored_points":int(group.measured.sum()),
                            "incumbent_accuracy_pct":float(case.before.mean()),"blend_accuracy_pct":float(case.after.mean()),
                            "delta_pp":float(difference.mean()),"paired_95_pct_pp":ci(difference.to_numpy()),
                            "months_at_95":int((case.after>=95).sum()),"months_improved":int(difference.gt(0).sum())})
    save_json(a.output/"paired.json",{"checked_products":len(receipts),"selection_sha256":file_hash(a.result/"selection.json"),
                  "station_months_sha256":file_hash(path),"receipts":receipts,"comparisons":comparisons})
    print(json.dumps(comparisons,indent=2),flush=True)


if __name__=="__main__":
    main()
