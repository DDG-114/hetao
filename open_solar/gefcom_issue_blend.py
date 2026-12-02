"""Fit a chronological blend of signed GEFCom products without using original contest months for fitting."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .audit import audit
from .civil_day import verify as verify_civil
from .gefcom_selection_headroom import loaded, KEYS
from .run import Scoring, file_hash, save_json

BASELINES = ("online_bias", "canberra_taf", "cfs_shortwave", "cfs_interval", "cfs_atmosphere",
             "mtsat_sensor", "mtsat_visible_extended", "jma_eps1", "jma_epsw")
REGIMES = ("dark", "thick_cloud", "disagreeing", "steady")
CASES = (("utc", "4h"), ("utc", "d1"), ("local", "d1"))
CANDIDATES = ("incumbent", "convex", "conditional_convex", "bounded_residual")
PHASES = {"formal":"official_rolling", "delay":"delay_sensitivity"}
MAX_SHIFT = .12
MINIMUM_GAIN = .025
HISTORICAL_TRAIN_SHARE = .60
COLUMNS = ("sun_east", "sun_north", "sun_up", "season_sin", "season_cos", "point_clear",
           "expected_fraction", "model_dispersion", "geographic_dispersion", "day_disagreement")


def read_json(path):
    return json.loads(path.read_text())


def manifest(path):
    return dict(row.split("  ",1)[::-1] for row in path.read_text().splitlines())


def freeze_inputs(release, snapshot, clock, horizon, task, stage):
    relative = Path(f"gefcom_task_{task:02d}",horizon)
    traces = release/"references"/"online_bias"/"trace"/clock/relative
    where = release/"evidence"
    branch = PHASES.get(stage,"")
    hashes = {}
    anchor = None
    predictions = []
    for model in BASELINES:
        source = where/model/clock/branch/relative/"test_predictions.csv.gz"
        part = loaded(source,horizon,snapshot,release,hashes)
        if anchor is None:
            anchor = part
        if not (part.index.equals(anchor.index) and
                np.array_equal(part.observed.to_numpy(),anchor.observed.to_numpy(),equal_nan=True)):
            raise ValueError(f"Different origin, lead, scoring window or power in {source}")
        predictions.append(part["prediction"].to_numpy())
    trace_name = "official" if stage == "formal" else stage
    path = traces/f"{trace_name}.csv.gz"
    receipt = traces/f"{trace_name}.json"
    for item in (path,receipt):
        name = str(item.relative_to(release))
        hashes[name] = file_hash(item)
        if hashes[name] != snapshot[name]:
            raise ValueError(f"Altered geometry and original forecast trace {item}")
    trace = read_json(receipt)
    if trace["trace_predictions_sha256"] != file_hash(path) or not trace["original_time_and_value_match"]:
        raise ValueError("Input geometry replay differs from its signed original")
    geometry = pd.read_csv(path,usecols=["zone","issue_utc","target_start_utc","target_end_utc","step",
                                         "point_clear","point_elevation","prediction"])
    for name in KEYS[:3]:
        geometry[name] = pd.to_datetime(geometry[name],unit="s",utc=True)
    geo = geometry.set_index(list(KEYS)).sort_index()
    if not geo.index.equals(anchor.index) or not np.isfinite(geo[["point_clear","point_elevation"]]).all().all():
        raise ValueError("Geometry trace has wrong rows or missing clear-sky response")
    result = np.column_stack(predictions)
    if not np.isfinite(result).all():
        raise ValueError("Each signed issued forecast must have complete model predictions")
    return anchor, geo, result, hashes


def signals(meta, geo, predictions):
    clock = pd.DatetimeIndex(meta.index.get_level_values("target_start_utc"))
    point_clear = geo.point_clear.to_numpy(dtype=float)
    sun_up = geo.point_elevation.to_numpy(dtype=float)
    q = np.clip(predictions/np.maximum(point_clear[:,None],.12),0.,1.5)
    consensus = np.median(q,axis=1)
    spread = np.quantile(q,.9,axis=1)-np.quantile(q,.1,axis=1)
    holds = pd.DataFrame({"model_fraction":consensus,"model_dispersion":spread},index=meta.index)
    paired = holds.groupby(level=["issue_utc","target_start_utc"],sort=False)
    station_gap = (paired.model_fraction.transform("max")-paired.model_fraction.transform("min")).to_numpy()
    regional_gap = holds.groupby(level="issue_utc",sort=False).model_dispersion.transform("mean").to_numpy()
    t = 2*np.pi*(clock.hour.to_numpy(dtype=float)+.5)/24
    season = 2*np.pi*clock.dayofyear.to_numpy(dtype=float)/365.25
    base = np.column_stack((np.sin(t),np.cos(t),sun_up,np.sin(season),np.cos(season),point_clear,consensus,spread,
                            station_gap,regional_gap))
    differences = np.clip(predictions - predictions[:,0,None],-.28,.28)
    state = np.full(len(meta),"steady",dtype=object)
    state[consensus<.52] = "thick_cloud"
    state[spread>.11] = "disagreeing"
    state[point_clear<.12] = "dark"
    return np.column_stack((base,predictions[:,0],differences[:,1:])), state, point_clear


def quantile_weights(meta, clock):
    timezone = "Australia/Sydney" if clock=="local" else "UTC"
    months = pd.DatetimeIndex(meta.index.get_level_values("target_start_utc")).tz_convert(timezone).strftime("%Y-%m")
    groups = pd.DataFrame({"zone": meta.index.get_level_values("zone"), "month": months})
    group_n = groups.groupby(["zone","month"],sort=False).zone.transform("size").to_numpy(dtype=float)
    nmonths = groups.groupby("zone",sort=False).month.transform("nunique").to_numpy(dtype=float)
    w = 1/(group_n*nmonths)
    return w/w.sum()


def fit_simplex(x, y, sample_weight, start, l2):
    # The output starts on the simplex. Use a convex objective and verify the constraints.
    centers = x - x[:,[0]]
    residual = y - x[:,0]
    gram = (centers*sample_weight[:,None]).T @ centers
    direction = centers.T @ (residual*sample_weight)

    def objective(weights):
        distance = weights-start
        return float(weights @ gram @ weights - 2*weights @ direction + l2*(distance @ distance))

    def gradient(weights):
        return 2*(gram@weights-direction+l2*(weights-start))

    result = minimize(objective,start,jac=gradient,method="SLSQP",bounds=[(0.,1.)]*len(start),
                      constraints={"type":"eq","fun":lambda w:w.sum()-1,"jac":lambda w:np.ones_like(w)},
                      options={"maxiter":160,"ftol":1e-12})
    values = result.x
    if not result.success or not np.isfinite(values).all() or np.min(values)<-1e-9 or abs(values.sum()-1)>1e-8:
        raise ValueError("Learned blend is outside its registered convex constraint")
    return values.clip(0.)/values.clip(0.).sum()


def fit_models(meta, geometry, predictions, clock):
    x, states, clear = signals(meta,geometry,predictions)
    truth = meta.observed.to_numpy()
    usable = np.isfinite(truth)&(clear>=.12)
    case = meta.iloc[usable]
    if len(case)<600:
        raise ValueError("Too few historical points for separate blend training")
    features = x[usable]
    original = predictions[usable]
    y = truth[usable]
    w = quantile_weights(case,clock)
    incumbent = np.r_[1.,np.zeros(len(BASELINES)-1)]
    constant = fit_simplex(original,y,w,incumbent,.00085)
    conditional = {}
    for state in REGIMES:
        selected = states[usable] == state
        represented = case.index.get_level_values("target_start_utc")[selected].normalize().nunique()
        if selected.sum() < 160 or represented < 12:
            conditional[state] = constant
        else:
            weights = w[selected]
            conditional[state] = fit_simplex(original[selected],y[selected],weights/weights.sum(),constant,.0025)
    # Stable station and month contributions are maintained with approximately unit-count weights.
    model = HistGradientBoostingRegressor(max_iter=110,max_leaf_nodes=9, learning_rate=.045,
                      min_samples_leaf=75,l2_regularization=6.,max_bins=63,
                      early_stopping=False,random_state=114)
    model.fit(features,y-original[:,0],sample_weight=w*len(w))
    return {"convex_weights":constant,"state_weights":conditional,"residual":model}


def candidate_predictions(meta, geometry, predictions, stack):
    x, states, clear = signals(meta,geometry,predictions)
    incumbent = predictions[:,0]
    convex = predictions @ stack["convex_weights"]
    conditional = np.array(convex)
    for state, weights in stack["state_weights"].items():
        pick = states == state
        conditional[pick] = predictions[pick] @ weights
    correction = np.clip(stack["residual"].predict(x),-MAX_SHIFT,MAX_SHIFT)
    proposals = np.column_stack((incumbent,convex,conditional,incumbent+correction))
    proposals[clear < .12] = incumbent[clear < .12,None]
    return np.clip(proposals,-.02,1.1), states


def score(meta, predictions, clock):
    tz = "Australia/Sydney" if clock=="local" else "UTC"
    station = meta.index.get_level_values("zone").to_numpy(dtype=int)
    time = pd.DatetimeIndex(meta.index.get_level_values("target_start_utc")).tz_convert(tz)
    return Scoring(pd.DataFrame({"zone":station,"month":time.year*100+time.month,
                                 "truth":meta.observed.to_numpy()})).metrics(predictions)


def fit_case(args, freeze, clock, horizon, task):
    data, geometry, predictions, inputs = freeze_inputs(args.release,freeze,clock,horizon,task,"history")
    ends = pd.DatetimeIndex(data.index.get_level_values("target_end_utc"))
    # Some day-ahead products are issued on the previous civil day of the formal month.
    # Leave an entire day plus a clock margin between the old series and the next delivery.
    clean = ends <= ends.max()-pd.Timedelta(hours=36)
    data, geometry, predictions = data.loc[clean], geometry.loc[clean], predictions[clean]
    issue = pd.DatetimeIndex(data.index.get_level_values("issue_utc"))
    ends = pd.DatetimeIndex(data.index.get_level_values("target_end_utc"))
    if (issue>=ends).any():
        raise ValueError("Original issued feature clock exceeds target completion")
    groups = issue.normalize().unique().sort_values()
    split = groups[int(len(groups)*HISTORICAL_TRAIN_SHARE)]
    train = ends<=split
    valid = issue>=split
    if not train.any() or not valid.any() or (train&valid).any() or len(groups)<45:
        raise ValueError("Inner history split does not define independent forecast blocks")
    reg = fit_models(data.loc[train],geometry.loc[train],predictions[train],clock)
    forecasts, _ = candidate_predictions(data.loc[valid],geometry.loc[valid],predictions[valid],reg)
    scores = [{"candidate":name,**score(data.loc[valid],forecast,clock)} for name,forecast in zip(CANDIDATES,forecasts.T)]
    winner = max(scores,key=lambda row:row["rmse_accuracy"])
    if winner["rmse_accuracy"]-scores[0]["rmse_accuracy"]<MINIMUM_GAIN:
        winner = scores[0]
    dest = args.output/clock/f"gefcom_task_{task:02d}"/horizon
    dest.mkdir(parents=True,exist_ok=True)
    table = dest/"inner_validation.csv"
    pd.DataFrame(scores).to_csv(table,index=False)
    model = dest/"stack.joblib"
    joblib.dump(reg,model,compress=2)
    save_json(dest/"frozen.json",{
        **winner,"model_sha256":file_hash(model),"validation_sha256":file_hash(table),
        "history_inputs":inputs,"history_last_meter_utc":str(ends[np.isfinite(data.observed.to_numpy())].max()),
        "training_last_meter_utc":str(ends[train&np.isfinite(data.observed.to_numpy())].max()),
        "validation_first_issue_utc":str(issue[valid].min()),"validation_rows":int(valid.sum()),
        "training_rows":int(train.sum()),"history_days":len(groups),"selection_registered_sha256":file_hash(args.registration),
        "source_code_sha256":file_hash(Path(__file__)), "incumbent_validation_rmse":scores[0]["rmse_accuracy"],
        "training_members":list(BASELINES),
    })
    print(clock,horizon,task,winner["candidate"],winner["rmse_accuracy"],flush=True)


def read_original(source):
    output = pd.read_csv(source,low_memory=False)
    time = lambda column: pd.to_datetime(output[column],utc=True,format="mixed")
    for name in KEYS[:3]:
        output[name] = time(name)
    return output


def paired_parent_path(args, clock, relative, stage):
    return args.release/"evidence"/BASELINES[0]/clock/PHASES[stage]/relative/"test_predictions.csv.gz"


def replay_case(args, freeze, clock, horizon, task):
    relative = Path(f"gefcom_task_{task:02d}",horizon)
    key = Path(clock)/relative/"frozen.json"
    model_dir = args.output/key.parent
    selection = args.output/"selection.json"
    seal = read_json(selection)
    locked = model_dir/"frozen.json"
    holdout = read_json(locked)
    if (len(seal)!=45 or seal[str(key)]!=file_hash(locked)
            or holdout["model_sha256"]!=file_hash(model_dir/"stack.joblib")
            or holdout["validation_sha256"]!=file_hash(model_dir/"inner_validation.csv")
            or holdout["source_code_sha256"]!=file_hash(Path(__file__))
            or holdout["selection_registered_sha256"]!=file_hash(args.registration)
            or any(freeze[name]!=value for name,value in holdout["history_inputs"].items())):
        raise ValueError("Model configuration changed after sealing")
    stack = joblib.load(model_dir/"stack.joblib")
    for stage, branch in PHASES.items():
        target, geometry, forecasts, hashes = freeze_inputs(args.release,freeze,clock,horizon,task,stage)
        first_issue = pd.DatetimeIndex(target.index.get_level_values("issue_utc")).min()
        if pd.Timestamp(holdout["history_last_meter_utc"])>first_issue:
            raise ValueError("Blend selection overlapped the formal contest month")
        estimates, states = candidate_predictions(target,geometry,forecasts,stack)
        selected = estimates[:,CANDIDATES.index(holdout["candidate"])]
        parent = paired_parent_path(args,clock,relative,stage)
        full = read_original(parent)
        mask = full.scored
        paired = full.loc[mask].set_index(list(KEYS))
        if not paired.index.sort_values().equals(target.index):
            raise ValueError("Archived full forecast has different keys")
        render = pd.Series(selected,index=target.index).reindex(paired.index).to_numpy()
        full["current_incumbent_prediction"] = full.prediction
        full.loc[mask,"prediction"] = render
        full["combination_regime"] = "outside_score_window"
        full.loc[mask,"combination_regime"] = pd.Series(states,index=target.index).reindex(paired.index).to_numpy()
        if not full.loc[~mask,"prediction"].equals(full.loc[~mask,"current_incumbent_prediction"]):
            raise ValueError("Unscored output changed")
        folder = args.output/clock/branch/relative
        folder.mkdir(parents=True,exist_ok=True)
        dest = folder/"test_predictions.csv.gz"
        full.to_csv(dest,index=False,float_format="%.8f",compression={"method":"gzip","compresslevel":2})
        result = score(target,selected,clock)
        signed = file_hash(selection)
        registration = file_hash(args.registration)
        save_json(folder/"test.json",{**result,"selection_sha256":signed,"registration_sha256":registration})
        original = args.data/"gefcom2014_solar/Solar"
        meter = (original/f"Task {task+1}/train{task+1}.csv" if task<15 else
                 original/"Solution to Task 15/Solution to Task 15.csv")
        if clock=="local":
            verify_civil(folder,meter,signed,registration)
        else:
            audit(args.output/clock/branch,args.data,"gefcom",task,horizon,truth_csv=meter)
        save_json(folder/"combination_audit.json",{
            "rule_frozen_before_first_issue":True,"issue_and_scoring_keys_match":True,
            "sealed_history_latest_meter_utc":holdout["history_last_meter_utc"],
            "first_issue_utc":str(first_issue),"selection_sha256":signed,
            "prediction_sha256":file_hash(dest),"parent_prediction_sha256":file_hash(parent),
            "raw_meter_sha256":file_hash(meter),"stage":stage,"sources":hashes,
        })
        print(clock,horizon,task,stage,result["rmse_accuracy"],flush=True)


def one(task):
    args,data_manifest,clock,horizon,fold=task
    with threadpool_limits(limits=1):
        action = fit_case if args.phase=="fit" else replay_case
        action(args,data_manifest,clock,horizon,fold)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("release","snapshot","data","registration","output"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--phase",choices=("fit","seal","replay"),required=True)
    p.add_argument("--tasks",type=int,nargs="+",default=list(range(1,16)))
    p.add_argument("--jobs",type=int,default=10)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    if a.phase=="seal":
        all_models=[f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                    for task in range(1,16) for clock,horizon in CASES]
        save_json(a.output/"selection.json",{file:file_hash(a.output/file) for file in all_models})
        return
    snapshot = manifest(a.snapshot)
    # Bundle only the 9-method release matrix. Avoid copying a large manifest into each worker task.
    names = [("evidence",m,c) for m in BASELINES for c in ("utc","local")]
    prefixes = tuple("/".join(n)+"/" for n in names)+("references/online_bias/trace/",)
    sources = {key:value for key,value in snapshot.items() if key.startswith(prefixes)}
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(one,[(a,sources,c,h,i) for i in a.tasks for c,h in CASES],chunksize=3))


if __name__=="__main__":
    main()
