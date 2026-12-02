"""Chronological validation, frozen model selection, and prospective forecast export."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .data import load_sites
from .features import Inputs, product


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(args, task):
    if args.dataset == "gefcom":
        folder = args.data / f"gefcom2014_solar/Solar/Task {task}"
        files = [folder / f"train{task}.csv", folder / f"predictors{task}.csv"]
    else:
        files = [args.data / "skippd/raw_pv/2019_pv_raw.csv"]
        if args.weather:
            files += [args.weather / f"{s}-00000-of-00001.parquet" for s in ("train", "test")]
        if args.regional:
            files.append(args.regional)
    sources = [Path(__file__).with_name(f) for f in ("data.py", "features.py", "run.py")]
    return {p.name: file_hash(p) for p in files+sources}


class Scoring:
    def __init__(self, meta):
        self.mask = np.isfinite(meta.truth.to_numpy())
        self.truth = meta.truth.to_numpy()[self.mask]
        groups = meta.loc[self.mask, ["zone", "month"]]
        if groups.empty:
            raise ValueError("No observed ground truth in scoring window")
        pairs, self.codes, self.count = np.unique(groups.to_numpy(), axis=0, return_inverse=True, return_counts=True)
        self.groups = pd.DataFrame(pairs, columns=["zone", "month"])
        _, zone_codes, n_months = np.unique(pairs[:, 0], return_inverse=True, return_counts=True)
        self.weights = 1/(len(n_months)*n_months[zone_codes])

    def metrics(self, prediction, details=False):
        errors = np.asarray(prediction)[self.mask] - self.truth
        if not np.isfinite(errors).all():
            raise ValueError("Missing prediction for an observed target")
        mae = np.bincount(self.codes, weights=np.abs(errors))/self.count
        rmse = np.sqrt(np.bincount(self.codes, weights=errors**2)/self.count)
        a, r = 100*(1-mae), 100*(1-rmse)
        if details:
            return self.groups.assign(points=self.count, mae_accuracy=a, rmse_accuracy=r)
        return {"mae_accuracy": float(a@self.weights), "rmse_accuracy": float(r@self.weights)}


def rank(scores, product_name):
    if product_name == "near":
        return min(scores["mae_accuracy"]-97, scores["rmse_accuracy"]-96)
    return scores["rmse_accuracy"]-95


def combine(inputs, product_name, split, mode):
    all_sites = [item.build(product_name, split, mode) for item in inputs]
    return tuple(pd.concat([site[i] for site in all_sites], ignore_index=True) for i in range(3))


def model_specs(has_weather, extended, name):
    options = [("history_boost", False, "recent_profile", "squared_error", 15, 135)]
    if has_weather:
        options += [("weather_boost", True, "weather_physics", "squared_error", 23, 170),
                    ("weather_direct", True, "clear_sky", "squared_error", 12, 210)]
    if extended:
        options += [("history_deep", False, "clear_sky", "squared_error", 31, 240)]
        if has_weather:
            options += [("weather_deep", True, "weather_physics", "squared_error", 45, 245)]
        if name == "near":
            options += [("absolute_error", has_weather, "smart_persistence", "absolute_error", 20, 165)]
    return options


def model_prediction(model, x, baseline):
    corrected = model["regressor"].predict(x[model["columns"]]) + baseline[model["reference"]].to_numpy()
    return np.clip(corrected, -.02, 1.1)


def fit_models(training, validation, name, args):
    meta, x, base = training
    _, vx, vb = validation
    pred = vb.copy()
    models = {}
    has_weather = "weather_physics" in base
    specs = model_specs(has_weather, args.extended, name)
    if "regional_cloud" in base:
        specs.append(("regional_boost", True, "regional_cloud", "squared_error", 20, 190))
        specs.append(("regional_change_boost", True, "regional_change", "squared_error", 15, 160))
    for key, weather, reference, loss, leaves, iterations in specs:
        columns = [k for k in x if weather or not k.startswith("wx_")]
        model = HistGradientBoostingRegressor(loss=loss, max_iter=iterations, learning_rate=.065,
                max_leaf_nodes=leaves, min_samples_leaf=30, max_bins=127,
                l2_regularization=3., early_stopping=False, random_state=114)
        model.fit(x[columns], meta.truth.to_numpy()-base[reference].to_numpy())
        fitted = {"regressor": model, "reference": reference, "columns": columns}
        pred[key] = model_prediction(fitted, vx, vb)
        models[key] = fitted
    if args.catboost:
        from catboost import CatBoostRegressor
        references = ["smart_persistence" if name=="near" else "recent_profile",
                      "regional_cloud" if "regional_cloud" in base else "weather_physics"]
        for index, reference in enumerate(references):
            if reference not in base:
                continue
            key = "cat_"+reference
            m = CatBoostRegressor(iterations=360, depth=6+index, learning_rate=.065,
                    l2_leaf_reg=6., random_seed=114, allow_writing_files=False,
                    thread_count=args.threads, verbose=False)
            columns = list(x.columns)
            m.fit(x[columns], meta.truth.to_numpy()-base[reference].to_numpy())
            fitted = {"regressor":m, "reference":reference, "columns":columns}
            pred[key] = model_prediction(fitted, vx, vb)
            models[key] = fitted
    return pred, models


def choose(pred, scorer, name):
    results = []
    for key in pred:
        m = scorer.metrics(pred[key])
        results.append({"candidate": key, **m, "margin": rank(m, name), "weights": {key: 1.}})
    best_names = [r["candidate"] for r in sorted(results, key=lambda r:-r["margin"])[:4]]
    for a, b in combinations(best_names, 2):
        for wa in (.25,.5,.75):
            m = scorer.metrics(wa*pred[a]+(1-wa)*pred[b])
            results.append({"candidate": f"{a} {wa:g} + {b} {1-wa:g}", **m,
                            "margin": rank(m, name), "weights": {a: wa, b: 1-wa}})
    return sorted(results, key=lambda r:-r["margin"])


def save_predictions(path, meta, values, site, product_name):
    horizon, first, stop = product(site, product_name)
    t = meta.copy()
    t["scored"] = (t.step>first) & (t.step<=stop)
    t["observed"] = t.pop("truth") * site.capacity
    t["prediction"] = np.asarray(values)*site.capacity
    t["capacity"] = site.capacity
    t["target_end_utc"] = t.target_start_utc + site.step
    for col in ("target_start_utc", "target_end_utc", "issue_utc", "history_end_utc",
                "weather_cycle_utc", "regional_cycle_utc"):
        # Convert integer seconds first. All-missing optional weather columns must also
        # export cleanly with NumPy floating-point exceptions enabled.
        stamps = t[col].to_numpy(dtype=np.int64)
        t[col] = pd.Series(pd.to_datetime(stamps, unit="s", utc=True), index=t.index).mask(stamps<0)
    temp = path.with_name(path.name+".tmp")
    t.to_csv(temp, index=False, float_format="%.8f", compression={"method":"gzip","compresslevel":2})
    temp.replace(path)


def experiment(args, task):
    sites = load_sites(args.data, args.dataset, task, args.weather, args.regional, args.coverage)
    item = sites[0]
    inputs = [Inputs(s, sites) for s in sites]
    folder = args.run / (f"gefcom_task_{task:02d}" if args.dataset=="gefcom" else "skippd_2019")
    folder.mkdir(parents=True, exist_ok=True)
    signature = fingerprint(args, task)
    v0, t0, n = item.cuts
    audit = {"data": args.dataset, "task": task, "validation_start":str(item.time[v0]),
             "test_start":str(item.time[t0]), "declared_end_exclusive":str(item.time[n]),
             "last_measured_interval":str(item.time[np.flatnonzero(np.isfinite(item.power))[ -1]]),
             "capacity": item.capacity, "cadence_minutes":item.step//60, "coverage":args.coverage,
             "observed_slots":[int(np.isfinite(item.power[a:b]).sum()) for a,b in [(0,v0),(v0,t0),(t0,n)]],
             "calendar_slots":[v0,t0-v0,n-t0],"fingerprints":signature}
    if args.phase!="test":
        save_json(folder / "protocol.json", audit)
    for name in args.products.split(","):
        out = folder/name
        out.mkdir(exist_ok=True)
        keyfile = out / "frozen.json"
        if args.phase=="fit" and args.resume and keyfile.exists():
            saved = json.loads(keyfile.read_text())
            if (saved["fingerprints"]!=signature or saved["extended"]!=args.extended
                    or saved["catboost"]!=args.catboost or saved["coverage"]!=args.coverage):
                raise ValueError("Resume configuration differs from frozen run")
            if any(file_hash(out/f)!=h for f,h in saved["model_digests"].items()):
                raise ValueError("Saved fitted model is incomplete")
            continue
        if args.phase == "test":
            frozen = json.loads(keyfile.read_text())
            if frozen["fingerprints"] != signature:
                raise RuntimeError("The frozen run and its input files or code differ")
            if frozen.get("coverage","calendar")!=args.coverage:
                raise RuntimeError("Evaluation coverage differs from the frozen split")
            for filename, digest in frozen["model_digests"].items():
                if file_hash(out/filename) != digest:
                    raise RuntimeError(f"Frozen model hash differs: {filename}")
            meta, x, base = combine(inputs, name, "test", "export")
            pred = np.zeros(len(meta), np.float64)
            for key, weight in frozen["weights"].items():
                values = base[key] if key in base else model_prediction(joblib.load(out/(key+".joblib")), x, base)
                pred += weight*np.asarray(values)
            _, first, stop = product(item, name)
            use = ((meta.step>first) & (meta.step<=stop)).to_numpy()
            scorer = Scoring(meta[use])
            stats = scorer.metrics(pred[use])
            per_month = scorer.metrics(pred[use], details=True)
            per_month.to_csv(out/"test_monthly.csv",index=False)
            save_predictions(out/"test_predictions.csv.gz", meta, pred, item, name)
            report = {**stats,"margin":rank(stats,name),"observed_points":int(scorer.mask.sum()),
                    "scheduled_scoring_points":int(use.sum()),"full_output_points":len(pred),
                    "frozen_weights":frozen["weights"],"test_months":sorted(per_month.month.unique().tolist())}
            save_json(out/"test.json", report)
            print(folder.name, name, "test", json.dumps(stats), flush=True)
            continue
        valid = combine(inputs, name, "val", "score")
        meta, _, baseline = valid
        scorer = Scoring(meta)
        if args.phase == "baseline":
            records = [{"candidate": k, **scorer.metrics(baseline[k])} for k in baseline]
            pd.DataFrame(records).to_csv(out/"baseline_validation.csv",index=False)
            best = max(records,key=lambda d:rank(d,name))
            print(folder.name,name,"validation baseline",best,flush=True)
            continue
        if (out/"test.json").exists() or keyfile.exists():
            raise FileExistsError(f"Use a fresh run directory for a new selection: {out}")
        trained = combine(inputs, name, "train", "train")
        pred, models = fit_models(trained, valid, name, args)
        results = choose(pred, scorer, name)
        chosen = results[0]
        for key in chosen["weights"]:
            if key in models:
                joblib.dump(models[key], out/(key+".joblib"), compress=2)
        model_digests = {p.name:file_hash(p) for p in out.glob("*.joblib")}
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in results]).to_csv(out/"validation_candidates.csv",index=False)
        vpred = sum(w*pred[k] for k,w in chosen["weights"].items())
        scorer.metrics(vpred, details=True).to_csv(out/"validation_monthly.csv",index=False)
        save_predictions(out/"validation_scored_predictions.csv.gz", meta, vpred, item, name)
        save_json(keyfile,{**chosen, "fingerprints":signature, "model_digests":model_digests, "extended":args.extended,
                           "catboost":args.catboost, "coverage":args.coverage,
                           "validation_start":audit["validation_start"],"test_start":audit["test_start"],
                           "training_examples":len(trained[0]),"validation_scoring_points":int(scorer.mask.sum())})
        print(folder.name,name,"validation frozen",chosen["candidate"],round(chosen["mae_accuracy"],4),round(chosen["rmse_accuracy"],4),flush=True)


def worker(arg):
    args, task = arg
    with threadpool_limits(limits=args.threads):
        experiment(args, task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", choices=["gefcom","skippd"], required=True)
    parser.add_argument("--phase", choices=["baseline","fit","test"], required=True)
    parser.add_argument("--tasks",default="1-15",help="GEFCom task range or comma-separated IDs")
    parser.add_argument("--products",default="near,4h,d1")
    parser.add_argument("--weather",type=Path,help="Directory with the two original Stanford GFS Parquet shards")
    parser.add_argument("--regional",type=Path,help="Stanford HRRR forecast-cycle CSV from open_solar.hrrr")
    parser.add_argument("--catboost",action="store_true",help="Include two CatBoost residual models")
    parser.add_argument("--coverage",choices=["calendar","available"],default="calendar",
                        help="2019 SKIPP'D split boundaries on the full year or the actual metered span")
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--extended",action="store_true")
    parser.add_argument("--resume",action="store_true",help="Reuse finished fits with identical inputs and settings")
    args = parser.parse_args()
    if args.dataset=="skippd":
        tasks = [1]
    elif "-" in args.tasks:
        a,b = map(int,args.tasks.split("-"))
        tasks = list(range(a,b+1))
    else:
        tasks = [int(v) for v in args.tasks.split(",")]
    if args.jobs>1 and len(tasks)>1:
        with ProcessPoolExecutor(max_workers=min(args.jobs,len(tasks))) as pool:
            list(pool.map(worker, [(args,t) for t in tasks]))
    else:
        for task in tasks:
            worker((args, task))


if __name__ == "__main__":
    main()
