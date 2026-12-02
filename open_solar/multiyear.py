"""Preregistered SKIPP'D day-ahead extension using earlier years of the same meter."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .audit import audit
from .data import GFS, HRRR, Site, _padded, geometry
from .features import Inputs, windows
from .run import Scoring, choose, file_hash, fit_models, model_prediction, save_json, save_predictions


@dataclass
class MeterHistory(Site):
    year_start: int = 0

    @property
    def cuts(self):
        length = self.n - self.year_start
        return self.year_start + int(.6*length), self.year_start + int(.7*length), self.n


def measured_year(path, year):
    raw = pd.read_csv(path, usecols=["Date", "Huang_E4102_kW"], parse_dates=["Date"]).set_index("Date")
    # The file interleaves both copies of repeated local minutes without identifying their fold.
    raw.index = raw.index.tz_localize("America/Los_Angeles", ambiguous="NaT")
    raw = raw[raw.index.notna()]
    if raw.index.has_duplicates:
        raise ValueError("Duplicate meter timestamps outside the repeated civil hour")
    clock = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", inclusive="left",
                          tz="America/Los_Angeles", freq="min")
    return (raw.Huang_E4102_kW.reindex(clock).to_numpy().reshape(-1,15)/30).mean(axis=1)


def load_meter(args):
    years = range(2017, args.year+1)
    annual = [measured_year(args.data/f"skippd/raw_pv/{year}_pv_raw.csv", year) for year in years]
    clock = pd.date_range("2017-01-01", f"{args.year+1}-01-01", inclusive="left",
                          tz="America/Los_Angeles", freq="15min")
    previous = sum(len(p) for p in annual[:-1])
    train_stop = previous + int(.6*len(annual[-1]))
    grid = _padded(clock)
    power = np.pad(np.concatenate(annual), (0, len(grid)-len(clock)), constant_values=np.nan)
    return MeterHistory("skippd", 1, 30., grid, power, len(clock), 900,
            geometry(grid, 900, power, train_stop, None), gfs=GFS(args.weather),
            hrrr=HRRR(args.regional), year_start=previous)


def analog_features(site, issue, target):
    # Centre past profiles on the same solar season. The closest possible input is 351 days old.
    offsets = np.array([years*365 + days for years in (1,2) for days in range(-14,15,2)])*site.day
    indices = target[:,None] - offsets
    if np.any(indices >= issue[:,None]):
        raise AssertionError("Historical analog overlaps an origin")
    valid = indices >= 0
    indices = np.maximum(indices, 0)
    old_clear = site.solar[indices,4]
    current_clear = site.solar[target,4]
    historical = np.where(valid, site.power[indices], np.nan)
    adjusted = historical + current_clear[:,None] - old_clear
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        q = np.nanquantile(adjusted, [.5,.85], axis=1)
    return q[0], q[1]


class YearInputs(Inputs):
    def build(self, name, split, mode):
        meta, x, refs = super().build(name, split, mode)
        issue, target, _ = windows(self.s, name, split, mode)
        median, upper = analog_features(self.s, issue, target)
        x["annual_median"], x["annual_upper"] = median, upper
        recent = refs["recent_profile"].to_numpy()
        upper = np.where(np.isfinite(upper), upper, np.maximum(recent,self.clear[target]))
        cloud = x["wx_regional_transmission"].to_numpy()
        gfs_cloud = np.clip(x["wx_total_cloud_cover_entire_atmosphere_nn1"].to_numpy()/100.,0.,1.)
        cloud = np.where(np.isfinite(cloud), cloud, 1-.75*gfs_cloud**2.4)
        refs["seasonal_cloud"] = np.clip(np.where(np.isfinite(cloud), upper*cloud, recent), -.02,1.1)
        x["wx_seasonal_cloud"] = refs.seasonal_cloud.to_numpy()
        return meta, x.astype(np.float32), refs


def signatures(args):
    files = [args.data/f"skippd/raw_pv/{y}_pv_raw.csv" for y in range(2017,args.year+1)]
    files += [args.weather/f"{s}-00000-of-00001.parquet" for s in ("train","test")]
    files += [args.regional, args.registration]
    files += [Path(__file__).with_name(s+".py") for s in ("data","features","run","multiyear")]
    return {p.name:file_hash(p) for p in files}


def fit(args, inputs, out, digests):
    if (out/"frozen.json").exists():
        raise FileExistsError("Use a fresh directory for a new validation selection")
    training = inputs.build("d1","train","train")
    valid = inputs.build("d1","val","score")
    args.extended = args.catboost = True
    predictions, models = fit_models(training, valid, "d1", args)
    train_meta, x, base = training
    valid_meta, vx, vb = valid
    model = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=20, min_samples_leaf=40,
            learning_rate=.055, l2_regularization=4., early_stopping=False, random_state=114)
    model.fit(x, train_meta.truth-base.seasonal_cloud)
    seasonal = {"regressor":model, "reference":"seasonal_cloud", "columns":list(x.columns)}
    models["seasonal_boost"] = seasonal
    predictions["seasonal_boost"] = model_prediction(seasonal, vx, vb)
    scorer = Scoring(valid_meta)
    candidates = choose(predictions, scorer, "d1")
    best = candidates[0]
    pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in candidates]).to_csv(
            out/"validation_candidates.csv",index=False)
    hashes = {}
    for key in best["weights"]:
        if key in models:
            path=out/(key+".joblib")
            joblib.dump(models[key], path, compress=2)
            hashes[path.name]=file_hash(path)
    tr, va, n = inputs.s.cuts
    save_json(out/"frozen.json", {**best, "inputs":digests, "models":hashes,
            "year":args.year,"training_examples":len(train_meta),"validation_points":int(scorer.mask.sum()),
            "validation_start":str(inputs.s.time[tr]),"test_start":str(inputs.s.time[va]),
            "end_exclusive":str(inputs.s.time[n])})
    print(args.year, "validation", best, flush=True)


def test(args, inputs, out, digests):
    frozen = json.loads((out/"frozen.json").read_text())
    seal = json.loads((args.output/"selection.json").read_text())
    if seal[str(args.year)] != file_hash(out/"frozen.json") or frozen["inputs"] != digests:
        raise ValueError("Registration, selection, source, or inputs changed")
    for filename, digest in frozen["models"].items():
        if file_hash(out/filename) != digest:
            raise ValueError("Fitted model differs from the frozen digest")
    meta,x,refs = inputs.build("d1","test","export")
    pred = np.zeros(len(meta))
    for key, weight in frozen["weights"].items():
        value = refs[key] if key in refs else model_prediction(joblib.load(out/(key+".joblib")), x, refs)
        pred += weight*np.asarray(value)
    selected = meta.step <= 96
    score = Scoring(meta[selected]).metrics(pred[selected])
    save_predictions(out/"test_predictions.csv.gz", meta, pred, inputs.s, "d1")
    save_json(out/"test.json", {**score, "selection_sha256":file_hash(args.output/"selection.json")})
    verified = audit(args.output, args.data, "skippd",1,"d1",
                 truth_csv=args.data/f"skippd/raw_pv/{args.year}_pv_raw.csv",group=f"skippd_{args.year}")
    print(args.year, "independent raw check", verified, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["fit","seal","test"], required=True)
    p.add_argument("--output",type=Path,required=True)
    for name in ("data","weather","regional","registration"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--year",type=int,choices=[2018,2019])
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.phase=="seal":
        target=args.output/"selection.json"
        if target.exists():
            raise FileExistsError(target)
        save_json(target,{str(y):file_hash(args.output/f"skippd_{y}/d1/frozen.json") for y in (2018,2019)})
        return
    if not all((args.year,args.data,args.weather,args.regional,args.registration)):
        p.error("fit and test require year, data, weather, regional and registration")
    out=args.output/f"skippd_{args.year}/d1"
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=args.threads):
        inputs=YearInputs(load_meter(args))
        digests=signatures(args)
        (fit if args.phase=="fit" else test)(args,inputs,out,digests)


if __name__=="__main__":
    main()
