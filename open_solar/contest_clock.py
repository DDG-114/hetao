"""Isolate the value of the midnight station-specific ECMWF forecast supplied by the GEFCom organizers."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .contest_replay import contest_sites, read_intervals
from .data import DAY, ECMWF_COLS, load_sites, utc_seconds
from .features import windows
from .run import Scoring, choose, combine, file_hash, fingerprint, model_prediction, save_json, save_predictions

CLOCKS = ("previous", "midnight")


def source_hours(start_index, offsets, clock):
    # Each native issue covers hours 0 through 23. The later two product days reuse that original profile.
    source_start = start_index - (24 if clock == "previous" else 0)
    return source_start, source_start + offsets % 24


class WeatherOnly:
    def __init__(self, site, sites, clock):
        self.site, self.peers, self.clock = site, sites, clock
        self.time = utc_seconds(site.time)

    def build(self, product, split, mode):
        s = self.site
        old_origin, target, offset = windows(s, product, split, mode)
        first = old_origin + 1
        training_stop = self.time[s.cuts[0]]
        if split == "val":
            # Give both arms identical dates after the full training segment has ended.
            usable = self.time[old_origin] >= training_stop
            first, target, offset = first[usable], target[usable], offset[usable]
        start, selected = source_hours(first, offset, self.clock)
        origin = first - int(self.clock == "previous")
        if np.any(self.time[start] > self.time[origin]) or not np.all(self.time[start] % DAY == 0):
            raise ValueError("Station-specific forecast cycle crosses the issue clock")
        weather = s.ecmwf[selected]
        east, north, up, poa, clear = s.solar[target].T
        transmission = np.clip(weather[:, 8] / np.maximum(weather[:, 10], 20.), 0., 1.1)
        flux = np.where(np.isfinite(transmission), clear * np.clip(transmission/.76, .02, 1.2), clear)
        cloud = weather[:,4]
        cloud_power = np.where(np.isfinite(cloud), clear*(1-.75*np.clip(cloud, 0, 1)**2.4), clear)
        x = {k:weather[:,j] for j,k in enumerate(ECMWF_COLS)}
        x.update(zone=np.full(len(target),s.zone), sun_east=east, sun_north=north, sun_up=up, poa=poa, clear=clear,
                 lead=offset+1, utc_hour=offset%24, transmission=transmission, flux_physics=flux, cloud_physics=cloud_power)
        # Neighboring valid hours are limited to the same 24-hour forecast package.
        for shift in (-2,-1,1,2):
            idx = np.clip(selected+shift, start, start+23)
            x[f"cloud_{shift}"] = s.ecmwf[idx,4]
            x[f"shortwave_{shift}"] = s.ecmwf[idx,8]
        for peer in self.peers:
            x[f"zone{peer.zone}_shortwave"] = peer.ecmwf[selected,8]
            x[f"zone{peer.zone}_total_cloud"] = peer.ecmwf[selected,4]
        # The solar calibration was frozen at the training cutoff. No later meter observation enters the predictors.
        meta = pd.DataFrame({"zone":s.zone, "issue_utc":self.time[origin], "target_start_utc":self.time[target],
                "history_end_utc":np.full(len(target),training_stop), "weather_cycle_utc":self.time[start],
                "regional_cycle_utc":np.full(len(target),-1), "step":offset+1, "truth":s.power[target],
                "month":s.time[target].year*100+s.time[target].month,
                "station_weather_valid_utc":pd.to_datetime(self.time[selected],unit="s",utc=True),
                "station_weather_downward_solar_w_m2":weather[:,8], "station_weather_total_cloud":cloud})
        refs = pd.DataFrame({"flux":flux, "cloud":cloud_power, "clear":clear}).clip(-.02,1.1)
        return meta, pd.DataFrame(x,dtype=np.float32), refs


def fit(folder, items, signed, threads):
    tr,x,refs = combine(items,"d1","train","train")
    val,vx,vr = combine(items,"d1","val","score")
    if tr.target_start_utc.max()+3600 > val.issue_utc.min():
        raise ValueError("Training interval crosses chronological validation boundary")
    models = {"station_radiation":(HistGradientBoostingRegressor(max_iter=170, max_leaf_nodes=17,
               min_samples_leaf=35, max_bins=127, l2_regularization=7., learning_rate=.052, early_stopping=False,
               random_state=114), "flux"),
              "station_weather":(CatBoostRegressor(iterations=460,depth=7,learning_rate=.052,l2_leaf_reg=8.,
               random_seed=114,thread_count=threads,allow_writing_files=False,verbose=False), "clear")}
    weight = np.where(tr.step <= 24, 1., .18)
    candidates = vr.copy()
    fitted = {}
    for name,(reg,reference) in models.items():
        reg.fit(x, tr.truth.to_numpy()-refs[reference].to_numpy(), sample_weight=weight)
        fitted[name] = {"regressor":reg,"columns":list(x),"reference":reference}
        candidates[name] = model_prediction(fitted[name],vx,vr)
    ranked = choose(candidates,Scoring(val),"d1")
    chosen,hashes = ranked[0],{}
    for key in chosen["weights"]:
        if key in fitted:
            path=folder/(key+".joblib")
            joblib.dump(fitted[key],path,compress=2)
            hashes[path.name]=file_hash(path)
    table=folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in ranked]).to_csv(table,index=False)
    save_json(folder/"frozen.json",{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table),
              "last_training_label_end":int(tr.target_start_utc.max()+3600)})
    print(folder, chosen["candidate"], flush=True)


def verify(dest, power_file, weather_file, clock, seal, registration):
    df = pd.read_csv(dest/"test_predictions.csv.gz")
    stamp = lambda col:pd.to_datetime(df[col], utc=True, format="mixed")
    issue, target, cycle, valid = (stamp(k) for k in ("issue_utc","target_start_utc","weather_cycle_utc","station_weather_valid_utc"))
    origin = (target - pd.to_timedelta(df.step - 1, unit="h"))
    src = origin - pd.Timedelta(days=int(clock == "previous"))
    if (df.duplicated(["zone","issue_utc","step"]).any() or not df.groupby(["zone","issue_utc"]).size().eq(72).all()
            or not df.scored.equals(df.step.le(24)) or not origin.dt.hour.eq(0).all()
            or not issue.equals(origin-pd.Timedelta(hours=int(clock=="previous"))) or not cycle.equals(src)
            or not valid.equals(src+pd.to_timedelta((df.step-1)%24,unit="h"))
            or not stamp("target_end_utc").equals(target+pd.Timedelta(hours=1))
            or (cycle>issue).any() or (stamp("history_end_utc")>issue).any() or not np.isfinite(df.prediction).all()):
        raise ValueError("Native forecast clock, frozen training cutoff, or 72-hour product differs")
    power = read_intervals(power_file,["POWER"]).POWER
    met = read_intervals(weather_file,["VAR169","VAR164"])
    index = lambda t:pd.MultiIndex.from_arrays([df.zone,t],names=["ZONEID","time"])
    np.testing.assert_allclose(power.reindex(index(target)),df.observed,atol=1e-7,rtol=0,equal_nan=True)
    cumulative = met.VAR169.reindex(index(valid)).to_numpy()
    prior = met.VAR169.reindex(index(valid-pd.Timedelta(hours=1))).to_numpy()
    native_flux = np.maximum(cumulative-np.where(valid.dt.hour.eq(0),0.,prior),0.)/3600.
    np.testing.assert_allclose(native_flux,df.station_weather_downward_solar_w_m2,atol=.0001,rtol=0,equal_nan=True)
    np.testing.assert_allclose(met.VAR164.reindex(index(valid)),df.station_weather_total_cloud,atol=1e-6,rtol=0,equal_nan=True)
    judged = df.loc[df.scored].copy()
    judged["month"] = target[df.scored].dt.strftime("%Y-%m")
    diff=judged.prediction-judged.observed
    judged["sq"],judged["abs"] = diff**2,diff.abs()
    monthly=judged.groupby(["zone","month"]).agg(expected=("step","size"),observed=("observed","count"),
                      mae=("abs","mean"),mse=("sq","mean")).reset_index()
    monthly["mae_accuracy"]=100*(1-monthly.mae)
    monthly["rmse_accuracy"]=100*(1-np.sqrt(monthly.mse))
    scores=monthly.groupby("zone")[["mae_accuracy","rmse_accuracy"]].mean().mean().to_dict()
    original=json.loads((dest/"test.json").read_text())
    for k,v in scores.items():
        if abs(v-original[k])>1e-5:raise ValueError("Independent original-data score differs")
    monthly.to_csv(dest/"audit_monthly.csv",index=False)
    save_json(dest/"audit.json",{**scores,"raw_truth_verified":True,"availability_verified_under_configured_lags":True,
        "expected_scoring_points":len(judged),"observed_scoring_points":int(judged.observed.notna().sum()),
        "output_steps_per_issue":72,"station_issues":int(df.groupby(["zone","issue_utc"]).ngroups)})
    save_json(dest/"station_clock_audit.json",{"mode":clock,"source_power_sha256":file_hash(power_file),
        "source_weather_sha256":file_hash(weather_file),"registration_sha256":registration,"selection_sha256":seal,
        "observed_policy":"training-only calibration, no meter input during forecasting",
        "verified_original_cloud_and_radiation_rows":len(df),"same_day_forecast_by_competition_convention":clock=="midnight"})
    return scores


def task_run(job):
    a, task = job
    a.dataset="gefcom"
    task_id=f"gefcom_task_{task:02d}"
    data=a.data/"gefcom2014_solar/Solar"/f"Task {task}"
    if a.phase=="official":
        sites, truth, _ = contest_sites(a.data,task)
    else:
        sites=load_sites(a.data,"gefcom",task)
        truth=data/f"train{task}.csv"
    source=data/f"predictors{task}.csv"
    signature={**fingerprint(a,task),"registration":file_hash(a.registration),"experiment":file_hash(Path(__file__))}
    with threadpool_limits(limits=a.threads):
        for clock in CLOCKS:
            rel=Path(clock)/task_id/"d1"
            folder=a.output/rel
            folder.mkdir(parents=True,exist_ok=True)
            items=[WeatherOnly(site,sites,clock) for site in sites]
            signed={**signature,"clock":clock}
            frozen=folder/"frozen.json"
            if a.phase=="fit" and not frozen.exists():
                fit(folder,items,signed,a.threads)
                continue
            config=json.loads(frozen.read_text())
            if (config["inputs"]!=signed or config["validation_sha256"]!=file_hash(folder/"validation_candidates.csv")
                    or any(file_hash(folder/k)!=v for k,v in config["models"].items())):
                raise ValueError("Station weather model or selection has changed")
            if a.phase=="fit":
                continue
            lock=a.output/"selection.json"
            matrix=json.loads(lock.read_text())
            key=str(rel/"frozen.json")
            if len(matrix)!=30 or matrix[key]!=file_hash(frozen):
                raise ValueError("Both weather clocks and all 15 tasks must be fixed")
            meta,x,refs=combine(items,"d1","test","export")
            y=np.zeros(len(meta))
            for name,weight in config["weights"].items():
                if name in refs:
                    pred=refs[name].to_numpy()
                else:
                    pred=model_prediction(joblib.load(folder/(name+".joblib")),x,refs)
                y+=weight*pred
            branch="official_rolling" if a.phase=="official" else ""
            dest=a.output/clock/branch/task_id/"d1"
            dest.mkdir(parents=True,exist_ok=True)
            save_predictions(dest/"test_predictions.csv.gz",meta,y,sites[0],"d1")
            judged=meta.step<=24
            seal=file_hash(lock)
            save_json(dest/"test.json",{**Scoring(meta[judged]).metrics(y[judged]),"selection_sha256":seal})
            score=verify(dest,truth,source,clock,seal,signature["registration"])
            print(task,clock,a.phase,score["rmse_accuracy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","output","registration"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","seal","test","official"),required=True)
    p.add_argument("--jobs",type=int,default=5)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    if args.phase=="seal":
        keys=[f"{c}/gefcom_task_{t:02d}/d1/frozen.json" for t in range(1,16) for c in CLOCKS]
        save_json(args.output/"selection.json",{k:file_hash(args.output/k) for k in keys})
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(task_run, [(args,t) for t in range(1,16)]))
