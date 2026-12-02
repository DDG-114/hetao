"""Use historical clear-sky rooftop power as a function of the solar direction on Stanford D+1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import flux_model, hourly_flux, multiyear, stanford_hourly
from .audit import audit
from .data import load_sites, sun_position, utc_seconds
from .features import windows
from .flux_model import FluxArchive, incumbent
from .hourly_flux import HourlyFlux
from .multiyear import measured_year
from .run import Scoring, file_hash, fingerprint, model_prediction, save_json, save_predictions
from .stanford_hourly import ForecastInputs, select


def fit_surface(source, clock):
    points, powers, seconds = [], [], []
    for year in (2017,2018):
        y = measured_year(source/f"skippd/raw_pv/{year}_pv_raw.csv",year)
        period = pd.date_range(f"{year}-01-01",f"{year+1}-01-01",inclusive="left",freq="15min",
                               tz="America/Los_Angeles")
        e,n,z,dist = sun_position(period,900,37.427,-122.174)
        valid = np.isfinite(y)
        points.append(np.column_stack((e,n,z))[valid])
        powers.append((y/dist)[valid])
        seconds.append(utc_seconds(period)[valid]+900)
    tree = cKDTree(np.concatenate(points))
    powers,seconds = np.concatenate(powers),np.concatenate(seconds)
    e,n,z,dist = sun_position(clock,900,37.427,-122.174)
    quantiles,latest,radius = [],[],[]
    direction = np.column_stack((e,n,z))
    for begin in range(0,len(clock),4096):
        length = slice(begin,begin+4096)
        distance,ix = tree.query(direction[length],k=96)
        levels = np.quantile(powers[ix],(.80,.92),axis=1).T*dist[length,None]
        quantiles.append(levels)
        latest.append(seconds[ix].max(axis=1))
        radius.append(np.rad2deg(2*np.arcsin(np.minimum(1.,distance[:,-1]/2))))
    return np.concatenate(quantiles),np.concatenate(latest),np.concatenate(radius),len(powers)


def signature(args):
    args.dataset = "skippd"
    original = fingerprint(args,1)
    frozen = [json.loads((src/"frozen.json").read_text()) for src in (args.incumbent,args.previous,args.calibrated)]
    for root,config,tag in zip((args.incumbent,args.previous,args.calibrated),frozen,("model_digests","models","models")):
        if any(file_hash(root/f)!=h for f,h in config[tag].items()):
            raise ValueError("Stanford historical weights changed")
    inputs = {"previous_flux":file_hash(args.previous/"frozen.json"),"coarse_flux":file_hash(args.flux),
              "hourly_flux":file_hash(args.hourly),"model_code":file_hash(Path(stanford_hourly.__file__)),
              "hourly_archive_code":file_hash(Path(hourly_flux.__file__))}
    if (frozen[0]["fingerprints"]!=original or frozen[1]["inputs"]["frozen.json"]!=file_hash(args.incumbent/"frozen.json") or
        frozen[1]["inputs"]["flux_model.py"]!=file_hash(Path(flux_model.__file__)) or
        any(frozen[1]["inputs"].get(k)!=v for k,v in original.items()) or
        any(frozen[2]["inputs"].get(k)!=v for k,v in {**original,**inputs}.items())):
        raise ValueError("Original solar model inputs changed")
    return {**original,**inputs,"calibrated_freeze":file_hash(args.calibrated/"frozen.json"),
        "roof_registration":file_hash(args.registration),**{p.name:file_hash(p) for p in (
        args.data/"skippd/raw_pv/2017_pv_raw.csv",args.data/"skippd/raw_pv/2018_pv_raw.csv",
        Path(__file__),Path(multiyear.__file__))}}


class RoofForecast:
    def __init__(self,args):
        self.site = load_sites(args.data,"skippd",weather_dir=args.weather,regional=args.regional)[0]
        self.hourly = ForecastInputs(self.site,FluxArchive(args.flux),HourlyFlux(args.hourly),args.previous,args.incumbent)
        self.calibrated = args.calibrated
        self.levels,self.latest,self.radius,self.samples = fit_surface(args.data,self.site.time)

    def build(self,split,mode,history):
        meta,x,refs = self.hourly.corrected(split,mode,history)
        _,target,_ = windows(self.site,"d1",split,mode)
        old = incumbent(self.calibrated,x,refs)
        moderate,upper = self.levels[target].T
        clear = x.clear.to_numpy()
        ratio = np.clip(x.hourly_flux_ratio.to_numpy(),0.,1.2)
        sun = x.sun_up.to_numpy()
        observed_slot = x.slot_q80.to_numpy()
        trans = np.where(np.isfinite(ratio),ratio,np.clip(old/np.maximum(clear,.05),.15,1.08))
        physical = np.where(sun>0,upper*trans**.85,moderate)
        gap = upper-clear
        gain = np.clip(old/np.maximum(clear,.06),.15,1.1)
        refs["previous_hourly"] = old
        refs["roof_physics"] = np.clip(physical,-.02,1.1)
        refs["roof_adjust"] = np.clip(old+np.where(sun>0,.65*gain*gap,0.),-.02,1.1)
        variable = upper-moderate
        new = {"roof_q80":moderate,"roof_q92":upper,"roof_spread":variable,"roof_radius":self.radius[target],
               "roof_clear_gap":gap,"roof_physics":physical,"roof_physics_gap":physical-old,"roof_density_gap":gain*gap,
               "roof_recent_gap":observed_slot-moderate,"roof_weather":upper*trans,"roof_weather2":upper*trans**2,
               "roof_uncertain":variable*trans,"roof_solar_e":upper*x.sun_east,"roof_solar_n":upper*x.sun_north,
               "roof_solar_up":upper*x.sun_up,"roof_base":old}
        latest=self.latest[target]
        if np.any(latest>meta.issue_utc.to_numpy()):
            raise ValueError("Future power in rooftop surface")
        meta["roof_last_meter_utc"] = pd.to_datetime(latest,unit="s",utc=True)
        return meta,pd.concat([x,pd.DataFrame(new,index=x.index,dtype=np.float32)],axis=1),refs


def run(args):
    signed = signature(args)
    inp = RoofForecast(args)
    dest = args.output/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    freeze,table = dest/"frozen.json",dest/"validation_candidates.csv"
    if args.phase=="fit":
        if freeze.exists():
            raise FileExistsError(freeze)
        history=inp.hourly.history(["train","val"])
        tr,x,r = inp.build("train","train",history)
        vm,vx,vr = inp.build("val","score",history)
        preds = vr[["previous_hourly","roof_adjust","roof_physics"]].copy()
        cols = [k for k in x if k.startswith("roof_")]
        weights = np.where(tr.step<=96,1.,.18)
        models = {}
        for key,reg,features in (
            ("roof_ridge",make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=75.)),cols),
            ("roof_tree",HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=16,min_samples_leaf=60,
                max_bins=127,learning_rate=.047,l2_regularization=6.,early_stopping=False,random_state=114),list(x.columns)),
            ("roof_cat",CatBoostRegressor(iterations=420,depth=6,learning_rate=.047,random_seed=114,
                l2_leaf_reg=7,allow_writing_files=False,verbose=False,thread_count=args.threads),list(x.columns))):
            kw={"ridge__sample_weight" if key=="roof_ridge" else "sample_weight":weights}
            reg.fit(x[features],tr.truth.to_numpy()-r.previous_hourly.to_numpy(),**kw)
            models[key]={"regressor":reg,"columns":features,"reference":"previous_hourly"}
            preds[key]=model_prediction(models[key],vx,vr)
        candidates=select(vm,preds)
        chosen=candidates[0]
        hashes={}
        for k in chosen["weights"]:
            if k in models:
                f=dest/(k+".joblib")
                joblib.dump(models[k],f,compress=2)
                hashes[f.name]=file_hash(f)
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in candidates]).to_csv(table,index=False)
        save_json(freeze,{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table),
                          "complete_historical_quarters":inp.samples})
        print("validation",chosen,flush=True)
        return
    cfg=json.loads(freeze.read_text())
    if (cfg["inputs"]!=signed or cfg["validation_sha256"]!=file_hash(table) or
        any(file_hash(dest/k)!=v for k,v in cfg["models"].items())):
        raise ValueError("Rooftop selection differs from its validation record")
    meta,x,refs=inp.build("test","export",inp.hourly.history(["train","val","test"]))
    y=incumbent(dest,x,refs)
    previous=pd.read_csv(args.calibrated/"test_predictions.csv.gz")
    for k in ("issue_utc","target_start_utc"):
        if not np.array_equal(pd.DatetimeIndex(pd.to_datetime(previous[k],utc=True)).as_unit("s").asi8,meta[k]):
            raise ValueError("Original Stanford forecast dates differ")
    if not np.array_equal(previous.step,meta.step):
        raise ValueError("Stanford output steps differ")
    np.testing.assert_allclose(previous.prediction,refs.previous_hourly*30.,atol=2e-5,rtol=0)
    first=meta.step<=96
    save_predictions(dest/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    save_json(dest/"test.json",{**Scoring(meta[first]).metrics(y[first]),"selection_sha256":file_hash(freeze)})
    checked=audit(args.output,args.data,"skippd",1,"d1")
    df=pd.read_csv(dest/"test_predictions.csv.gz")
    conv=lambda name:pd.to_datetime(df[name],utc=True,format="mixed")
    issue=conv("issue_utc")
    historical,rolling,wx = (conv(k) for k in ("roof_last_meter_utc","bias_history_end_utc","hourly_radiation_cycle_utc"))
    limit=pd.Timestamp("2019-01-01",tz="America/Los_Angeles")
    if (historical.isna().any() or (historical>limit).any() or (historical>issue).any() or
        (rolling>issue).any() or (wx+pd.Timedelta(hours=4)>issue).any()):
        raise ValueError("Future information used in rooftop or operational forecast")
    save_json(dest/"roof_audit.json",{"previous_reproduced":True,"rows":len(df),"roof_rows":int(historical.notna().sum()),
        "latest_historical_interval_end_utc":historical.max().isoformat(),"historical_observed_quarters":inp.samples,
        "surface_neighbors":96,"minimum_irradiance_cycle_delay_hours":4})
    print("test",checked["rmse_accuracy"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",required=True,choices=["fit","test"])
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","registration","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
