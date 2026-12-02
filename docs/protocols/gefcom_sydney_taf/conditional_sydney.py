"""Apply the as-issued Sydney TAF under a frozen directional Canberra wind gate."""
from __future__ import annotations

import json
from pathlib import Path
from shutil import copyfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import civil_weather_model
from .aus_taf_stations import CanberraTAF, FIELDS
from .features import product, windows
from .run import Scoring, combine, file_hash, model_prediction, save_json

CLOCKS = ("release", "issued", "start", "end")
FEATURES = ("cloud_5000ft", "cloud_reported", "ceiling_kft", "cavok", "rain", "fog", "thunder",
            "change_cloud_5000ft", "change_cloud_reported", "change_probability", "change_rain_probability",
            "hours_since_issue", "hours_left_valid")
CONTROL = "sydney_yscb_control.joblib"
CANDIDATE = "sydney_gated_model.joblib"
MATCHED = "taf_at_station.joblib"
GATE = "sydney_gate"


class Sydney:
    def __init__(self, folder, registration, proof, incumbent):
        self.config = json.loads(registration.read_text())
        if tuple(self.config["sydney_features"]) != FEATURES:
            raise ValueError("Sydney features differ from the frozen registration")
        source = json.loads((folder/"source.json").read_text())
        anchor = self.config["source"]
        independent = json.loads(proof.read_text())
        archive = folder/"sydney_taf.npz"
        native = {
            "sydney_manifest": file_hash(folder/"source.json"), "sydney_native_checks": file_hash(proof),
            "sydney_registration": file_hash(registration), "sydney_data": file_hash(archive),
            "sydney_raw": file_hash(folder/source["raw_file"]),
            "sydney_ledger": file_hash(folder/"taf_source_rows.jsonl"),
            "sydney_merged_receipt": file_hash(folder/"yssy_collection_receipt.json"),
            "sydney_decoder": file_hash(Path(__file__).with_name("aus_taf_stations.py")),
        }
        if (source["station"] != "YSSY" or source["npz_sha256"] != native["sydney_data"]
                or source["raw_sha256"] != native["sydney_raw"] or source["ledger_sha256"] != native["sydney_ledger"]
                or source["collection_receipt_sha256"] != native["sydney_merged_receipt"]
                or source["parser_sha256"] != native["sydney_decoder"]
                or anchor["raw_sha256"] != native["sydney_raw"] or anchor["archive_sha256"] != native["sydney_data"]
                or anchor["independent_clocks_sha256"] != native["sydney_native_checks"]
                or independent["cache_sha256"] != native["sydney_data"]
                or independent["manifest_sha256"] != native["sydney_manifest"]):
            raise ValueError("Sydney original source and archive bindings differ")
        self.archive = CanberraTAF(archive, station="YSSY")
        self.incumbent = incumbent
        self.selection = json.loads((incumbent/"selection.json").read_text())
        if len(self.selection) != 45:
            raise ValueError("Expected the sealed 45 Canberra validation model specifications")
        self.signatures = {**native, "sydney_code": file_hash(Path(__file__)),
                           "sydney_incumbent_selection":file_hash(incumbent/"selection.json")}

    def previous(self, zone, rel):
        folder = self.incumbent/zone/rel
        key = str(Path(zone)/rel/"frozen.json")
        if file_hash(folder/"frozen.json") != self.selection[key]:
            raise ValueError("Earlier Canberra model freeze differs from its selection")
        cfg = json.loads((folder/"frozen.json").read_text())
        if (file_hash(folder/"validation_candidates.csv") != cfg["validation_sha256"]
                or any(file_hash(folder/key) != value for key,value in cfg["models"].items())):
            raise ValueError("Earlier Canberra model or validation score log differ")
        return folder,cfg

    def weather_gate(self, east, north, visible, cloud):
        speed = np.hypot(east,north)
        direction = np.degrees(np.arctan2(-east,-north))%360.
        bearing = self.config["source"]["airport_bearing_from_canberra_deg"]
        rule = self.config["direction_rule"]
        separation = np.abs((direction-bearing+180.)%360.-180.)
        qualified = (visible & (speed>=rule["minimum_forecast_wind_kt"])
                     & (direction>=rule["airport_forecast_wind_from_min_deg"])
                     & (direction<rule["airport_forecast_wind_from_max_exclusive_deg"])
                     & (separation<=rule["max_angular_separation_from_source_deg"]))
        return direction, qualified, qualified&np.isfinite(cloud)

    def inputs(self, canberra, delay):
        return SydneyInputs(self, canberra, delay)

    def audit_pair(self, frame, origin, delay):
        secs = origin.astype("datetime64[s, UTC]").astype("int64").to_numpy()
        utc = lambda col:pd.to_datetime(frame[col],utc=True,format="mixed")
        target = utc("target_start_utc").astype("datetime64[s, UTC]").astype("int64").to_numpy()
        vals, stamps = self.archive.lookup(secs,target,target+3600,delay)
        for key in CLOCKS:
            actual = utc(f"sydney_{key}_utc")
            expected = pd.Series(pd.to_datetime(stamps[key],unit="s",utc=True)).where(stamps[key]>=0)
            if not expected.equals(actual):
                raise ValueError("Native Sydney source clock or forecast duration changed after replay")
        if not np.array_equal(frame.sydney_original_source_row,stamps["source_rows"]):
            raise ValueError("Original Sydney bulletin identifier changed")
        _,qualified,gate = self.weather_gate(frame.canberra_gate_wind_e.to_numpy(dtype=np.float32),frame.canberra_gate_wind_n.to_numpy(dtype=np.float32),
                                            frame.sydney_daylight.to_numpy(),vals[:,FIELDS.index("cloud_reported")])
        if not np.array_equal(qualified,frame.sydney_sector_daylight) or not np.array_equal(gate,frame[GATE]):
            raise ValueError("Sydney wind/daylight gate cannot be independently reconstructed")
        observed = frame.scored & frame.observed.notna()
        return {"sydney_daily_sector_observed":int((observed&qualified).sum()),
                "sydney_gated_observed":int((observed&gate).sum()),"sydney_delay_minutes":delay,
                "sydney_nongated_forecast_exact_match":True,"sydney_recomputed_gate":True}


class SydneyInputs:
    def __init__(self, archive, canberra, delay):
        self.archive,self.canberra,self.base,self.delay = archive,canberra,canberra.base,delay

    def build(self, name, split, mode):
        meta,x,refs = self.canberra.build(name,split,mode)
        issue,target,_ = windows(self.base.s,name,split,mode)
        started = self.base.unix[target]
        vals,stamps = self.archive.archive.lookup(self.base.unix[issue],started,started+3600,self.delay)
        east,north = x.taf_wind_e.to_numpy(),x.taf_wind_n.to_numpy()
        visible = x.point_elevation.to_numpy()>0
        cloud = vals[:,FIELDS.index("cloud_reported")]
        _,qualified,gate = self.archive.weather_gate(east,north,visible,cloud)
        for key in CLOCKS:
            meta[f"sydney_{key}_utc"] = pd.to_datetime(stamps[key],unit="s",utc=True).where(stamps[key]>=0)
        meta["sydney_original_source_row"] = stamps["source_rows"]
        meta["canberra_gate_wind_e"],meta["canberra_gate_wind_n"] = east,north
        meta["sydney_daylight"],meta["sydney_sector_daylight"],meta[GATE] = visible,qualified,gate
        fitted = {f"sydney_{column}":np.where(gate,vals[:,FIELDS.index(column)],np.nan) for column in FEATURES}
        return meta,pd.concat([x,pd.DataFrame(fitted,index=x.index,dtype=np.float32)],axis=1),refs


def raw_predictions(prior,models,frame,x,refs):
    root,cfg=prior
    control,new=models
    incumbent=civil_weather_model.ensemble(root,cfg,x,refs)
    previous=model_prediction(control,x,refs)
    altered=model_prediction(new,x,refs)
    marked=frame[GATE].to_numpy()
    matched=np.where(marked,altered,previous)
    return incumbent,previous,matched


def blend(incumbent,control,matched,marked,weight):
    if not weight:
        return incumbent
    return np.where(marked,np.clip(incumbent+weight*(matched-control),-.02,1.1),incumbent)


def fit(folder,sources,product_name,references,signature,archive,prior):
    train,x,r=combine(sources,product_name,"train","train")
    val,vx,vr=combine(sources,product_name,"val","score")
    base=sources[0].base
    cut=base.unix[base.s.cuts[0]]
    first,stop=product(base.s,product_name)[1:]
    valid=val.issue_utc.ge(cut)&val.step.between(first+1,stop)
    if train.target_start_utc.max()+3600>cut or not valid.any():
        raise ValueError("New model fit or blend selection crosses the original chronological split")
    references(x,r)
    references(vx,vr)
    weights=np.where(train.step.between(first+1,stop),1.,.18)
    control=joblib.load(prior[0]/MATCHED)
    live_columns={s:s for s in x}
    common=[live_columns[s] for s in control["columns"]]
    wanted=set("sydney_"+key for key in FEATURES)
    regional=[k for k in x if k in wanted]
    if set(regional)!=wanted:
        raise ValueError("Sydney compiled feature schema differs from preregistration")
    configs={}
    for file,cols in ((CONTROL,common),(CANDIDATE,common+regional)):
        learner=HistGradientBoostingRegressor(**control["regressor"].get_params())
        learner.fit(x[cols],train.truth-r.incumbent_cfs,sample_weight=weights)
        model={"regressor":learner,"columns":cols,"reference":"incumbent_cfs"}
        model_prediction(model,vx,vr)
        joblib.dump(model,folder/file,compress=2)
        configs[file]=file_hash(folder/file)
    independently_fitted=joblib.load(folder/CONTROL)
    original_tree=control["regressor"]._predictors
    refit_tree=independently_fitted["regressor"]._predictors
    if (len(original_tree)!=len(refit_tree)
            or any(not np.array_equal(a.nodes,b.nodes) for level1,level2 in zip(original_tree,refit_tree)
                   for a,b in zip(level1,level2))
            or not np.array_equal(model_prediction(independently_fitted,x,r),model_prediction(control,x,r))
            or not np.array_equal(model_prediction(independently_fitted,vx,vr),model_prediction(control,vx,vr))):
        raise ValueError("The same-specification Canberra-only refit differs from its original trees or predictions")
    refit_serialization_sha256=configs[CONTROL]
    if configs[CONTROL]!=prior[1]["models"][MATCHED]:
        # Joblib may memoize equal feature-name strings differently after a load.
        # Exact trees and training/validation predictions were checked above.
        copyfile(prior[0]/MATCHED,folder/CONTROL)
        configs[CONTROL]=file_hash(folder/CONTROL)
    models=[joblib.load(folder/k) for k in (CONTROL,CANDIDATE)]
    baseline,control_values,matched=raw_predictions(prior,models,val,vx,vr)
    score_vals=Scoring(val[valid])
    observed=valid & np.isfinite(val.truth) & val[GATE]
    gated_points=int(observed.sum())
    gated_dates=int((val.target_start_utc[observed]//86400).nunique())
    options=archive.config["blend_weights"]
    if (gated_points<archive.config["validation_min_gated_scored_points"]
            or gated_dates<archive.config["validation_min_gated_target_utc_dates"]):
        options=options[:1]
    table=[]
    for weight in options:
        values=blend(baseline,control_values,matched,val[GATE].to_numpy(),weight)
        table.append({"weight":weight,**score_vals.metrics(values[valid])})
    best=max(table,key=lambda item:item["rmse_accuracy"])
    (folder/"validation_candidates.csv").write_text(pd.DataFrame(table).to_csv(index=False))
    cfg={"candidate":f"sydney_gated correction {best['weight']:g}","sydney_weight":best["weight"],
         "models":configs,"inputs":signature,"train_until_utc":int(cut),"validation_rows":int(valid.sum()),
         "validation_gate_rows":gated_points,"validation_gate_utc_dates":gated_dates,
         "refitted_canberra_model_sha256":refit_serialization_sha256,"refitted_canberra_trees_and_predictions_exact":True,
         "base_validation_rmse":score_vals.metrics(baseline[valid])["rmse_accuracy"],
         "validation_sha256":file_hash(folder/"validation_candidates.csv")}
    save_json(folder/"frozen.json",cfg)
    print(folder,cfg["candidate"],gated_points,gated_dates,flush=True)


def predict(folder,frozen,prior,meta,x,refs,old_export,capacity):
    models=[joblib.load(folder/k) for k in (CONTROL,CANDIDATE)]
    baseline,control,candidate=raw_predictions(prior,models,meta,x,refs)
    gated=meta[GATE].to_numpy()
    selected=blend(baseline,control,candidate,gated,frozen["sydney_weight"])
    before=pd.read_csv(old_export,usecols=["prediction","point_prediction"])
    if (len(before)!=len(meta)
            or not np.allclose(baseline*capacity,before.prediction,rtol=0.,atol=5.01e-9)
            or not np.allclose(control*capacity,before.point_prediction,rtol=0.,atol=5.01e-9)):
        raise ValueError("Captured prior Canberra frozen or matched predictions are not reproduced")
    if not (np.array_equal(selected[~gated],baseline[~gated]) and np.array_equal(candidate[~gated],control[~gated])):
        raise ValueError("Sydney features changed an ineligible forecast")
    meta["proxy_prediction"] = control
    meta["point_prediction"] = candidate
    meta["canberra_frozen_prediction"] = baseline
    return selected
