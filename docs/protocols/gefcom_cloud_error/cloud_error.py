"""Fit a signed severe cloud-error mixture inside the original GEFCom folds."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import civil_weather_model
from .features import product
from .run import Scoring, choose, combine, file_hash, save_json

NAMES = ("canberra", "direct", "cloud_balanced", "signed_mixture")
EVENTS = (-1, 0, 1)
EVENT_LABELS = ("overforecast", "ordinary", "underforecast")


def read(path):
    return json.loads(path.read_text())


class Experiment:
    def __init__(self, args):
        self.previous_root = args.cloud_error_prior
        self.registration = read(args.cloud_error_registration)
        self.fields = self.registration["physical_inputs"]
        self.seal = read(self.previous_root/"selection.json")
        if args.delay_hours != self.registration["clock"]["CFS_hours"] or len(self.seal) != 45:
            raise ValueError("Expected unchanged 12-hour CFS and original 45 Canberra validations")
        if tuple(self.registration["candidates"]) != NAMES:
            raise ValueError("Candidate registry changed")
        self.signature = {"cloud_error_code":file_hash(Path(__file__)), "cloud_error_registration":file_hash(args.cloud_error_registration),
                          "cloud_error_canberra_selection":file_hash(self.previous_root/"selection.json")}

    @property
    def root(self):
        return self.previous_root

    def previous(self, clock, relative):
        folder = self.root/clock/relative
        frozen = folder/"frozen.json"
        data = read(frozen)
        if (self.seal[str(frozen.relative_to(self.root))] != file_hash(frozen)
          or data["validation_sha256"] != file_hash(folder/"validation_candidates.csv")
          or any(file_hash(folder/p) != v for p,v in data["models"].items())):
            raise ValueError("Canberra predecessor differs from chronologically frozen reference")
        return folder,data

    def weather(self, x):
        cfs, jma = x.band_window_transmission, x.point_transmission
        shift = x.band_centered_transmission-cfs
        cfs_change, jma_change = x.band_window_transmission_revision, x.point_weather_revision
        sources = pd.concat([cfs,jma],axis=1)
        consensus = sources.mean(axis=1).to_numpy()
        disagree = (cfs-jma).to_numpy()
        revision = pd.concat([cfs_change.abs(),jma_change.abs()],axis=1).max(axis=1).to_numpy()
        rule = self.registration["regime"]
        regime = np.searchsorted(rule["consensus_transmission_edges"],consensus,side="right")
        regime[~np.isfinite(consensus)] = 3
        conflict = (np.abs(disagree)>=rule["conflicting_models_absolute"]) | (revision>=rule["recent_revision_absolute"])
        state = regime+4*conflict
        out = pd.DataFrame({"cloud_error_transmission_consensus":consensus,"cloud_error_model_difference":disagree,
                            "cloud_error_model_revision_magnitude":revision,"cloud_error_cfs_shift":shift,
                            "cloud_error_jma_shortwave_difference":jma-x.six_transmission,
                            "cloud_error_taf_cloud_surprise":x.taf_change_cloud_reported-x.taf_cloud_reported,
                            "cloud_error_transmission_source_count":sources.notna().sum(axis=1),
                            "cloud_error_regime":state},index=x.index,dtype=np.float32)
        return out,state

    def scale(self, x):
        clear = x.point_clear.to_numpy()
        scale = np.clip(clear,self.registration["clear_scale_floor"],1.1)
        threshold = np.maximum(self.registration["minimum_tail_capacity_fraction"]/scale,self.registration["minimum_tail_clear_fraction"])
        return scale, threshold, clear>=self.registration["daylight_threshold"]

    def weighted_regimes(self, state, weight):
        rule = self.registration["regime"]
        mass = np.bincount(state,weights=weight,minlength=8)
        share = mass/mass.sum()
        active = share >= rule["minimum_train_weight_share"]
        if not active.any():
            raise ValueError("No documented daylight weather strata for robust model")
        median = np.median(share[active])
        factor = np.ones(len(mass))
        factor[active] = np.clip(np.sqrt(median/share[active]),*rule["balance_weight_clip"])
        return factor,share

    def predictors(self, x, columns):
        extra,state = self.weather(x)
        return pd.concat([x[columns],extra],axis=1),state

    def fit_mixture(self, x, y, event, weights, params):
        cfg = self.registration["mixture"]
        logistic = HistGradientBoostingClassifier(**cfg["probability_model"]).fit(x,event,sample_weight=weights)
        seen = np.array([(event==key).sum() for key in EVENTS])
        if set(logistic.classes_) != set(EVENTS):
            raise ValueError("Missing sign in historical tail training")
        model = {}
        magnitude_cfg = {**params,**cfg["magnitude_overrides"]}
        for key,n in zip(EVENTS,seen):
            include = event==key
            if n >= cfg["minimum_historical_class_samples"]:
                model[key] = HistGradientBoostingRegressor(**magnitude_cfg).fit(x.loc[include],y[include],sample_weight=weights[include])
            else:
                model[key] = float(np.average(y[include],weights=weights[include]))
        prior = (np.bincount(event+1,weights=weights,minlength=3)/weights.sum()).tolist()
        return {"likelihood":logistic,"conditionals":model,"counts":seen.tolist(),"prior":prior}

    def model_predictions(self, meta, x, refs, old, models, columns):
        solar_scale, barrier, day = self.scale(x)
        weather,state = self.predictors(x,columns)
        base = refs.incumbent_cfs.to_numpy()
        inherited = civil_weather_model.ensemble(*old,x,refs)
        prediction = {NAMES[0]:inherited}
        for key in NAMES[1:3]:
            residual = models[key].predict(weather)
            prediction[key] = np.where(day,(base+solar_scale*residual).clip(-.02,1.1),inherited)
        head = models["signed_mixture"]
        likelihood = head["likelihood"].predict_proba(weather)
        if not np.array_equal(head["likelihood"].classes_,EVENTS):
            raise ValueError("Expected fixed sign order in probabilistic output")
        values = np.empty_like(likelihood)
        bound = self.registration["normalized_residual_cap"]
        for i,key in enumerate(EVENTS):
            model = head["conditionals"][key]
            pred = np.full(len(weather),model) if isinstance(model,float) else model.predict(weather)
            lower,upper = ((-bound,-barrier),(-barrier,barrier),(barrier,bound))[i]
            values[:,i] = np.clip(pred,lower,upper)
        mixture = (likelihood*values).sum(axis=1)
        prediction["signed_mixture"] = np.where(day,(base+solar_scale*mixture).clip(-.02,1.1),inherited)
        evidence = {"cloud_error_regime":state,"cloud_error_clear":x.point_clear,"cloud_error_scale":solar_scale,
                    "cloud_error_tail_barrier":barrier,"cloud_error_daylight":day}
        for i,label in enumerate(EVENT_LABELS):
            evidence["cloud_error_prob_"+label] = likelihood[:,i]
            evidence["cloud_error_conditional_"+label] = values[:,i]
        return pd.DataFrame(prediction,index=meta.index),pd.DataFrame(evidence,index=meta.index)

    def fit(self, folder, sources, name, references, signed, old):
        train,x,r = combine(sources,name,"train","train")
        val,vx,vr = combine(sources,name,"val","score")
        base = sources[0].base
        cutoff = int(base.unix[base.s.cuts[0]])
        if train.target_start_utc.max()+3600 > cutoff or cutoff != old[1]["train_until_utc"]:
            raise ValueError("Weather-error labels exceed original chronological cutoff")
        references(x,r)
        references(vx,vr)
        old_head = joblib.load(old[0]/"taf_at_station.joblib")
        params = old_head["regressor"].get_params()
        columns = list(dict.fromkeys(old_head["columns"]+self.fields))
        weather, state = self.predictors(x,columns)
        scale,threshold,use = self.scale(x)
        bound = self.registration["normalized_residual_cap"]
        normalized = np.clip((train.truth.to_numpy()-r.incumbent_cfs.to_numpy())/scale,-bound,bound)[use]
        barrier = threshold[use]
        event = np.where(normalized <= -barrier,-1,np.where(normalized>=barrier,1,0))
        _,first,stop = product(base.s,name)
        weights = (np.where(train.step.between(first+1,stop),1.,.18)*scale**2)[use]
        context = weather.loc[use]
        multiplier,shares = self.weighted_regimes(state[use],weights)
        models = {"direct":HistGradientBoostingRegressor(**params).fit(context,normalized,sample_weight=weights),
                  "cloud_balanced":HistGradientBoostingRegressor(**params).fit(context,normalized,sample_weight=weights*multiplier[state[use]]),
                  "signed_mixture":self.fit_mixture(context,normalized,event,weights,params)}
        forecasts,_ = self.model_predictions(val,vx,vr,old,models,columns)
        valid = val.issue_utc.ge(cutoff)
        ranked = choose(forecasts.loc[valid],Scoring(val.loc[valid]),name)
        parameters = folder/"cloud_error_fit.json"
        save_json(parameters,{"credits":"power labels from chronological train only", "train_until_utc":cutoff,
                              "latest_train_target_end_utc":int(train.target_start_utc.max()+3600),"daylight_train_rows":int(use.sum()),
                              "regime_weight_share":shares.tolist(),"regime_weight_applied":multiplier.tolist(),
                              "event_order":EVENT_LABELS,"event_train_counts":models["signed_mixture"]["counts"],
                              "historical_event_priors":models["signed_mixture"]["prior"],"matched_feature_columns":list(weather.columns)})
        path = folder/"cloud_error_models.joblib"
        joblib.dump({"models":models,"columns":columns},path,compress=2)
        table = folder/"validation_candidates.csv"
        pd.DataFrame([{k:v for k,v in option.items() if k!="weights"} for option in ranked]).to_csv(table,index=False)
        save_json(folder/"frozen.json",{**ranked[0],"models":{path.name:file_hash(path)},"inputs":signed,
                    "train_until_utc":cutoff,"validation_rows":int(valid.sum()),"validation_sha256":file_hash(table),
                    "cloud_error_fit_sha256":file_hash(parameters)})
        print(folder,ranked[0]["candidate"],flush=True)

    def predict(self, folder, cfg, old, archive, meta, x, refs, output):
        if cfg["cloud_error_fit_sha256"] != file_hash(folder/"cloud_error_fit.json"):
            raise ValueError("Cloud rank, priors or weather weights changed after original validation")
        data = joblib.load(folder/"cloud_error_models.joblib")
        predictions,evidence = self.model_predictions(meta,x,refs,old,data["models"],data["columns"])
        exact = pd.read_csv(archive,usecols=["prediction"]).prediction
        if not np.allclose(predictions.canberra,exact,rtol=0,atol=5.01e-9):
            raise ValueError("Matched Canberra predecessor did not reproduce exactly")
        for col,key in zip(("canberra_frozen_prediction","cloud_direct_prediction","proxy_prediction","point_prediction"),NAMES):
            meta[col] = predictions[key]
        exported = pd.concat([meta[["zone","issue_utc","target_start_utc","step"]],x[[*self.fields,"point_clear"]],evidence],axis=1)
        exported.to_csv(output/"cloud_error_probabilities.csv.gz",index=False,float_format="%.8f",compression="gzip")
        return sum(weight*predictions[key].to_numpy() for key,weight in cfg["weights"].items())
