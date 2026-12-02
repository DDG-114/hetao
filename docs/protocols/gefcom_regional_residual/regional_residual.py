"""Validation-frozen regional and station-deviation PV residual forecasts."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import civil_weather_model
from .features import product
from .run import Scoring, choose, combine, file_hash, save_json

KEYS = ["issue_utc", "target_start_utc", "step"]
GEOMETRY = ["point_elevation", "lead_hours", "clock_sin", "clock_cos", "year_sin", "year_cos"]
NAMES = ["canberra", "normalized_local", "shared_plus_local", "ranked_shared_plus_local"]


def read(path):
    return json.loads(path.read_text())


class Experiment:
    def __init__(self, args):
        self.root = args.regional_residual_prior
        self.registration = read(args.regional_residual_registration)
        self.fields = self.registration["forecast_fields"]
        self.scale = self.registration["scale"]
        self.rank = self.registration["rank"]
        self.seal = read(self.root/"selection.json")
        if len(self.seal) != 45 or self.registration["group_key"] != KEYS or self.registration["candidates"] != NAMES:
            raise ValueError("Expected a locked three-station Canberra registry of all 45 cases")
        if args.delay_hours != self.registration["clock_policy"]["cfs_receipt_hours"]:
            raise ValueError("CFS availability differs from the registered clock")
        self.signature = {"regional_residual_code": file_hash(Path(__file__)),
                          "regional_residual_registration": file_hash(args.regional_residual_registration),
                          "regional_canberra_selection": file_hash(self.root/"selection.json")}

    def previous(self, clock, relative):
        folder = self.root/clock/relative
        frozen = folder/"frozen.json"
        cfg = read(frozen)
        if (self.seal[str(frozen.relative_to(self.root))] != file_hash(frozen)
                or cfg["validation_sha256"] != file_hash(folder/"validation_candidates.csv")
                or any(file_hash(folder/k) != v for k,v in cfg["models"].items())):
            raise ValueError("The Canberra predecessor differs from its original chronologically sealed fit")
        return folder, cfg

    def context(self, metadata, weather):
        selected = pd.concat((metadata[KEYS+["zone"]], weather[self.fields+GEOMETRY]), axis=1)
        source = selected.groupby(KEYS, sort=True, observed=True)
        counts = source.zone.nunique()
        if not counts.eq(3).all() or len(selected) != 3*len(counts):
            raise ValueError("Each common forecast context must use all three exogenous station timelines exactly once")
        mean = source[self.fields+GEOMETRY].mean()
        spread_keys = self.fields[:7]
        spread = source[spread_keys].max()-source[spread_keys].min()
        context = mean.add_prefix("regional_").add_suffix("_mean").join(spread.add_prefix("regional_").add_suffix("_range"))
        context["regional_model_disagreement"] = mean.band_window_transmission-mean.point_transmission
        context["regional_centered_disagreement"] = mean.band_centered_transmission-mean.point_transmission
        return context.astype(np.float32)

    def full_context(self, sources, name, split):
        # The ordinary training mode drops rows with a missing future meter target.
        # Give weather aggregation a complete independent exogenous key grid first.
        frames = []
        for source in sources:
            meta, x, _ = source.build(name, split, "export")
            frames.append((meta[KEYS+["zone"]], x[self.fields+GEOMETRY]))
        metadata, weather = (pd.concat(parts, ignore_index=True) for parts in zip(*frames))
        return self.context(metadata, weather)

    def rank_fit(self, context):
        state = self.rank
        labels = np.searchsorted(state["mean_elevation_bin_edges"], context.regional_point_elevation_mean, side="right")
        calibration = {}
        for k in state["columns"]:
            values = context[k].to_numpy()
            valid = np.isfinite(values)
            values_pool = values[valid]
            box = {"all": np.quantile(values_pool, state["probabilities"]).tolist() if len(values_pool) >= state["minimum_groups"] else [], "n": int(valid.sum()), "bins": {}}
            for b in range(len(state["mean_elevation_bin_edges"])+1):
                sample = values[valid & (labels == b)]
                box["bins"][str(b)] = {"n":len(sample), "quantiles":np.quantile(sample,state["probabilities"]).tolist() if len(sample) >= state["minimum_groups"] else []}
            calibration[k] = box
        return calibration

    def rank_apply(self, context, calibration):
        if not calibration:
            return context
        labels = np.searchsorted(self.rank["mean_elevation_bin_edges"], context.regional_point_elevation_mean, side="right")
        probabilities = np.asarray(self.rank["probabilities"])
        ranks = {}
        for key, box in calibration.items():
            values = context[key].to_numpy()
            result = np.full(len(values), np.nan, np.float32)
            for b, record in box["bins"].items():
                known = record["quantiles"] or box["all"]
                mask = (labels == int(b)) & np.isfinite(values)
                if known and mask.any():
                    unique, offsets, sizes = np.unique(known, return_index=True, return_counts=True)
                    levels = np.add.reduceat(probabilities, offsets)/sizes
                    result[mask] = np.interp(values[mask], unique, levels, left=0., right=1.)
            ranks[key+"_rank"] = result
        return pd.concat([context,pd.DataFrame(ranks,index=context.index)],axis=1)

    def row_predictors(self, meta, x, columns, context):
        wanted = pd.MultiIndex.from_frame(meta[KEYS])
        context_index = context.index.get_indexer(wanted)
        if (context_index < 0).any():
            raise ValueError("Site forecast is absent from the independently full regional weather grid")
        regional = context.iloc[context_index].reset_index(drop=True)
        local = x[columns].reset_index(drop=True)
        return pd.concat([local, regional], axis=1), context_index

    def response(self, meta, x, refs, native_weights):
        solar = x.point_clear.to_numpy()
        scale = np.clip(solar, self.scale["residual_denominator_floor"], 1.1)
        useful = solar >= self.scale["min_daylight_clear"]
        maxres = self.scale["max_absolute_normalized_label"]
        residual = np.clip((meta.truth.to_numpy()-refs.incumbent_cfs.to_numpy())/scale,-maxres,maxres)
        return pd.DataFrame({"label":residual, "squared_clear":scale**2, "weight":native_weights*scale**2, "day":useful})

    def fit_joint(self, meta, x, labels, common_cols, context, settings):
        local, _ = self.row_predictors(meta,x,common_cols,context)
        training = pd.concat([meta[KEYS+["zone"]],labels],axis=1).loc[labels.day].copy()
        training["mass"] = training.label * training.squared_clear
        sums = training.groupby(KEYS,sort=True).agg(count=("zone","size"), mass=("mass","sum"),
                                        denominator=("squared_clear","sum"), weight=("weight","mean"))
        shared = sums[sums["count"]>=2].copy()
        shared["common_label"] = shared.mass/shared.denominator
        common_hgb = HistGradientBoostingRegressor(**settings).fit(context.loc[shared.index],shared.common_label,
                                                                   sample_weight=shared.weight)
        responses = training.join(shared.common_label.rename("common_label"),on=KEYS,how="inner")
        deviations = {}
        for zone, group in responses.groupby("zone",sort=True):
            deviations[int(zone)] = HistGradientBoostingRegressor(**settings).fit(local.loc[group.index],
                                             group.label-group.common_label,sample_weight=group.weight)
        if set(deviations) != {1,2,3}:
            raise ValueError("All three historically observed sources need station-deviation training support")
        return {"common":common_hgb,"deviations":deviations,"columns":common_cols,"shared_groups":len(shared)}

    def model_predictions(self, meta, x, refs, context, old, fitted, calibration):
        inherited = civil_weather_model.ensemble(*old,x,refs)
        solar = x.point_clear.to_numpy()
        scale = np.clip(solar, self.scale["residual_denominator_floor"],1.1)
        day = solar >= self.scale["min_daylight_clear"]
        prediction = {NAMES[0]:inherited}
        for label in NAMES[1:]:
            model = fitted[label]
            if label == "normalized_local":
                residual = model["regressor"].predict(x[model["columns"]])
            else:
                features = self.rank_apply(context,calibration if label == "ranked_shared_plus_local" else None)
                local, idx = self.row_predictors(meta,x,model["columns"],features)
                regional_component = model["common"].predict(features)[idx]
                residual = regional_component.copy()
                for zone, learner in model["deviations"].items():
                    at = meta.zone.to_numpy()==zone
                    residual[at] += learner.predict(local.loc[at])
            value = (refs.incumbent_cfs.to_numpy()+scale*residual).clip(-.02,1.1)
            prediction[label] = np.where(day,value,inherited)
        return pd.DataFrame(prediction,index=meta.index)

    def fit(self, folder, sources, name, references, signed, old):
        train,x,r = combine(sources,name,"train","train")
        val,vx,vr = combine(sources,name,"val","score")
        base = sources[0].base
        cutoff = int(base.unix[base.s.cuts[0]])
        if train.target_start_utc.max()+3600 > cutoff or cutoff != old[1]["train_until_utc"]:
            raise ValueError("Training labels crossed the exact original chronological fold")
        references(x,r)
        references(vx,vr)
        old_model = joblib.load(old[0]/"taf_at_station.joblib")
        columns = old_model["columns"]
        params = old_model["regressor"].get_params()
        _,first,stop = product(base.s,name)
        weight = np.where(train.step.between(first+1,stop),1.,.18)
        labels = self.response(train,x,r,weight)
        context = self.full_context(sources,name,"train")
        wanted = (context.index.get_level_values("target_start_utc")+3600 <= cutoff)
        context = context[wanted]
        ranks = self.rank_fit(context)
        ranked = self.rank_apply(context,ranks)
        fitted = {"normalized_local":{"columns":columns, "regressor":HistGradientBoostingRegressor(**params).fit(
            x.loc[labels.day,columns],labels.loc[labels.day,"label"],sample_weight=labels.loc[labels.day,"weight"])},
            "shared_plus_local":self.fit_joint(train.loc[labels.day].reset_index(drop=True),x.loc[labels.day].reset_index(drop=True),
                                   labels.loc[labels.day].reset_index(drop=True),columns,context,params),
            "ranked_shared_plus_local":self.fit_joint(train.loc[labels.day].reset_index(drop=True),x.loc[labels.day].reset_index(drop=True),
                                   labels.loc[labels.day].reset_index(drop=True),columns,ranked,params)}
        vctx = self.context(val,vx)
        values = self.model_predictions(val,vx,vr,vctx,old,fitted,ranks)
        eligible = val.issue_utc.ge(cutoff)
        choices = choose(values.loc[eligible],Scoring(val.loc[eligible]),name)
        archives = {}
        for key, model in fitted.items():
            path = folder/(key+".joblib")
            joblib.dump(model,path,compress=2)
            archives[path.name] = file_hash(path)
        ranking = folder/"regional_rank_fit.json"
        save_json(ranking,{"rank":ranks,"original_cutoff_utc":cutoff,"latest_weather_target_end_utc":int(context.index.get_level_values("target_start_utc").max()+3600),
                           "training_labels":len(train),"daylight_training_labels":int(labels.day.sum()),"rank_weather_groups":len(context),
                           "shared_daylight_training_groups":fitted["shared_plus_local"]["shared_groups"]})
        valfile = folder/"validation_candidates.csv"
        pd.DataFrame([{k:v for k,v in item.items() if k!="weights"} for item in choices]).to_csv(valfile,index=False)
        save_json(folder/"frozen.json",{**choices[0],"models":archives,"inputs":signed,"train_until_utc":cutoff,
                  "validation_rows":int(eligible.sum()),"validation_sha256":file_hash(valfile),"regional_rank_sha256":file_hash(ranking)})
        print(folder,choices[0]["candidate"],flush=True)

    def predict(self, folder, cfg, old, archive, meta, x, refs, output):
        ranking = folder/"regional_rank_fit.json"
        if cfg["regional_rank_sha256"] != file_hash(ranking):
            raise ValueError("Frozen ranks changed after original validation")
        ranks = read(ranking)["rank"]
        fitted = {name:joblib.load(folder/(name+".joblib")) for name in NAMES[1:]}
        context = self.context(meta,x)
        pred = self.model_predictions(meta,x,refs,context,old,fitted,ranks)
        existing = pd.read_csv(archive,usecols=["prediction"]).prediction
        if not np.allclose(pred.canberra,existing,rtol=0,atol=5.01e-9):
            raise ValueError("Exact matched Canberra prediction could not be reproduced")
        for col, model in zip(("canberra_frozen_prediction","regional_normalized_local_prediction","proxy_prediction","point_prediction"),NAMES):
            meta[col] = pred[model]
        output_context = pd.concat([meta[["zone"]+KEYS],x[["point_clear"]+self.fields+GEOMETRY]],axis=1)
        output_context[["regional_band_window_transmission_mean","regional_point_transmission_mean","regional_model_disagreement"]] = context.reindex(pd.MultiIndex.from_frame(meta[KEYS]))[["regional_band_window_transmission_mean","regional_point_transmission_mean","regional_model_disagreement"]].to_numpy()
        output_context.to_csv(output/"regional_weather_inputs.csv.gz",index=False,float_format="%.8f",compression="gzip")
        return sum(weight*pred[key].to_numpy() for key,weight in cfg["weights"].items())
