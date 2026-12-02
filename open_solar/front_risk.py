"""Calibrate prospective low-output risks from bulletins and original weather forecasts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from . import day_analogue as day
from . import goes_day_model as goes, ndfd_model, point_model
from .audit import audit
from .data import utc_seconds
from .gefs_risk_inputs import EnsembleWeather, relative_shortwave
from .run import Scoring, file_hash, save_json, save_predictions


PATTERNS = tuple(re.compile(r"\b(?:" + pattern + r")\b") for pattern in (
    r"cold front|frontal (?:boundary|passage)|front moves",
    r"rain|showers|precipitation|drizzle",
    r"marine layer|marine intrusion|stratus",
    r"low clouds?|cloud decks?|overcast",
    r"partly cloudy|mostly cloudy|increased clouds?",
    r"clearing|clear skies|mostly clear|dissipat\w+",
    r"clouds? persist|remain cloudy|clouds? linger",
    r"north bay|north coast|south bay|santa clara|san mateo|peninsula",
    r"late morning|morning hours|by noon|midday",
    r"late afternoon|afternoon hours|through the afternoon|early afternoon",
    r"tonight|overnight|this evening",
    r"afternoon (?:rain|showers|clouds?)|(?:rain|showers|clouds?) (?:into|through) the afternoon",
    r"dry conditions|little or no|no significant precipitation",
))


def text_features(bulletins, issues):
    conditions = np.zeros((len(issues), len(PATTERNS)*2))
    for j, minimum in enumerate((30, 180)):
        reports, stamp = bulletins.at(issues, minimum)
        if np.any((stamp >= 0) & (stamp + minimum*60 > issues)):
            raise ValueError("Weather discussion published after cutoff")
        for i, report in enumerate(reports):
            if stamp[i] >= 0:
                conditions[i, j*len(PATTERNS):(j+1)*len(PATTERNS)] = [
                    min(3, len(pattern.findall(report))) for pattern in PATTERNS]
            else:
                conditions[i, j*len(PATTERNS):(j+1)*len(PATTERNS)] = np.nan
    return conditions


class FrontalWeather:
    """Midpoint weather and interval-end precipitation from the same published HRRR run."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.cycles, self.leads, self.weather = (z[k] for k in ("cycle", "leads", "weather"))
            self.sites, self.names, self.statistics = (list(z[k]) for k in ("sites", "variables", "statistics"))
        expected_shape = (len(self.cycles), len(self.leads), len(self.sites), len(self.names), len(self.statistics))
        if (self.weather.shape != expected_shape or not np.array_equal(self.leads, np.arange(1, 37))
                or not np.all(np.diff(self.cycles) > 0) or not np.all(self.cycles % 86400 == 0)
                or self.names != ["precipitation", "reflectivity", "middle_cloud", "high_cloud", "dewpoint"]
                or self.statistics != ["point", "mean", "coverage"]):
            raise ValueError("Unexpected HRRR frontal forecast archive layout")

    def lookup(self, issue, midpoint, delay):
        idx = np.searchsorted(self.cycles, issue-delay*3600, side="right")-1
        safe = idx.clip(0, len(self.cycles)-1)
        cycles = self.cycles[safe]
        lead = (midpoint-cycles)/3600.
        upper = np.ceil(lead).astype(int)
        lower = np.floor(lead).astype(int)
        ok = (idx >= 0) & (upper <= self.leads[-1]) & (lower >= self.leads[0])
        a = self.weather[safe, (upper-1).clip(0, len(self.leads)-1)]
        b = self.weather[safe, (lower-1).clip(0, len(self.leads)-1)]
        w = (lead-lower)[:, None, None, None]
        selected = a*w + (1.-w)*b
        selected[:, :, 0, :] = a[:, :, 0, :]
        selected[~ok] = np.nan
        usable = np.isfinite(selected).any(axis=(1,2,3))
        stamps = np.where(usable, cycles, -1)
        if np.any((stamps >= 0) & (stamps+delay*3600>issue)):
            raise ValueError("Weather cycle missed its assigned availability cutoff")
        return selected[:, :, :, 1:].reshape(len(issue), -1), stamps


def design(ref, extras, ensemble, bulletins, satellite, issues, delay):
    grid, scenes, earlier = satellite.features(issues, 45)
    if np.any((scenes>=0)&(scenes+2700>issues)) or np.any((earlier>=0)&(earlier+9900>issues)):
        raise ValueError("Satellite archive outside forecast origin")
    base = goes.design(ref["weather"], ref["day"], np.column_stack([grid,text_features(bulletins,issues)]))
    samples = np.full(ref["start"].shape, -1, dtype=np.int64)
    receipts = samples.copy()
    stamp = np.repeat(issues,96)
    midpoint = ref["start"].ravel()+450
    features = [base]
    for weather, transport, clock in ((extras,delay,samples),(ensemble,0 if delay==4 else 60,receipts)):
        if weather is not None:
            values, seconds = weather.lookup(stamp,midpoint,transport)
            features.append(day.weighted_segments(ref["hour"],ref["amplitude"],values.reshape(len(issues),96,-1)))
            clock[:] = seconds.reshape(clock.shape)
            if weather is ensemble:
                ref["ensemble_shortwave"] = tuple(v.reshape(clock.shape) for v in relative_shortwave(midpoint,values))
    return np.concatenate(features,axis=2),samples,receipts

def train(x, labels, weights=None):
    y = labels[:, :, 0]
    good = np.isfinite(y)
    models = []
    for threshold in (.50,.72):
        target = y[good] <= threshold
        fit = HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=10,learning_rate=.045,
                min_samples_leaf=42,l2_regularization=12.,early_stopping=False,random_state=114)
        sample_weight = np.broadcast_to(np.asarray(weights)[:,None],y.shape)[good] if weights is not None else None
        fit.fit(x[good],target,sample_weight=sample_weight)
        models.append(fit)
    return models


def event_moments(labels):
    """Estimate expected daylight transmission in each risk class from historical meter values."""
    transmission = labels[:, :, 0]
    groups = np.digitize(transmission, (.50, .72), right=True)
    valid = np.isfinite(transmission)
    global_mean = np.array([transmission[valid & (groups==j)].mean() for j in range(3)])
    result = np.zeros((transmission.shape[1],3))
    for window in range(transmission.shape[1]):
        for case in range(3):
            usable = valid[:,window] & (groups[:,window]==case)
            samples = transmission[usable,window]
            result[window,case] = (samples.sum() + 25*global_mean[case]) / (len(samples)+25)
    if not np.isfinite(result).all() or np.any(np.diff(result,axis=1)<=0):
        raise ValueError("Risk class means are invalid")
    return result


def probabilities(models, features, hour):
    by_window = [m.predict_proba(features.reshape(-1,features.shape[-1]))[:, 1].reshape(features.shape[:2])
                 for m in models]
    low, dim = (np.stack([np.interp(clock, day.CENTERS, row) for clock,row in zip(hour,p)]) for p in by_window)
    return np.minimum(low,dim), dim


def candidates(models, features, ref, prior):
    floor_prob, risk_prob = probabilities(models["augmented"],features,ref["hour"])
    normal_features = goes.design(ref["weather"],ref["day"])
    normal_floor, normal_risk = probabilities(models["weather_only"],normal_features,ref["hour"])
    amp = ref["amplitude"]
    valid = amp > .065
    above_floor = np.maximum(prior-.42*amp,0)
    above_dim = np.maximum(prior-.62*amp,0)
    damp = np.where(valid, floor_prob*above_floor + (risk_prob-floor_prob)*above_dim, 0)
    excess = np.maximum(0.,risk_prob-.35)/.65
    strong = np.where(valid, excess*(.65*above_floor+.35*above_dim),0)
    shift = np.where(valid,amp*(.28*(normal_floor-floor_prob)+.16*(normal_risk-risk_prob)),0)
    variants={"coastal_baseline": prior, "risk_expected_half":prior-.5*damp,
              "risk_expected_full":prior-damp, "risk_threshold":prior-strong,
              "risk_change_half":prior+.5*shift,"risk_change_full":prior+shift}
    if "class_means" in models:
        means = models["class_means"]
        low_gap = np.stack([np.interp(t,day.CENTERS,means[:,1]-means[:,0]) for t in ref["hour"]])
        high_gap = np.stack([np.interp(t,day.CENTERS,means[:,2]-means[:,1]) for t in ref["hour"]])
        learned = np.where(valid,amp*(low_gap*(normal_floor-floor_prob)+high_gap*(normal_risk-risk_prob)),0.)
        variants["class_mean_adjustment"] = prior+learned
    if "ensemble_shortwave" in ref:
        radiation,spread = ref["ensemble_shortwave"]
        coastal = []
        for clock,row in zip(ref["hour"],ref["weather"][:,:,0]):
            present = np.isfinite(row)
            coast = np.interp(clock,day.CENTERS[present],row[present]) if present.any() else np.full(len(clock),np.nan)
            coastal.append(coast)
        tr = np.asarray(coastal)
        uncertainty = 1/(1+np.nan_to_num(spread,nan=.25)/.20)
        signal = np.where(valid & np.isfinite(radiation) & np.isfinite(tr),
                          np.clip(radiation-tr,-.45,.45)*amp*uncertainty,0.)
        variants["ensemble_flux_half"] = prior + .5*signal
        variants["ensemble_flux_full"] = prior + signal
    return pd.DataFrame({key:np.clip(value.ravel(),-.02,1.1) for key,value in variants.items()}), floor_prob, risk_prob


def first_day_state(source, sat, meter, extras, ensemble, fit, delay):
    span = ["train","val"] if fit else ["train","val","test"]
    mode = ("val","score") if fit else ("test","export")
    meta, _, refs = source.build(*mode, source.inputs.upstream.history(span), 30)
    first, valid, issues = day.first_day(meta)
    ref = day.cube(source, meter, issues, 30)
    np.testing.assert_array_equal(ref["start"].ravel(), valid.target_start_utc)
    inputs, cycles, receipts = design(ref,extras,ensemble,source.bulletins,sat,issues,delay)
    return meta, first, valid, issues, ref, inputs, cycles, receipts, refs.previous_coastal.to_numpy()


def run(args,ensemble_loader=EnsembleWeather,extra_signatures=None,
        extend_training=None,forecasts=candidates,satellite_loader=goes.CloudArchive):
    up = ndfd_model.Upstream(args)
    satellite = satellite_loader(args.satellites)
    meter = day.library_meter(args.data)
    native = FrontalWeather(args.frontal) if args.frontal else None
    if native and json.loads(args.frontal_source.read_text())["sha256"] != file_hash(args.frontal):
        raise ValueError("HRRR input does not match its archived source record")
    ensemble = ensemble_loader(args.gefs) if args.gefs else None
    if ensemble and json.loads(args.gefs_source.read_text())["sha256"] != file_hash(args.gefs):
        raise ValueError("GEFS input does not match its archived source record")
    signed = {**day.input_signature(args, up), "satellite_file":file_hash(args.satellites),
              "satellite_code":file_hash(Path(goes.__file__)), "roof_frontal_code":file_hash(Path(__file__)),
              "front_registration":file_hash(args.front_registration),
              "front_weather":file_hash(args.frontal) if native else None,
               "front_weather_source":file_hash(args.frontal_source) if native else None,
              "gefs_weather":file_hash(args.gefs) if ensemble else None,
              "gefs_source":file_hash(args.gefs_source) if ensemble else None,
              "gefs_reader":file_hash(Path(__file__).with_name("gefs_risk_inputs.py")),
              "calibrate_risk_effect":args.calibrate_risk_effect}
    signed.update(extra_signatures or {})
    folder = args.output/"skippd_2019/d1"
    folder.mkdir(parents=True, exist_ok=True)
    freeze, table, weights = (folder/name for name in ("frozen.json","validation_candidates.csv","risk.joblib"))
    fit = args.phase=="fit"
    delay = 6 if args.phase=="delay" else 4
    meta, first, scoring, issues, ref, x, cycles, receipts, baseline = first_day_state(up,satellite,meter,native,ensemble,fit,delay)
    if fit:
        if freeze.exists():
            raise FileExistsError(freeze)
        cutoff=utc_seconds(up.inputs.site.time[up.inputs.site.cuts[0]:][:1])[0]
        old=day.catalogue(up,meter,min(cutoff,issues.min()),30)
        older=day.cube(up,meter,old["reference_issues"],30)
        historic, used, arrived=design(older,native,ensemble,up.bulletins,satellite,old["reference_issues"],4)
        models={"augmented":train(historic,old["labels"]),
                "weather_only":train(goes.design(old["weather"],old["day"]),old["labels"])}
        if args.calibrate_risk_effect:
            models["class_means"] = event_moments(old["labels"])
        if extend_training is not None:
            models.update(extend_training(historic,old))
        forecast, _, _=forecasts(models,x,ref,baseline[first].reshape(-1,96))
        ranking=day.selections(scoring,forecast)
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in ranking]).to_csv(table,index=False)
        chosen_alt=next(row for row in ranking if any(k!="coastal_baseline" for k in row["weights"]))
        joblib.dump(models,weights,compress=3)
        save_json(freeze,{**ranking[0], "best_risk":chosen_alt["weights"], "inputs":signed,
              "validation_sha256":file_hash(table),"models":{weights.name:file_hash(weights)},
              "training_last_interval_end_utc":old["training_last_interval_end_utc"],
              "training_days":old["reference_days"],"training_days_with_new_weather":int((used>=0).any(axis=1).sum()),
              "validation_days_with_new_weather":int((cycles>=0).any(axis=1).sum()),
              "training_days_with_gefs":int((arrived>=0).any(axis=1).sum()),
              "validation_days_with_gefs":int((receipts>=0).any(axis=1).sum())})
        print(ranking[0],chosen_alt,flush=True)
        return
    cfg=ndfd_model.saved(folder)
    if cfg["inputs"]!=signed or cfg["training_last_interval_end_utc"]>issues.min():
        raise ValueError("Forecast inputs or cutoff changed after fit")
    point_model.paired(args.coastal_fit/"test_predictions.csv.gz",meta,baseline)
    origins=pd.to_datetime(meta.issue_utc,unit="s",utc=True)
    for name,hours in (("station_latest_cycle_utc",6),("coastal_00utc_cycle",4),("coastal_18utc_cycle",4),
                       ("hourly_radiation_cycle_utc",4),("discussion_issued_utc",.5),("bias_history_end_utc",0)):
        if (meta[name]+pd.Timedelta(hours=hours)>origins).any():
            raise ValueError(f"Ineligible precursor {name}")
    refs, prob50, prob72=forecasts(joblib.load(weights),x,ref,baseline[first].reshape(-1,96))
    pred=baseline.copy()
    pred[first]=sum(w*refs[key].to_numpy() for key,w in cfg["weights"].items())
    extra=baseline.copy()
    extra[first]=sum(w*refs[key].to_numpy() for key,w in cfg["best_risk"].items())
    stamp=np.full(len(meta),-1,dtype=np.int64)
    stamp[first]=cycles.ravel()
    meta["frontal_cycle_utc"]=pd.to_datetime(stamp,unit="s",utc=True).where(stamp>=0)
    raw_stamp = np.full(len(meta),-1,dtype=np.int64)
    raw_stamp[first] = receipts.ravel()
    meta["gefs_original_receipt_utc"] = pd.to_datetime(raw_stamp,unit="s",utc=True).where(raw_stamp>=0)
    for name, value in (("front_probability_50",prob50),("front_probability_72",prob72),("front_risk_candidate_kw",extra[first]*30)):
        col=np.full(len(meta),np.nan)
        col[first]=value.ravel()
        meta[name]=col
    root=args.output/"delay6" if args.phase=="delay" else args.output
    dest=root/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    save_predictions(dest/"test_predictions.csv.gz",meta,pred,up.inputs.site,"d1")
    scorer=Scoring(scoring)
    save_json(dest/"test.json",{**scorer.metrics(pred[first]),"selection_sha256":file_hash(freeze)})
    check=audit(root,args.data,"skippd",1,"d1")
    metrics=pd.concat([scorer.metrics(v,details=True).assign(method=k) for k,v in
                        (("previous_coastal",baseline[first]),("selected",pred[first]),("best_risk",extra[first]))])
    metrics.to_csv(dest/"risk_monthly_comparison.csv",index=False)
    used=scoring.truth.notna().to_numpy()
    save_json(dest/"risk_audit.json",{"reproduced_coastal_reference":True,"weather_delay_hours":delay,
              "checked_meter_points":int(used.sum()),"points_with_new_weather":int((used&(stamp[first]>=0)).sum()),
              "assumptions_checked":True,"used_weather":bool(native),
              "ensemble_receipt_buffer_minutes":0 if delay==4 else 60,
              "points_with_gefs":int((used&(raw_stamp[first]>=0)).sum()),"used_gefs":bool(ensemble)})
    print(args.phase,check,flush=True)


def parser(description=__doc__):
    p=argparse.ArgumentParser(description=description)
    for name in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance","discussions",
        "discussion-fit","discussion-registration","coastal","native-flux","coastal-fit","coastal-registration","ndfd",
        "registration","analogue-registration","satellites","front-registration","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--phase",choices=("fit","test","delay"),required=True)
    p.add_argument("--frontal",type=Path)
    p.add_argument("--frontal-source",type=Path)
    p.add_argument("--gefs",type=Path)
    p.add_argument("--gefs-source",type=Path)
    p.add_argument("--calibrate-risk-effect",action="store_true")
    p.add_argument("--threads",type=int,default=4)
    return p


def arguments(p):
    a=p.parse_args()
    if (a.frontal is None)!=(a.frontal_source is None):
        p.error("Provide both the compact forecast archive and its provenance if enabled")
    if (a.gefs is None)!=(a.gefs_source is None):
        p.error("Provide both the compact GEFS forecast archive and its provenance if enabled")
    return a


if __name__ == "__main__":
    a=arguments(parser())
    with threadpool_limits(limits=a.threads):
        run(a)
