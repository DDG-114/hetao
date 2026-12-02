"""Train day-ahead Stanford power models on regional NWS station forecasts and a multi-year meter."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import mos, mos_fetch, roof_model
from .audit import audit
from .data import load_sites, sun_position, utc_seconds
from .flux_model import FluxArchive, incumbent
from .hourly_flux import HourlyFlux
from .mos import Archive
from .multiyear import measured_year
from .run import Scoring, file_hash, model_prediction, save_json, save_predictions
from .stanford_hourly import ForecastInputs, select

TZ = "America/Los_Angeles"


def features(archive, issue, start, delay):
    clock = pd.to_datetime(start,unit="s",utc=True).tz_convert(TZ)
    east,north,up,distance = sun_position(clock,900,37.427,-122.174)
    tilt,azimuth = np.deg2rad([22.5,195.])
    incident = up*np.cos(tilt)+(east*np.sin(azimuth)+north*np.cos(azimuth))*np.sin(tilt)
    amplitude = .92*distance*np.where(up>0,.12*np.maximum(up,0.)+
        np.maximum(incident,0.)*np.exp(-.14/np.maximum(up,.03)),0.)
    field,latest,span = archive.features(issue,start+450,delay)
    direct = latest.copy()
    count = field.guidance_channels.to_numpy().copy()
    local_day = clock.tz_localize(None).normalize().as_unit("s").asi8
    pair,take = np.unique(np.column_stack((issue,local_day)),axis=0,return_inverse=True)
    for hour in (8,12,16):
        valid = (pd.to_datetime(pair[:,1],unit="s")+pd.Timedelta(hours=hour)).tz_localize(TZ)
        f,cycle,width = archive.features(pair[:,0],utc_seconds(valid),delay)
        for key in ("mos_cover","NAM_cover","GFS_cover","NBS_cover","forecast_cloud_spread"):
            if key in f:
                field[f"day_{hour}_{key}"] = f[key].to_numpy()[take]
        latest = np.maximum(latest,cycle[take])
        span = np.maximum(span,width[take])
    cloud = field.mos_cover.to_numpy()
    trans = 1.-.77*np.where(np.isfinite(cloud),cloud,.40)**2.2
    physics = np.clip(amplitude*trans,-.02,1.1)
    field = field.assign(solar_east=east,solar_north=north,solar_up=up,roof_amplitude=amplitude,
                         physics=physics,lead_hours=(start+450-issue)/3600.,sky_transmission=trans).astype(np.float32)
    return field,latest,direct,span,count


def older_samples(archive,data,delay):
    values,labels,annual = [],[],{}
    for year in (2017,2018):
        y = measured_year(data/f"skippd/raw_pv/{year}_pv_raw.csv",year)
        clock = pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="15min",inclusive="left",tz=TZ)
        days = utc_seconds(clock[(clock.hour==0)&(clock.minute==0)])
        targets = days[:,None]+np.arange(96)[None,:]*900
        issues = np.broadcast_to(days[:,None]-900,targets.shape)
        offset = (targets.ravel()-utc_seconds(clock[:1])[0])//900
        valid = (offset<len(y))&np.isfinite(y[offset.clip(0,len(y)-1)])
        x,_,_,_,_ = features(archive,issues.ravel()[valid],targets.ravel()[valid],delay)
        values.append(x)
        labels.append(y[offset[valid]])
        annual[str(year)] = {"quarters":int(valid.sum()),"latest_label_end_utc":int(targets.ravel()[valid].max()+900)}
    return pd.concat(values,ignore_index=True),np.concatenate(labels),annual


class Inputs:
    def __init__(self,a):
        self.site = load_sites(a.data,"skippd",weather_dir=a.weather,regional=a.regional)[0]
        self.upstream = ForecastInputs(self.site,FluxArchive(a.flux),HourlyFlux(a.hourly),a.previous,a.incumbent)
        self.archive = Archive(a.guidance)
        self.calibrated = a.calibrated

    def make(self,split,mode,history,delay):
        meta,old_x,old_refs = self.upstream.corrected(split,mode,history)
        old = incumbent(self.calibrated,old_x,old_refs)
        issue = meta.issue_utc.to_numpy()
        direct,latest,cycle,span,count = features(self.archive,issue,meta.target_start_utc.to_numpy(),delay)
        combined = pd.concat([direct,old_x.add_prefix("prior_")],axis=1)
        combined["previous_power"] = old
        wx = np.clip(old_x.hourly_flux_ratio.to_numpy(),.04,1.2)
        difference = np.where(np.isfinite(direct.mos_cover)&np.isfinite(wx),
                              .45*old_x.clear.to_numpy()*(direct.sky_transmission.to_numpy()-wx),0.)
        combined["station_cloud_adjustment"] = difference
        refs = pd.DataFrame(dict(station_physics=direct.physics.to_numpy(),previous_hourly=old,
                                  cloud_adjust=np.clip(old+difference,-.02,1.1)))
        meta["station_latest_cycle_utc"] = pd.to_datetime(latest,unit="s",utc=True).where(latest>=0)
        meta["station_target_cycle_utc"] = pd.to_datetime(cycle,unit="s",utc=True).where(cycle>=0)
        meta["station_bracket_hours"] = span
        meta["station_target_channels"] = count
        return meta,direct,combined,refs


def signature(a):
    # This verifier checks every predecessor weight plus the 2017, 2018 and 2019 meter files.
    hashes = roof_model.signature(a)
    hashes["registration"] = hashes.pop("roof_registration")
    for p in (a.guidance/"inventory.json",a.guidance/"source.json",a.guidance/"station_guidance.npz",
              Path(mos.__file__),Path(mos_fetch.__file__),Path(__file__)):
        hashes[p.name] = file_hash(p)
    return hashes


def run(a):
    signed = signature(a)
    inp = Inputs(a)
    path = a.output/"skippd_2019/d1"
    path.mkdir(parents=True,exist_ok=True)
    freeze,table = path/"frozen.json",path/"validation_candidates.csv"
    if a.phase=="fit":
        if freeze.exists():
            raise FileExistsError(freeze)
        history = inp.upstream.history(["train","val"])
        tr,dx,cx,refs = inp.make("train","train",history,6)
        vm,vd,vc,vr = inp.make("val","score",history,6)
        past,py,counts = older_samples(inp.archive,a.data,6)
        use = tr.step<=96
        both = pd.concat([past,dx.loc[use]],ignore_index=True)
        y = np.concatenate([py,tr.loc[use,"truth"]])
        counts["2019"] = {"quarters":int(use.sum()),"latest_label_end_utc":int(tr.loc[use,"target_start_utc"].max()+900)}
        if max(v["latest_label_end_utc"] for v in counts.values())>int(vm.issue_utc.min()):
            raise ValueError("Post-training meter in direct fit")
        models = {}
        pred = vr.copy()
        for key,train_x,train_y,base,valid_x,reg in (
            ("multi_station_tree",both,y,"station_physics",vd,HistGradientBoostingRegressor(max_iter=230,
                max_leaf_nodes=23,min_samples_leaf=42,max_bins=127,learning_rate=.055,l2_regularization=5.,
                early_stopping=False,random_state=114)),
            ("multi_station_cat",both,y,"station_physics",vd,CatBoostRegressor(iterations=500,depth=7,
                learning_rate=.055,l2_leaf_reg=7,random_seed=114,thread_count=a.threads,verbose=False,allow_writing_files=False)),
            ("station_residual",cx.loc[use],tr.loc[use,"truth"].to_numpy(),"previous_hourly",vc,
              CatBoostRegressor(iterations=360,depth=6,learning_rate=.05,l2_leaf_reg=7,random_seed=114,
                                thread_count=a.threads,verbose=False,allow_writing_files=False))):
            ref = train_x.physics.to_numpy() if base=="station_physics" else refs.loc[use,base].to_numpy()
            reg.fit(train_x,train_y-ref)
            models[key] = {"regressor":reg,"reference":base,"columns":list(train_x.columns)}
            pred[key] = model_prediction(models[key],valid_x,vr)
        ranking = select(vm,pred)
        chosen = ranking[0]
        hashes = {}
        for key in chosen["weights"]:
            if key in models:
                file = path/(key+".joblib")
                joblib.dump(models[key],file,compress=2)
                hashes[file.name] = file_hash(file)
        pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in ranking]).to_csv(table,index=False)
        save_json(freeze,{**chosen,"inputs":signed,"models":hashes,"validation_sha256":file_hash(table),
                          "historical_observations":counts})
        print("validation",chosen,counts,flush=True)
        return
    cfg = json.loads(freeze.read_text())
    if (signed!=cfg["inputs"] or file_hash(table)!=cfg["validation_sha256"] or
            any(file_hash(path/k)!=v for k,v in cfg["models"].items())):
        raise ValueError("MOS fitted model differs from validation freeze")
    delay = 12 if a.phase=="delay" else 6
    meta,_,combined,refs = inp.make("test","export",inp.upstream.history(["train","val","test"]),delay)
    y = incumbent(path,combined,refs)
    previous = pd.read_csv(a.calibrated/"test_predictions.csv.gz")
    for key in ("issue_utc","target_start_utc"):
        np.testing.assert_array_equal(utc_seconds(pd.to_datetime(previous[key],utc=True,format="mixed")),meta[key])
    np.testing.assert_array_equal(previous.step,meta.step)
    np.testing.assert_allclose(previous.prediction,refs.previous_hourly*30.,rtol=0,atol=2e-5)
    root = a.output/"delay12" if a.phase=="delay" else a.output
    dest = root/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    save_predictions(dest/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    first = meta.step<=96
    save_json(dest/"test.json",{**Scoring(meta[first]).metrics(y[first]),"selection_sha256":file_hash(freeze)})
    checked = audit(root,a.data,"skippd",1,"d1")
    df = pd.read_csv(dest/"test_predictions.csv.gz")
    conv = lambda k:pd.to_datetime(df[k],format="mixed",utc=True)
    issue,last,target = (conv(k) for k in ("issue_utc","station_latest_cycle_utc","station_target_cycle_utc"))
    hours = ((issue-last).dt.total_seconds()/3600.)
    if ((hours<delay).any() or (target>last).any() or (df.station_bracket_hours>3).any() or
            (conv("bias_history_end_utc")>issue).any() or (conv("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>issue).any()):
        raise ValueError("MOS or previous inputs exceeded origin")
    measured = df.scored & df.observed.notna()
    observed_target = df.loc[measured,"station_target_channels"]
    save_json(dest/"mos_audit.json",{"previous_reproduced":True,"delay_hours":delay,"minimum_cycle_age_hours":float(hours.min()),
        "maximum_bracket_hours":int(df.station_bracket_hours.max()),"scored_meter_points":int(measured.sum()),
        "scored_quarters_with_station_forecast":int((observed_target>0).sum()),
        "mean_active_station_model_pairs":float(observed_target.mean()),"forecast_rows":len(df)})
    print("test",delay,checked,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance","registration","output"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--phase",required=True,choices=("fit","test","delay"))
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
