"""Weather-conditioned forecast bounds learned and calibrated entirely on older Stanford seasons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import mos_model
from .audit import audit
from .data import utc_seconds
from .mos_model import Inputs, TZ, features
from .multiyear import measured_year
from .run import Scoring, file_hash, save_json, save_predictions
from .stanford_hourly import select


LEVELS = (25,50,65,80)


def regime(x):
    cover = x[["NAM_cover","GFS_cover","NBS_cover"]].to_numpy()
    sky = np.zeros(len(x),np.int8)
    sky[(cover>=.70).sum(axis=1)>=2] = 1
    sky[(cover<=.25).sum(axis=1)>=2] = -1
    return sky


def common_columns(x):
    return [c for c in x if c.startswith(("NAM_","GFS_","solar_")) or c=="roof_amplitude" or
            (c.startswith("day_") and ("NAM_" in c or "GFS_" in c))]


def historical(archive,source):
    fields,powers,times=[],[],[]
    for year in (2017,2018):
        y = measured_year(source/f"skippd/raw_pv/{year}_pv_raw.csv",year)
        clock = pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="15min",inclusive="left",tz=TZ)
        # Build the original local midnight issue grid, one quarter before the first target.
        midnight = utc_seconds(clock[(clock.hour==0)&(clock.minute==0)])
        start = midnight[:,None]+np.arange(96)[None,:]*900
        issue = np.broadcast_to(midnight[:,None]-900,start.shape)
        idx = (start.ravel()-utc_seconds(clock[:1])[0])//900
        ok = (idx<len(y))&np.isfinite(y[np.minimum(idx,len(y)-1)])
        x,_,_,_,_ = features(archive,issue.ravel()[ok],start.ravel()[ok],6)
        fields.append(x)
        powers.append(y[idx[ok]])
        times.append(start.ravel()[ok])
    return pd.concat(fields,ignore_index=True),np.concatenate(powers),np.concatenate(times)


def group(x):
    sun = np.digitize(x.solar_up.to_numpy(),[.05,.35,.65])
    return (regime(x)+1)*4+sun


def train(source,archive):
    x,y,when = historical(archive,source)
    start = int(pd.Timestamp("2018-01-01",tz=TZ).timestamp())
    cutoff = start+int(365*86400*.60)
    fit = when+900<=cutoff
    calibrate = when>=cutoff
    cols = common_columns(x)
    fitted = {"columns":cols,"models":{},"shifts":{}}
    cal = x.loc[calibrate]
    cal_group, actual = group(cal),y[calibrate]
    rows=[]
    for level in LEVELS:
        q=level/100.
        model=HistGradientBoostingRegressor(loss="quantile",quantile=q,max_leaf_nodes=20,max_iter=185,
            min_samples_leaf=42,max_bins=127,l2_regularization=5.,learning_rate=.06,
            early_stopping=False,random_state=114)
        model.fit(x.loc[fit,cols],y[fit]-x.loc[fit,"roof_amplitude"].to_numpy())
        before=model.predict(cal[cols])+cal.roof_amplitude.to_numpy()
        residual=actual-before
        adjustments={}
        for cell in range(12):
            subset=(cal_group==cell)
            if subset.sum()>=64:
                shift=float(np.quantile(residual[subset],q))
            else:
                similar=(cal_group%4==cell%4)
                shift=float(np.quantile(residual[similar],q)) if similar.any() else 0.
            adjustments[cell]=shift
            if subset.any():
                rows.append(dict(quantile=level,cloud_solar_group=cell,n=int(subset.sum()),shift=shift,
                    observed_coverage_before=float(np.mean(residual[subset]<=0)),
                    observed_coverage_after=float(np.mean(residual[subset]<=shift))))
        fitted["models"][level],fitted["shifts"][level]=model,adjustments
    audit_info={"fitted_quarters":int(fit.sum()),"calibration_quarters":int(calibrate.sum()),
        "fit_last_interval_end_utc":int(when[fit].max()+900),"calibration_first_interval_start_utc":int(when[calibrate].min()),
        "calibration_last_interval_end_utc":int(when[calibrate].max()+900)}
    return fitted,pd.DataFrame(rows),audit_info


def predict(model,x,old):
    cells=group(x)
    bins=regime(x)
    q=[]
    for k in LEVELS:
        initial=model["models"][k].predict(x[model["columns"]])+x.roof_amplitude.to_numpy()
        correction=np.asarray([model["shifts"][k][i] for i in range(12)])
        q.append(initial+correction[cells])
    lower,median,first,second=np.sort(np.stack(q),axis=0)
    sunlight=x.solar_up.to_numpy()>.05
    dark=(bins==1)&sunlight
    clear=(bins==-1)&sunlight
    estimates={"previous_hourly":old}
    for label,bound in (("65",first),("80",second)):
        lower_cloud=dark&(old>bound)
        adjust_cloud=np.where(lower_cloud,np.minimum(old,median),old)
        estimates["cloud_"+label]=np.clip(adjust_cloud,-.02,1.1)
        estimates["cloud_clear_"+label]=np.clip(np.where(clear&(old<lower),np.maximum(old,median),adjust_cloud),-.02,1.1)
    return pd.DataFrame(estimates),bins


def run(a):
    signed=mos_model.signature(a)
    signed.update(bounds_method=file_hash(Path(__file__)),guidance_method=file_hash(Path(mos_model.__file__)))
    inp=Inputs(a)
    path=a.output/"skippd_2019/d1"
    path.mkdir(parents=True,exist_ok=True)
    freeze=path/"frozen.json"
    estimator=path/"historical_quantiles.joblib"
    reliability=path/"historical_calibration.csv"
    table=path/"validation_candidates.csv"
    if a.phase=="fit":
        if freeze.exists(): raise FileExistsError(freeze)
        model,cal,info=train(a.data,inp.archive)
        vm,x,_,refs=inp.make("val","score",inp.upstream.history(["train","val"]),6)
        if info["calibration_last_interval_end_utc"]>vm.issue_utc.min(): raise ValueError("Historical labels after validation issue")
        values,_=predict(model,x,refs.previous_hourly.to_numpy())
        ranking=select(vm,values)
        chosen=ranking[0]
        cal.to_csv(reliability,index=False)
        joblib.dump(model,estimator,compress=2)
        pd.DataFrame([{k:v for k,v in r.items() if k!="weights"} for r in ranking]).to_csv(table,index=False)
        save_json(freeze,{**chosen,"inputs":signed,"models":{estimator.name:file_hash(estimator)},
            "validation_sha256":file_hash(table),"calibration_sha256":file_hash(reliability),"historical_periods":info})
        print("validation",chosen,info,flush=True)
        return
    cfg=json.loads(freeze.read_text())
    if (cfg["inputs"]!=signed or cfg["models"].get(estimator.name)!=file_hash(estimator) or
            cfg["validation_sha256"]!=file_hash(table) or cfg["calibration_sha256"]!=file_hash(reliability)):
        raise ValueError("Cloud-conditioned quantiles differ from the frozen fit")
    delay=12 if a.phase=="delay" else 6
    meta,x,_,refs=inp.make("test","export",inp.upstream.history(["train","val","test"]),delay)
    values,bins=predict(joblib.load(estimator),x,refs.previous_hourly.to_numpy())
    y=sum(w*values[k].to_numpy() for k,w in cfg["weights"].items())
    previous=pd.read_csv(a.calibrated/"test_predictions.csv.gz")
    for k in ("issue_utc","target_start_utc"):
        np.testing.assert_equal(utc_seconds(pd.to_datetime(previous[k],format="mixed",utc=True)),meta[k].to_numpy())
    np.testing.assert_array_equal(previous.step,meta.step)
    np.testing.assert_allclose(previous.prediction,refs.previous_hourly.to_numpy()*30.,atol=2e-5,rtol=0)
    meta["cloud_regime"]=bins
    meta["bounds_adjustment_kw"]=(y-refs.previous_hourly.to_numpy())*30.
    root=a.output/"delay12" if a.phase=="delay" else a.output
    dest=root/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    first=meta.step<=96
    save_predictions(dest/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    save_json(dest/"test.json",{**Scoring(meta[first]).metrics(y[first]),"selection_sha256":file_hash(freeze)})
    audited=audit(root,a.data,"skippd",1,"d1")
    df=pd.read_csv(dest/"test_predictions.csv.gz")
    stamp=lambda k:pd.to_datetime(df[k],format="mixed",utc=True)
    ix=stamp("issue_utc")
    age=(ix-stamp("station_latest_cycle_utc")).dt.total_seconds()/3600.
    active=df.scored&df.observed.notna()
    old_end=pd.Timestamp(cfg["historical_periods"]["calibration_last_interval_end_utc"],unit="s",tz="UTC")
    if ((age<delay).any() or (df.station_bracket_hours>3).any() or (stamp("bias_history_end_utc")>ix).any() or
            (stamp("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>ix).any() or old_end>ix.min()):
        raise ValueError("Weather or historical quantiles unavailable at issue")
    save_json(dest/"bounds_audit.json",{"previous_reproduced":True,"delay_hours":delay,"minimum_cycle_age_hours":float(age.min()),
        "maximum_bracket_hours":int(df.station_bracket_hours.max()),
        "adjusted_scored_quarters":int((active&(df.bounds_adjustment_kw.abs()>1e-6)).sum()),
        "scored_quarters_with_station_forecast":int((active&(df.station_target_channels>0)).sum()),
        "scored_meter_points":int(active.sum()),"historical_calibration_ends":old_end.isoformat()})
    print("test",delay,audited,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","guidance","registration","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--phase",required=True,choices=("fit","test","delay"))
    p.add_argument("--threads",type=int,default=3)
    a=p.parse_args()
    with threadpool_limits(limits=a.threads):
        run(a)
