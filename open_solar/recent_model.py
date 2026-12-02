"""Use forecast-to-forecast HRRR radiation revisions available at the local Stanford deadline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from catboost import CatBoostRegressor
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import flux_model, hourly_flux, recent_flux, stanford_hourly
from .audit import audit
from .data import load_sites,sun_position
from .flux_model import FluxArchive,incumbent
from .hourly_flux import HourlyFlux
from .recent_flux import HOUR,ShortFlux
from .run import Scoring,file_hash,fingerprint,model_prediction,save_json,save_predictions
from .stanford_hourly import ForecastInputs,select


def signature(args):
    args.dataset="skippd"
    original=fingerprint(args,1)
    roots=(args.incumbent,args.previous,args.calibrated)
    first,coarse,hourly=[json.loads((root/"frozen.json").read_text()) for root in roots]
    for root,models in zip(roots,(first["model_digests"],coarse["models"],hourly["models"])):
        if any(file_hash(root/k)!=v for k,v in models.items()):
            raise ValueError("Earlier Stanford estimator changed")
    weather={"coarse_flux":file_hash(args.flux),"hourly_flux":file_hash(args.hourly),
        "previous_flux":file_hash(args.previous/"frozen.json"),"model_code":file_hash(Path(stanford_hourly.__file__)),
        "hourly_archive_code":file_hash(Path(hourly_flux.__file__))}
    if (first["fingerprints"]!=original or coarse["inputs"]["frozen.json"]!=file_hash(args.incumbent/"frozen.json") or
        coarse["inputs"]["flux_model.py"]!=file_hash(Path(flux_model.__file__)) or
        any(coarse["inputs"].get(k)!=h for k,h in original.items()) or
        any(hourly["inputs"].get(k)!=h for k,h in {**original,**weather}.items())):
        raise ValueError("Original Stanford input chain differs")
    return {**original,**weather,"calibrated_freeze":file_hash(args.calibrated/"frozen.json"),
        "recent_registration":file_hash(args.registration),
        **{p.name:file_hash(p) for p in (args.recent,Path(__file__),Path(recent_flux.__file__))}}


class Revisions:
    def __init__(self,args):
        self.site=load_sites(args.data,"skippd",weather_dir=args.weather,regional=args.regional)[0]
        self.long=HourlyFlux(args.hourly)
        self.base=ForecastInputs(self.site,FluxArchive(args.flux),self.long,args.previous,args.incumbent)
        self.old=args.calibrated
        self.short=ShortFlux(args.recent)

    def build(self,split,mode,history,delay):
        meta,x,refs=self.base.corrected(split,mode,history)
        old=incumbent(self.old,x,refs)
        t=meta.target_start_utc.to_numpy()+450
        i=meta.issue_utc.to_numpy()
        values,cycle,direct,valid,extra=self.short.lookup(i,t,delay)
        effective=np.where(valid>=0,valid,t)
        previous,previous_cycle=self.long.lookup(i,effective)
        available=(cycle>=0)&(previous_cycle>=0)
        dates,reverse=np.unique(effective,return_inverse=True)
        angles=sun_position(pd.to_datetime(dates,unit="s",utc=True),0,37.427,-122.174)[2][reverse]
        denom=np.maximum(60.,1080.*np.maximum(angles,0.)**1.12)
        correction=np.clip((values-previous)/denom[:,None],-.9,.9)
        reliable=available & (angles>.07)
        change=np.where(reliable,correction[:,1],0.)
        clear=x.clear.to_numpy()
        decay=np.exp(-extra/2.5)
        update=clear*change
        refs["previous_hourly"]=old
        refs["direct_revision"]=np.clip(old+np.where(direct,update,0.),-.02,1.1)
        refs["decaying_revision"]=np.clip(old+decay*update,-.02,1.1)
        new={"rev_direct":direct,"rev_available":reliable,"rev_delta":change,"rev_decay":decay,
             "rev_extra_hours":extra,"rev_clear_update":update,"rev_decayed_update":update*decay,
             "rev_gated_update":np.where(direct,update,0.),"rev_old":old,"rev_sun":clear,
             "rev_east":x.sun_east,"rev_local_solar":clear*x.sun_east,"rev_wx_base":x.hourly_flux_ratio,
             "rev_difference_site":correction[:,0],"rev_difference_sd":correction[:,2],
             "rev_abs_site":values[:,0],"rev_abs_regional":values[:,1],"rev_spread":values[:,2]}
        meta["short_cycle_utc"]=pd.to_datetime(cycle,unit="s",utc=True).where(cycle>=0)
        meta["short_flux_valid_utc"]=pd.to_datetime(valid,unit="s",utc=True).where(valid>=0)
        meta["short_00z_comparison_cycle_utc"]=pd.to_datetime(previous_cycle,unit="s",utc=True).where(available)
        meta["short_target_direct"]=direct
        meta["short_revision_available"]=reliable
        meta["short_cycle_delay_hours"]=delay
        return meta,pd.concat([x,pd.DataFrame(new,index=x.index,dtype=np.float32)],axis=1),refs


def gated(model,x,refs):
    return np.where(x.rev_available.to_numpy().astype(bool),model_prediction(model,x,refs),refs.previous_hourly)


def run(args):
    signed=signature(args)
    inp=Revisions(args)
    folder=args.output/"skippd_2019/d1"
    folder.mkdir(parents=True,exist_ok=True)
    freeze,table=folder/"frozen.json",folder/"validation_candidates.csv"
    if args.phase=="fit":
        if freeze.exists():
            raise FileExistsError(freeze)
        history=inp.base.history(["train","val"])
        train,x,r=inp.build("train","train",history,4)
        vm,vx,vr=inp.build("val","score",history,4)
        pred=vr[["previous_hourly","direct_revision","decaying_revision"]].copy()
        use=x.rev_available.to_numpy().astype(bool)
        if use.sum()<500:
            raise ValueError("Too little complete short-cycle weather in training period")
        cols=[k for k in x if k.startswith("rev_")]
        weights=np.where(train.step<=96,1.,.18)[use]
        models={}
        for key,reg,features in (
            ("revision_ridge",make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=150.)),cols),
            ("revision_tree",HistGradientBoostingRegressor(max_iter=190,max_leaf_nodes=15,min_samples_leaf=55,
                max_bins=127,learning_rate=.045,l2_regularization=6.,early_stopping=False,random_state=114),list(x)),
            ("revision_cat",CatBoostRegressor(iterations=380,depth=6,learning_rate=.045,random_seed=114,
                l2_leaf_reg=7,allow_writing_files=False,verbose=False,thread_count=args.threads),list(x))):
            kw={"ridge__sample_weight" if key=="revision_ridge" else "sample_weight":weights}
            reg.fit(x.loc[use,features],(train.truth-r.previous_hourly).to_numpy()[use],**kw)
            models[key]={"regressor":reg,"columns":features,"reference":"previous_hourly"}
            pred[key]=gated(models[key],vx,vr)
        options=select(vm,pred)
        best,hashes=options[0],{}
        for k in best["weights"]:
            if k in models:
                f=folder/(k+".joblib")
                joblib.dump(models[k],f,compress=2)
                hashes[f.name]=file_hash(f)
        pd.DataFrame([{k:v for k,v in row.items() if k!="weights"} for row in options]).to_csv(table,index=False)
        save_json(freeze,{**best,"models":hashes,"inputs":signed,"validation_sha256":file_hash(table),
                         "training_rows_with_revision":int(use.sum())})
        print("validation",best,flush=True)
        return
    saved=json.loads(freeze.read_text())
    if (saved["inputs"]!=signed or saved["validation_sha256"]!=file_hash(table) or
        any(file_hash(folder/k)!=v for k,v in saved["models"].items())):
        raise ValueError("Changed model or original revision files")
    delay=4 if args.phase=="test" else 6
    meta,x,refs=inp.build("test","export",inp.base.history(["train","val","test"]),delay)
    y=np.zeros(len(meta))
    for k,w in saved["weights"].items():
        v=refs[k] if k in refs else gated(joblib.load(folder/(k+".joblib")),x,refs)
        y+=w*np.asarray(v)
    old=pd.read_csv(args.calibrated/"test_predictions.csv.gz")
    for k in ("issue_utc","target_start_utc"):
        if not np.array_equal(pd.DatetimeIndex(pd.to_datetime(old[k],utc=True)).as_unit("s").asi8,meta[k]):
            raise ValueError("Earlier forecast times do not match")
    if not np.array_equal(meta.step,old.step):
        raise ValueError("Earlier leads differ")
    np.testing.assert_allclose(refs.previous_hourly*30.,old.prediction,atol=2e-5,rtol=0)
    root=args.output/("delay6" if delay==6 else "")
    dest=root/"skippd_2019/d1"
    dest.mkdir(parents=True,exist_ok=True)
    score=meta.step<=96
    save_predictions(dest/"test_predictions.csv.gz",meta,y,inp.site,"d1")
    save_json(dest/"test.json",{**Scoring(meta[score]).metrics(y[score]),"selection_sha256":file_hash(freeze)})
    measured=audit(root,args.data,"skippd",1,"d1")
    df=pd.read_csv(dest/"test_predictions.csv.gz")
    convert=lambda k:pd.to_datetime(df[k],utc=True,format="mixed")
    issue,target,cycle,valid,earlier=(convert(k) for k in ("issue_utc","target_start_utc","short_cycle_utc",
        "short_flux_valid_utc","short_00z_comparison_cycle_utc"))
    midpoint=target+pd.Timedelta(seconds=450)
    recorded=cycle.notna()
    if (not recorded.equals(valid.notna()) or (cycle+pd.Timedelta(hours=delay)>issue).any() or
        (earlier+pd.Timedelta(hours=4)>issue).any() or (valid>midpoint).any() or
        ((valid-cycle)>pd.Timedelta(hours=18)).any() or ((valid-cycle)<pd.Timedelta(hours=9)).any() or
        (df.short_target_direct & (midpoint!=valid)).any() or
        (df.short_revision_available & (~recorded|earlier.isna())).any() or not df.short_cycle_delay_hours.eq(delay).all() or
        (convert("bias_history_end_utc")>issue).any() or (convert("hourly_radiation_cycle_utc")+pd.Timedelta(hours=4)>issue).any()):
        raise ValueError("HRRR short revision or historical power failed its issue-time check")
    test=df.scored & df.observed.notna()
    save_json(dest/"revision_audit.json",{"previous_reproduced":True,"delay_hours":delay,"scored_observations":int(test.sum()),
        "direct_short_cycle_points":int((test&df.short_target_direct).sum()),"usable_revision_points":int((test&df.short_revision_available).sum()),
        "minimum_short_cycle_age_hours":float(((issue-cycle).dt.total_seconds()/HOUR).min()) if recorded.any() else None})
    print("test",delay,measured["rmse_accuracy"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase",choices=["fit","test","delay"],required=True)
    for k in ("data","weather","regional","flux","hourly","incumbent","previous","calibrated","recent","registration","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--threads",type=int,default=3)
    args=parser.parse_args()
    with threadpool_limits(limits=args.threads):
        run(args)
