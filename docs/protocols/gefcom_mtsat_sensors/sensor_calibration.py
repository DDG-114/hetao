"""Frozen pooled and spacecraft-specific MTSAT scene normalization for GEFCom."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import civil_weather_model
from .features import product, windows
from .gefcom_ir4_inputs import BandArchive
from .run import Scoring, choose, combine, file_hash, model_prediction, save_json
from .satellite import LAT, LON

CANDIDATES = ("prior_canberra","satellite_pooled","satellite_sensor")
COLUMNS = ("ir1_kelvin","ir4_kelvin","ir4_minus_ir1_kelvin","visible_brightness")


def read(path):
    return json.loads(path.read_text())


class SpacecraftArchive:
    def __init__(self, args, cloud):
        self.register=read(args.sensor_registration)
        self.sensor_intervals=[tuple(pd.Timestamp(x).timestamp() for x in row) for row in self.register["sensor_intervals_utc"]]
        self.bins=np.asarray(self.register["scene_sun_sine_bin_edges"])
        self.quantiles=np.asarray(self.register["rank_quantiles"])
        self.minimum=self.register["minimum_unique_scenes_per_bin"]
        self.lag=self.register["lag"]
        if tuple(self.register["calibration_inputs"]) != COLUMNS:
            raise ValueError("Radiometric inputs differ from preregistration")
        if self.lag["fixed_cfs_hours"]!=args.delay_hours or self.lag["fixed_canberra_taf_minutes"]!=60:
            raise ValueError("CFS or airport forecast clock differs from preregistration")
        self.bands={
            "ir4":BandArchive(args.sensor_ir4,args.sensor_ir4_manifest,cloud,"IR4"),
            "vis":BandArchive(args.sensor_vis,args.sensor_vis_manifest,cloud,"VIS"),
        }
        checks={kind:args.sensor_proofs/name for kind,name in (
            ("boundary","native_compare_edges.json"),("raw_comparison","native_compare.json"),("cached_coverage","backup_coverage_exact.json"))}
        for kind,path in checks.items():
            if file_hash(path)!=self.register["native_checks"][kind+"_sha256"]:
                raise ValueError("Native sensor proof differs from preregistration")
        self.previous=args.sensor_incumbent
        self.freeze=read(self.previous/"selection.json")
        if len(self.freeze)!=45:
            raise ValueError("Canberra incumbent must contain all 45 frozen case models")
        self.signed={"sensor_registration":file_hash(args.sensor_registration),
                     "sensor_calibration_code":file_hash(Path(__file__)),
                     "sensor_previous_selection":file_hash(self.previous/"selection.json"),
                     "sensor_ir4_archive":self.bands["ir4"].hash,"sensor_visible_archive":self.bands["vis"].hash,
                     "sensor_ir4_manifest":file_hash(args.sensor_ir4_manifest),"sensor_visible_manifest":file_hash(args.sensor_vis_manifest),
                     **{"sensor_proof_"+kind:file_hash(path) for kind,path in checks.items()}}

    def labels(self, stamps):
        out=np.where(stamps>=0,2,-1).astype(np.int8)
        for begin,end in self.sensor_intervals:
            out[(stamps>=begin)&(stamps<end)]=1
        return out

    def context(self, incumbent, coordinates, delay):
        return CalibrationInputs(incumbent,self,coordinates,delay)

    def previous_configuration(self, zone, rel):
        root=self.previous/zone/rel
        cfg=read(root/"frozen.json")
        if (self.freeze[str(Path(zone)/rel/"frozen.json")]!=file_hash(root/"frozen.json")
                or cfg["validation_sha256"]!=file_hash(root/"validation_candidates.csv")
                or any(file_hash(root/f)!=h for f,h in cfg["models"].items())):
            raise ValueError("Canberra incumbent differs from its validation freeze")
        return root,cfg

    def mappings(self, coordinate, cutoff):
        main=self.lag["main_minutes_after_completion"]+self.lag["conservative_scan_completion_minutes"]
        ir4,vis=self.bands["ir4"],self.bands["vis"]
        la,lo=coordinate
        y1,x1=(int(np.argmin(abs(LAT-la))),int(np.argmin(abs(LON-lo))))
        ir1_grid=ir4.reference.raw[ir4.source_rows,y1,x1]
        ir1=np.where(ir1_grid==255,np.nan,300-ir1_grid.astype(float)*100/254)
        rays={}
        for name,archive in self.bands.items():
            y,x=(int(np.argmin(abs(archive.latitude-la))),int(np.argmin(abs(archive.longitude-lo))))
            values=archive.sample(np.arange(len(archive.epochs)),x,y)
            rays[name]=(values,archive)
        values=(ir1,rays["ir4"][0],rays["ir4"][0]-ir1,rays["vis"][0])
        sources=(ir4,ir4,ir4,vis)
        result={}
        for field,data,archive in zip(COLUMNS,values,sources):
            available=(archive.epochs+main*60<=cutoff)&np.isfinite(data)
            groups=np.digitize(archive.sun,self.bins)
            labels=self.labels(archive.epochs)
            def q(mask):
                n=int(mask.sum())
                return {"n":n,"knots":np.quantile(data[mask],self.quantiles).tolist() if n>=self.minimum else []}
            per_bin={}
            for i in range(len(self.bins)+1):
                usable=available&(groups==i)
                per_bin[str(i)]={"pooled":q(usable),"1":q(usable&(labels==1)),"2":q(usable&(labels==2))}
            result[field]={"pooled_all":q(available),"bins":per_bin,
                           "latest_nominal_scene":int(archive.epochs[available].max()) if available.any() else -1}
        return result


class CalibrationInputs:
    def __init__(self, prior, imagery, coordinate, delay):
        self.prior,self.imagery,self.coordinate,self.delay=prior,imagery,coordinate,delay
        self.base=prior.base

    def build(self, task_name,split,mode):
        m,x,r=self.prior.build(task_name,split,mode)
        origins,targets,_=windows(self.base.s,task_name,split,mode)
        issue=self.base.unix[origins]
        target=self.base.unix[targets]+1800
        pad=self.imagery.lag["conservative_scan_completion_minutes"]
        out={}
        for name,archive in self.imagery.bands.items():
            fields,scan,past=archive.features(issue,target,self.coordinate,self.delay+pad,task_name=="d1")
            sun=fields["band_scan_sun"]
            m[f"sensor_{name}_scene_utc"]=pd.to_datetime(scan,unit="s",utc=True).where(scan>=0)
            m[f"sensor_{name}_previous_utc"]=pd.to_datetime(past,unit="s",utc=True).where(past>=0)
            m[f"sensor_{name}_spacecraft"]=self.imagery.labels(scan)
            out[f"sensor_{name}_scene_sun"]=sun
            for field,series in fields.items():
                suffix=name+"_"+field.removeprefix("band_")
                if suffix in self.imagery.register["retained_satellite_features"]:
                    out["sensor_"+suffix]=series
        return m,pd.concat([x,pd.DataFrame(out,index=x.index,dtype=np.float32)],axis=1),r


def ranks(meta,x,fit,archive,segmented):
    columns={
        "ir1_kelvin":x.sensor_ir4_kelvin-x.sensor_ir4_minus_ir1_kelvin,
        "ir4_kelvin":x.sensor_ir4_kelvin,
        "ir4_minus_ir1_kelvin":x.sensor_ir4_minus_ir1_kelvin,
        "visible_brightness":x.sensor_vis_visible_brightness,
    }
    values={}
    bins={k:np.digitize(x[f"sensor_{k}_scene_sun"],archive.bins) for k in ("ir4","vis")}
    for field,source in columns.items():
        row=np.full(len(meta),np.nan,np.float32)
        kind="vis" if field=="visible_brightness" else "ir4"
        group=bins[kind]
        label=meta[f"sensor_{kind}_spacecraft"].to_numpy()
        data=source.to_numpy()
        for zone,mapping in fit.items():
            selected=(meta.zone.to_numpy()==int(zone))&np.isfinite(data)
            rec=mapping[field]
            for i,known in rec["bins"].items():
                for number in (1,2):
                    use=selected&(group==int(i))&(label==number)
                    if not use.any():
                        continue
                    expected=known[str(number)]["knots"] if segmented else ()
                    knots=expected or known["pooled"]["knots"] or rec["pooled_all"]["knots"]
                    if not len(knots):
                        continue
                    uniq,indices,counts=np.unique(knots,return_index=True,return_counts=True)
                    percent=np.add.reduceat(archive.quantiles,indices)/counts
                    row[use]=np.interp(data[use],uniq,percent,left=0.0,right=1.0)
        values["sensor_rank_"+field]=row
    out=pd.DataFrame(values,index=x.index,dtype=np.float32)
    return pd.concat([x,out],axis=1)


def outputs(prior,folder,models,meta,x,refs,mapping,archive):
    baseline=civil_weather_model.ensemble(*prior,x,refs)
    support=(np.isfinite(x.sensor_ir4_kelvin.to_numpy())|np.isfinite(x.sensor_vis_visible_brightness.to_numpy()))
    result={CANDIDATES[0]:baseline}
    for key,split in zip(CANDIDATES[1:],(False,True)):
        learner=models[key] if models else joblib.load(folder/(key+".joblib"))
        forecast=model_prediction(learner,ranks(meta,x,mapping,archive,split),refs)
        result[key]=np.where(support,forecast,baseline)
    return pd.DataFrame(result,index=x.index)


def fit(folder, sources, name, references, signatures, camera, prior):
    train,x,r=combine(sources,name,"train","train")
    val,vx,vr=combine(sources,name,"val","score")
    first,stop=product(sources[0].base.s,name)[1:]
    weights=np.where(train.step.between(first+1,stop),1.,.18)
    cut=sources[0].base.unix[sources[0].base.s.cuts[0]]
    if train.target_start_utc.max()+3600>cut:
        raise ValueError("Satellite training targets crossed the original cutoff")
    params=joblib.load(prior[0]/"taf_at_station.joblib")
    common=params["columns"]
    raw=["sensor_"+k for k in camera.register["retained_satellite_features"]]
    calibrated=["sensor_rank_"+k for k in COLUMNS]
    models,hashes={},{}
    mapping={str(item.base.s.zone):camera.mappings(item.coordinate,cut) for item in sources}
    references(x,r)
    references(vx,vr)
    for key,split in zip(CANDIDATES[1:],(False,True)):
        cols=common+raw+calibrated
        xx=ranks(train,x,mapping,camera,split)
        learner=HistGradientBoostingRegressor(**params["regressor"].get_params())
        learner.fit(xx[cols],train.truth-r.incumbent_cfs,sample_weight=weights)
        model={"columns":cols,"regressor":learner,"reference":"incumbent_cfs"}
        models[key]=model
        target=folder/(key+".joblib")
        joblib.dump(model,target,compress=2)
        hashes[target.name]=file_hash(target)
    vmask=val.issue_utc.ge(cut)&val.step.between(first+1,stop)
    values=outputs(prior,folder,models,val,vx,vr,mapping,camera)
    ranked=choose(values[vmask],Scoring(val[vmask]),name)
    calibration=folder/"radiometric_calibration.json"
    save_json(calibration,{"cutoff_utc":int(cut),"calibration":mapping})
    table=folder/"validation_candidates.csv"
    pd.DataFrame([{k:v for k,v in option.items() if k!="weights"} for option in ranked]).to_csv(table,index=False)
    save_json(folder/"frozen.json",{**ranked[0],"models":hashes,"inputs":signatures,"train_until_utc":int(cut),
              "validation_rows":int(vmask.sum()),"validation_sha256":file_hash(table),
              "radiometric_calibration_sha256":file_hash(calibration)})
    print(folder,ranked[0]["candidate"],flush=True)


def predict(folder, config, prior, meta,x,refs,camera,old_export,capacity):
    fitted=folder/"radiometric_calibration.json"
    if file_hash(fitted)!=config["radiometric_calibration_sha256"]:
        raise ValueError("Spacecraft quantile curves changed after the validation freeze")
    d=read(fitted)
    model=outputs(prior,folder,None,meta,x,refs,d["calibration"],camera)
    prior_values=pd.read_csv(old_export,usecols=["prediction"]).prediction
    if not np.allclose(model.prior_canberra*capacity,prior_values,atol=5.01e-9,rtol=0):
        raise ValueError("Prior Canberra official forecast is not reproduced exactly")
    meta["canberra_frozen_prediction"]=model.prior_canberra
    meta["proxy_prediction"]=model.satellite_pooled
    meta["point_prediction"]=model.satellite_sensor
    result=sum(float(weight)*model[key].to_numpy() for key,weight in config["weights"].items())
    return result


def verify(frame, issue,camera,delay):
    minimum=delay+camera.lag["conservative_scan_completion_minutes"]
    scored=frame.scored&frame.observed.notna()
    out={"verified_completion_buffer_minutes":camera.lag["conservative_scan_completion_minutes"],
         "lag_minutes_after_completion":delay}
    for name in camera.bands:
        col=f"sensor_{name}_scene_utc"
        scene=pd.to_datetime(frame[col],format="mixed",utc=True)
        prior=pd.to_datetime(frame[f"sensor_{name}_previous_utc"],format="mixed",utc=True)
        if ((scene+pd.Timedelta(minutes=minimum)>issue).any()
                or (prior+pd.Timedelta(minutes=minimum+60)>issue).any() or (prior>=scene).any()):
            raise ValueError("Satellite feature outran verified native completion and publication policy")
        finite=scene.notna()
        epoch=np.where(finite,scene.astype("datetime64[s, UTC]").astype("int64"),-1)
        source=camera.labels(epoch)
        if not np.array_equal(source,frame[f"sensor_{name}_spacecraft"]):
            raise ValueError("Satellite label doesn't match the actual input acquisition")
        out[f"{name}_eligible_scored"]=int((scored&finite).sum())
        out[f"{name}_1r_scored"]=int((scored&(source==1)).sum())
    return out
