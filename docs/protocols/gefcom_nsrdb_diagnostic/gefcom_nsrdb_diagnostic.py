"""Compare retroactively reconstructed radiation with signed GEFCom release curves on identical meter points."""
from __future__ import annotations

import argparse
from datetime import timezone, timedelta
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from open_solar.data import sun_position
from open_solar.panel import GEOMETRY, panel_irradiance

LOCATIONS = {1: (-35.275, 149.1136111111111), 2: (-35.39222222222222, 149.06694444444446),
             3: (-35.53333333333333, 149.15)}
CASES = (("utc", "4h", "UTC"), ("utc", "d1", "UTC"), ("local", "d1", "Australia/Sydney"))
PHYSICS = ("retrospective_ghi", "retrospective_three_components", "retrospective_geometry_calibration")
KEYS = ("zone", "target_start_utc")
OPERATIONS = "https://www.data.jma.go.jp/mscweb/en/operation/mtsat.html"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def read_meter(bundle, member):
    with bundle.open(member) as source:
        raw = pd.read_csv(source, usecols=["ZONEID", "TIMESTAMP", "POWER"])
    raw = raw.rename(columns={"ZONEID": "zone", "POWER": "power"})
    raw["target_start_utc"] = pd.to_datetime(raw.pop("TIMESTAMP"), format="%Y%m%d %H:%M", utc=True)-pd.Timedelta(hours=1)
    series = raw.set_index(list(KEYS)).power
    if series.index.has_duplicates:
        raise ValueError("Duplicate original GEFCom meter rows")
    return series


def hourly_features(directory):
    files = sorted(directory.glob("nsrdb_*.csv.gz"))
    if len(files) != 3:
        raise ValueError("Expected the complete 2012 to 2014 NSRDB extract")
    raw = []
    for path in files:
        meta = json.loads(path.with_name(path.name.replace(".csv.gz",".json")).read_text())
        if digest(path) != meta["output_sha256"]:
            raise ValueError("Wrong sliced NSRDB input")
        raw.append(pd.read_csv(path, parse_dates=["utc"]))
    source = pd.concat(raw, ignore_index=True)
    out = []
    for zone,(lat,lon) in LOCATIONS.items():
        weather = source.loc[source.station.eq(zone)].set_index("utc")
        if weather.index.has_duplicates or not weather.index.is_monotonic_increasing:
            raise ValueError("Bad chronology in the radiation archive")
        time = weather.index
        east,north,up,_ = sun_position(time,0,lat,lon)
        solar = np.column_stack((east,north,up))
        azimuth,tilt = np.deg2rad(GEOMETRY[zone])
        incidence = up*np.cos(tilt)+(east*np.sin(azimuth)+north*np.cos(azimuth))*np.sin(tilt)
        beam = np.where(up>0,np.maximum(incidence,0)*weather.dni,0)
        diffuse = np.where(up>0,(1+np.cos(tilt))*.5*weather.dhi,0)
        ground = np.where(up>0,.2*(1-np.cos(tilt))*.5*weather.ghi,0)
        plane = beam+diffuse+ground
        # The diagnostic fixes air temperature and wind. They are not target-weather inputs.
        derived = panel_irradiance(solar,np.asarray(time.dayofyear),zone,
                                   weather.ghi.to_numpy(),298.15,2.)[0]
        native_response = plane/1000*np.clip(1-.004*plane/(25+6.84*2),.7,1.15)
        physical = pd.DataFrame({"ghi_only":derived,"native":native_response,"beam":beam/1000,
                                 "diffuse":diffuse/1000,"ghi":weather.ghi/1000,"elevation":np.maximum(up,0)},
                                index=time)
        starts = time[time.minute == 0][:-1]
        offsets = [pd.Timedelta(minutes=x) for x in (0,30,60)]
        values = [.25*physical.reindex(starts+offsets[0]).to_numpy(),.5*physical.reindex(starts+offsets[1]).to_numpy(),
                  .25*physical.reindex(starts+offsets[2]).to_numpy()]
        result = pd.DataFrame(sum(values),index=starts,columns=physical.columns)
        result["any_filled"] = np.any([weather.fill_flag.reindex(starts+k).to_numpy()!=0 for k in offsets], axis=0)
        result["east"] = east[time.get_indexer(starts+offsets[1])]
        if not np.isfinite(result.drop(columns="any_filled").to_numpy()).all():
            raise ValueError("Incomplete NSRDB corroboration window")
        result["zone"] = zone
        out.append(result.rename_axis("target_start_utc").reset_index())
    return pd.concat(out, ignore_index=True).set_index(list(KEYS)).sort_index()


def geometry_features(rows):
    native = rows.native.to_numpy()
    return np.column_stack((native, rows.ghi, rows.beam, rows.diffuse,
                            native*rows.elevation, native*np.clip(rows.east,-1,1),
                            native*np.minimum(native,1)))


def calibrated(training, target):
    truth = training.power.to_numpy()
    prediction = {}
    for key, label in zip(("ghi_only","native"), PHYSICS):
        provider = training[key].to_numpy()
        slope = np.dot(provider,truth)/np.dot(provider,provider)
        prediction[label] = np.clip(target[key].to_numpy()*slope, -.02, 1.1)
    reg = Ridge(alpha=.8).fit(geometry_features(training),truth)
    estimate = reg.predict(geometry_features(target))
    prediction[PHYSICS[2]] = np.where(target.elevation>0,np.clip(estimate,-.02,1.1),0.)
    return prediction


def acdb_proof(sample, weather):
    with ZipFile(sample) as bundle:
        file, = [x for x in bundle.namelist() if Path(x).name.startswith("CA_")]
        native = bundle.read(file)
    lines = native.decode("ascii").splitlines()
    if any(len(line)!=60 or line[:2]!="CA" for line in lines):
        raise ValueError("Unexpected Canberra ACDB fixed-width record")
    loc = pd.to_datetime([line[52:54]+line[2:8]+line[8:10].strip().zfill(2) for line in lines],
                         format="%Y%m%d%H").tz_localize(timezone(timedelta(hours=10))).tz_convert("UTC")
    ghi = pd.Series([int(line[33:37]) for line in lines],index=loc).sort_index()
    if len(ghi)!=8760 or ghi.index.has_duplicates or not ghi.index.equals(pd.date_range(ghi.index[0],periods=len(ghi),freq="h")):
        raise ValueError("ACDB sample is not one consecutive year of observations")
    point=weather.xs(1)
    paired=pd.DataFrame({"nsrdb":1000*point.ghi,"acdb_centered":(.5*(ghi+ghi.shift(-1)))})
    paired=paired.dropna()
    daylight=paired.loc[paired.max(axis=1)>50]
    between=daylight.index.to_series().ge("2012-10-19") & daylight.index.to_series().lt("2012-12-26")
    periods={}
    for key, table in (("MTSAT_1R_period_2012",daylight.loc[between]),
                       ("rest_of_common_sample",daylight.loc[~between])):
        periods[key]={"points":len(table),
                      "rmse_w_m2":float(np.sqrt(((table.nsrdb-table.acdb_centered)**2).mean())),
                      "pearson_ghi":float(table.corr().iloc[0,1])}
    return {"url":"https://exemplary.com.au/download/data/RTYs.zip","zip_sha256":digest(sample),
            "member":file,"member_sha256":sha256(native).hexdigest(),"rows":len(ghi),"first_utc":str(ghi.index[0]),
            "last_utc":str(ghi.index[-1]),"paired_daylight_hours":len(daylight),
            "pearson_ghi_for_paired_daylight":float(daylight.corr().iloc[0,1]),
            "rmse_w_m2_paired_daylight":float(np.sqrt(((daylight.nsrdb-daylight.acdb_centered)**2).mean())),
            "published_satellite_operations":OPERATIONS,"calendar_stratified":periods}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--radiation",required=True,type=Path)
    parser.add_argument("--acdb",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    weather=hourly_features(args.radiation)
    source=args.root/"inputs/gefcom2014_solar/GEFCom2014-S_V2.zip"
    previous=args.root/"evidence/canberra_taf"
    receipts, pairs, outputs = {}, [], []
    with ZipFile(source) as bundle:
        for task in range(1,16):
            historic=read_meter(bundle,f"Solar/Task {task}/train{task}.csv")
            truth=read_meter(bundle,f"Solar/Task {task+1}/train{task+1}.csv" if task<15
                             else "Solar/Solution to Task 15/Solution to Task 15.csv")
            task_key=f"gefcom_task_{task:02d}"
            prior=previous/"utc"/task_key/"4h"/"frozen.json"
            cutoff=pd.Timestamp(json.loads(prior.read_text())["train_until_utc"],unit="s",tz="UTC")
            complete=historic.index.get_level_values("target_start_utc")+pd.Timedelta(hours=1)<=cutoff
            training=weather.join(historic.loc[complete],how="inner").dropna(subset=["power"])
            if training.index.get_level_values("target_start_utc").max()+pd.Timedelta(hours=1)>cutoff:
                raise ValueError("Diagnosis calibration overlaps later electric meter inputs")
            for clock,horizon,tz in CASES:
                folder=previous/clock/"official_rolling"/task_key/horizon
                official=folder/"test_predictions.csv.gz"
                folder_cut=previous/clock/task_key/horizon/"frozen.json"
                if json.loads(folder_cut.read_text())["train_until_utc"] != int(cutoff.timestamp()):
                    raise ValueError("Different calibration cutoff across scored products")
                measured=pd.read_csv(official,usecols=[*KEYS,"step","issue_utc","scored","capacity","prediction","observed"])
                measured["target_start_utc"]=pd.to_datetime(measured.target_start_utc,utc=True,format="mixed")
                lead=measured.step.eq(4) if horizon=="4h" else measured.step.between(1,24)
                if not lead.equals(measured.scored) or not measured.capacity.eq(1).all():
                    raise ValueError("Incorrect paired baseline scoring mask or normalisation")
                measured=measured.loc[lead].set_index(list(KEYS))
                actual = truth.reindex(measured.index)
                # The signed forecast CSV rounds the original meter to eight decimals.
                np.testing.assert_allclose(actual,measured.observed,rtol=0,atol=5.00001e-9,equal_nan=True)
                measured["observed"] = actual
                measured=measured.dropna(subset=["observed"]).join(weather,how="left")
                if measured.native.isna().any():
                    raise ValueError("Retrospective source misses an originally measured target")
                measured["calendar_month"]=measured.index.get_level_values("target_start_utc").tz_convert(tz).strftime("%Y-%m")
                audit=json.loads((folder/"audit.json").read_text())
                if len(measured)!=audit["observed_scoring_points"] or not audit["raw_truth_verified"]:
                    raise ValueError("Completeness or raw meter proof changed")
                receipts[str(official.relative_to(args.root))]=digest(official)
                for zone, rows in measured.groupby(level="zone",sort=True):
                    feature=training.xs(zone)
                    all_predictions=calibrated(feature,rows)
                    tested=rows[["calendar_month","observed","prediction","any_filled"]].assign(
                        **all_predictions, task=task,clock=clock,horizon=horizon)
                    outputs.append(tested.reset_index())
                    for month, month_frame in tested.groupby("calendar_month"):
                        for filter_ in ("all","all_samples_unfilled"):
                            clean=month_frame if filter_=="all" else month_frame.loc[~month_frame.any_filled]
                            if clean.empty:
                                continue
                            margins={}
                            for label in ("prediction",*PHYSICS):
                                err=(clean[label]-clean.observed).to_numpy()
                                sse=np.dot(err,err)
                                margins[label]=100*(1-np.sqrt(sse/len(err)))
                                margins[label+"_sse"]=sse
                            pairs.append({"task":task,"clock":clock,"horizon":horizon,"station":zone,"month":month,
                                          "coverage":filter_,"points":len(clean),"training_points":len(feature),
                                          **margins})
    paired=pd.DataFrame(pairs)
    metrics=["prediction",*PHYSICS]
    official=paired.loc[paired.coverage.eq("all")].groupby(["clock","horizon","task"])[metrics].mean().reset_index()
    aggregates=[]
    for (clock,horizon),q in official.groupby(["clock","horizon"],sort=False):
        original=paired.loc[(paired.clock==clock)&(paired.horizon==horizon)&paired.coverage.eq("all")]
        if len(q)!=15 or len(original)!=45:
            raise ValueError("Missing original contest months")
        aggregates.append({"clock":clock,"horizon":horizon,"measured_points":int(original.points.sum()),
                           "methods":{name:{"mean_accuracy":float(q[name].mean()),
                                            "months_at_95":int(q[name].ge(95).sum()),
                                            "months_improved":int(q[name].gt(q.prediction).sum()),
                                            "total_same_points_sse":float(original[name+"_sse"].sum())}
                                      for name in metrics},
                           "baseline_sse_reduction_needed_fraction":float(
                               max(0,1-original.points.sum()*.05**2/original.prediction_sse.sum()))})
    paired.to_csv(args.output/"station_months.csv",index=False,float_format="%.8f")
    predictions=pd.concat(outputs,ignore_index=True)
    predictions.to_csv(args.output/"diagnostic_points.csv.gz",index=False)
    # Omitting the handover dates avoids assumptions about the exact time of the cutovers.
    target=predictions.target_start_utc
    period=target.ge("2013-10-23") & target.lt("2013-12-19")
    regimes=[]
    for (clock,horizon,switched), rows in predictions.groupby(["clock","horizon",period]):
        error=rows[metrics].sub(rows.observed,axis=0).pow(2)
        regimes.append({"clock":clock,"horizon":horizon,"inside_published_2013_backup":bool(switched),
                        "points":len(rows),"points_with_nsrdb_fill_flag":int(rows.any_filled.sum()),
                        "pooled_same_points_accuracy":(100*(1-error.mean().pow(.5))).to_dict(),
                        "pooled_same_points_squared_error":error.sum().to_dict()})
    info={"requires_hindsight_target_hour_radiation":True,"may_be_used_as_issued_benchmark":False,
          "meter_sha256":digest(source),"acdb_cross_processing_check":acdb_proof(args.acdb,weather),
          "published_2013_backup_strata":{"source":OPERATIONS,"checked_from_utc":"2013-10-23",
                                        "checked_until_exclusive_utc":"2013-12-19","results":regimes},
          "baseline_forecasts_sha256":receipts,"results":aggregates}
    (args.output/"summary.json").write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(info["results"],indent=2),flush=True)


if __name__ == "__main__":
    main()
