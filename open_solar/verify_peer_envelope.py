"""Independently reconstruct completed-peer states and compare all scored power intervals."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import median

import numpy as np
import pandas as pd

from .run import file_hash

TIMES = ("issue_utc","target_start_utc","target_end_utc")
INDEX = [*TIMES,"zone","step"]
PRODUCTS = (("utc","4h"),("utc","d1"),("local","d1"))
BRANCHES = (("official_rolling","official",0),("delay_sensitivity","delay",3600))
WINDOWS = {"short":(3,2),"long":(10,4)}
CASE_NAMES = ("incumbent","selected","unit_short","unit_long")


def load_table(path):
    output=pd.read_csv(path,low_memory=False)
    for key in TIMES:
        output[key]=pd.to_datetime(output[key],utc=True,format="mixed")
    return output


def load_grid(path):
    output=pd.read_csv(path)
    for key in TIMES:
        output[key]=pd.to_datetime(output[key],utc=True,unit="s")
    return output


def bind_observations(grid, parent):
    active=parent.loc[parent.scored].sort_values(INDEX).reset_index(drop=True)
    result=grid.sort_values(INDEX).reset_index(drop=True)
    assert result[INDEX].equals(active[INDEX])
    np.testing.assert_allclose(result.truth,active.observed,rtol=0,atol=5.1e-8,equal_nan=True)
    result["truth"]=active.observed
    return result


def input_meters(grids):
    measured=pd.concat([part[["zone","point_clear","truth","target_end_utc","issue_utc"]] for part in grids])
    measured=measured.sort_values("issue_utc",kind="stable").drop_duplicates(["zone","target_end_utc"],keep="last")
    cols=["truth","point_clear"]
    by_site=measured.pivot(index="target_end_utc",columns="zone",values=cols)
    by_site=by_site.reindex(columns=pd.MultiIndex.from_product([cols,(1,2,3)])).sort_index()
    values=by_site["truth"].to_numpy()
    clears=by_site["point_clear"].to_numpy()
    good=np.isfinite(values).all(axis=1)&(clears>=.2).all(axis=1)
    absolute_end=by_site.index.to_numpy(dtype="datetime64[s]").astype(np.int64)
    local_day=(by_site.index-pd.Timedelta(minutes=30)).tz_convert("Australia/Sydney").date
    references={zone:defaultdict(list) for zone in (1,2,3)}
    for idx in np.flatnonzero(good):
        ratios=values[idx]/clears[idx]
        end=int(absolute_end[idx])
        for zone,other in ((1,(1,2)),(2,(0,2)),(3,(0,1))):
            pair=ratios[list(other)]
            if min(pair)<.55 or max(pair)-min(pair)>.30:
                continue
            denominator=np.sqrt(max(pair[0],.08)*max(pair[1],.08))
            value=float(np.log(max(ratios[zone-1],.08)/denominator))
            references[zone][local_day[idx].toordinal()].append((end,value))
    return references


def expected_states(table,grids,delay):
    record=input_meters(grids)
    counts={zone:{date:(tuple(x for x,_ in history),tuple(v for _,v in history),median(v for _,v in history))
                  for date,history in data.items()} for zone,data in record.items()}
    fields={f"{arm}_{column}":np.zeros(len(table),dtype=float)
            for arm in WINDOWS for column in ("factor","days","reference_days","latest_meter_utc")}
    for arm in WINDOWS:
        fields[f"{arm}_latest_meter_utc"].fill(-1)
    timestamp=table.issue_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
    local_date=table.issue_utc.dt.tz_convert("Australia/Sydney").dt.date
    for (t,date,z), picks in table.groupby([pd.Series(timestamp,index=table.index),local_date,"zone"]).indices.items():
        cutoff=int(t)-delay
        day=date.toordinal()
        daily=[]
        for d in range(day-44,day+1):
            stats=counts[z].get(d)
            if stats is None:
                continue
            edges,values,full_median=stats
            known=bisect_right(edges,cutoff)
            if known>=3:
                med=full_median if known==len(edges) else median(values[:known])
                daily.append((d,med,edges[known-1]))
        for arm,(window,required) in WINDOWS.items():
            recent=[value for d,value,end in daily if d>day-window]
            past=[value for d,value,end in daily if d<=day-window]
            fields[f"{arm}_days"][picks]=len(recent)
            fields[f"{arm}_reference_days"][picks]=len(past)
            if len(recent)<required or len(past)<8:
                continue
            factor=np.exp(median(recent)-median(past))-1
            fields[f"{arm}_factor"][picks]=np.clip(factor,-.25,.18) if abs(factor)>=.06 else 0.
            fields[f"{arm}_latest_meter_utc"][picks]=max(end for _,_,end in daily)
    return fields


def predict(parent, clear, altitude, factor, weight):
    group=(clear>=.15)&(altitude>0)&(factor!=0)&(weight!=0)
    forecast=np.array(parent,copy=True)
    forecast[group]=np.clip(parent[group]+np.clip(parent[group]*factor[group]*weight,-.12,.12),-.02,1.1)
    return forecast


def scores(frame,prediction,clock):
    residual=prediction-frame.observed
    month=frame.target_start_utc.dt.tz_convert("Australia/Sydney" if clock=="local" else "UTC").dt.strftime("%Y%m")
    grouped=frame[["zone"]].assign(month=month,abs=residual.abs(),sq=residual**2).groupby(["month","zone"])
    values=grouped[["abs","sq"]].mean()
    acc=pd.DataFrame({"mae":100*(1-values["abs"]),"rmse":100*(1-values.sq.pow(.5))})
    return acc, float(acc.rmse.mean())


def compare(params):
    args,manifest,lock,seal,clock,horizon,task=params
    rel=Path(f"gefcom_task_{task:02d}",horizon)
    frozen=args.result/clock/rel/"frozen.json"
    spec=json.loads(frozen.read_text())
    assert file_hash(frozen)==lock[str(frozen.relative_to(args.result))]
    assert spec["source_sha256"]==file_hash(args.source)
    assert spec["registration_sha256"]==file_hash(args.registration)
    assert spec["validation_sha256"]==file_hash(frozen.parent/"validation_candidates.csv")
    assert spec["validation_states_sha256"]==file_hash(frozen.parent/"validation_states.csv.gz")
    for name,digest in spec["history_input_sha256"].items():
        assert manifest[name]==digest==file_hash(args.release/name)
    choices=pd.read_csv(frozen.parent/"validation_candidates.csv")
    winner=choices.loc[choices.rmse_accuracy.idxmax()]
    if winner.rmse_accuracy-choices.rmse_accuracy.iloc[0]<.015:
        winner=choices.iloc[0]
    assert winner.candidate==spec["choice"]["candidate"]
    trace=args.release/"references/online_bias/trace"/clock/rel
    signed_history=args.release/"evidence/online_bias"/clock/rel/"test_predictions.csv.gz"
    history=bind_observations(load_grid(trace/"history.csv.gz"),load_table(signed_history))
    signed=[]
    station_scores=[]
    for branch,stage,delay in BRANCHES:
        folder=args.result/clock/branch/rel
        checked=json.loads((folder/"audit.json").read_text())
        documented=json.loads((folder/"peer_audit.json").read_text())
        assert checked["raw_truth_verified"] and checked["availability_verified_under_configured_lags"]
        assert documented["first_formal_issue_utc"]>=spec["last_history_meter"]
        assert documented["power_delay_seconds"]==delay and documented["selection_sha256"]==seal
        for name,digest in documented["inputs"].items():
            assert manifest[name]==digest==file_hash(args.release/name)
        parent=args.release/"evidence/online_bias"/clock/branch/rel/"test_predictions.csv.gz"
        new=folder/"test_predictions.csv.gz"
        assert documented["prior_sha256"]==file_hash(parent)
        assert documented["output_sha256"]==file_hash(new)
        old,new=load_table(parent),load_table(new)
        for key in [*INDEX,"scored","observed","capacity"]:
            assert old[key].equals(new[key]),key
        outside=~old.scored
        np.testing.assert_allclose(old.loc[outside,"prediction"],new.loc[outside,"prediction"],rtol=0,atol=1e-8)
        scored=new.loc[new.scored].sort_values(INDEX).reset_index(drop=True)
        raw=old.loc[old.scored].sort_values(INDEX).prediction.to_numpy()
        current=bind_observations(load_grid(trace/f"{stage}.csv.gz"),old)
        assert current[INDEX].equals(scored[INDEX])
        np.testing.assert_allclose(scored.peer_parent_prediction,raw,atol=1e-8,rtol=0)
        independent=expected_states(scored,(history,current),delay)
        for key,expected in independent.items():
            np.testing.assert_allclose(expected,scored[key],rtol=0,atol=1e-8,err_msg=f"{clock} {horizon} {task} {stage}: {key}")
        for arm in WINDOWS:
            latest=independent[f"{arm}_latest_meter_utc"]
            issued=scored.issue_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
            assert (latest[latest>=0]+delay<=issued[latest>=0]).all()
        name,weight=winner.window,winner.weight
        clear,alt=current.point_clear.to_numpy(),current.point_elevation.to_numpy()
        predictions={"incumbent":raw,"selected":predict(raw,clear,alt,independent[f"{name}_factor"],weight)}
        np.testing.assert_allclose(scored.prediction,predictions["selected"],rtol=0,atol=2e-8)
        for arm in WINDOWS:
            pred=predict(raw,clear,alt,independent[f"{arm}_factor"],1.)
            predictions[f"unit_{arm}"]=pred
            np.testing.assert_allclose(scored[f"peer_unit_{arm}_prediction"],pred,rtol=0,atol=2e-8)
        if horizon=="d1":
            combined=args.release/"evidence/prequential_tail"/clock/branch/rel/"test_predictions.csv.gz"
            assert file_hash(combined)==documented["prequential_prior_sha256"]
            pre=load_table(combined)
            for key in (*INDEX,"scored","observed"):
                assert pre[key].equals(old[key])
            base=pre.loc[pre.scored].sort_values(INDEX).prediction.to_numpy()
            combined=predict(base,clear,alt,independent[f"{name}_factor"],weight)
            np.testing.assert_allclose(scored.prequential_parent_prediction,base,rtol=0,atol=1e-8)
            np.testing.assert_allclose(scored.peer_on_prequential_prediction,combined,rtol=0,atol=2e-8)
            predictions.update(prequential=base,prequential_plus_peer=combined)
        measured=scored.observed.notna()
        months=scored.target_start_utc.dt.tz_convert("Australia/Sydney" if clock=="local" else "UTC").dt.strftime("%Y%m")
        for (month,zone),group in scored.loc[measured].groupby([months,"zone"]):
            rows={"clock":clock,"horizon":horizon,"month":month,"zone":int(zone),"task":task,"phase":branch,
                  "points":len(group),"used_short":int(group.short_factor.ne(0).sum()),
                  "used_long":int(group.long_factor.ne(0).sum())}
            for candidate,series in predictions.items():
                err=series[group.index]-group.observed.to_numpy()
                rows[candidate]=float(100*(1-np.sqrt(np.mean(err**2))))
            station_scores.append(rows)
        _,actual=scores(scored.loc[measured],predictions["selected"][measured],clock)
        assert abs(actual-checked["rmse_accuracy"])<1e-6
        signed.append({"clock":clock,"horizon":horizon,"task":task,"phase":branch,"model":winner.candidate,
                       "forecast_sha256":documented["output_sha256"],"parent_sha256":documented["prior_sha256"],
                       "optional_tail_parent_sha256":documented["prequential_prior_sha256"],
                       "scored_rows":len(scored),"observed_scored":int(measured.sum()),
                       "observed_changed":int((measured&scored.prediction.ne(scored.peer_parent_prediction)).sum())})
    return signed,station_scores


def ci(values):
    generator=np.random.default_rng(5483)
    size=len(values)
    blocks=generator.integers(0,size,size=(5000,(size+2)//3))
    picks=((blocks[:,:,None]+np.arange(3))%size).reshape(5000,-1)[:,:size]
    return np.quantile(values[picks].mean(axis=1),[.025,.975]).tolist()


def main():
    parse=argparse.ArgumentParser(description=__doc__)
    for arg in ("release","result","snapshot","source","registration","output"):
        parse.add_argument("--"+arg,type=Path,required=True)
    args=parse.parse_args()
    manifest=dict(line.split("  ",1)[::-1] for line in args.snapshot.read_text().splitlines())
    lock=json.loads((args.result/"selection.json").read_text())
    seal=file_hash(args.result/"selection.json")
    cases=[(clock,h,t) for clock,h in PRODUCTS for t in range(1,16)]
    assert len(lock)==len(cases)==45
    shared=(args,manifest,lock,seal)
    with ProcessPoolExecutor(max_workers=10) as pool:
        pairs=list(pool.map(compare,((*shared,*item) for item in cases),chunksize=2))
    receipts=[r for part,_ in pairs for r in part]
    table=pd.DataFrame(m for _,months in pairs for m in months)
    summary=[]
    for (clock,horizon,phase),df in table.groupby(["clock","horizon","phase"]):
        arms=list(CASE_NAMES)+(["prequential","prequential_plus_peer"] if horizon=="d1" else [])
        curve=df.groupby("task")[arms].mean().sort_index()
        assert len(curve)==15
        trials={}
        for arm in arms:
            parent="prequential" if arm=="prequential_plus_peer" else "incumbent"
            delta=(curve[arm]-curve[parent]).to_numpy()
            trials[arm]={"accuracy":float(curve[arm].mean()),"months_at_95":int(curve[arm].ge(95).sum()),
                         "difference_pp":float(delta.mean()),"paired_95_pp":ci(delta)}
        summary.append(dict(clock=clock,horizon=horizon,phase=phase,scored=int(df.points.sum()),
                            short_support=int(df.used_short.sum()),long_support=int(df.used_long.sum()),methods=trials))
    args.output.mkdir(parents=True,exist_ok=True)
    output=args.output/"station_months.csv"
    table.to_csv(output,index=False,float_format="%.10f")
    data={"checked_exports":len(receipts),"checked_fits":len(pairs),"selection_sha256":seal,
          "registration_sha256":file_hash(args.registration),"station_months_sha256":file_hash(output),
          "comparisons":summary,"cases":receipts}
    (args.output/"paired.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
