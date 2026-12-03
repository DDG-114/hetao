"""Pair native GFS outputs against independent archived field tables and official meters."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import file_hash

PRODUCTS=(("utc","4h"),("utc","d1"),("local","d1"))
TIMER=("issue_utc","target_start_utc","target_end_utc")
ORDER=[*TIMER,"zone","step"]
GFS=("LCLD","MCLD","HCLD","T2MS","TD2M","P03M")
EXPORT=("gfs_low","gfs_middle","gfs_high","gfs_temp","gfs_dew","gfs_rain")
CLOCK=("gfs_cycle_utc","gfs_mtime_utc","gfs_ready_utc","gfs_left_valid_utc","gfs_right_valid_utc")
CHOICES=("incumbent","optical15","optical30","geometry_half","geometry_full","cloud_half","cloud_full")


def lookup_csv(path):
    data=pd.read_csv(path,low_memory=False)
    for col in TIMER:
        data[col]=pd.to_datetime(data[col],format="mixed",utc=True)
    return data


def seconds(stamp):
    return stamp.to_numpy(dtype="datetime64[s]").astype(np.int64)


def receipt(path,index,surface,root):
    details=json.loads(path.read_text())
    assert file_hash(index)==details["cycle_index_sha256"]
    assert file_hash(surface)==details["surface_sha256"]
    rows=pd.read_csv(index)
    signed=rows[rows.status.eq("available")&rows.same_day_mtime_verified.astype(str).str.lower().eq("true")].copy()
    for row in signed.itertuples(index=False):
        src=root/row.native_path
        assert file_hash(src)==row.raw_sha256 and src.stat().st_size==row.raw_bytes
    assert len(signed)==details["available_cycles"]
    signed["cycle"]=seconds(pd.to_datetime(signed.cycle_utc,utc=True))
    signed["mtime"]=seconds(pd.to_datetime(signed.archive_mtime_utc,utc=True))
    assert (signed.mtime>=signed.cycle).all() and (signed.mtime-signed.cycle<=86400).all()
    signed=signed.sort_values("cycle")
    raw=pd.read_csv(surface)
    assert len(raw)==details["surface_rows"]
    raw["cycle"]=seconds(pd.to_datetime(raw.cycle_utc,utc=True))
    raw["valid"]=seconds(pd.to_datetime(raw.valid_utc,utc=True))
    assert set(raw.cycle)==set(signed.cycle)
    by_cycle={}
    for cycle,rows in raw.groupby("cycle"):
        ordered=rows.sort_values("valid")
        assert np.array_equal(ordered.valid.to_numpy(),cycle+np.arange(61)*3*3600)
        fields=ordered[list(GFS)].to_numpy(dtype=float)
        fields[fields<=-999]=np.nan
        fields[:,:3]*=.01
        by_cycle[cycle]=(ordered.valid.to_numpy(),fields)
    return signed.cycle.to_numpy(),signed.mtime.to_numpy(),by_cycle


def expected(frame,info,hours):
    cycles,mtime,native=info
    available=np.maximum(cycles+hours*3600,mtime)
    issued=seconds(frame.issue_utc)
    target=seconds(frame.target_start_utc)+1800
    apply=(available[None,:]<=issued[:,None])&(issued[:,None]-cycles[None,:]<=86400)
    choose=np.where(apply, np.arange(len(cycles))[None,:],-1).max(axis=1)
    best=np.full((len(frame),len(GFS)),np.nan)
    clocks=np.full((len(frame),5),-1,dtype=np.int64)
    for i in np.unique(choose[choose>=0]):
        rows=np.flatnonzero(choose==i)
        dates,features=native[cycles[i]]
        point=target[rows]
        left=np.searchsorted(dates,point,side="left")-1
        known=(left>=0)&(left+1<len(dates))
        chosen=rows[known]
        lo,hi=left[known],left[known]+1
        p=target[chosen]
        fraction=(p-dates[lo])/(dates[hi]-dates[lo])
        best[chosen]=features[lo]+fraction[:,None]*(features[hi]-features[lo])
        # Use the archived cycle and receipt, with both endpoints of the bracket.
        clocks[chosen,:3]=[cycles[i],mtime[i],available[i]]
        clocks[chosen,3:]=np.stack((dates[lo],dates[hi]),axis=1)
    return best,clocks


def scores(frame,forecast,clock):
    t=frame.target_start_utc.dt.tz_convert("Australia/Sydney" if clock=="local" else "UTC")
    err=forecast-frame.observed
    out=frame[["zone"]].assign(month=t.dt.strftime("%Y%m"),mae=err.abs(),sse=err**2).groupby(["zone","month"]).mean()
    return float(100*(1-out.mae.mean())),float(100*(1-np.sqrt(out.sse).mean()))


def compare(params):
    args,raw_input,freeze,seal,clock,horizon,task=params
    spec=freeze["configurations"][f"{clock}_{horizon}"]
    results,summary=[],[]
    rel=Path(f"gefcom_task_{task:02d}",horizon)
    for branch,stage,hours in (("official_rolling","official",6),("delay_sensitivity","delay",12)):
        folder=args.result/clock/branch/rel
        parent=args.release/"evidence/online_bias"/clock/branch/rel/"test_predictions.csv.gz"
        new=folder/"test_predictions.csv.gz"
        proof=json.loads((folder/"gfs_cloud_audit.json").read_text())
        qc=json.loads((folder/"audit.json").read_text())
        assert proof["signature"]==seal and proof["primary_weather_delay"]==hours
        assert proof["index_sha256"]==file_hash(args.formal_index)
        assert proof["parent_sha256"]==file_hash(parent) and proof["prediction_sha256"]==file_hash(new)
        assert proof["power_labels_verified"] and qc["raw_truth_verified"]
        assert spec["last_selection_meter"] is None or proof["first_issue"]>spec["last_selection_meter"]
        old,current=lookup_csv(parent),lookup_csv(new)
        for key in (*ORDER,"scored","observed","capacity"):
            assert old[key].equals(current[key]),key
        s=old.scored
        np.testing.assert_allclose(old.loc[~s,"prediction"],current.loc[~s,"prediction"],atol=1e-8,rtol=0)
        a=current.loc[s].sort_values(ORDER).reset_index(drop=True)
        parent_value=old.loc[s].sort_values(ORDER).prediction.to_numpy()
        geo=pd.read_csv(args.release/"references/online_bias/trace"/clock/rel/f"{stage}.csv.gz",usecols=[*ORDER,"point_clear","point_elevation"])
        for key in TIMER:
            geo[key]=pd.to_datetime(geo[key],unit="s",utc=True)
        geo=geo.sort_values(ORDER).reset_index(drop=True)
        assert geo[ORDER].equals(a[ORDER])
        expected_fields,clocks=expected(a,raw_input,hours)
        np.testing.assert_allclose(a[list(EXPORT)],expected_fields,atol=2e-8,rtol=0,equal_nan=True)
        np.testing.assert_array_equal(a[list(CLOCK)].to_numpy(dtype=np.int64),clocks)
        clear,up=geo.point_clear.to_numpy(),geo.point_elevation.to_numpy()
        use=(clear>=.12)&(up>0)&np.isfinite(expected_fields).all(axis=1)
        np.testing.assert_array_equal(a.gfs_supported.to_numpy(dtype=bool),use)
        assert int((use&a.observed.notna()).sum())==proof["supported_obs"]
        lead=(seconds(a.target_start_utc)-seconds(a.issue_utc)+1800)/86400
        low,mid,high,temp,dew,rain=expected_fields.T
        delta=clear*np.exp(-.9*low-.6*mid-.23*high)-parent_value
        baseline=np.column_stack((np.ones(len(a)),clear,parent_value,up,lead))
        x=np.column_stack((baseline,delta,clear*low,clear*mid,clear*high,
                           clear*np.clip((temp-dew)/15,0,2),clear*np.log1p(np.maximum(rain,0))/5))
        coeff=spec["coefficients"]
        d1,d2=((baseline@coeff["geometry"],x@coeff["weather"]) if coeff is not None else
               (np.zeros(len(a)),np.zeros(len(a))))
        for arm,correction in zip(CHOICES,(np.zeros(len(a)),.15*delta,.30*delta,.5*d1,d1,.5*d2,d2)):
            new_value=np.where(use,np.clip(parent_value+np.clip(correction,-.16,.16),-.02,1.1),parent_value)
            if arm=="incumbent":
                new_value=parent_value
            np.testing.assert_allclose(a[f"gfs_{arm}_prediction"],new_value,atol=2e-8,rtol=0)
        np.testing.assert_allclose(a.prediction,a[f"gfs_{spec['choice']['candidate']}_prediction"],atol=1e-8,rtol=0)
        mae,rmse=scores(a,a.prediction,clock)
        assert abs(mae-qc["mae_accuracy"])<1e-6 and abs(rmse-qc["rmse_accuracy"])<1e-6
        observed=a.observed.notna()
        for scope,mask in (("all",observed),("supported",observed&use)):
            if not mask.any():
                continue
            points=a.loc[mask]
            summary.append({"clock":clock,"horizon":horizon,"task":task,"stage":branch,"scope":scope,
                            "points":len(points),"selected":scores(points,points.prediction,clock)[1],
                            **{arm:scores(points,points[f"gfs_{arm}_prediction"],clock)[1] for arm in CHOICES}})
        results.append({"clock":clock,"horizon":horizon,"task":task,"stage":branch,
                       "selected":spec["choice"]["candidate"],"count":int(observed.sum()),"supported":proof["supported_obs"],
                       "prediction_sha256":proof["prediction_sha256"],"parent_sha256":proof["parent_sha256"]})
    return results,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("release","result","weather","formal-index","formal-surface","formal-receipt",
                "development-index","development-surface","development-receipt","registration","source","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    a=parser.parse_args()
    locked=a.result/"freeze.json"
    freeze=json.loads(locked.read_text())
    assert freeze["source_sha256"]==file_hash(a.source) and freeze["registration_sha256"]==file_hash(a.registration)
    assert freeze["development_index_sha256"]==file_hash(a.development_index)
    pre=receipt(a.development_receipt,a.development_index,a.development_surface,a.weather)
    post=receipt(a.formal_receipt,a.formal_index,a.formal_surface,a.weather)
    assert max(pre[0])<min(post[0]) and len(pre[0])==freeze["decoded_development_cycles"]
    for key,spec in freeze["configurations"].items():
        fit=a.result/"development"/key
        assert spec["selection_sha256"]==file_hash(fit/"selection.csv")
        assert spec["trace_sha256"]==file_hash(fit/"supported_trace.csv.gz")
        for signed,digest in spec["history_inputs"].items():
            assert file_hash(a.release/signed)==digest
        source=lookup_csv(fit/"supported_trace.csv.gz")
        assert int(source.train_mask.sum())==spec["training_points"]
        assert int(source.val_mask.sum())==spec["selection_points"]
        assert not (source.train_mask&source.val_mask).any()
        if source.val_mask.any():
            assert seconds(source.loc[source.val_mask,"target_end_utc"]).max()==spec["last_selection_meter"]
        eligible=source.train_mask|source.val_mask
        expected_f,expected_t=expected(source.loc[eligible],pre,6)
        np.testing.assert_allclose(source.loc[eligible,list(EXPORT)],expected_f,atol=2e-8,rtol=0)
        np.testing.assert_array_equal(source.loc[eligible,list(CLOCK)].to_numpy(dtype=np.int64),expected_t)
        val=pd.read_csv(fit/"selection.csv")
        base=val.iloc[0]
        qualified=(spec["training_points"]>=120 and spec["selection_points"]>=90
                   and spec["training_days"]>=8 and spec["selection_days"]>=5)
        best=val.loc[val.rmse_accuracy.idxmax()] if qualified else base
        if qualified and best.rmse_accuracy-base.rmse_accuracy<.025:
            best=base
        assert best.candidate==spec["choice"]["candidate"]
    work=[(a,post,freeze,file_hash(locked),c,h,t) for c,h in PRODUCTS for t in range(1,16)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        inspected=list(pool.map(compare,work))
    receipts=[row for cases,_ in inspected for row in cases]
    scores_table=pd.DataFrame([row for _,stats in inspected for row in stats])
    assert len(receipts)==90
    a.output.mkdir(parents=True,exist_ok=True)
    table=a.output/"monthly.csv"
    scores_table.to_csv(table,index=False,float_format="%.10f")
    summary=[]
    for (clock,horizon,stage,scope),frame in scores_table.groupby(["clock","horizon","stage","scope"]):
        labels=(*CHOICES,"selected")
        summary.append(dict(clock=clock,horizon=horizon,stage=stage,scope=scope,points=int(frame.points.sum()),
                            months=len(frame),scores={c:float(frame[c].mean()) for c in labels},
                            months_at_95={c:int(frame[c].ge(95).sum()) for c in labels}))
    result={"checked_products":len(receipts),"validated_fits":len(freeze["configurations"]),
            "selection_sha256":file_hash(locked),"formal_index_sha256":file_hash(a.formal_index),
            "month_table_sha256":file_hash(table),"comparisons":summary,"receipts":receipts}
    (a.output/"paired.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
