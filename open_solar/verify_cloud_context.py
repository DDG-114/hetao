"""Check all held-out cloud-context forecasts against the signed power stream and scan clock."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

TIMES = ("issue_utc","target_start_utc","target_end_utc")
KEY = [*TIMES,"zone","step"]
CASES = (("utc","4h"),("utc","d1"),("local","d1"))
BRANCHES = {"official_rolling":120,"delay_sensitivity":210}
ARMS = ("incumbent","near_image","regional_image","directional_image")
ANCHOR = "context_incumbent_prediction"


def digest(path):
    with path.open("rb") as handle:
        hashed = sha256()
        for chunk in iter(lambda:handle.read(2**20),b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def read(path):
    return json.loads(path.read_text())


def csv(path):
    table = pd.read_csv(path,low_memory=False)
    for field in TIMES:
        table[field] = pd.to_datetime(table[field],format="mixed",utc=True)
    return table


def compare(options):
    args, snapshot, scans, seal, image_sha, source_sha, registration_sha, clock,horizon,task = options
    rel = Path(f"gefcom_task_{task:02d}",horizon)
    lock = args.result/clock/rel/"frozen.json"
    spec = read(lock)
    assert seal[str(lock.relative_to(args.result))]==digest(lock)
    assert spec["image_sha256"]==image_sha and spec["source_sha256"]==source_sha
    assert spec["registration_sha256"]==registration_sha
    assert spec["model_sha256"]==digest(lock.parent/"image.joblib")
    candidates = lock.parent/"validation_candidates.csv"
    assert spec["validation_sha256"]==digest(candidates)
    assert spec["last_training_meter"]<=spec["first_selection_issue"]<=spec["last_history_meter"]
    for name,checksum in spec["history_inputs"].items():
        assert snapshot[name]==checksum==digest(args.release/name)
    valid = pd.read_csv(candidates)
    assert tuple(valid.candidate)==ARMS
    accepted, best = ARMS[0], valid.rmse_accuracy.iloc[0]
    for row in list(valid.itertuples())[1:]:
        if row.rmse_accuracy-best>=.025:
            accepted,best = row.candidate,row.rmse_accuracy
    assert accepted==spec["candidate"] and abs(best-spec["rmse_accuracy"])<1e-10
    evidence, metrics = [],[]
    for branch,lag in BRANCHES.items():
        folder = args.result/clock/branch/rel
        parent = args.release/"evidence/online_bias"/clock/branch/rel/"test_predictions.csv.gz"
        p = folder/"test_predictions.csv.gz"
        checked = read(folder/"cloud_context_audit.json")
        proof = read(folder/"audit.json")
        assert proof["raw_truth_verified"] and proof["availability_verified_under_configured_lags"]
        assert digest(parent)==checked["parent_prediction_sha256"]==snapshot[str(parent.relative_to(args.release))]
        assert digest(p)==checked["prediction_sha256"]
        assert checked["selection_sha256"]==digest(args.result/"selection.json")
        assert checked["scan_delay_minutes_including_completion"]==lag
        assert checked["image_sha256"]==image_sha and checked["original_mask_preserved"]
        old,new=csv(parent),csv(p)
        for name in [*KEY,"capacity","scored","observed"]:
            assert old[name].equals(new[name]), (p,name)
        np.testing.assert_allclose(old.prediction,new[ANCHOR],atol=1e-8,rtol=0)
        mask = old.scored
        np.testing.assert_allclose(old.loc[~mask,"prediction"],new.loc[~mask,"prediction"],atol=1e-8,rtol=0)
        frame = new.loc[mask].copy()
        anchor = frame[ANCHOR]
        assert not frame.duplicated(KEY).any()
        chosen = frame[ANCHOR if accepted==ARMS[0] else accepted]
        np.testing.assert_allclose(chosen,frame.prediction,atol=1e-8,rtol=0)
        for arm in ARMS[1:]:
            assert ((frame[arm]-anchor).abs()<=.14000001).all()
            assert frame.loc[~frame.context_supported,arm].equals(anchor.loc[~frame.context_supported])
        issued = frame.issue_utc.to_numpy(dtype="datetime64[s]").astype(np.int64)
        cut = issued - lag*60
        pos = np.searchsorted(scans,cut,side="right")-1
        last = scans[pos.clip(0)]
        has_scan = (pos>=0)&(cut-last<=14400)
        prev = scans[(pos-1).clip(0)]
        has_prev = has_scan&(pos>0)&(last-prev<=11880)
        np.testing.assert_array_equal(frame.context_scan_utc,np.where(has_scan,last,-1))
        np.testing.assert_array_equal(frame.context_previous_scan_utc,np.where(has_prev,prev,-1))
        assert checked["last_history_meter"]==spec["last_history_meter"]<=issued.min()==checked["first_issue_utc"]
        assert np.count_nonzero(has_scan)==checked["rows_scored_with_available_scan"]
        retain=frame.observed.notna()
        assert retain.sum()==proof["observed_scoring_points"]
        assert (retain&frame.context_supported).sum()==checked["supported_observed"]
        assert not (frame.context_supported&~has_scan).any()
        zone_month=frame.loc[retain].copy()
        tz="Australia/Sydney" if clock=="local" else "UTC"
        zone_month["month"]=zone_month.target_start_utc.dt.tz_convert(tz).dt.strftime("%Y%m")
        columns = (ANCHOR,*ARMS[1:],"prediction")
        labels = (*ARMS,"selected")
        for (zone,month), group in zone_month.groupby(["zone","month"],sort=True):
            errors = group[list(columns)].sub(group.observed,axis=0)
            acc = 100*(1-np.sqrt(errors.pow(2).mean(axis=0)))
            metrics.append({"clock":clock,"horizon":horizon,"phase":branch,"task":task,"zone":int(zone),
                            "month":month,"measured":len(group),**dict(zip(labels,acc))})
        event = [item["selected"] for item in metrics if item["phase"]==branch]
        assert len(event)==3 and abs(np.mean(event)-proof["rmse_accuracy"])<2e-6
        evidence.append({"clock":clock,"horizon":horizon,"phase":branch,"task":task,"model":accepted,
                         "full_rows":len(new),"scored_rows":len(frame),"measured":int(retain.sum()),
                         "observed_with_scan":int((retain&has_scan).sum()),
                         "prediction_sha256":checked["prediction_sha256"],
                         "parent_sha256":checked["parent_prediction_sha256"]})
    return evidence,metrics


def interval(values):
    rng=np.random.default_rng(65537)
    k=len(values)
    start=rng.integers(0,k,size=(5000,(k+2)//3))
    windows=((start[:,:,None]+np.arange(3))%k).reshape(len(start),-1)[:,:k]
    return np.quantile(values[windows].mean(axis=1),[.025,.975]).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("release","result","snapshot","source","registration","output"):
        parser.add_argument("--"+arg,type=Path,required=True)
    flags=parser.parse_args()
    snap=dict(line.split("  ",1)[::-1] for line in flags.snapshot.read_text().splitlines())
    image=flags.release/"inputs/weather/MTSAT/australia_motion.npz"
    image_sha=digest(image)
    assert image_sha==snap[str(image.relative_to(flags.release))]
    with np.load(image) as archive:
        scans=archive["scan"]
    seal=read(flags.result/"selection.json")
    assert len(seal)==45
    shared=(flags,snap,scans,seal,image_sha,digest(flags.source),digest(flags.registration))
    items=[(*shared,clock,horizon,task) for clock,horizon in CASES for task in range(1,16)]
    with ThreadPoolExecutor(max_workers=8) as work:
        results=list(work.map(compare,items))
    evidence=[case for cases,_ in results for case in cases]
    rows=pd.DataFrame([part for _,months in results for part in months])
    flags.output.mkdir(parents=True,exist_ok=True)
    table=flags.output/"station_months.csv"
    rows.to_csv(table,index=False,float_format="%.10f")
    summary=[]
    for (clock,horizon,branch), values in rows.groupby(["clock","horizon","phase"]):
        agg=values.groupby("task")[[*ARMS,"selected"]].mean().sort_index()
        assert len(agg)==15 and len(values)==45
        scores=[]
        for method in agg:
            change=(agg[method]-agg.incumbent).to_numpy()
            scores.append({"method":method,"rmse_accuracy":float(agg[method].mean()),
                           "months_at_95":int(agg[method].ge(95).sum()),
                           "delta_pp":float(change.mean()),"paired_95_pct_pp":interval(change)})
        summary.append({"clock":clock,"horizon":horizon,"phase":branch,"measured":int(values.measured.sum()),"results":scores})
    report = {"checked_products":len(evidence),"validated_fits":len(results),"selection_sha256":digest(flags.result/"selection.json"),
              "registration_sha256":digest(flags.registration),"image_sha256":image_sha,
              "station_months_sha256":digest(table),"comparisons":summary,"receipts":evidence}
    (flags.output/"paired.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    main()
