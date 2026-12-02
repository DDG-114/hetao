"""Separately freeze, replay and audit the development-only Stanford 4h alternative."""

from argparse import ArgumentParser
from collections import defaultdict, deque
import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import median

from causal_4h_residual import LATENCIES, TEST_START, validation, residuals, offsets, amended, monthly
from stanford_block_audit import FORECAST_FILES, TICK, date, digest, forecast, raw_meter, sun_up, utc

THRESHOLD = 95.
MIN_GAIN = .025


def write_once(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def anchored_json(file, manifest):
    digest_by_name = {}
    for line in manifest.read_text().splitlines():
        checksum, relative = line.split("  ",1)
        digest_by_name[relative]=checksum
    assert digest(file)==digest_by_name[file.name]
    return json.loads(file.read_text())


def freeze(a, registration_hash):
    prior = anchored_json(a.development, a.development.parent/"development.sha256")
    assert prior["selected"] is None
    assert not prior["official_forecasts_opened_in_selection"]
    assert len(prior["candidates"])==12
    baseline = prior["validation_monthly_control"]
    assert set(baseline)=={"2019-08","2019-09"}
    control_min=min(row["rmse_accuracy"] for row in baseline.values())
    passed=[]
    for row in prior["candidates"]:
        table=row["monthly"]
        assert set(table)=={"15","60"} and all(set(cols)==set(baseline) for cols in table.values())
        gains={delay:min(x["rmse_accuracy"] for x in month.values())-control_min for delay,month in table.items()}
        assert all(isclose(gains[d],row["worst_gain_by_latency_pp"][d],abs_tol=1e-10) for d in gains)
        if min(gains.values())>=MIN_GAIN and all(x["rmse_accuracy"]>=THRESHOLD for month in table.values() for x in month.values()):
            passed.append((min(gains.values()),row["weight"],row["window_minutes"],row))
    passed.sort(key=lambda r:(-r[0],r[1],r[2]))
    if not passed:
        raise ValueError("No development candidate reaches the separate dual-delay monthly rule")
    gain,weight,window,row=passed[0]
    result={"decision":"separate exploratory formal replay", "freeze_utc":datetime.now(timezone.utc).isoformat(),
            "registration_sha256":registration_hash,"development_sha256":digest(a.development),
            "code_sha256":digest(Path(__file__)), "validation_archive_sha256":prior["validation_archive_sha256"],
            "original_strict_development_selected":None,"candidate_count":len(passed),
            "minimum_development_month_accuracy":THRESHOLD,"required_gain_each_latency_pp":MIN_GAIN,
            "chosen_min_gain_pp":gain,"weight":weight,"window_minutes":window,"clip_kw":prior["clip_kw"],
            "development_reference":baseline,"chosen_development_candidate":row}
    write_once(a.output/"exploratory_freeze.json",result)
    print(a.output/"exploratory_freeze.json")


def read_seal(a,register):
    file=a.output/"exploratory_freeze.json"
    seal=json.loads(file.read_text())
    assert seal["registration_sha256"]==register and seal["development_sha256"]==digest(a.development)
    assert seal["code_sha256"]==digest(Path(__file__))
    return seal,file


def load_after_freeze(a):
    meter=raw_meter(a.meter)
    before=validation(a.validation,meter)
    name=FORECAST_FILES["4h"]
    signed={r.removeprefix("./"):d for d,r in (line.split("  ",1) for line in
            (a.delivery/"证据文件.sha256").read_text().splitlines())}
    original=a.delivery/name
    assert digest(original)==signed[name]
    rows,summary=forecast(original,"4h",meter)
    assert min(row[0] for row in rows)>=TEST_START
    return meter,before,original,rows,summary


def prediction_copy(original, dest, estimates):
    with gzip.open(original,"rt",newline="") as src,gzip.open(dest,"xt",newline="") as out:
        reader=csv.DictReader(src)
        writer=csv.DictWriter(out,fieldnames=reader.fieldnames)
        writer.writeheader()
        for old in reader:
            k=(utc(old["issue_utc"]),utc(old["target_start_utc"]),int(old["step"]))
            if k in estimates and estimates[k]!=float(old["prediction"]):
                old["prediction"]=repr(estimates[k])
            writer.writerow(old)


def replay(a,reg):
    rule,seal=read_seal(a,reg)
    _,earlier,original,rows,_=load_after_freeze(a)
    history=residuals(earlier+rows)
    origins=sorted({r[0] for r in rows})
    result={}
    for latency in LATENCIES:
        est=offsets(history,origins,rule["clip_kw"],rule["window_minutes"],latency)
        updated=amended(rows,est,rule["weight"])
        output=a.output/f"comparative_latency_{latency}_min.csv.gz"
        prediction_copy(original,output,{row[:3]:row[-1] for row in updated})
        result[str(latency)]={"baseline":monthly(rows),"alternative":monthly(updated),
                              "prediction_sha256":digest(output)}
    write_once(a.output/"replay_receipt.json",{"freeze_sha256":digest(seal),
               "official_source_sha256":digest(original),"comparison":result})
    print(a.output/"replay_receipt.json")


def independent_offsets(earlier,current,minutes,window,limit):
    per_target=defaultdict(list)
    for issue,target,step,truth,pred in earlier+current:
        if truth is not None and sun_up(target):
            per_target[target].append((issue,step,truth-pred))
    readings=[]
    for target,rows in sorted(per_target.items()):
        issue,step,error=max(rows,key=lambda r:r[0])
        assert 13<=step<=16 and issue+TICK*(step-1)==target
        readings.append((target+TICK,issue,error))
    active=deque()
    offsets={}
    pos=0
    for issue in sorted({row[0] for row in current}):
        cutoff=issue-timedelta(minutes=minutes)
        lower=cutoff-timedelta(minutes=window)
        while pos<len(readings) and readings[pos][0]<=cutoff:
            active.append(readings[pos])
            pos+=1
        while active and active[0][0]<=lower:
            active.popleft()
        applied=0.
        if len(active)>=2:
            assert all(end>lower and end+timedelta(minutes=minutes)<=issue and prev_i<issue
                       for end,prev_i,_ in active)
            measured=median(error for _,_,error in active)
            applied=min(limit,max(-limit,measured))
        offsets[issue]=applied
    return offsets


def compare_exports(old_file,new_file,expected_bias,weight):
    altered=0
    with gzip.open(old_file,"rt",newline="") as prev,gzip.open(new_file,"rt",newline="") as result:
        a,b=csv.DictReader(prev),csv.DictReader(result)
        assert a.fieldnames==b.fieldnames
        for old,new in zip(a,b,strict=True):
            old_value=float(old.pop("prediction"))
            new_value=float(new.pop("prediction"))
            assert old==new
            target=utc(old["target_start_utc"])
            issue=utc(old["issue_utc"])
            expected=old_value
            if old["scored"]=="True" and sun_up(target):
                expected+=expected_bias[issue]*weight
            assert isclose(expected,new_value,rel_tol=0,abs_tol=1e-11)
            altered+=new_value!=old_value
    return altered


def audit(a,registration):
    frozen,seal=read_seal(a,registration)
    receipt=json.loads((a.output/"replay_receipt.json").read_text())
    assert receipt["freeze_sha256"]==digest(seal)
    meter,earlier,original,rows,structure=load_after_freeze(a)
    assert receipt["official_source_sha256"]==digest(original)
    out={}
    for latency in LATENCIES:
        output=a.output/f"comparative_latency_{latency}_min.csv.gz"
        prior=receipt["comparison"][str(latency)]
        assert prior["prediction_sha256"]==digest(output)
        expected=independent_offsets(earlier,rows,latency,frozen["window_minutes"],frozen["clip_kw"])
        n=compare_exports(original,output,expected,frozen["weight"])
        result,shape=forecast(output,"4h",meter)
        assert shape==structure
        report=monthly(result)
        assert report==prior["alternative"]
        months={}
        for month in ("2019-09","2019-10","2019-11","2019-12"):
            x,y=prior["baseline"][month],report[month]
            assert x["observed"]==y["observed"]
            months[month]={"points":x["observed"],"baseline":x["rmse_accuracy"],"alternative":y["rmse_accuracy"],
                           "change_pp":y["rmse_accuracy"]-x["rmse_accuracy"] if x["observed"] else None,
                           "passes":y["rmse_accuracy"]>=THRESHOLD if x["observed"] else None}
        official=[month for month in months.values() if month["points"]]
        below = [month for month in official if not month["passes"]]
        worst_gain=min(month["alternative"] for month in official)-min(month["baseline"] for month in official)
        out[str(latency)]={"months":months,"altered_scored_rows":n,"exact_original_targets_and_quality_mask":True,
                           "deadline_and_night_fallback_replayed_independently":True,
                           "min_official_gain_pp":worst_gain,
                           "both_months_pass_and_minimum_improves":not below and worst_gain>0}
    write_once(a.output/"independent_comparison.json",{"freeze_sha256":digest(seal),"replay_receipt_sha256":
               digest(a.output/"replay_receipt.json"),"source_sha256":digest(Path(__file__)),"comparison":out,
               "qualifies_both_latencies":all(v["both_months_pass_and_minimum_improves"] for v in out.values())})
    print(a.output/"independent_comparison.json")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("freeze","replay","audit"),required=True)
    for key in ("registration","development","output"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("validation","meter","delivery"):
        p.add_argument("--"+key,type=Path)
    args=p.parse_args()
    registered=(args.registration.parent/"registration.sha256").read_text().strip().split()
    assert registered==[digest(args.registration),args.registration.name]
    {"freeze":freeze,"replay":replay,"audit":audit}[args.mode](args,registered[0])
