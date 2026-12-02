"""Evaluate a preregistered causal correction of frozen Stanford fourth-hour forecasts."""

from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
import json
from math import isfinite
from pathlib import Path
from statistics import median

from stanford_block_audit import LOCAL, UTC, METERSHA, CAP, TICK, FORECAST_FILES, date, digest, forecast, group, raw_meter, score, sun_up, utc, verify_obs
from verify_4h_validation import PREDICTION_SHA, SELECTED_FREEZE_SHA


FIT_END = datetime(2019, 8, 24, tzinfo=LOCAL).astimezone(UTC)
TEST_START = datetime(2019, 9, 13, 13, tzinfo=LOCAL).astimezone(UTC)
LATENCIES = (15, 60)
WINDOWS = (30, 60, 120, 180)
WEIGHTS = (.125, .25, .5)
MINIMUM = .02


def read_pretest_meter(path):
    assert digest(path) == METERSHA
    out = defaultdict(list)
    seen = set()
    with path.open() as source:
        for row in csv.DictReader(source):
            local = datetime.fromisoformat(row["Date"]).replace(tzinfo=LOCAL)
            time = local.astimezone(UTC)
            if time >= TEST_START:
                break
            assert time not in seen and not time.second and not time.microsecond
            seen.add(time)
            left = time.replace(minute=(time.minute//15)*15)
            val = float(row["Huang_E4102_kW"])
            assert isfinite(val)
            out[left].append(val)
    return {target: sum(values)/15 for target, values in out.items() if len(values)==15}


def validation(predictions, meter):
    assert digest(predictions)==PREDICTION_SHA
    assert digest(predictions.parent/"frozen.json")==SELECTED_FREEZE_SHA
    rows = []
    by_issue=defaultdict(set)
    with gzip.open(predictions,"rt",newline="") as source:
        for r in csv.DictReader(source):
            i,t,end,h = (utc(r[k]) for k in ("issue_utc","target_start_utc","target_end_utc","history_end_utc"))
            step = int(r["step"])
            assert 13<=step<=16 and r["scored"]=="True" and float(r["capacity"])==CAP and h<=i
            assert t == i+TICK*(step-1) and t+TICK==end and end<=TEST_START
            assert step not in by_issue[i]
            by_issue[i].add(step)
            assert t in meter
            verify_obs(r["observed"],meter[t])
            rows.append((i,t,step,meter[t],float(r["prediction"])))
    assert len(rows)==13956 and all(steps=={13,14,15,16} for steps in by_issue.values())
    return rows


def residuals(evidence):
    by_target = {}
    for i,t,step,actual,pred in evidence:
        if actual is None or not sun_up(t):
            continue
        assert 13<=step<=16 and i+TICK*(step-1)==t
        if t not in by_target or by_target[t][0] < i:
            by_target[t] = (i,step,actual-pred)
    return [(t+TICK,*by_target[t]) for t in sorted(by_target)]


def fit_cap(history):
    values = sorted(abs(e[-1]) for e in history if e[0]<=FIT_END)
    assert values
    q = (len(values)-1)*.9
    pos = int(q)
    value = values[pos] + (q-pos)*(values[pos+1]-values[pos])
    return min(3.,value),len(values)


def offsets(history, origins, cap, window, delay):
    ends = [r[0] for r in history]
    out = {}
    for i in origins:
        as_of = i-timedelta(minutes=delay)
        right = bisect_right(ends,as_of)
        left = bisect_right(ends,as_of-timedelta(minutes=window))
        feedback = history[left:right]
        if len(feedback)<2:
            out[i] = 0.0
        else:
            assert all(e[0]+timedelta(minutes=delay)<=i and e[1]<i for e in feedback)
            bias = median(r[-1] for r in feedback)
            out[i] = max(-cap,min(cap,bias))
    return out


def amended(data, estimates, weight):
    return [(i,t,s,y,p+weight*estimates[i] if sun_up(t) else p) for i,t,s,y,p in data]


def monthly(rows):
    return {m:score(points) for m,points in group(rows,lambda r:date(r[1])[:7]).items()}


def gate_eval(arguments, register_hash):
    pretest = validation(arguments.validation,read_pretest_meter(arguments.meter))
    history=residuals(pretest)
    cap,fit_count=fit_cap(history)
    holdback=[r for r in pretest if r[0]>=FIT_END and r[1]+TICK<=TEST_START]
    origins=sorted({r[0] for r in holdback})
    control=monthly(holdback)
    assert set(control)=={"2019-08","2019-09"} and min(origins)>=FIT_END
    worst_base=min(m["rmse_accuracy"] for m in control.values())
    candidates=[]
    for window in WINDOWS:
        estimates={str(delay):offsets(history,origins,cap,window,delay) for delay in LATENCIES}
        for weight in WEIGHTS:
            trial={k:monthly(amended(holdback,x,weight)) for k,x in estimates.items()}
            worst={k:min(s["rmse_accuracy"] for s in m.values()) for k,m in trial.items()}
            gain={k:v-worst_base for k,v in worst.items()}
            no_loss=all(x[m]["rmse_accuracy"]>=control[m]["rmse_accuracy"]-1e-10
                        for x in trial.values() for m in control)
            allowed=no_loss and all(v>=MINIMUM for v in gain.values())
            candidates.append({"window_minutes":window,"weight":weight,"monthly":trial,
                               "worst_gain_by_latency_pp":gain,"min_accuracy":min(worst.values()),
                               "no_monthly_degradation":no_loss,"passed_gate":allowed})
    ordering=sorted(candidates,key=lambda r:(-r["min_accuracy"],r["weight"],r["window_minutes"]))
    passes = [item for item in ordering if item["passed_gate"]]
    receipt = {"registration_sha256":register_hash,"source_code_sha256":digest(Path(__file__)),
               "validation_archive_sha256":PREDICTION_SHA,"training_residuals":fit_count,
               "clip_kw":cap,"validation_monthly_control":control,"required_worst_month_gain_pp":MINIMUM,
               "validation_first_issue_local":origins[0].astimezone(LOCAL).isoformat(),
               "validation_last_issue_local":origins[-1].astimezone(LOCAL).isoformat(),
               "validation_scoring_rows":len(holdback),"candidates":ordering,
               "selected":passes[0] if passes else None,"official_forecasts_opened_in_selection":False}
    path=arguments.output/"development.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    if passes:
        freeze={"registration_sha256":register_hash,"clip_kw":cap,"selected":passes[0],
                "development_receipt_sha256":digest(path),"source_code_sha256":digest(Path(__file__))}
        (arguments.output/"freeze.json").write_text(json.dumps(freeze,indent=2,allow_nan=False)+"\n")
    print(path)


def formal(arguments, register_hash):
    dev=arguments.output/"development.json"
    seal=json.loads((arguments.output/"freeze.json").read_text())
    assert seal["development_receipt_sha256"]==digest(dev) and seal["registration_sha256"]==register_hash
    assert seal["source_code_sha256"]==digest(Path(__file__)) and seal["selected"]["passed_gate"]
    meter=raw_meter(arguments.meter)
    pretest=validation(arguments.validation,meter)
    formal_file=arguments.delivery/FORECAST_FILES["4h"]
    manifest={path.removeprefix("./"):d for d,path in (line.split("  ",1)
              for line in (arguments.delivery/"证据文件.sha256").read_text().splitlines())}
    assert digest(formal_file)==manifest[FORECAST_FILES["4h"]]
    rows, counts=forecast(formal_file,"4h",meter)
    assert min(r[0] for r in rows)>=TEST_START
    history=residuals(pretest+rows)
    origins=sorted({r[0] for r in rows})
    stats={}
    choice=seal["selected"]
    for delay in LATENCIES:
        est=offsets(history,origins,seal["clip_kw"],choice["window_minutes"],delay)
        corrected=amended(rows,est,choice["weight"])
        deltas={(r[0],r[1],r[2]):n[-1] for r,n in zip(rows,corrected)}
        result=arguments.output/f"formal_delay{delay}_predictions.csv.gz"
        with gzip.open(formal_file,"rt",newline="") as source,gzip.open(result,"wt",newline="") as output:
            reader=csv.DictReader(source)
            writer=csv.DictWriter(output,fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                key=(utc(row["issue_utc"]),utc(row["target_start_utc"]),int(row["step"]))
                if key in deltas:
                    row["prediction"]=repr(deltas[key])
                writer.writerow(row)
        replay, verification=forecast(result,"4h",meter)
        assert [(i,t,s,y) for i,t,s,y,_ in replay]==[(i,t,s,y) for i,t,s,y,_ in rows]
        assert counts==verification
        a,b=monthly(rows),monthly(replay)
        assert set(a)==set(b)
        assert all(a[m]["observed"]==b[m]["observed"] for m in a)
        stats[str(delay)]={"baseline":a,"amended":b,"prediction_sha256":digest(result)}
    (arguments.output/"formal.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("development","formal"),required=True)
    for name in ("delivery","meter","validation","output","registration"):
        parser.add_argument("--"+name,required=True,type=Path)
    a=parser.parse_args()
    d,path=(a.registration.parent/"registration.sha256").read_text().strip().split(maxsplit=1)
    assert path==a.registration.name and d==digest(a.registration)
    if a.mode=="development":
        gate_eval(a,d)
    else:
        formal(a,d)
