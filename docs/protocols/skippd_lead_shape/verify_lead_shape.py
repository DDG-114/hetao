"""Independent raw-meter, per-issuance mean, and paired day-block audit."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo

UTC = timezone.utc
STANFORD = ZoneInfo("America/Los_Angeles")
METER_SHA = "b7f39a4a50bf050427be54cc45dc09fb78652593577e27c33f7a26d0302e3157"
SOURCE_SHA = "d302fa5c493b337174c5c1b9036872dcfd1ed1716ebfadd29a7285e78a5d956d"
SHAPE_SHA = "88f05a5083887c1b3a33b5c89a72f32ad8628c2154137893886e59c4f7ef9b5e"
SHAPE_CSV_SHA = "ea654e136c00db741283e9aadc3743db08c379f71551da01184bb856047aa218"
SLOTS = tuple(range(1,17))
SCORED = (13,14,15,16)
N_BOOTSTRAP = 20000
BOOTSTRAP_SEED = 781309
CAPACITIES = (30.,30.1)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


@lru_cache(maxsize=65000)
def seconds(text):
    parsed = datetime.fromisoformat(text.replace("Z","+00:00"))
    if parsed.tzinfo is None or parsed.microsecond:
        raise ValueError(f"Invalid UTC archive clock: {text}")
    return int(parsed.timestamp())


@lru_cache(maxsize=65000)
def civil_date(epoch):
    return datetime.fromtimestamp(epoch,STANFORD).date().isoformat()


def read_minutes(file):
    assert digest(file)==METER_SHA
    original={}
    with file.open() as source:
        for row in csv.DictReader(source):
            wall = datetime.fromisoformat(row["Date"])
            assert wall.tzinfo is None and wall.second==wall.microsecond==0
            candidate = wall.replace(tzinfo=STANFORD,fold=0)
            assert candidate.utcoffset()==wall.replace(tzinfo=STANFORD,fold=1).utcoffset()
            stamp=int(candidate.timestamp())
            reading=float(row["Huang_E4102_kW"])
            assert stamp not in original and isfinite(reading)
            original[stamp]=reading
    return original


@lru_cache(maxsize=12500)
def quarter(original_key):
    start=original_key
    slots=range(start,start+900,60)
    if all(t in raw for t in slots):
        return fsum(raw[t] for t in slots)/15
    return None


def read_truth_label(label):
    return float(label) if label.strip() else None


def initial_counts():
    return {"planned":0,"observed":0,"changed_observed":0,"changed_any":0}


def verify_pair(baseline, alternative):
    assert digest(baseline)==SOURCE_SHA
    with gzip.open(alternative,"rb") as payload:
        assert sha256(payload.read()).hexdigest()==SHAPE_CSV_SHA
    issues=defaultdict(dict)
    daily=defaultdict(lambda:[0,[],[]])
    months=defaultdict(initial_counts)
    observed_labels=0
    total=0
    max_observation_difference=0.
    max_step_change=0.
    with gzip.open(baseline,"rt",newline="") as source,gzip.open(alternative,"rt",newline="") as candidate:
        old_rows=csv.DictReader(source)
        new_rows=csv.DictReader(candidate)
        assert old_rows.fieldnames==new_rows.fieldnames
        for old,new in zip(old_rows,new_rows,strict=True):
            before=float(old.pop("prediction"))
            after=float(new.pop("prediction"))
            assert old==new and isfinite(before) and isfinite(after)
            issue=seconds(old["issue_utc"])
            target=seconds(old["target_start_utc"])
            stop=seconds(old["target_end_utc"])
            step=int(old["step"])
            assert old["zone"]=="1" and float(old["capacity"])==30.0
            assert step in SLOTS and step not in issues[issue]
            assert target==issue+(step-1)*900 and stop==target+900
            assert seconds(old["history_end_utc"])<=issue
            assert old["scored"]==str(step in SCORED)
            expected=quarter(target)
            reported=read_truth_label(old["observed"])
            assert (expected is None)==(reported is None)
            if expected is not None:
                observed_labels+=1
                delta=abs(expected-reported)
                max_observation_difference=max(max_observation_difference,delta)
                assert delta<=5.1e-9
            issues[issue][step]=(before,after)
            total+=1
            change=abs(after-before)
            if step not in SCORED:
                assert change==0
                continue
            max_step_change=max(change,max_step_change)
            assert change<=1+1e-10
            day=civil_date(target)
            month=months[day[:7]]
            month["planned"]+=1
            month["changed_any"]+=change!=0
            if expected is None:
                continue
            month["observed"]+=1
            month["changed_observed"]+=change!=0
            error=daily[day]
            error[0]+=1
            error[1].append((before-expected)**2)
            error[2].append((after-expected)**2)
    assert len(issues)==10497 and total==167952 and observed_labels==67208
    means=[]
    for issue,steps in issues.items():
        assert sorted(steps)==list(SLOTS)
        a=fsum(steps[s][0] for s in SCORED)/len(SCORED)
        b=fsum(steps[s][1] for s in SCORED)/len(SCORED)
        means.append(abs(a-b))
    assert max(means)<=1e-10
    audit = {"rows_checked":total,"rows_with_raw_quarter":observed_labels,
             "raw_meter_minutes":len(raw),"issued_windows_with_verified_four_step_mean":len(means),
             "mean_bit_equal_issues":sum(x==0 for x in means),"maximum_mean_difference_kw":max(means),
             "maximum_changed_step_kw":max_step_change,
             "maximum_exported_truth_rounding_error_kw":max_observation_difference,
             "unscored_steps_bit_equal":True,"original_scoring_mask_exact":True,
             "months":dict(sorted(months.items()))}
    group = defaultdict(list)
    for d,(n,e0,e1) in sorted(daily.items()):
        group[d[:7]].append((d,n,fsum(e0),fsum(e1)))
    return audit,dict(group)


def scores(rows,cap):
    n=sum(r[1] for r in rows)
    e0,e1=(fsum(r[col] for r in rows) for col in (2,3))
    values=[100*(1-sqrt(error/n)/cap) for error in (e0,e1)]
    return values[0],values[1],values[1]-values[0]


def interval(sorted_vals):
    def point(q):
        pos=q*(len(sorted_vals)-1)
        j=int(pos)
        return sorted_vals[j]+(pos-j)*(sorted_vals[j+1]-sorted_vals[j])
    return [point(q) for q in (.025,.5,.975)]


def block_bootstrap(months, block):
    rng=Random(BOOTSTRAP_SEED+block)
    series={month:[] for month in months}
    series["minimum_month"]=[]
    for values in months.values():
        dates=[date.fromisoformat(r[0]) for r in values]
        assert all((b-a).days==1 for a,b in zip(dates,dates[1:]))
    for _ in range(N_BOOTSTRAP):
        old_scores,new_scores=[],[]
        for month,days in months.items():
            n=len(days)
            sampled=[]
            while len(sampled)<n:
                start=rng.randrange(n-block+1)
                sampled.extend(days[start:start+block])
            old,new,delta=scores(sampled[:n],30.)
            series[month].append(delta)
            old_scores.append(old)
            new_scores.append(new)
        series["minimum_month"].append(min(new_scores)-min(old_scores))
    return {m:{"change_pp_percentiles_2p5_50_97p5":interval(sorted(v)),
               "fraction_positive_change":sum(x>1.e-10 for x in v)/len(v)}
            for m,v in series.items()}


def main():
    parser=ArgumentParser(description=__doc__)
    for name in ("meter","baseline","alternative","output"):
        parser.add_argument("--"+name,required=True,type=Path)
    a=parser.parse_args()
    global raw
    raw=read_minutes(a.meter)
    verified,days=verify_pair(a.baseline,a.alternative)
    assert set(days)=={"2019-09","2019-10"}
    numbers={}
    for c in CAPACITIES:
        m={}
        for month,series in days.items():
            before,after,gain=scores(series,c)
            m[month]={"baseline":before,"alternative":after,"change_pp":gain,
                      "first_target_date":series[0][0],"last_target_date":series[-1][0],
                      "covered_target_days":len(series),"alternative_reaches_95":after>=95.}
        scores_before=[r["baseline"] for r in m.values()]
        scores_after=[r["alternative"] for r in m.values()]
        numbers[str(c)]={"months":m,"equal_weight_baseline":fsum(scores_before)/len(m),
                         "equal_weight_alternative":fsum(scores_after)/len(m),
                         "minimum_month_gain_pp":min(scores_after)-min(scores_before)}
    results={"meter_sha256":METER_SHA,"baseline_sha256":SOURCE_SHA,
             "alternative_sha256":digest(a.alternative),"canonical_alternative_sha256":SHAPE_SHA,
             "alternative_uncompressed_csv_sha256":SHAPE_CSV_SHA,
             "verifier_sha256":digest(Path(__file__)),"exact_pair_checks":verified,"scores_at_capacity_kw":numbers,
             "paired_date_block_uncertainty": {
                 "definition":"Non-circular moving blocks of observed target dates, sampled within each month. Each sampled day retains its exact scoring row count.",
                 "draws_per_block_length":N_BOOTSTRAP,"paired_at_capacity_kw":30.,
                 "one_day":block_bootstrap(days,1),"three_consecutive_days":block_bootstrap(days,3)}}
    a.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    print(a.output)


if __name__=="__main__":
    main()
