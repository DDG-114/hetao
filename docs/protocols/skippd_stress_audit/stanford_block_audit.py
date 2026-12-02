"""Recheck sealed Stanford scores, daylight windows and paired target-day stress."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from math import cos, sin, sqrt, pi, radians, isfinite, isclose
from pathlib import Path
from random import Random
from zoneinfo import ZoneInfo

UTC = timezone.utc
LOCAL = ZoneInfo("America/Los_Angeles")
TICK = timedelta(minutes=15)
CAP = 30.0
METERSHA = "b7f39a4a50bf050427be54cc45dc09fb78652593577e27c33f7a26d0302e3157"
DRAWS = 20000
LATEST = "evidence/gefs_amplitude_gate/skippd_2019/d1/"
PRETEST = "references/gefs_amplitude_gate/"
FORECAST_FILES = {
    "d1": LATEST + "test_predictions.csv.gz",
    "predecessor": "evidence/revision_west/skippd_2019/d1/test_predictions.csv.gz",
    "4h": "evidence/regional/skippd_2019/4h/test_predictions.csv.gz",
    "near": "evidence/regional/skippd_2019/near/test_predictions.csv.gz",
}


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


@lru_cache(maxsize=60000)
def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(UTC)


@lru_cache(maxsize=60000)
def date(stamp):
    return stamp.astimezone(LOCAL).date().isoformat()


def raw_meter(path):
    assert digest(path) == METERSHA
    seen = set()
    quarters = defaultdict(list)
    with path.open() as source:
        for row in csv.DictReader(source):
            wall = datetime.fromisoformat(row["Date"])
            local = wall.replace(tzinfo=LOCAL, fold=0)
            assert local.utcoffset() == wall.replace(tzinfo=LOCAL, fold=1).utcoffset()
            stamp = local.astimezone(UTC)
            value = float(row["Huang_E4102_kW"])
            assert stamp not in seen and not stamp.second and not stamp.microsecond and isfinite(value)
            seen.add(stamp)
            left = stamp.replace(minute=stamp.minute - stamp.minute % 15)
            quarters[left].append(value)
    return {time: sum(values)/15 for time, values in quarters.items() if len(values) == 15}


def verify_obs(observed, truth):
    if truth is None:
        assert observed == "" or not isfinite(float(observed))
    else:
        assert isclose(float(observed), truth, rel_tol=0, abs_tol=1e-7)


def forecast(path, product, meter):
    width = {"near": 1, "4h": 16, "d1": 288}[product]
    issuances = defaultdict(int)
    scoring = []
    counts = Counter()
    with gzip.open(path, "rt", newline="") as source:
        for row in csv.DictReader(source):
            i, t, end = (utc(row[col]) for col in ("issue_utc", "target_start_utc", "target_end_utc"))
            step = int(row["step"])
            assert 1 <= step <= width and row["zone"] == "1" and float(row["capacity"]) == CAP
            bit = 1 << (step - 1)
            assert not issuances[i] & bit
            issuances[i] |= bit
            assert end == t + TICK and t == i + TICK * (step - (product != "d1"))
            assert utc(row["history_end_utc"]) <= i
            if product == "d1" and step == 1:
                first = t.astimezone(LOCAL)
                assert first.hour == first.minute == 0
            scored = step <= 96 if product == "d1" else step >= 13 if product == "4h" else step == 1
            assert row["scored"] == str(scored)
            pred = float(row["prediction"])
            assert isfinite(pred)
            observed = meter.get(t)
            verify_obs(row["observed"], observed)
            counts["product_rows"] += 1
            counts["product_rows_with_meter"] += observed is not None
            if scored:
                scoring.append((i, t, step, observed, pred))
    assert all(mask == (1 << width) - 1 for mask in issuances.values())
    return scoring, {**counts, "issuing_times": len(issuances), "steps_per_issue": width}


@lru_cache(maxsize=65000)
def sun_up(stamp):
    midpoint = stamp + TICK / 2
    h = midpoint.hour + midpoint.minute/60 + midpoint.second/3600
    phase = 2*pi/365 * (midpoint.timetuple().tm_yday - 1 + (h - 12)/24)
    eq = 229.18*(.000075 + .001868*cos(phase) - .032077*sin(phase)
                 - .014615*cos(2*phase) - .040849*sin(2*phase))
    d = (.006918 - .399912*cos(phase) + .070257*sin(phase) - .006758*cos(2*phase)
         + .000907*sin(2*phase) - .002697*cos(3*phase) + .00148*sin(3*phase))
    angle = radians((h*60 + 4*(-122.174) + eq)/4 - 180)
    lat = radians(37.427)
    return sin(lat)*sin(d) + cos(lat)*cos(d)*cos(angle) > 0


def accuracy(sse, n):
    return 100*(1 - sqrt(sse/n)/CAP)


def score(rows):
    errors = [prediction - truth for _, _, _, truth, prediction in rows if truth is not None]
    n = len(errors)
    sse = sum(e*e for e in errors)
    return {"planned": len(rows), "observed": n, "sse_kw2": sse,
            "rmse_accuracy": accuracy(sse, n) if n else None,
            "mae_accuracy": 100*(1 - sum(map(abs, errors))/(n*CAP)) if n else None}


def ppt_pass(s, product):
    if not s["observed"]:
        return None
    if product == "near":
        return s["mae_accuracy"] >= 97 and s["rmse_accuracy"] >= 96
    return s["rmse_accuracy"] >= 95


def group(rows, key):
    out = defaultdict(list)
    for row in rows:
        out[key(row)].append(row)
    return dict(sorted(out.items()))


def monthly(rows, product):
    result = {}
    for month, points in group(rows, lambda r: date(r[1])[:7]).items():
        days = {d: score(pts) for d, pts in group(points, lambda r: date(r[1])).items()}
        days = {d: s for d, s in days.items() if s["observed"]}
        s = score(points)
        result[month] = {
            "formal": {**s, "passes_ppt": ppt_pass(s, product)},
            "daylight_only_diagnostic": score([r for r in points if sun_up(r[1])]),
            "first_observed_date": min(days) if days else None,
            "last_observed_date": max(days) if days else None,
            "observed_dates": len(days),
            "dates_below_monthly_threshold_diagnostic": [d for d, s in days.items() if not ppt_pass(s, product)],
        }
    return result


def pair_days(new, old, qinfo, weather, gate):
    assert [r[:4] for r in new] == [r[:4] for r in old]
    result = defaultdict(lambda: defaultdict(float))
    for a, b in zip(new, old):
        i, t, _, observed, pred = a
        past = b[-1]
        info = qinfo[(i, t)]
        d = date(t)
        triggered = weather[d]["triggered"] == "True"
        assert (float(weather[d]["daily_gefs_ratio"]) <= gate) == triggered
        assert sun_up(t) == (float(info["geometry_kw"]) > 0) and info["day"] == d
        assert abs(float(info["candidate_kw"]) - pred) < 1e-7 and abs(float(info["baseline_kw"]) - past) < 1e-7
        changed = abs(pred - past) > 1e-9
        if changed:
            assert triggered and sun_up(t) and int(info["latest_receipt_utc"]) <= i.timestamp()
        if observed is None:
            continue
        row = result[d]
        row["n"] += 1
        row["n_daylight"] += sun_up(t)
        row["changed"] += changed
        row["new"] += (pred-observed)**2
        row["old"] += (past-observed)**2
        row["new_daylight"] += (pred-observed)**2*sun_up(t)
        row["old_daylight"] += (past-observed)**2*sun_up(t)
        for field, value in (("truth_kwh", observed), ("old_kwh", past), ("new_kwh", pred)):
            row[field] += value/4
    return [{"date": d, **row, "triggered": weather[d]["triggered"] == "True",
             "daily_gefs_ratio": float(weather[d]["daily_gefs_ratio"]),
             "sse_reduction_kw2": row["old"] - row["new"]} for d, row in sorted(result.items())]


def paired_score(days, only_light=False):
    tag = "_daylight" if only_light else ""
    n = sum(d["n"+tag] for d in days)
    old, new = (sum(d[m+tag] for d in days) for m in ("old", "new"))
    result = {"dates": len(days), "points": int(n), "old_sse_kw2": old, "new_sse_kw2": new}
    if n:
        a, b = accuracy(old, n), accuracy(new, n)
        result.update(old_accuracy=a, new_accuracy=b, change_pp=b-a)
    return result


def intervals(values):
    ordered = sorted(values)
    quantiles = []
    for q in (.025,.5,.975):
        at = (len(ordered)-1)*q
        i = int(at)
        quantiles.append(ordered[i] + (at-i)*(ordered[i+1]-ordered[i]))
    return quantiles


def resample(months, length, seed):
    rng = Random(seed)
    metrics = ("old_accuracy", "new_accuracy", "change_pp")
    distributions = {m: defaultdict(list) for m in (*months, "equal_weight_months")}
    for _ in range(DRAWS):
        for m, days in months.items():
            picks = []
            for step in range(0,len(days),length):
                start = rng.randrange(len(days))
                picks.extend(days[(start+j) % len(days)] for j in range(min(length,len(days)-step)))
            trial = paired_score(picks)
            for field in metrics:
                distributions[m][field].append(trial[field])
        for field in metrics:
            distributions["equal_weight_months"][field].append(
                sum(distributions[m][field][-1] for m in months)/len(months))
    return {month: {**{field + "_q025_q50_q975": intervals(dist[field]) for field in metrics},
                    "fraction_positive_change": sum(n > 1e-10 for n in dist["change_pp"])/DRAWS,
                    "fraction_reaching_95": sum(n >= 95 for n in dist["new_accuracy"])/DRAWS}
            for month, dist in distributions.items()}


def earlier_validation(path, receipt, meter):
    assert receipt["gate_triggers"] == 0
    rows = []
    with gzip.open(path, "rt", newline="") as source:
        for r in csv.DictReader(source):
            i,t = (datetime.fromtimestamp(int(r[k]),UTC) for k in ("issue_utc","target_start_utc"))
            step = int(r["step"])
            assert t == i + TICK * step and t in meter and 1 <= step <= 96
            verify_obs(str(float(r["truth"])*CAP),meter[t])
            rows.append((i,t,step,meter[t],float(r["prediction_kw"])))
    assert len(rows) == len({(r[0],r[2]) for r in rows}) == 35*96
    total = score(rows)
    assert abs(total["rmse_accuracy"] - receipt["original"]["rmse_accuracy_pct"]) < 1e-7
    return {"all_aug09_sep12": total,
            "aug09_aug31": score([r for r in rows if date(r[1]).startswith("2019-08")]),
            "sep01_sep12": score([r for r in rows if date(r[1]).startswith("2019-09")]),
            "sep13_present": any(date(r[1]) == "2019-09-13" for r in rows),
            "same_for_candidate_and_predecessor_without_triggers": True}


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("delivery","meter","output"):
        p.add_argument("--"+name,required=True,type=Path)
    a = p.parse_args()
    manifest = a.delivery/"证据文件.sha256"
    signed = {line.split("  ", 1)[1].removeprefix("./"):line.split("  ", 1)[0]
              for line in manifest.read_text().splitlines()}
    checked = {}
    def get(rel):
        path = a.delivery/rel
        actual = digest(path)
        assert actual == signed[rel], rel
        checked[rel] = actual
        return path
    meter = raw_meter(a.meter)
    products = {name: forecast(get(rel),"d1" if name=="predecessor" else name,meter)
                for name,rel in FORECAST_FILES.items()}
    with gzip.open(get(LATEST+"first_quarter_receipt.csv.gz"),"rt") as source:
        qinfo = {(datetime.fromtimestamp(int(r["issue"]),UTC),datetime.fromtimestamp(int(r["target"]),UTC)):r
                 for r in csv.DictReader(source)}
    with get(LATEST+"trigger_days.csv").open() as source:
        weather = {r["day"]:r for r in csv.DictReader(source)}
    gate = json.loads(get(PRETEST+"freeze.json").read_text())["gate"]
    daily = pair_days(products["d1"][0],products["predecessor"][0],qinfo,weather,gate)
    months = group(daily,lambda d:d["date"][:7])
    pre_seen = earlier_validation(get(PRETEST+"pretest.csv.gz"),
                                 json.loads(get(PRETEST+"pretest_receipt.json").read_text()),meter)
    stress = {}
    for month,day_pool in months.items():
        half = len(day_pool)//2
        stress[month] = {
            "calendar_first_15": paired_score([d for d in day_pool if int(d["date"][-2:])<=15]),
            "calendar_16_to_end": paired_score([d for d in day_pool if int(d["date"][-2:])>15]),
            "first_half_observed_dates": paired_score(day_pool[:half]),
            "second_half_observed_dates": paired_score(day_pool[half:]),
            "daylight_only": paired_score(day_pool,only_light=True),
            "candidate_rmse_accuracy_leave_one_date_out": {
                d["date"]: paired_score([x for x in day_pool if x is not d])["new_accuracy"] for d in day_pool},
        }
    result = {
        "capacity_kw": CAP, "signed_inputs": checked, "raw_meter_sha256": METERSHA,
        "delivery_manifest_sha256": digest(manifest), "audit_script_sha256": digest(Path(__file__)),
        "raw_dates_with_a_valid_quarter_by_month": dict(sorted(Counter(d[:7] for d in {date(t) for t in meter}).items())),
        "monthly": {name: {"output_verification": detail, "months": monthly(rows,"d1" if name=="predecessor" else name)}
                    for name,(rows,detail) in products.items()},
        "gate": gate, "scored_dates_with_prediction_changes": [x["date"] for x in daily if x["changed"]],
        "observed_low_radiation_regime": paired_score([d for d in daily if d["triggered"]]),
        "observed_other_weather": paired_score([d for d in daily if not d["triggered"]]),
        "sep_excluding_trigger_dates": paired_score([d for d in months["2019-09"] if not d["triggered"]]),
        "calendar_and_daylight_stress": stress, "earlier_validation": pre_seen,
        "daily_block_bootstrap": {"draws": DRAWS,"one_day":resample(months,1,711915),
                                  "moving_three_days_circular":resample(months,3,711916)},
    }
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (a.output/"daily_pairs.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(daily[0]))
        writer.writeheader()
        writer.writerows(daily)
    print(a.output/"receipt.json")


if __name__ == "__main__":
    main()
