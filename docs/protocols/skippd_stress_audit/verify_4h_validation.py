"""Verify the previously saved step-13 to step-16 Stanford validation predictions."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
import json
from math import isclose, isfinite
from pathlib import Path

from stanford_block_audit import CAP, LOCAL, METERSHA, TICK, date, digest, raw_meter, score, utc, verify_obs


PREDICTION_SHA = "3b12da959e3740ba6c57111039139910547b528d3a117451f6ed968fa2ca051e"
SELECTED_FREEZE_SHA = "a0fb1e6e2d989e65785931c572505052f8fd52c0a16a64bb97fc7c73f9ea7170"
MONTHLY_SHA = "2cbcc29c8e460676fa7228622fc61e8cfe6d74729a258e005478e326bb343110"


def main():
    parser = ArgumentParser(description=__doc__)
    for item in ("predictions", "meter", "delivery", "output"):
        parser.add_argument("--"+item, required=True, type=Path)
    a = parser.parse_args()
    ref = a.delivery / "evidence/regional/skippd_2019/4h"
    assert digest(a.predictions) == PREDICTION_SHA
    assert digest(ref/"frozen.json") == SELECTED_FREEZE_SHA
    assert digest(ref/"validation_monthly.csv") == MONTHLY_SHA
    parent = a.predictions.parent/"frozen.json"
    assert digest(parent) == SELECTED_FREEZE_SHA
    freeze = json.loads((ref/"frozen.json").read_text())
    train_cutoff = utc(freeze["validation_start"])
    formal_test_cutoff = utc(freeze["test_start"])
    observed = raw_meter(a.meter)
    issues = defaultdict(set)
    months = defaultdict(list)
    with gzip.open(a.predictions,"rt",newline="") as source:
        actual = csv.DictReader(source)
        for r in actual:
            i, t, end, h = (utc(r[k]) for k in ("issue_utc","target_start_utc","target_end_utc","history_end_utc"))
            step = int(r["step"])
            assert 13 <= step <= 16 and r["zone"] == "1" and r["scored"] == "True" and float(r["capacity"]) == CAP
            assert step not in issues[i] and h <= i and t == i + (step-1)*TICK and t + TICK == end
            assert train_cutoff <= i and end <= formal_test_cutoff
            for k, delay in (("weather_cycle_utc",6),("regional_cycle_utc",4)):
                if r[k].strip():
                    assert utc(r[k]) + (delay*4)*TICK <= i
            assert isfinite(float(r["prediction"]))
            verify_obs(r["observed"],observed.get(t))
            assert t in observed
            issues[i].add(step)
            months[date(t)[:7]].append((i,t,step,observed[t],float(r["prediction"])))
    assert all(s == {13,14,15,16} for s in issues.values())
    measures = {month:score(rows) for month,rows in months.items()}
    all_rows = sum(list(months.values()),[])
    assert len(all_rows) == freeze["validation_scoring_points"] == 13956
    with (ref/"validation_monthly.csv").open() as f:
        checks = list(csv.DictReader(f))
    assert len(checks) == len(measures)
    for signed in checks:
        tag = signed["month"]
        result = measures[tag[:4]+"-"+tag[4:]]
        assert int(signed["points"]) == result["observed"]
        for key in ("rmse_accuracy","mae_accuracy"):
            assert isclose(result[key],float(signed[key]),rel_tol=0,abs_tol=2e-7)
    to_local = lambda t:t.astimezone(LOCAL).isoformat()
    receipt = {"product":"4h", "purpose":"previous chronological validation; steps 13 through 16",
               "archive_name": a.predictions.name, "archive_sha256": PREDICTION_SHA,
               "source_meter_sha256": METERSHA, "selected_model_sha256": SELECTED_FREEZE_SHA,
               "validation_monthly_sha256": MONTHLY_SHA,
               "audit_script_sha256":digest(Path(__file__)),
               "frozen_model":freeze["candidate"],"frozen_training_cutoff_local":to_local(train_cutoff),
               "formal_test_cutoff_local":to_local(formal_test_cutoff),
               "first_issue_local":to_local(min(issues)),"last_issue_local":to_local(max(issues)),
               "first_target_start_local":to_local(min(r[1] for r in all_rows)),
               "last_target_end_local":to_local(max(r[1] for r in all_rows)+TICK),
               "issuing_times":len(issues),"verified_rows":len(all_rows),"monthly":measures}
    a.output.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(a.output)


if __name__ == "__main__":
    main()
