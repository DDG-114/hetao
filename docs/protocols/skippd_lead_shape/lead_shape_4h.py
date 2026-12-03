"""Fit, freeze and replay fourth-hour zero-mean quarter-hour shape calibration."""

from argparse import ArgumentParser
import csv
from datetime import timezone, datetime
from functools import lru_cache
import gzip
import json
from math import cos, exp, fsum, pi, radians, sin, isclose
from pathlib import Path
from statistics import mean

from causal_4h_residual import FIT_END, TEST_START, monthly, read_pretest_meter, validation
from goal_4h_exploratory import prediction_copy, write_once
from stanford_block_audit import CAP, FORECAST_FILES, TICK, UTC, digest, forecast, group, raw_meter, utc
from verify_4h_validation import PREDICTION_SHA

FAMILIES = ("flat", "geometry_global", "geometry_conditioned")
INTENSITIES = (.25,.5,1.)
MIN_SCORE = 95.
NUMERICAL_MARGIN = 1e-9
RATIO_CUT = .65
MIN_GROUP_ISSUES = 48
MAX_QUARTER_CHANGE = 1.


@lru_cache(maxsize=17000)
def geometry(t):
    midpoint = t + TICK/2
    local_hour = midpoint.hour + midpoint.minute/60 + midpoint.second/3600
    day = midpoint.timetuple().tm_yday
    phase = 2*pi/365 * (day-1 + (local_hour-12)/24)
    eq = 229.18*(.000075 + .001868*cos(phase) - .032077*sin(phase)
                 - .014615*cos(2*phase) - .040849*sin(2*phase))
    dec = (.006918 - .399912*cos(phase) + .070257*sin(phase) - .006758*cos(2*phase)
           + .000907*sin(2*phase) - .002697*cos(3*phase) + .00148*sin(3*phase))
    hour_angle = radians((local_hour*60 + 4*(-122.174) + eq)/4 - 180)
    lat = radians(37.427)
    up = sin(lat)*sin(dec) + cos(lat)*cos(dec)*cos(hour_angle)
    if up <= 0:
        return 0.
    east = -cos(dec)*sin(hour_angle)
    north = cos(lat)*sin(dec) - sin(lat)*cos(dec)*cos(hour_angle)
    tilt, azimuth = radians(22.5), radians(195.)
    beam = up*cos(tilt) + (east*sin(azimuth)+north*cos(azimuth))*sin(tilt)
    orbit = 1 + .033*cos(2*pi*day/365)
    return CAP*.92*orbit*(.12*up+max(beam,0)*exp(-.14/max(up,.03)))


def issue_records(rows):
    out=[]
    for issue,records in group(rows,lambda row:row[0]).items():
        records=sorted(records,key=lambda row:row[2])
        assert [r[2] for r in records]==[13,14,15,16]
        original=[r[-1] for r in records]
        anchor=fsum(original)/4
        sun=[geometry(r[1]) for r in records]
        sunbar=fsum(sun)/4
        analog=[anchor*q/sunbar for q in sun] if min(sun)>0 and sunbar>=1 and anchor>.25 else None
        out.append((issue,records,anchor,anchor/sunbar if sunbar else 0.,analog))
    return out


def slope(records, kind):
    numerator, denominator = [], []
    for _,rows,anchor,_,geo in records:
        target = [anchor]*4 if kind=="flat" else geo
        for row,value in zip(rows,target):
            diff=value-row[-1]
            numerator.append(diff*(row[-2]-row[-1]))
            denominator.append(diff*diff)
    denom=fsum(denominator)
    return min(1.,max(0.,fsum(numerator)/denom)) if denom>0 else 0.


def fit(issues):
    mature=[x for x in issues if x[4] is not None and x[1][-1][1]+TICK<=FIT_END
            and all(r[-2] is not None for r in x[1])]
    low,high=([x for x in mature if (x[3]<RATIO_CUT)==want_low] for want_low in (True,False))
    common=slope(mature,"geometry")
    fit_coefficients={k:slope(x,"geometry") if len(x)>=MIN_GROUP_ISSUES else common
                      for k,x in (("low",low),("high",high))}
    return {"flat":slope(mature,"flat"),"geometry_global":common,"geometry_conditioned":fit_coefficients,
            "fit_issues":len(mature),"class_fit_issues":{"low":len(low),"high":len(high)}}


def amend(issues,coefficients,family,intensity):
    out=[]
    for _,rows,anchor,proxy,geo in issues:
        if geo is None:
            out.extend(rows)
            continue
        target = [anchor]*4 if family=="flat" else geo
        coefficient = coefficients[family]
        if isinstance(coefficient,dict):
            coefficient = coefficient["low" if proxy<RATIO_CUT else "high"]
        raw = [(expected-row[-1])*coefficient*intensity for row,expected in zip(rows,target)]
        residual_mean=fsum(raw)/4
        shape=[d-residual_mean for d in raw]
        peak=max(map(abs,shape))
        limiter=min(1.,MAX_QUARTER_CHANGE/peak) if peak else 1.
        updated = [r[-1]+delta*limiter for r,delta in zip(rows,shape)]
        assert abs(fsum(updated)/4-anchor)<1e-10
        assert all(abs(old[-1]-new)<=MAX_QUARTER_CHANGE+1e-10 for old,new in zip(rows,updated))
        out.extend((*row[:4],value) for row,value in zip(rows,updated))
    return out


def registration(a):
    data=(a.registration.parent/"registration.sha256").read_text().strip().split()
    assert data==[digest(a.registration),a.registration.name]
    return data[0]


def development(a,reg):
    rows=validation(a.validation,read_pretest_meter(a.meter))
    issues=issue_records(rows)
    fitted=fit(issues)
    after=[x for x in issues if x[0]>=FIT_END and x[1][-1][1]+TICK<=TEST_START]
    base=monthly([r for x in after for r in x[1]])
    assert set(base)=={"2019-08","2019-09"}
    floor=min(m["rmse_accuracy"] for m in base.values())
    rank=[]
    for fname in FAMILIES:
        for strength in INTENSITIES:
            run=monthly(amend(after,fitted,fname,strength))
            minimum=min(m["rmse_accuracy"] for m in run.values())
            rank.append({"family":fname,"intensity":strength,"monthly":run,"worst":minimum,
                         "worst_gain_pp":minimum-floor,"qualifies":minimum>=MIN_SCORE and minimum-floor>NUMERICAL_MARGIN})
    rank.sort(key=lambda r:(-r["worst"],r["intensity"],FAMILIES.index(r["family"])))
    pick=next((x for x in rank if x["qualifies"]),None)
    report={"registration_sha256":reg,"source_code_sha256":digest(Path(__file__)),
            "validation_archive_sha256":PREDICTION_SHA,"fit_cutoff_utc":FIT_END.isoformat(),
            "selection_issue_count":len(after),"fit":fitted,"baseline":base,
            "results":rank,"selected":pick,"formal_rows_opened":False}
    path=a.output/"development.json"
    write_once(path,report)
    if pick is not None:
        write_once(a.output/"frozen.json",{"registration_sha256":reg,"development_sha256":digest(path),
                  "source_code_sha256":digest(Path(__file__)),"freeze_utc":datetime.now(timezone.utc).isoformat(),
                  "selected":pick,"coefficients":fitted})
    print(path)


def check_columns(base,changed):
    counts={"changed_issue":set(),"changed_scored_rows":0}
    with gzip.open(base,"rt",newline="") as a,gzip.open(changed,"rt",newline="") as b:
        first,second=csv.DictReader(a),csv.DictReader(b)
        assert first.fieldnames==second.fieldnames
        for left,right in zip(first,second,strict=True):
            p,q=float(left.pop("prediction")),float(right.pop("prediction"))
            assert left==right
            if p!=q:
                assert left["scored"]=="True" and geometry(utc(left["target_start_utc"]))>0
                counts["changed_issue"].add(left["issue_utc"])
                counts["changed_scored_rows"]+=1
    counts["changed_issue"]=len(counts["changed_issue"])
    return counts


def formal(a,reg):
    frozen=a.output/"frozen.json"
    sealed=json.loads(frozen.read_text())
    assert sealed["registration_sha256"]==reg and sealed["development_sha256"]==digest(a.output/"development.json")
    assert sealed["source_code_sha256"]==digest(Path(__file__)) and sealed["selected"]["qualifies"]
    path=a.delivery/FORECAST_FILES["4h"]
    entries={r.removeprefix("./"):d for d,r in (l.split("  ",1) for l in
             (a.delivery/"证据文件.sha256").read_text().splitlines())}
    assert digest(path)==entries[FORECAST_FILES["4h"]]
    meter=raw_meter(a.meter)
    old,structure=forecast(path,"4h",meter)
    issued=issue_records(old)
    rule=sealed["selected"]
    updated=amend(issued,sealed["coefficients"],rule["family"],rule["intensity"])
    dest=a.output/"formal_predictions.csv.gz"
    prediction_copy(path,dest,{r[:3]:r[-1] for r in updated})
    counts=check_columns(path,dest)
    checked,structure_after=forecast(dest,"4h",meter)
    assert structure==structure_after and [r[:4] for r in checked]==[r[:4] for r in old]
    assert monthly(checked)==monthly(updated)
    left,right=issue_records(old),issue_records(checked)
    assert all(isclose(x[2],y[2],abs_tol=1e-10,rel_tol=0) for x,y in zip(left,right,strict=True))
    baseline,trial=monthly(old),monthly(checked)
    months=list(m for m,x in baseline.items() if x["observed"])
    assert months==["2019-09","2019-10"]
    pair={m:{"points":baseline[m]["observed"],"old":baseline[m]["rmse_accuracy"],
             "new":trial[m]["rmse_accuracy"]} for m in months}
    old_floor=min(x["old"] for x in pair.values())
    new_floor=min(x["new"] for x in pair.values())
    report={"freeze_sha256":digest(frozen),"source_prediction_sha256":digest(path),
            "output_prediction_sha256":digest(dest),"issue_shape_mean_preserved":True,
            "unchanged_issue_timing_raw_meter_and_score_mask":True,"verification":counts,
            "monthly":pair, "worst_change_pp":new_floor-old_floor,
            "mean_old":mean(x["old"] for x in pair.values()),"mean_new":mean(x["new"] for x in pair.values()),
            "qualification":new_floor>=MIN_SCORE and new_floor-old_floor>NUMERICAL_MARGIN}
    write_once(a.output/"independent_formal_receipt.json",report)
    print(a.output/"independent_formal_receipt.json")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("development","formal"),required=True)
    for name in ("validation","meter","delivery","output","registration"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    (development if a.mode=="development" else formal)(a,registration(a))
