"""Independently compare all scored GEFCom forecasts against EPS and frozen controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


from . import gefcom_point_summary as point_summary
from open_solar.run import file_hash, save_json


def summarize(output, coverage_file):
    report = json.loads(coverage_file.read_text())
    point_summary.LABELS = {
        "prediction":"validation_frozen",
        "operational_prediction":"previous_operational",
        "proxy_prediction":"matched_proxy",
        "point_prediction":"matched_location",
    }
    for branch,lag in (("official_rolling",6),("delay_sensitivity",24)):
        table = point_summary.collect(output,branch)
        scores = point_summary.summary(table)
        for score in scores:
            clock,period=score["clock"],score["product"]
            expected = next(m for m in report if (m["clock"],m["product"],m["buffer_hours"])==(clock,period,lag))
            actual = []
            for task in range(1,16):
                folder = output/clock/branch/f"gefcom_task_{task:02d}"/period
                check = json.loads((folder/"eps_audit.json").read_text())
                if not check["frozen_cfs_baseline_exact_match"]:
                    raise ValueError("Paired frozen forecast failed its comparison")
                actual.append(check["scored_with_eps"])
            if actual != [m["scored_with_eps"] for m in expected["tasks"]] or score["scored_points"]!=expected["scored_observed"]:
                raise ValueError("Scored source coverage changed between independent clock test and output")
            score["scored_with_eps"] = sum(actual)
            score["scored_with_same_utc_day_edition"] = expected["scored_with_same_utc_day_edition"]
            score["recorded_release_age_hours_quantiles"] = expected["recorded_release_age_hours_quantiles"]
            score["paired_interpretation"] = {"previous_operational":"frozen NOAA CFSv2",
                "matched_proxy":"matched residual model without JMA EPSW","matched_location":"matched residual model using JMA EPSW"}
        table.to_csv(output.parent/(branch+".csv"),index=False,float_format="%.8f")
        save_json(output.parent/(branch+".json"),scores)
    branches = ("","official_rolling","delay_sensitivity")
    forecast_count = 0
    total = {}
    for branch in branches:
        files = list(output.glob(f"*/{branch + '/' if branch else ''}gefcom_task_*/*/eps_audit.json"))
        if len(files)!=45:
            raise ValueError("Missing export audit for a frozen model")
        forecast_count += len(files)
        total[branch or "original_test"] = {str(path.relative_to(output)):file_hash(path) for path in sorted(files)}
    save_json(output.parent/"eps_comparison_audit.json",{"original_forecast_audits":forecast_count,
        "selection_sha256":file_hash(output/"selection.json"),"coverage_sha256":file_hash(coverage_file),"audit_digests":total})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--coverage",type=Path,required=True)
    a=p.parse_args()
    summarize(a.output,a.coverage)
