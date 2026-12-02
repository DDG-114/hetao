"""Quantify the squared-error reduction required by the award in each measured station-month."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .nameplate import CAPACITY


def station_months(folder, zone_clock, capacity, dataset, product, model, task):
    columns = ["zone", "issue_utc", "step", "target_start_utc", "observed", "prediction", "scored", "capacity"]
    frame = pd.read_csv(folder / "test_predictions.csv.gz", usecols=columns)
    measured = frame.loc[frame.scored & frame.observed.notna()].copy()
    if measured.duplicated(["zone", "issue_utc", "step"]).any() or not np.isfinite(measured.prediction).all():
        raise ValueError(f"Duplicate issued forecast or invalid power in {folder}")
    clock = pd.to_datetime(measured.target_start_utc, utc=True, format="mixed").dt.tz_convert(zone_clock)
    measured["date"] = clock.dt.strftime("%Y-%m-%d")
    measured["month"] = measured.date.str[:7]
    measured["squared"] = (measured.prediction - measured.observed) ** 2
    audits = pd.read_csv(folder / "audit_monthly.csv").query("observed > 0").set_index(["zone", "month"])
    results = []
    groups = measured.groupby(["zone", "month"])
    if set(groups.groups) != set(audits.index):
        raise ValueError(f"Months with original meter readings differ in {folder}")
    for (site, month), rows in groups:
        score = audits.loc[(site, month)]
        sse = rows.squared.sum()
        n = len(rows)
        previous_capacity = rows.capacity.iloc[0]
        rmse = np.sqrt(sse / n)
        if (not rows.capacity.eq(previous_capacity).all() or n != score.observed
                or abs(100 * (1 - rmse / previous_capacity) - score.rmse_accuracy) > 1e-5):
            raise ValueError(f"Independent meter audit could not be reproduced for {site}, {month}")
        allowed = n * (capacity * 0.05) ** 2
        reduction = max(0., sse - allowed)
        by_day = rows.groupby("date").squared.sum()
        results.append({"数据集":dataset, "起报时钟":zone_clock, "时域":product, "模型":model, "任务":task,
                        "站点":site, "评分月":month, "有实测的预测点数":n, "不重复实测时点":rows.target_start_utc.nunique(),
                        "实测日数":len(by_day),
                        "功率单位":"kW" if dataset == "SKIPP’D" else "装机容量比例", "装机容量":capacity,
                        "实际RMSE":rmse, "达标RMSE上限":capacity * 0.05, "RMSE准确率%":100 * (1 - rmse / capacity),
                        "实际平方误差和":sse, "达标允许平方误差和":allowed, "还需减少平方误差和":reduction,
                        "还需减少的平方误差%":100 * reduction / sse if sse else 0.,
                        "误差最大日期":by_day.idxmax(), "该日占本月平方误差%":100 * by_day.max() / sse if sse else 0.})
    return results


def write(root, output):
    forecasts = root / "evidence"
    rows = []
    methods = [("discussion", "前一晚预报员天气讨论", CAPACITY),
               ("coastal", "七地云况和短波辐射", CAPACITY)]
    for variant, label, capacity in (
        ("ndfd", "屋顶所在网格的数字云量预报", CAPACITY),
        ("revision_west", "西侧云图和GEFS时次订正", 30.0),
        ("gefs_amplitude_gate", "低辐照幅度订正", 30.0),
    ):
        if (forecasts / variant / "skippd_2019/d1/audit_monthly.csv").is_file():
            methods.append((variant, label, capacity))
    for method, label, capacity in methods:
        rows.extend(station_months(forecasts / method / "skippd_2019/d1", "America/Los_Angeles", capacity,
                                   "SKIPP’D", "日前 D+1", label, "2019"))
    for clock, timezone, name, label in (("utc", "UTC", "4h", "第 4 小时"),
                                         ("utc", "UTC", "d1", "日前 D+1"),
                                         ("local", "Australia/Sydney", "d1", "日前 D+1")):
        series = []
        for task in range(1, 16):
            folder = forecasts / "operational" / clock / "official_rolling" / f"gefcom_task_{task:02d}" / name
            result = station_months(folder, timezone, 1., "GEFCom2014", label, "六小时天气更新", str(task))
            if len(result) != 3 or len({r["评分月"] for r in result}) != 1:
                raise ValueError(f"Expected one contest month for the three sites in {folder}")
            series.append(result[0]["评分月"])
            rows.extend(result)
        if series != list(pd.period_range(series[0], periods=15, freq="M").astype(str)):
            raise ValueError("Contest months overlap or have gaps")
    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig", float_format="%.7f")


def local_day_mask(issue, target):
    """Compare dates on the Sydney clock after locating each first target in elapsed time."""
    start = (issue + pd.Timedelta(hours=1)).dt.tz_convert("Australia/Sydney")
    if not start.dt.hour.eq(0).all() or not start.dt.minute.eq(0).all():
        raise ValueError("Expected origins one real hour before local midnight")
    return start.dt.date.eq(target.dt.tz_convert("Australia/Sydney").dt.date)


def compare_daylight_days(root, output):
    base = root / "evidence/operational/local/official_rolling"
    result = []
    for task in range(1, 16):
        folder = base / f"gefcom_task_{task:02d}/d1"
        frame = pd.read_csv(folder / "test_predictions.csv.gz", usecols=[
            "zone", "issue_utc", "target_start_utc", "step", "scored", "observed", "prediction"])
        issue = pd.to_datetime(frame.issue_utc, utc=True, format="mixed")
        target = pd.to_datetime(frame.target_start_utc, utc=True, format="mixed")
        if not frame.scored.equals(frame.step.le(24)) or not target.equals(issue + pd.to_timedelta(frame.step, unit="h")):
            raise ValueError("Issued product differs from the registered 24-hour rule")
        frame["date_mask"] = local_day_mask(issue, target)
        frame["month"] = target.dt.tz_convert("Australia/Sydney").dt.strftime("%Y-%m")
        frame["sq"] = (frame.prediction - frame.observed) ** 2
        audits = pd.read_csv(folder / "audit_monthly.csv").query("observed > 0").set_index(["zone", "month"])
        for (site, month), a in audits.iterrows():
            part = frame.loc[(frame.zone == site) & (frame.month == month) & frame.observed.notna()]
            fixed = part.loc[part.scored]
            civil = part.loc[part.date_mask]
            fixed_score = 100 * (1 - np.sqrt(fixed.sq.mean()))
            civil_score = 100 * (1 - np.sqrt(civil.sq.mean()))
            if len(fixed) != a.observed or abs(a.rmse_accuracy - fixed_score) > 1e-5 or civil.target_start_utc.duplicated().any():
                raise ValueError("Original audit differs or the midnight-to-midnight rule repeats observations")
            result.append({"任务":task, "站点":site, "当地月":month, "固定24小时有实测的预测点":len(fixed),
                           "固定24小时重复使用的实测时点数":len(fixed) - fixed.target_start_utc.nunique(),
                           "当地零点到零点实测点":len(civil), "增加的有实测预测点":int((part.date_mask & ~part.scored).sum()),
                           "移除的有实测预测点":int((~part.date_mask & part.scored).sum()),
                           "固定24小时RMSE准确率%":fixed_score, "零点到零点RMSE准确率%":civil_score,
                           "准确率变化百分点":civil_score-fixed_score})
    pd.DataFrame(result).to_csv(output, index=False, encoding="utf-8-sig", float_format="%.7f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-midnight-output", type=Path)
    args = parser.parse_args()
    write(args.root, args.output)
    if args.local_midnight_output:
        compare_daylight_days(args.root, args.local_midnight_output)
