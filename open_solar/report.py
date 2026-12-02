"""Summarise audited exports, preserving separate protocols and task-level evidence."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(root):
    details, monthly, files, groups = [], [], {}, {}
    order={"near":"1", "4h":"2", "d1":"3"}

    def record(protocol, ds, task, name, folder, frozen, validation):
        scores = json.loads((folder/"audit.json").read_text())
        if not (scores["raw_truth_verified"] and scores["availability_verified_under_configured_lags"]):
            raise ValueError(f"Incomplete verification in {folder}")
        a, r = scores["mae_accuracy"],scores["rmse_accuracy"]
        group = (protocol,ds,order[name],name)
        groups.setdefault(group,[]).append((a,r,scores["observed_scoring_points"],
                                            scores["expected_scoring_points"],validation))
        if name=="near":
            horizon="15 分钟" if ds=="SKIPP’D" else "1 小时"
        else:
            horizon="第 4 小时" if name=="4h" else "日前 D+1"
        common={"切分或复核":protocol,"数据集":ds,"任务或年份":task,"预测时域":horizon}
        details.append({**common,"验证MAE准确率%":validation[0],"验证RMSE准确率%":validation[1],
            "测试MAE准确率%":a,"测试RMSE准确率%":r,
            "有真值评分点":scores["observed_scoring_points"],"计划评分点":scores["expected_scoring_points"],
            "每次输出点数":scores["output_steps_per_issue"],"冻结模型":frozen,
            "预测文件":str((folder/"test_predictions.csv.gz").relative_to(root))})
        with (folder/"audit_monthly.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                monthly.append({**common,"电站":row["zone"],"月份":row["month"],"计划评分点":row["expected"],
                    "有真值评分点":row["observed"],"MAE准确率%":row["mae_accuracy"],
                    "RMSE准确率%":row["rmse_accuracy"]})

    for cov,label in (("calendar","主实验"),("available","观测区间切分")):
        mf=root/f"selection_{cov}.json"
        files[mf]=digest(mf)
        for d in json.loads(mf.read_text())["selection"]:
            key=root/"evidence"/d["variant"]/d["relative_freeze"]
            if digest(key)!=d["candidate_sha256"]:
                raise ValueError(f"Changed selection {key}")
            saved=json.loads(key.read_text())
            for model,ref in saved["model_digests"].items():
                if digest(key.parent/model)!=ref:
                    raise ValueError(f"Changed fitted model {model}")
            ds="SKIPP’D" if d["dataset"]=="skippd" else "GEFCom2014"
            record(label,ds,2019 if ds=="SKIPP’D" else d["task"],d["product"],key.parent,
                   d["candidate"],(d["validation_mae"],d["validation_rmse"]))
    june=root/"evidence/official_june/gefcom_task_15"
    for name in order:
        if (june/name/"audit.json").is_file():
            record("官方 2014-06 外推","GEFCom2014",15,name,june/name,"沿用任务 15 主实验",("",""))
    extension=root/"evidence/multiyear"
    for year in (2018,2019):
        folder=extension/f"skippd_{year}/d1"
        if (folder/"audit.json").is_file():
            saved=json.loads((folder/"frozen.json").read_text())
            record(f"多年历史追加 {year}","SKIPP’D",year,"d1",folder,saved["candidate"],
                   (saved["mae_accuracy"],saved["rmse_accuracy"]))
    flux=root/"evidence/shortwave/skippd_2019/d1"
    if (flux/"audit.json").is_file():
        saved=json.loads((flux/"frozen.json").read_text())
        record("区域辐射追加 2019","SKIPP’D",2019,"d1",flux,saved["candidate"],
               (saved["mae_accuracy"],saved["rmse_accuracy"]))
    hourly = root/"evidence/hourly/skippd_2019/d1"
    if (hourly/"audit.json").is_file():
        saved = json.loads((hourly/"frozen.json").read_text())
        timing = json.loads((hourly/"timing_audit.json").read_text())
        if (not timing["reproduced_original_forecast"] or timing["max_history_cutoff_lead_seconds"]>0 or
                any(digest(hourly/f)!=h for f,h in saved["models"].items())):
            raise ValueError("Stanford hourly irradiance or correction timing does not match its freeze")
        record("逐小时辐射与偏差校正","SKIPP’D",2019,"d1",hourly,saved["candidate"],
               (saved["mae_accuracy"],saved["rmse_accuracy"]))
    cfs=root/"evidence/cfs"
    for folder in sorted(cfs.glob("gefcom_task_*/*")):
        if (folder/"audit.json").is_file():
            saved=json.loads((folder/"frozen.json").read_text())
            task=int(folder.parent.name.split("_")[-1])
            record("业务天气追加","GEFCom2014",task,folder.name,folder,saved["candidate"],
                   (saved["mae_accuracy"],saved["rmse_accuracy"]))
    for name in order:
        folder=cfs/"official_june/gefcom_task_15"/name
        if (folder/"audit.json").is_file():
            record("业务天气六月外推","GEFCom2014",15,name,folder,"沿用业务天气追加任务 15",("",""))
    panel = root/"evidence/panel"
    if (panel/"selection.json").exists():
        choices = json.loads((panel/"selection.json").read_text())
        if len(choices)!=45:
            raise ValueError("Incomplete set of frozen panel models")
        for relative, checksum in choices.items():
            frozen = panel/relative
            if digest(frozen)!=checksum:
                raise ValueError(f"Changed panel selection {frozen}")
            selected = json.loads(frozen.read_text())
            for file, expected in selected["models"].items():
                if digest(frozen.parent/file)!=expected:
                    raise ValueError(f"Changed panel estimator {file}")
            group, name = frozen.parent.parent.name, frozen.parent.name
            task = int(group.split("_")[-1])
            validation = selected["mae_accuracy"], selected["rmse_accuracy"]
            replays = [("场站与机场云况追加",panel),("机场观测延迟三小时",panel/"delay180"),
                       ("原赛逐月外推",panel/"official_rolling")]
            if task==15:
                replays.append(("场站云况六月外推",panel/"official_june"))
            for label, base in replays:
                folder = base/group/name
                timing = json.loads((folder/"airport_audit.json").read_text())
                if timing["min_observation_age_minutes"]<timing["buffer_minutes"]:
                    raise ValueError(f"Invalid archived airport timing for {folder}")
                record(label,"GEFCom2014",task,name,folder,selected["candidate"],validation)
    japan = root/"evidence/jma"
    if (japan/"selection.json").is_file():
        matrix = json.loads((japan/"selection.json").read_text())
        if len(matrix)!=45:
            raise ValueError("Incomplete set of Japanese operational-weather fits")
        for key,h in matrix.items():
            freeze = japan/key
            selected = json.loads(freeze.read_text())
            if (digest(freeze)!=h or digest(freeze.parent/"validation_candidates.csv")!=selected["validation_sha256"] or
                any(digest(freeze.parent/f)!=v for f,v in selected["models"].items())):
                raise ValueError(f"Changed JMA fit or validation record {freeze}")
            group,name = freeze.parent.parent.name,freeze.parent.name
            validation = selected["mae_accuracy"],selected["rmse_accuracy"]
            for label, base in (("日本业务预报追加",japan),("日本业务预报原赛逐月",japan/"official_rolling")):
                folder = base/group/name
                when = json.loads((folder/"jma_audit.json").read_text())
                if when["earliest_hours_from_archive_to_issue"]<0 or when["checked_cycle_delay_hours"]!=6:
                    raise ValueError(f"JMA archive availability failed in {folder}")
                record(label,"GEFCom2014",int(group.split("_")[-1]),name,folder,selected["candidate"],validation)
    summary=[]
    for (protocol,ds,_,name),rows in sorted(groups.items()):
        threshold=96 if name=="near" else 95
        a,r=(mean(x[i] for x in rows) for i in (0,1))
        horizon=({"near":"15 分钟" if ds=="SKIPP’D" else "1 小时","4h":"第 4 小时","d1":"日前 D+1"})[name]
        threshold_scores=[x for x in rows if x[1]>=threshold and (name!="near" or x[0]>=97)]
        summary.append({"切分或复核":protocol,"数据集":ds,"预测时域":horizon,"任务数":len(rows),
            "测试MAE准确率%":round(a,5),"测试RMSE准确率%":round(r,5),
            "RMSE门槛%":threshold,"RMSE超出门槛百分点":round(r-threshold,5),
            "短临MAE门槛%":97 if name=="near" else "",
            "短临MAE达标任务数":sum(x[0]>=97 for x in rows) if name=="near" else "",
            "达到该时域全部数值门槛的任务数":len(threshold_scores),
            "有真值评分点":sum(x[2] for x in rows),"计划评分点":sum(x[3] for x in rows),
            "分辨率": "实测 15 分钟" if ds=="SKIPP’D" else "实测 1 小时，PPT 小时实验"})
    write_csv(root/"验收汇总.csv",summary)
    write_csv(root/"逐任务成绩.csv",details)
    write_csv(root/"逐站逐月成绩.csv",monthly)
    for folder in (root/"evidence",root/"inputs",root/"references",root/"source"):
        for path in folder.rglob("*"):
            if path.is_file() and not path.name.startswith("."):
                files[path]=digest(path)
    (root/"证据文件.sha256").write_text("".join(f"{h}  {p.relative_to(root)}\n" for p,h in sorted(files.items())))
    print(f"{len(details)} audited products, {len(monthly)} station-month records, {len(files)} evidence files")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
