"""Score the issued Stanford forecasts in kW using the dataset paper's 30.1 kW-DC nameplate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import file_hash, save_json

CAPACITY = 30.1
PAPER = "https://arxiv.org/pdf/2207.00913"
PRODUCTS = {"near":"15 分钟","4h":"第 4 小时","d1":"日前 D+1"}


def check(root,meter,out):
    out.mkdir(parents=True,exist_ok=True)
    chosen = json.loads((root/"selection_calendar.json").read_text())["selection"]
    experiments = []
    for item in chosen:
        if item["dataset"]=="skippd":
            freeze = root/"evidence"/item["variant"]/item["relative_freeze"]
            if file_hash(freeze)!=item["candidate_sha256"]:raise ValueError("Original validation choice differs")
            experiments.append(("主实验",item["product"],freeze.parent))
    for key,label in (("hourly","逐小时辐射与偏差校正"),("mos","邻近机场数值云量预报"),
                      ("bounds","历史云况条件功率范围"),("discussion","湾区预报员天气讨论"),("point","湾区逐点云况矩阵"),
                      ("coastal","海岸至内陆云况和辐射"),("ndfd","屋顶所在网格的数字云量预报"),
                      ("analogue","日内云况相似日"),("goes_day","起报前卫星云场"),
                      ("adaptive_day","历史误差动态组合"),("front_text","锋面低出力风险"),
                      ("front_hrrr","HRRR锋面低出力风险"),("front_gefs","GEFS低出力风险"),
                      ("front_combined","HRRR与GEFS低出力风险"),
                      ("front_gefs_calibrated","GEFS风险强度校准"),
                      ("front_combined_calibrated","HRRR与GEFS风险强度校准"),
                      ("gefs_member_four_moments","GEFS四成员原特征"),("gefs_member_four_events","GEFS四成员事件比例"),
                      ("gefs_member_four_seasonal","GEFS四成员季节加权"),("gefs_member_all_moments","GEFS全成员原特征"),
                      ("gefs_member_all_events","GEFS全成员事件比例"),("gefs_member_all_seasonal","GEFS全成员季节加权"),
                      ("gefs_member_west_four","GOES西侧与GEFS四成员"),("gefs_member_west_all","GOES西侧与GEFS全成员"),
                      ("phase_east","东侧云掩膜加相态"),("phase_west","西侧云掩膜加相态"),
                      ("revision_east","GEFS前后时次订正"),("revision_west","西侧云图和GEFS时次订正"),
                      ("transmission_mean","连续日照透过率校准"),("gefs_amplitude_gate","低辐照幅度订正")):
        folder = root/"evidence"/key/"skippd_2019/d1"
        if (folder/"test_predictions.csv.gz").is_file():experiments.append((label,"d1",folder))
    original = pd.read_csv(meter,parse_dates=["Date"]).set_index("Date")
    original.index = original.index.tz_localize("America/Los_Angeles",ambiguous="NaT",nonexistent="raise").tz_convert("UTC")
    measured = original.loc[original.index.notna(),"Huang_E4102_kW"].resample("15min").agg(["mean","count"])
    quarter = measured["mean"].where(measured["count"].eq(15))
    details,means,files = [],[],{}
    for label,product,folder in experiments:
        path = folder/"test_predictions.csv.gz"
        df = pd.read_csv(path,usecols=["zone","issue_utc","target_start_utc","step","observed","prediction","scored","capacity"])
        target = pd.to_datetime(df.target_start_utc,format="mixed",utc=True)
        issue = pd.to_datetime(df.issue_utc,format="mixed",utc=True)
        expected = df.step.eq(1) if product=="near" else df.step.between(13,16) if product=="4h" else df.step.between(1,96)
        if (not expected.equals(df.scored) or not df.capacity.eq(30.).all() or not np.isfinite(df.prediction).all()
                or df.duplicated(["zone","issue_utc","step"]).any()
                or not df.groupby(["zone","issue_utc"]).size().eq({"near":1,"4h":16,"d1":288}[product]).all()
                or not (target==issue+pd.to_timedelta((df.step-1+int(product=="d1"))*15,unit="min")).all()):
            raise ValueError("Forecast window differs from original product")
        observation = quarter.reindex(pd.DatetimeIndex(target)).to_numpy()
        np.testing.assert_allclose(observation,df.observed,rtol=0,atol=1e-7,equal_nan=True)
        first = df.loc[expected].assign(month=target[expected].dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m"))
        first["abs_error"] = np.abs(first.prediction.to_numpy()-observation[expected])
        first["squared_error"] = (first.prediction.to_numpy()-observation[expected])**2
        raw = first.groupby("month").agg(points=("observed","count"),planned=("step","size"),mae=("abs_error","mean"),mse=("squared_error","mean"))
        legacy = pd.read_csv(folder/"audit_monthly.csv",index_col="month")
        if raw.index.tolist()!=legacy.index.tolist() or not np.array_equal(raw.points,legacy.observed):
            raise ValueError("Monthly raw meter coverage differs")
        m = raw.mae.to_numpy()
        r = np.sqrt(raw.mse.to_numpy())
        for de,old in ((m,legacy.mae_accuracy),(r,legacy.rmse_accuracy)):
            np.testing.assert_allclose(100*(1-de/30.),old,rtol=0,atol=2e-5,equal_nan=True)
        valid = raw.points.to_numpy()>0
        ma,rm = 100*(1-m/CAPACITY),100*(1-r/CAPACITY)
        passed = (rm>=(96 if product=="near" else 95)) & ((ma>=97) if product=="near" else True)
        case = {"方案":label,"时域":PRODUCTS[product],"装机容量kW_DC":CAPACITY}
        for i,month in enumerate(raw.index):
            details.append({**case,"月份":month,"有效评分点":int(raw.points.iloc[i]),"计划评分点":int(raw.planned.iloc[i]),
                "MAE_kW":m[i],"RMSE_kW":r[i],"MAE准确率%":ma[i],"RMSE准确率%":rm[i],
                "30kW口径MAE准确率%":legacy.mae_accuracy.iloc[i],"30kW口径RMSE准确率%":legacy.rmse_accuracy.iloc[i],
                "当月达标":"是" if passed[i] else "否" if valid[i] else "缺测"})
        means.append({**case,"有实测月份":int(valid.sum()),"达标月数":int((valid&passed).sum()),
                      "有效评分点":int(raw.points.sum()),"MAE准确率%":float(ma[valid].mean()),
                      "RMSE准确率%":float(rm[valid].mean()),"30kW口径RMSE准确率%":float(legacy.rmse_accuracy.mean())})
        files[str(path.relative_to(root))]=file_hash(path)
    for name,rows in (("Stanford按额定容量逐月.csv",details),("Stanford按额定容量汇总.csv",means)):
        pd.DataFrame(rows).to_csv(out/name,index=False,encoding="utf-8-sig",float_format="%.7f")
    save_json(out/"nameplate_audit.json",{"source":PAPER,"published_nameplate_kW_DC":CAPACITY,
        "original_training_scale_kW":30.,"source_meter_sha256":file_hash(meter),"checked_files":files,
        "code_sha256":file_hash(Path(__file__)),"original_power_and_first_day_masks_reproduced":True})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--meter",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    check(a.root,a.meter,a.output)
