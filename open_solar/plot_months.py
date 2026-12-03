"""Plot the monthly award scores directly from the two published, independently checked CSV tables."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def draw(tables, path, font=None):
    names = {item.name for item in font_manager.fontManager.ttflist}
    if font:
        font_manager.fontManager.addfont(font)
        family = font_manager.FontProperties(fname=font).get_name()
    else:
        family = next((n for n in ("Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
                                   "PingFang SC", "WenQuanYi Zen Hei") if n in names), None)
    zh = bool(family)
    def label(cn, en):
        return cn if zh else en
    plt.rcParams.update({"font.family":family or "DejaVu Sans","font.size":10,"axes.unicode_minus":False,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.spines.left":False})
    stanford = read(tables/"Stanford按额定容量逐月.csv")
    gefcom = read(tables/"GEFCom原赛逐站逐月.csv")
    cases = {row["切分或复核"] for row in gefcom}
    fixed = "预登记半力度云况修正"
    shape = "屋顶几何形状订正"
    has_fixed = all(fixed+horizon+"原赛逐月" in cases for horizon in ("第4小时","UTC日前","当地日前"))
    shape_model = shape if any(r["方案"]==shape for r in stanford) else "主实验"
    fig, (left,right) = plt.subplots(1,2,figsize=(13.3,5.45),gridspec_kw={"width_ratios":[.95,1.52]})
    fig.subplots_adjust(left=.115,right=.975,bottom=.23,top=.72,wspace=.36)
    fig.text(.055,.93,label("公开光伏预测的逐月准确率","Monthly solar forecast accuracy"),fontsize=23,weight="bold",color="#143643")
    scoring_caption = label("Stanford 按火花奖 30.0 kW 评分，GEFCom 使用原始小时电表",
                            "Stanford uses the award's 30.0 kW rating. GEFCom uses the original hourly meters.")
    if has_fixed:
        scoring_caption += label("，显示预登记半力度试验", " The GEFCom chart shows the preregistered half-strength run.")
    fig.text(.055,.855,scoring_caption,fontsize=11,color="#456873")
    blue,orange,green = "#156082","#c05625","#16796c"
    items = [("主实验","15 分钟","MAE",97.),("主实验","15 分钟","RMSE",96.),
             (shape_model,"第 4 小时","RMSE",95.),("低辐照幅度订正","日前 D+1","RMSE",95.)]
    labels=[]
    months = ("2019-09","2019-10")
    for index,(model,horizon,metric,threshold) in enumerate(items):
        name = {"15 分钟":label("15 分钟","15 min"),"第 4 小时":label("第 4 小时","4th hour"),
                "日前 D+1":label("日前","Day ahead")}[horizon]
        labels.append(f"{name}  {metric}\n{label('门槛','Threshold')} {threshold:g}%")
        for j,month in enumerate(months):
            found=[r for r in stanford if (r["方案"],r["时域"],r["月份"])==(model,horizon,month) and int(r["有效评分点"])>0]
            award_rows = [r for r in found if float(r["装机容量kW_DC"])==30.]
            if award_rows:
                found = award_rows
            if len(found)!=1:
                raise ValueError(f"Missing or duplicated measured Stanford month {model} {horizon} {month}")
            accuracy=float(found[0]["30kW口径"+metric+"准确率%"])
            y=3-index+(.13 if j==0 else -.13)
            margin=accuracy-threshold
            color=(blue,orange)[j]
            left.plot(margin,y,"o" if j==0 else "s",color=color,markersize=6,
                      label=(label("9 月","September"),label("10 月","October"))[j] if index==0 else None)
            offset,align = (-6,"right") if margin<0 else (6,"left")
            left.annotate(f"{accuracy:.2f}%",(margin,y),xytext=(offset,0),textcoords="offset points",
                          va="center",ha=align,fontsize=8.7,color=color)
    left.set_title("Stanford SKIPP’D · 2019",loc="left",fontsize=16,fontfamily="DejaVu Sans",weight="bold",pad=14,color="#143643")
    left.set_yticks([3,2,1,0],labels)
    left.tick_params(axis="y",length=0,pad=8,labelsize=9)
    left.set_xlim(-1.03,3.11)
    left.set_ylim(-.52,3.52)
    left.axvline(0,color="#41535a",linestyle=(0,(4,3)),linewidth=1.1)
    left.set_xlabel(label("相对门槛的差值（百分点）","Difference from threshold (percentage points)"),labelpad=8)
    left.legend(loc="upper left",bbox_to_anchor=(-.02,-.28),ncol=2,frameon=False,handletextpad=.3)
    prefix = "近月电表偏差订正" if "近月电表偏差订正第4小时原赛逐月" in cases else "堪培拉机场预报"
    tail = "样本外大幅误差校准"
    utc_day = tail if tail+"UTC日前原赛逐月" in cases else prefix
    local_day = tail if tail+"当地日前原赛逐月" in cases else prefix
    if has_fixed:
        prefix = utc_day = local_day = fixed
    series=[(prefix+"第4小时原赛逐月","第 4 小时",label("第 4 小时","4th hour"),blue,"-","o"),
            (utc_day+"UTC日前原赛逐月","日前 D+1",label("UTC 日前","UTC day ahead"),orange,"--","s"),
            (local_day+"当地日前原赛逐月","日前 D+1",label("东澳当地日前","Local day ahead"),green,"-.","^")]
    shared=None
    for model,horizon,title,color,line,marker in series:
        by_month={}
        for row in gefcom:
            if (row["切分或复核"],row["预测时域"])!=(model,horizon) or int(row["有真值评分点"])==0:
                continue
            site=row["电站"]
            sites=by_month.setdefault(row["月份"],{})
            if site in sites:
                raise ValueError("Repeated site and month in contest data")
            sites[site]=float(row["RMSE准确率%"])
        keys=sorted(by_month)
        if len(keys)!=15 or any(len(sites)!=3 for sites in by_month.values()) or (shared is not None and keys!=shared):
            raise ValueError("Expected 15 identical contest months with three sites")
        shared=keys
        right.plot(range(15),[mean(by_month[k].values()) for k in keys],linestyle=line,marker=marker,
                   linewidth=1.8,markersize=4,color=color,label=title)
    right.axhline(95,color="#41535a",linestyle=(0,(4,3)),linewidth=1.15)
    right.text(14,95.18,label("门槛 95%","95% threshold"),ha="right",color="#41535a",fontsize=9)
    right.set_xlim(-.3,14.3)
    right.set_ylim(87.5,96.1)
    right.set_yticks([88,90,92,94,96])
    right.set_xticks([0,3,6,9,12,14],[shared[i] for i in (0,3,6,9,12,14)],fontsize=9)
    right.set_title("GEFCom2014 Solar",loc="left",fontsize=16,fontfamily="DejaVu Sans",weight="bold",pad=14,color="#143643")
    right.set_ylabel(label("三站平均 RMSE 准确率（%）","Mean RMSE accuracy across three sites (%)"))
    right.set_xlabel(label("原赛目标月","Original contest month"),labelpad=8)
    right.legend(loc="upper center",bbox_to_anchor=(.5,-.28),ncol=3,frameon=False,handlelength=2,columnspacing=1.0,fontsize=9)
    for ax in (left,right):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dbe3e5",linewidth=.8)
        ax.spines["bottom"].set_color("#b8c6ca")
        ax.tick_params(color="#b8c6ca",labelcolor="#304c58")
    fig.savefig(path,dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--font",type=Path)
    args=p.parse_args()
    draw(args.tables,args.output,args.font)
