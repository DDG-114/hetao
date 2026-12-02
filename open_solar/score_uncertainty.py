"""Paired, calendar-block uncertainty for the observed Stanford months and the 15 distinct GEFCom months."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def samples(length, width, runs, rng):
    starts=rng.integers(0,length,(runs,int(np.ceil(length/width))))
    return ((starts[:,:,None]+np.arange(width))%length).reshape(runs,-1)[:,:length]


def summarize(dataset,product,unit,count,point,draws):
    results=[]
    for label,v,array in (("上一轮",point[0],draws[:,0]),("本轮",point[1],draws[:,1]),
                          ("本轮减上一轮",point[1]-point[0],draws[:,1]-draws[:,0])):
        lo,hi=np.quantile(array,[.025,.975])
        results.append({"数据集":dataset,"时域":product,"指标":"RMSE准确率","方案":label,"重采样单位":unit,
                        "原始单位数":count,"实算值":v,"区间下限":lo,"区间上限":hi,"重复数":len(array)})
    return results


def stanford(old,new,rng,runs,capacity=30.):
    keys=["zone","issue_utc","target_start_utc","step"]
    cols=[*keys,"observed","prediction","scored","capacity"]
    pair=[pd.read_csv(f,usecols=cols).set_index(keys).sort_index() for f in (old,new)]
    if not pair[0].index.is_unique or not pair[0].index.equals(pair[1].index) or not pair[0].scored.equals(pair[1].scored):
        raise ValueError("Stanford output origins differ")
    np.testing.assert_allclose(pair[0].observed,pair[1].observed,equal_nan=True,atol=1e-8,rtol=0)
    if not all(df.capacity.eq(30.).all() for df in pair):
        raise ValueError("Mismatched Stanford power normalization")
    mask=pair[0].scored & pair[0].observed.notna()
    local=pd.to_datetime(pair[0][mask].index.get_level_values("target_start_utc"),utc=True).tz_convert("America/Los_Angeles")
    table=pd.DataFrame({"month":local.strftime("%Y-%m"),"day":local.date,"n":1})
    for j,df in enumerate(pair):
        error=(df.prediction[mask]-df.observed[mask]).to_numpy()/capacity
        table[str(j)]=error**2
    point,draws,total=[],[],0
    for _,g in table.groupby("month"):
        by=g.groupby("day")[["n","0","1"]].sum()
        if not (np.diff(pd.to_datetime(by.index).as_unit("s").asi8)==86400).all():
            raise ValueError("Observed Stanford dates in this calendar month need an explicit missing-day rule")
        chosen=samples(len(by),3,runs,rng)
        vals=by.to_numpy()
        def metric(sums):
            return 100*(1-np.sqrt(sums[...,1:]/sums[...,0,None]))
        point.append(metric(vals.sum(axis=0)))
        draws.append(metric(vals[chosen].sum(axis=1)))
        total+=len(vals)
    return summarize("SKIPP’D","日前 D+1","每个实测月内连续三个当地日",total,np.mean(point,axis=0),np.mean(draws,axis=0))


def gefcom(old,new,rng,runs,products=("near","4h","d1")):
    rows=[]
    names={"near":"1 小时","4h":"第 4 小时","d1":"日前 D+1"}
    for product in products:
        label=names[product]
        scores=[]
        months=[]
        for t in range(1,16):
            rel=Path(f"gefcom_task_{t:02d}")/product/"audit_monthly.csv"
            a,b=[pd.read_csv(root/rel).query("observed > 0").set_index(["month","zone"]).sort_index() for root in (old,new)]
            dates=a.index.get_level_values("month").unique()
            if (not a.index.equals(b.index) or not a.observed.equals(b.observed) or
                    len(dates)!=1 or len(a)!=3):
                raise ValueError("Paired contest month or stations differ")
            months.append(dates[0])
            scores.append([a.rmse_accuracy.mean(),b.rmse_accuracy.mean()])
        if list(pd.period_range(months[0],periods=15,freq="M").astype(str))!=months:
            raise ValueError("Expected 15 non-overlapping consecutive contest months")
        scores=np.asarray(scores)
        chosen=samples(len(scores),3,runs,rng)
        rows.extend(summarize("GEFCom2014",label,"连续三个原赛自然月，同步抽三个站",len(scores),
                    scores.mean(axis=0),scores[chosen].mean(axis=1)))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("stanford-old","stanford-new","gefcom-old","gefcom-new"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--stanford-labels",nargs=2,default=("上一轮","本轮"))
    p.add_argument("--gefcom-labels",nargs=2,default=("上一轮","本轮"))
    p.add_argument("--gefcom-products",nargs="+",choices=("near","4h","d1"),default=("near","4h","d1"))
    p.add_argument("--stanford-capacity",type=float,choices=(30.,30.1),default=30.)
    a=p.parse_args()
    for dataset,before,after in (("stanford",a.stanford_old,a.stanford_new),
                                 ("gefcom",a.gefcom_old,a.gefcom_new)):
        if (before is None)!=(after is None):
            p.error(f"Pass both --{dataset}-old and --{dataset}-new to compare {dataset}")
    if a.stanford_old is None and a.gefcom_old is None:
        p.error("Supply at least one pair of forecast archives")
    rng=np.random.default_rng(114)
    rows=[]
    if a.stanford_old is not None:
        rows.extend(stanford(a.stanford_old,a.stanford_new,rng,5000,a.stanford_capacity))
    if a.gefcom_old is not None:
        rows.extend(gefcom(a.gefcom_old,a.gefcom_new,rng,5000,a.gefcom_products))
    for row in rows:
        old,new=a.stanford_labels if row["数据集"]=="SKIPP’D" else a.gefcom_labels
        row["方案"]={"上一轮":old,"本轮":new,"本轮减上一轮":new+" 减 "+old}[row["方案"]]
    pd.DataFrame(rows).to_csv(a.output,index=False,encoding="utf-8-sig",float_format="%.5f")
