"""Summarize the paired fixed-arm scores by Southern Hemisphere season, without changing forecasts."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
from hashlib import sha256

SEASONS = ("summer","summer","autumn","autumn","autumn","winter","winter","winter","spring","spring","spring","summer")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table",type=Path,required=True)
    p.add_argument("--receipt",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    received=json.loads(a.receipt.read_text())
    assert sha256(a.table.read_bytes()).hexdigest()==received["station_month_sha256"]
    months=defaultdict(list)
    with a.table.open(encoding="utf-8-sig",newline="") as handle:
        for row in csv.DictReader(handle):
            key=tuple(row[field] for field in ("stage","clock","product","month"))
            months[key].append((int(row["zone"]),float(row["fixed"]),float(row["best_frozen"])))
    groups=defaultdict(list)
    for (stage,clock,product,month),stations in months.items():
        assert sorted(site for site,_,_ in stations)==[1,2,3]
        basis=mean(before for _,_,before in stations)
        fixed=mean(current for _,current,_ in stations)
        groups[stage,clock,product,SEASONS[int(month[-2:])-1]].append((month,basis,fixed))
    assert len(months)==90 and len(groups)==24
    rows=[]
    for (stage,clock,product,season), group in sorted(groups.items()):
        before=mean(f[1] for f in group)
        fixed=mean(f[2] for f in group)
        rows.append({"stage":stage,"clock":clock,"product":product,"season":season,
                     "months":len(group),"fixed_4h_or_d1_accuracy":fixed,"best_other_frozen_accuracy":before,
                     "delta_percentage_points":fixed-before,
                     "positive_months":sum(f[2]>f[1] for f in group),
                     "scored_months":" ".join(sorted(f[0] for f in group))})
    with a.output.open("w",encoding="utf-8",newline="") as handle:
        output=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator="\n")
        output.writeheader()
        output.writerows(rows)
    for row in rows:
        if row["stage"]=="official":
            print(row["clock"],row["product"],row["season"],row["months"],f"{row['delta_percentage_points']:+.5f}")


if __name__=="__main__":
    main()
