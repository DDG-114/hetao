"""Freeze cross-round choices from validation, then score only those models on the test set."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


def catalog(root, variant):
    rows = []
    for path in sorted(root.glob("*/*/frozen.json")):
        candidate = json.loads(path.read_text())
        group = path.parent.parent.name
        ds, task = ("skippd",1) if group=="skippd_2019" else ("gefcom",int(group.split("_")[-1]))
        rows.append({"dataset":ds,"task":task,"product":path.parent.name,
                     "coverage":candidate.get("coverage","calendar"),"variant":variant,
                     "relative_freeze":str(path.relative_to(root)),
                     "candidate_sha256":sha256(path.read_bytes()).hexdigest(),
                     "candidate":candidate["candidate"],"margin":candidate["margin"],
                     "validation_mae":candidate["mae_accuracy"],"validation_rmse":candidate["rmse_accuracy"]})
    return rows


def freeze(args):
    if args.output.exists():
        raise FileExistsError(f"Release selection already exists: {args.output}")
    selected = {}
    keys = None
    for source in args.catalogs:
        rows = json.loads(source.read_text())
        present = set()
        for r in rows:
            if r["coverage"]!=args.coverage:
                raise ValueError("Cannot compare different split definitions")
            key = (r["dataset"],r["task"],r["product"])
            present.add(key)
            if key not in selected or r["margin"]>selected[key]["margin"]:
                selected[key] = r
        if keys is not None and present!=keys:
            raise ValueError("Validation campaigns do not cover the same products")
        if len(rows)!=len(present):
            raise ValueError("Duplicate fit key")
        keys=present
    expected = {(ds,task,p) for ds,tasks in (("skippd",[1]),("gefcom",range(1,16)))
                if args.coverage=="calendar" or ds=="skippd" for task in tasks for p in ("near","4h","d1")}
    if keys!=expected:
        raise ValueError("Incomplete validation campaign")
    manifest = {"frozen_at_utc":datetime.now(timezone.utc).isoformat(),"coverage":args.coverage,
                "criterion":"highest own validation margin, ties follow catalogue order",
                "selection":[selected[k] for k in sorted(selected)]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp=args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n")
    temp.replace(args.output)


def score_group(job):
    from open_solar.audit import audit
    from open_solar.run import worker
    args, rows = job
    ds, task=rows[0]["dataset"],rows[0]["task"]
    args.dataset=ds
    args.products=",".join(r["product"] for r in rows)
    args.phase="test"
    if ds=="gefcom":
        args.weather=None
        args.regional=None
    for r in rows:
        path=args.run/r["relative_freeze"]
        if sha256(path.read_bytes()).hexdigest()!=r["candidate_sha256"]:
            raise ValueError(f"Model freeze changed: {path}")
    worker((args,task))
    for r in rows:
        result=audit(args.run,args.data,ds,task,r["product"])
        print(ds,task,r["product"],"raw score verified",result["observed_scoring_points"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest="action",required=True)
    cat=sp.add_parser("catalog")
    cat.add_argument("--run",type=Path,required=True)
    cat.add_argument("--variant",required=True)
    choose=sp.add_parser("freeze")
    choose.add_argument("--catalogs",type=Path,nargs="+",required=True)
    choose.add_argument("--coverage",default="calendar",choices=["calendar","available"])
    choose.add_argument("--output",required=True,type=Path)
    score=sp.add_parser("score")
    score.add_argument("--manifest",required=True,type=Path)
    score.add_argument("--variant",required=True)
    score.add_argument("--run",required=True,type=Path)
    score.add_argument("--data",required=True,type=Path)
    score.add_argument("--weather",type=Path)
    score.add_argument("--regional",type=Path)
    score.add_argument("--threads",type=int,default=2)
    score.add_argument("--jobs",type=int,default=4)
    args=p.parse_args()
    if args.action=="catalog":
        print(json.dumps(catalog(args.run,args.variant),ensure_ascii=False))
    elif args.action=="freeze":
        freeze(args)
    else:
        manifest=json.loads(args.manifest.read_text())
        args.coverage=manifest["coverage"]
        tasks={}
        for r in manifest["selection"]:
            if r["variant"]==args.variant:
                tasks.setdefault((r["dataset"],r["task"]),[]).append(r)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(score_group,[(args,rows) for rows in tasks.values()]))


if __name__=="__main__":
    main()
