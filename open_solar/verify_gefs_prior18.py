"""Check compact GEFS predictor clocks, completeness, and independent raw pilot agreement."""
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def clock(day):
    return int(datetime.combine(day,time(0),timezone.utc).timestamp())


def validate(folder:Path, pilot:Path, dest:Path):
    path = folder/"stanford_gefs_front.npz"
    inventory = folder/"inventory.jsonl"
    described = json.loads((folder/"source.json").read_text())
    if described["sha256"]!=digest(path) or described["inventory_sha256"]!=digest(inventory):
        raise ValueError("Received compact GEFS data or object inventory is inconsistent")
    with np.load(path,allow_pickle=False) as c:
        table={k:c[k] for k in c.files}
    cycles, times, data, rec, flags = (table[k] for k in ("cycle","issue_utc","weather","received_utc","status"))
    begin,end = (date.fromisoformat(described[k]) for k in ("requested_first","requested_last"))
    days=[begin+timedelta(days=i) for i in range((end-begin).days+1)]
    np.testing.assert_array_equal(table["target_cycle"],[clock(d) for d in days])
    np.testing.assert_array_equal(cycles,table["target_cycle"]-6*3600)
    np.testing.assert_array_equal(table["leads"],table["target_leads"]+6)
    np.testing.assert_array_equal(cycles[:,None]+table["leads"][None,:]*3600,
                                  table["target_cycle"][:,None]+table["target_leads"][None,:]*3600)
    expected=[int(datetime.combine(d-timedelta(days=1),time(23,45),ZoneInfo("America/Los_Angeles")).timestamp()) for d in days]
    np.testing.assert_array_equal(times,expected)
    available = flags == 0
    if not np.array_equal(np.isfinite(data).all(axis=(3,4)),available):
        raise ValueError("Usable rows must have all fields and coordinates")
    if np.isfinite(data[~available]).any():
        raise ValueError("Unavailable GEFS information leaked into feature data")
    if np.any(rec[available]<np.broadcast_to(cycles[:,None,None],rec.shape)[available]):
        raise ValueError("GEFS publication appears to predate forecast")
    if not np.array_equal(available,(rec>=0)&(rec<=times[:,None,None])):
        raise ValueError("GEFS availability clock wrong")
    lead_idx={int(v):i for i,v in enumerate(table["leads"])}
    member_idx={str(v):i for i,v in enumerate(table["members"])}
    cyc_idx={int(t):i for i,t in enumerate(cycles)}
    known = {}
    for line in inventory.read_text().splitlines():
        row=json.loads(line)
        i,j,k=cyc_idx[row["cycle"]],lead_idx[row["lead"]],member_idx[row["member"]]
        if (i,j,k) in known:
            raise ValueError("Duplicate original GEFS lead/member/cycle receipt")
        if row["target_cycle"]!=int(table["target_cycle"][i]):
            raise ValueError("GEFS prior-cycle receipt matches a different target date")
        if (row["issue"],row["received_utc"],row["status"])!=(int(times[i]),int(rec[i,j,k]),str(table["status_labels"][flags[i,j,k]])):
            raise ValueError("GEFS inventory states differ from compact data")
        if available[i,j,k]:
            m=np.asarray([row["values"][name] for name in table["variables"]],np.float32).T
            np.testing.assert_array_equal(data[i,j,k],m)
        known[i,j,k]=row
    if len(known)!=np.prod(available.shape):
        raise ValueError("Original receipt record coverage is incomplete")
    pilot_checks=0
    fields_checked=0
    excluded=0
    for x in json.loads(pilot.read_text())["rows"]:
        day=datetime.strptime(x["target_cycle"][:8],"%Y%m%d").date()
        if x["member"] not in member_idx or day not in days:
            continue
        i,j,k=cyc_idx[clock(day)-6*3600],lead_idx[x["lead"]],member_idx[x["member"]]
        sample=known[i,j,k]
        if x["status"]!="OK":
            if available[i,j,k]:
                raise ValueError("Archive reported a missing member that was used")
            continue
        if x["etag"]!=sample["etag"] or x["available_at_issue"]!=available[i,j,k]:
            raise ValueError("Independently downloaded NOAA identifier or release state changed")
        if int(datetime.fromisoformat(x["received_utc"]).timestamp()) != sample["received_utc"]:
            raise ValueError("Independent NOAA upload instant changed")
        pilot_checks+=1
        if not x["available_at_issue"]:
            excluded+=1
            continue
        for n,name in enumerate(table["variables"]):
            earlier=x["fields"][name]
            message=sample["messages"][name]
            if earlier["sha256"]!=message["sha256"] or earlier["byte_offsets"]!=[message["start"],message["stop"]]:
                raise ValueError("Independently recovered native NOAA field bytes changed")
            np.testing.assert_array_equal(np.array([z[2] for z in earlier["values"]],np.float32),data[i,j,k,:,n])
            fields_checked+=1
    result=dict(archive_sha256=digest(path),inventory_rows=len(known),available_rows=int(np.count_nonzero(available)),
                same_valid_interval_comparisons=int(len(cycles)*len(table["leads"])),
                earlier_independently_decoded_pilot_sha256=digest(pilot),compared_raw_original_receipts=pilot_checks,
                verified_forecast_fields=fields_checked,verified_local_and_upwind_values=fields_checked*len(table["sites"]),
                post_issue_pilot_receipts_excluded=excluded)
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("pilot",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    validate(a.folder,a.pilot,a.output)
