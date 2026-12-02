"""Audit the native Sydney clock fields, parsed sample groups and station isolation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from aus_taf_stations import CanberraTAF, FIELDS

UTC=timezone.utc


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def raw_clock(token, reference):
    if len(token) not in (4,6) or not token.isdecimal():
        raise ValueError("Invalid native bulletin timestamp")
    day, hour = map(int,(token[:2],token[2:4]))
    minute = int(token[4:]) if len(token)==6 else 0
    best=None
    day_start=reference.replace(hour=0,minute=0,second=0,microsecond=0)
    for offset in range(-35,36):
        base=day_start+timedelta(days=offset)
        if base.day==day:
            candidate=base+timedelta(hours=hour,minutes=minute)
            if best is None or abs(candidate-reference)<abs(best-reference):
                best=candidate
    if best is None:
        raise ValueError("Date cannot be resolved from the tagged calendar day")
    return best


def dt(text):
    return datetime.fromisoformat(text.replace("Z","+00:00"))


def epoch(timestamp):
    return int(timestamp.timestamp())


def inspect(root):
    base=root/"taf_archive"
    manifest=json.loads((base/"source.json").read_text())
    receipt=base/"yssy_collection_receipt.json"
    raw=base/manifest["raw_file"]
    ledger=base/"taf_source_rows.jsonl"
    npz=base/"sydney_taf.npz"
    if (manifest["station"]!="YSSY" or manifest["collection_receipt_sha256"]!=digest(receipt)
        or manifest["raw_sha256"]!=digest(raw) or manifest["ledger_sha256"]!=digest(ledger)
        or manifest["npz_sha256"]!=digest(npz) or manifest["parser_sha256"]!=digest(root/"aus_taf_stations.py")):
        raise ValueError("Sydney data, station, parser or raw source receipt differs")
    merged=json.loads(receipt.read_text())
    parts=[root/part["file"] for part in merged["parts"]]
    if any(digest(path)!=expected["sha256"] for path,expected in zip(parts,merged["parts"])):
        raise ValueError("Native response fragment changed")
    first,second=(x.read_bytes() for x in parts)
    if raw.read_bytes()!=first.rstrip(b"\r\n")+b"\n"+second.partition(b"\n")[2]:
        raise ValueError("Early raw bytes or tail rows changed during merge")
    with raw.open() as f:
        cells=list(csv.reader(f))
    lines=[json.loads(line) for line in ledger.read_text().splitlines()]
    reports={}
    checked=defaultdict(int)
    corrected=[]
    if len(cells)!=len(lines)+1 or len(lines)!=manifest["records"]:
        raise ValueError("Per-row source/hash ledger is incomplete")
    for n,line in enumerate(lines,2):
        src=cells[n-1]
        original=src[-1]
        stamp=datetime(*[int(x) for x in src[1:6]],tzinfo=UTC)
        raw_digest=sha256(original.encode("ascii")).hexdigest()
        if line["row"]!=n or src[0]!="YSSY" or raw_digest!=line["message_sha256"] or line["archive"]!=epoch(stamp):
            raise ValueError("Exact original message identity or archive clock cannot be reproduced")
        if line["status"]=="unparsed":
            if line["start"]!=-1 or line["end"]!=-1:
                raise ValueError("An undecodable original report exposed model features")
            continue
        checked["archive"]+=1
        tokens=original.rstrip("=").split()
        pos=tokens.index("YSSY")
        tag=tokens[pos+1]
        source_issuance=raw_clock(tag[:-1],stamp) if re.fullmatch(r"\d{6}Z",tag) else stamp
        issue=epoch(source_issuance)
        release=epoch(max(stamp,source_issuance))
        if issue!=line["issue"] or release!=line["release"]:
            raise ValueError("Independent original issuance differs")
        checked["native_issue_and_effective_release"]+=1
        if line["status"]=="usable":
            lower,upper=tokens[pos+2].split("/")
            valid_from=raw_clock(lower,source_issuance)
            valid_until=raw_clock(upper,valid_from)
            if not valid_from<valid_until or (epoch(valid_from),epoch(valid_until))!=(line["start"],line["end"]):
                raise ValueError("Independent encoded valid interval differs")
            checked["native_valid_interval"]+=1
        if issue>epoch(stamp):
            corrected.append((int((issue-epoch(stamp))/60),n))
        reports[n]=line
    if len(corrected)!=manifest["clock_difference"]["archive_earlier"]:
        raise ValueError("Independently counted backdated records differ")
    adapter=CanberraTAF(npz,station="YSSY")
    cache=adapter.data
    checked["cache_source_row_hash"]=0
    for i,(row,expected_hash) in enumerate(zip(cache["source_rows"],cache["hashes"])):
        entry=lines[int(row)-2]
        if expected_hash!=entry["message_sha256"] or cache["release"][i]!=entry["release"]:
            raise ValueError("Original raw source row cannot be traced from the Sydney cache")
        if cache["start"][i]>=0 and (int(row) not in reports or cache["start"][i]!=entry["start"] or cache["end"][i]!=entry["end"]):
            raise ValueError("Usable Sydney output has unbound original validity")
        checked["cache_source_row_hash"]+=1
    try:
        CanberraTAF(npz,station="YSCB")
    except ValueError:
        checked["wrong_station_rejected"]+=1
    choices=[
        ("2012-04-01T11:45:00Z","2012-04-01T14:00:00Z","2012-04-01T10:38:00Z",
         "TAF YSSY 011038Z", {"cloud_5000ft":.1875,"visibility_km":10.,"change_cloud_5000ft":.75,"change_probability":.5}),
        ("2013-04-01T12:10:00Z","2013-04-02T02:00:00Z","2013-04-01T11:05:00Z",
         "TAF AMD YSSY 011105Z",{"cloud_5000ft":.4375,"visibility_km":10.,"change_cloud_5000ft":0.}),
        ("2014-06-30T12:15:00Z","2014-07-01T04:00:00Z","2014-06-30T11:07:00Z",
         "TAF YSSY 301107Z",{"cloud_5000ft":0.,"visibility_km":10.,"cavok":1.}),
    ]
    samples=[]
    for issue,target,original_issued,header,features in choices:
        start=epoch(dt(target))
        actual,clocks=adapter.lookup([epoch(dt(issue))],[start],[start+3600],60)
        row=int(clocks["source_rows"][0])
        if int(clocks["issued"][0])!=epoch(dt(original_issued)) or not cells[row-1][-1].startswith(header):
            raise ValueError(f"Matched raw report changed for {target}")
        for name,value in features.items():
            if not np.isclose(actual[0,FIELDS.index(name)],value):
                raise ValueError(f"Raw TAF group failed representative decoding {target} {name}")
        samples.append({"source_row":row,"raw_message_sha256":reports[row]["message_sha256"],
                        "matched_archive_issue":original_issued,"issue_utc":issue,"target_hour_start_utc":target,
                        "independently_expected_fields":features})
    worst_minutes,worst_row=max(corrected)
    worst=reports[worst_row]
    forecast_issue=worst["release"]+3600-60
    forecast_start=max(forecast_issue+3*3600,worst["start"])
    _,clocks=adapter.lookup([forecast_issue],[forecast_start],[forecast_start+3600],60)
    if int(clocks["source_rows"][0])==worst_row:
        raise ValueError("Backdated archive report leaks across availability cutoff")
    result={"raw_sha256":digest(raw),"manifest_sha256":digest(base/"source.json"),"cache_sha256":digest(npz),
            "clock_check_code_sha256":digest(Path(__file__)),"verified_records":dict(checked),
            "independent_samples":samples,"backdated_archive_check":{"rows":len(corrected),"maximum_minutes":worst_minutes,
            "source_row":worst_row,"archive":worst["archive"],"raw_issue":worst["issue"],"release":worst["release"],
            "test_issue_one_minute_before_modeled_delivery":forecast_issue,"explicitly_not_eligible":True}}
    (root/"yssy_native_clocks.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    print(json.dumps(inspect(p.parse_args().folder),indent=2))
