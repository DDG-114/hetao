"""Fetch the later portion of the original Sydney TAF mirror with strict pacing."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
import io
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlencode

import requests

UTC=timezone.utc
HEADER=["ESTACION","ANO","MES","DIA","HORA","MINUTO","PARTE"]


def digest(data):
    return sha256(data).hexdigest()


def atomic(path,body):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_bytes(body)
    tmp.replace(path)


def verify(response, code, lower, upper):
    dataset=list(csv.reader(io.StringIO(response.decode("ascii"))))
    if not dataset or dataset[0]!=HEADER or len(dataset)<2:
        raise ValueError("Canonical Ogimet CSV report header or complete records missing")
    clocks=[]
    messages=[]
    for n,row in enumerate(dataset[1:],2):
        if len(row)!=7 or row[0]!=code or code not in row[-1].split() or not row[-1].endswith("="):
            raise ValueError(f"Malformed native {code} report at response line {n}")
        stamp=datetime(*(int(v) for v in row[1:6]),tzinfo=UTC)
        code_time=stamp.strftime("%Y%m%d%H%M")
        if not lower<=code_time<=upper:
            raise ValueError(f"Unexpected timestamp {code_time}")
        clocks.append(stamp)
        messages.append(digest(row[-1].encode("ascii")))
    if any(b<a for a,b in zip(clocks,clocks[1:])):
        raise ValueError("Ogimet returned out-of-order native messages")
    hours={d.date() for d in clocks}
    first=datetime.strptime(lower,"%Y%m%d%H%M").date()
    final=datetime.strptime(upper,"%Y%m%d%H%M").date()
    return {"sha256":digest(response),"bytes":len(response),"records":len(clocks),
            "message_unique_sha256":len(set(messages)),"first_utc":clocks[0].isoformat(),
            "last_utc":clocks[-1].isoformat(),"source_days":len(hours),
            "days_without_bulletin":sorted((first+timedelta(days=i)).isoformat() for i in range((final-first).days+1)
                                          if first+timedelta(days=i) not in hours)}


def tail(endpoint, query, config, dest, headers_path, log):
    wait=max(22,config["minimum_gap_after_each_request_seconds"])
    for attempt in range(1,config["maximum_attempts"]+1):
        pause=wait
        record={"attempt":attempt,"started_utc":datetime.now(UTC).isoformat()}
        try:
            with requests.get(endpoint,params=query, timeout=(12,70)) as response:
                record.update(status=response.status_code,reason=response.reason,bytes=len(response.content))
                if response.status_code==200:
                    verify(response.content,query["icao"],query["begin"],query["end"])
                    atomic(dest,response.content)
                    headers={k:v for k,v in response.headers.items() if k.lower() in
                             ("date","content-type","content-length","last-modified","content-encoding")}
                    atomic(headers_path,(json.dumps(headers,indent=2)+"\n").encode())
                    print(json.dumps(record),flush=True)
                    return
                retry=response.headers.get("Retry-After","")
                if retry:
                    try:
                        seconds=int(retry) if retry.isdecimal() else (parsedate_to_datetime(retry)-datetime.now(UTC)).total_seconds()
                        pause=max(pause, seconds)
                    except (ValueError, TypeError):
                        pass
        except (requests.RequestException,ValueError,UnicodeError) as error:
            record["error"]=repr(error)
        record["next_wait_seconds"]=pause
        print(json.dumps(record),flush=True)
        if attempt<config["maximum_attempts"]:
            sleep(pause)
    raise RuntimeError(f"Complete Ogimet response unavailable; attempt log retained at {log}")


def collect(folder):
    config_file=folder/"collection.json"
    config=json.loads(config_file.read_text())
    chunks=[]
    receipts=[]
    for part in config["parts"]:
        raw=folder/part["file"]
        query=dict(icao=config["station"],begin=part["begin"],end=part["end"],lang="eng",header="yes")
        if not raw.exists():
            if part.get("expected_sha256"):
                raise FileNotFoundError("The verified early part is missing")
            tail(config["source"],query,config,raw,folder/"tail_response_headers.json",folder/"collect.log")
        value=raw.read_bytes()
        info=verify(value,config["station"],part["begin"],part["end"])
        if part.get("expected_sha256") and part["expected_sha256"]!=info["sha256"]:
            raise ValueError("Early pilot bytes changed")
        chunks.append(value)
        receipts.append({**part,**info,"query":config["source"]+"?"+urlencode(query)})
    first,rest=chunks
    head,sep,remaining=rest.partition(b'\n')
    if not sep or first.partition(b'\n')[0]!=head:
        raise ValueError("Report schema differs across source fragments")
    merged=first.rstrip(b'\r\n')+b'\n'+remaining
    complete=verify(merged,config["station"],config["parts"][0]["begin"],config["parts"][-1]["end"])
    if complete["records"]!=sum(p["records"] for p in receipts):
        raise ValueError("Raw original rows lost across the request boundary")
    atomic(folder/config["output"],merged)
    manifest={"station":config["station"],"collection_sha256":digest(config_file.read_bytes()),
              "collector_sha256":digest(Path(__file__).read_bytes()),"source":config["source"],"parts":receipts,
              "merged_file":config["output"],"merged":complete,
              "timestamp_precision":"Original raw DDHHMMZ plus archive field are kept in exact source rows; archive receipt is not an independent issue time.",
              "merge_rule":"Keep both original source files byte-for-byte; concatenate every raw row once and discard only the duplicate header."}
    atomic(folder/"yssy_collection_receipt.json",(json.dumps(manifest,indent=2)+"\n").encode())
    print(json.dumps(complete),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    collect(p.parse_args().folder)
