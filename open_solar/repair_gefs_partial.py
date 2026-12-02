"""Normalize incomplete JSONL file ends after a stopped GEFS extraction."""
from pathlib import Path
import argparse
import json


def normalize(path):
    payload=path.read_bytes()
    if not payload or payload.endswith(b"\n"):
        return False
    before, separator, last=payload.rpartition(b"\n")
    try:
        json.loads(last)
    except json.JSONDecodeError:
        output=before+separator
    else:
        output=payload+b"\n"
    tmp=path.with_suffix(".repair")
    tmp.write_bytes(output)
    tmp.replace(path)
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stopped_run_folder",type=Path)
    args=p.parse_args()
    count=sum(normalize(path) for path in (args.stopped_run_folder/"partial").glob("*.jsonl"))
    print(f"{count} interrupted cache endings repaired")
