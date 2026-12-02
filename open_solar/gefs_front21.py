"""Expand the signed four-member Stanford extract to all 21 original GEFS members."""
from __future__ import annotations

import argparse
from datetime import date, datetime, time, timezone
from hashlib import sha256
import itertools
import json
from pathlib import Path

from . import gefs_front as four

FIRST, LAST = date(2018,8,1), date(2019,12,31)
MEMBERS = ("c00", *(f"p{i:02d}" for i in range(1, 21)))
SEED_MEMBERS = four.MEMBERS
SEED_HASHES = {
    "stanford_gefs_front.npz":"d7ab1e0b86594e84f03e386e286e6eae93e109a4493e175b72b3a89db5b5027e",
    "inventory.jsonl":"d702b6f8cc3e9bb8b7b6c9a87cced2b16070f9ad13d49a1e04dc01193c4208cf",
}
BASE = {}
SOURCE_CODE_HASH = four.CODE_HASH
CODE = sha256(Path(__file__).read_bytes()+Path(four.__file__).read_bytes()).hexdigest()


def clock(day):
    return int(datetime.combine(day,time(0),timezone.utc).timestamp())


def seed(folder):
    for name,known in SEED_HASHES.items():
        if sha256((folder/name).read_bytes()).hexdigest()!=known:
            raise ValueError("The pinned prior four-member extraction or receipt changed")
    with (folder/"inventory.jsonl").open() as lines:
        for line in lines:
            row=json.loads(line)
            cycle=row.pop("cycle")
            picked=BASE.setdefault(cycle,{})
            original=(row["lead"],row["member"])
            if original in picked:
                raise ValueError("Original four-member receipt contains a duplicate")
            issue=row.pop("issue")
            day=datetime.fromtimestamp(cycle,timezone.utc).date()
            if (not FIRST<=day<=LAST or original[0] not in four.LEADS or
                original[1] not in SEED_MEMBERS or issue!=int(four.issues(day).timestamp())):
                raise ValueError("Original four-member forecast clock or source dimensions changed")
            picked[original]=row
    expected_days=(LAST-FIRST).days+1
    if len(BASE)!=expected_days or any(len(records)!=len(SEED_MEMBERS)*len(four.LEADS)
                                       for records in BASE.values()):
        raise ValueError("Four-member seed coverage is inconsistent")


def extract(day, members, dest):
    target=dest/"days"/f"{day}.json"
    issue=int(four.issues(day).timestamp())
    if target.exists():
        info=json.loads(target.read_text())
        if info["script_sha256"]!=CODE or info["issued"]!=issue or info["members"]!=list(members):
            raise ValueError(f"Existing cache has different members, cutoff or extractor for {day}")
        return target
    expected=set(itertools.product(four.LEADS, members))
    products=dict(BASE[clock(day)])
    # Preserve new individual member receipts before consolidating a day's cache.
    # A killed process repeats at most the in-flight field request per worker.
    partial=dest/"partial"/f"{day}.jsonl"
    if partial.exists():
        with partial.open() as lines:
            for line in lines:
                try:
                    prior=json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    continue
                key=(prior["lead"],prior["member"])
                if prior.pop("key")!=CODE or key not in expected or key in products:
                    raise ValueError("Interrupted GEFS member cache has a different specification")
                products[key]=prior
        if partial.stat().st_size and not partial.read_bytes().endswith(b"\n"):
            valid=partial.read_bytes().rsplit(b"\n",1)[0]
            part=partial.with_suffix(".part")
            part.write_bytes(valid+b"\n" if valid else b"")
            part.replace(partial)
    with partial.open("a") as cache:
        for lead,member in itertools.product(four.LEADS,members):
            key=(lead,member)
            if key in products:
                continue
            row=four.record(day,lead,member)
            cache.write(json.dumps({"key":CODE,**row},separators=(",",":"),allow_nan=False)+"\n")
            cache.flush()
            products[key]=row
    result=dict(date=str(day),issued=issue,members=members,script_sha256=CODE,
                products=[products[key] for key in itertools.product(four.LEADS,members)])
    part=target.with_suffix(".part")
    part.write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
    part.replace(target)
    return target


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--base-four",type=Path,required=True)
    parser.add_argument("--jobs",type=int,default=48)
    a=parser.parse_args()
    seed(a.base_four)
    (a.output/"partial").mkdir(parents=True,exist_ok=True)
    four.forecast=extract
    four.CODE_HASH=CODE
    four.prepare(FIRST,LAST,MEMBERS,a.output,a.jobs)


if __name__=="__main__":
    main()
