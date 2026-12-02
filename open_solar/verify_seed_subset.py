"""Verify all four supplied members inside the complete 21-member GEFS output."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def identical(seed:Path, full:Path, receipt:Path):
    with np.load(seed/"stanford_gefs_front.npz",allow_pickle=False) as x, np.load(
        full/"stanford_gefs_front.npz",allow_pickle=False
    ) as y:
        for column in ("cycle","issue_utc","leads","sites","variables","status_labels"):
            np.testing.assert_array_equal(x[column],y[column])
        if list(y["members"])!=["c00",*(f"p{i:02d}" for i in range(1,21))]:
            raise ValueError("Complete 21-member roster is inconsistent")
        positions=[list(y["members"]).index(xi) for xi in x["members"]]
        for column in ("weather","received_utc","status"):
            np.testing.assert_array_equal(x[column],y[column][:,:,positions])
        members=x["members"].tolist()
        print("Exact forecasts, receipt clocks, and flags for",members,flush=True)
        count=int(np.prod(x["status"].shape))
        payload_values=int(np.isfinite(x["weather"]).sum())
    digest = sha256()
    matched = 0
    with (full/"inventory.jsonl").open("rb") as f:
        for line in f:
            if json.loads(line)["member"] in members:
                digest.update(line)
                matched+=1
    observed=digest.hexdigest()
    expected=sha256((seed/"inventory.jsonl").read_bytes()).hexdigest()
    if observed!=expected or matched!=count:
        raise ValueError("The original four-member inventory comparison differs byte-for-byte")
    summary=dict(members=members,original_receipt_rows=count,verified_feature_values=payload_values,
                 filtered_inventory_sha256=observed,
                 full_archive_sha256=sha256((full/"stanford_gefs_front.npz").read_bytes()).hexdigest())
    receipt.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed",type=Path)
    p.add_argument("full",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args()
    identical(a.seed,a.full,a.receipt)
