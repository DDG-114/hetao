"""Confirm the previous and current GEFS cycles predict exactly the same UTC windows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def compare(prior_path,current_path,destination):
    with np.load(prior_path,allow_pickle=False) as prior, np.load(current_path,allow_pickle=False) as current:
        for key in ("issue_utc","members","sites","variables"):
            np.testing.assert_array_equal(prior[key],current[key])
        np.testing.assert_array_equal(prior["target_cycle"],current["cycle"])
        np.testing.assert_array_equal(prior["target_leads"],current["leads"])
        old_end=prior["cycle"][:,None]+prior["leads"]*3600
        new_end=current["cycle"][:,None]+current["leads"]*3600
        np.testing.assert_array_equal(old_end,new_end)
        a,b=(prior["status"]==0,current["status"]==0)
        issue=prior["issue_utc"][:,None,None]
        rec_prior,rec_current=(prior["received_utc"],current["received_utc"])
        if (np.any(rec_prior[a]>np.broadcast_to(issue,a.shape)[a]) or
            np.any(rec_current[b]>np.broadcast_to(issue,b.shape)[b])):
            raise ValueError("An accepted prior or current GEFS object was uploaded after the issue")
        common=a&b
        delta=(current["weather"]-prior["weather"])[common]
        report={"prior_sha256":sha256(prior_path.read_bytes()).hexdigest(),
                "current_sha256":sha256(current_path.read_bytes()).hexdigest(),
                "same_valid_window_count":int(old_end.size),
                "matched_original_cycle_lead_members":int(common.sum()),
                "complete_common_dates":int(common.all(axis=(1,2)).sum()),
                "dates_at_least_one_common_member":int(common.any(axis=(1,2)).sum()),
                "finite_feature_differences":int(np.isfinite(delta).sum()),
                "nonzero_differences":dict(zip(prior["variables"].tolist(),np.count_nonzero(delta,axis=(0,1)).tolist()))}
    destination.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior_npz",type=Path)
    p.add_argument("current_npz",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args()
    compare(a.prior_npz,a.current_npz,a.receipt)
