"""Audit the compressed four-cycle cache against NOAA fields already decoded for CFS at 12 UTC."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json

import numpy as np


def audit(root, prior):
    new = root / "shortwave_cycles.npz"
    source = json.loads((root / "shortwave_source.json").read_text())
    old_sha = sha256(prior.read_bytes()).hexdigest()
    published = json.loads(prior.with_name("source.json").read_text())
    if old_sha != published["sha256"]:
        raise ValueError("Original saved CFS decode differs from its receipt")
    digest = sha256(new.read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise ValueError("Four-cycle cache differs from its receipt")
    with np.load(new) as four, np.load(prior) as two:
        old_grid = {(float(y), float(x)):i for i,(y,x) in enumerate(zip(two["lat"],two["lon"]))}
        cells = np.array([old_grid[(float(y),float(x))] for y,x in zip(four["lat"],four["lon"])])
        cycles, leads = four["cycle"], four["leads"]
        by_hour = Counter(int(c % 86400 // 3600) for c in cycles)
        if not np.all(np.diff(cycles) == 21600):
            raise ValueError("Four-cycle coverage is not contiguous")
        cube = four["weather"]
        mask = np.isfinite(cube).all(axis=(1,2))
        if len(source["records"]) != len(cycles) or len(source["cycle_utc"]) != len(cycles):
            raise ValueError("Source manifest contains a different calendar")
        valid = np.array([[field is not None for field in record] for record in source["records"]])
        if not np.array_equal(mask, valid) or not np.array_equal(np.isfinite(cube).any(axis=(1,2)), valid):
            raise ValueError("Missing field count differs from source manifest")
        new_cycle_indices = np.searchsorted(cycles,two["cycle"])
        np.testing.assert_array_equal(cycles[new_cycle_indices],two["cycle"])
        new_lead_indices = np.searchsorted(leads,two["leads"])
        np.testing.assert_array_equal(leads[new_lead_indices],two["leads"])
        old_values = two["weather"][:,:,cells,:2]
        new_values = cube[new_cycle_indices[:,None],new_lead_indices[None,:]]
        comparable = np.isfinite(old_values) & np.isfinite(new_values)
        errors = np.abs(old_values[comparable]-new_values[comparable])
        # The raw all-sky and packaged time-series store the same decimal values.
        if np.max(errors) > 0.00013:
            raise ValueError(f"Raw full history and time-series radiation values differ: {np.max(errors)}")
        details = {
            "source_sha256": digest, "prior_sha256": old_sha,
            "cycles": len(cycles), "cycle_first_utc": datetime.fromtimestamp(cycles[0].item(), timezone.utc).isoformat(),
            "cycle_last_utc": datetime.fromtimestamp(cycles[-1].item(), timezone.utc).isoformat(),
            "cycles_by_utc_hour": dict(sorted(by_hour.items())),
            "weather_shape": cube.shape, "native_leads_hours": leads.tolist(),
            "both_fields_complete_cycles": int(valid.all(axis=1).sum()),
            "complete_cycles_by_field": dict(zip(four["names"].tolist(),valid.sum(axis=0).tolist())),
            "missing_cycle_fields": source["missing"],
            "source_requested_bytes": sum(r["request_bytes"] for row in source["records"] for r in row if r is not None),
            "prior_raw_cycles": len(new_cycle_indices), "prior_raw_leads": two["leads"].tolist(),
            "paired_raw_vs_timeseries_weather_values": int(comparable.sum()),
            "paired_raw_vs_timeseries_max_error_w_m2": float(np.max(errors)),
        }
    return details


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root,args.prior)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
