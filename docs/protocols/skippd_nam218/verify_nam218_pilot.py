"""Compare NAM-218 indexed message bytes and points with independent full-object samples."""
from pathlib import Path
import argparse
import gzip
import json

import numpy as np

FIELDS = {
    "dswrf_wm2": ("sdswrf", 0, False),
    "tcc_pct": ("tcc", 0, False),
    "rh925_pct": ("r", 925, False),
    "rh950_pct": ("r", 950, False),
    "rh2m_pct": ("2r", 2, False),
    "apcp3_mm": ("tp", 0, True),
}


def verify(pilot, compact):
    native = json.loads(pilot.read_text())
    inventory = json.loads(gzip.decompress((compact/"inventory.json.gz").read_bytes()))
    by_cycle = {v["cycle"]:v for v in inventory}
    checked = []
    with np.load(compact/"stanford_nam218.npz",allow_pickle=False) as z:
        variables = list(z["variables"])
        for document in native:
            lead = document["forecast_hour"]
            cycle = document["cycle_utc"]
            original = by_cycle[cycle]
            hour = next(v for v in original["leads"] if v["lead_h"]==lead)
            i = int(np.flatnonzero(z["cycle"]==cycle)[0])
            j = int(np.flatnonzero(z["lead_h"]==lead)[0])
            for variable, (short_name, level, accumulate) in FIELDS.items():
                sample = next(r for r in document["records"]
                              if r["meta"]["shortName"]==short_name and r["meta"]["level"]==level
                              and (not accumulate or r["meta"]["startStep"]==lead-3))
                field = hour["fields"][variable]
                for property_name in ("message_sha256","byte_offset","byte_count"):
                    if field[property_name] != sample[property_name]:
                        raise ValueError(f"{variable} differs at original {cycle} + {lead}h")
                values = z["values"][i,j,:,variables.index(variable)]
                np.testing.assert_allclose(values,[sample["samples"][site]["value"] for site in z["sites"]],
                                           rtol=2e-7,atol=2e-5)
                checked.append((cycle,lead,variable))
        return dict(native_original_messages=len(checked),individual_point_values=len(checked)*len(z["sites"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    args=parser.parse_args()
    print(json.dumps(verify(args.pilot,args.compact),indent=2))
