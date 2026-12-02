"""Augment the pre-issue Stanford cloud mask with quality-filtered cloud-top phase."""
from __future__ import annotations

from functools import partial
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import front_risk
from .gefs_member_model import MemberWeather
from .goes_day_model import CloudArchive,REGIONS
from .run import file_hash


PHASES = ("liquid","supercooled","mixed","ice")
CUTOFF = pd.Timestamp("2019-05-06T00:00:00Z")


class PhaseCloudArchive(CloudArchive):
    def __init__(self, path, phase_path):
        super().__init__(path)
        self.phase = {}
        product = json.loads(phase_path.read_text())
        for row in product["days"]:
            stamp = pd.Timestamp(row["issue"])
            local = stamp.tz_convert("America/Los_Angeles")
            if local.strftime("%H:%M")!="23:45" or (local.date()+pd.Timedelta(days=1)).isoformat()!=row["date"]:
                raise ValueError("Phase catalogue contains an incorrect origin/date pair")
            epoch = int(stamp.timestamp())
            if epoch in self.phase:
                raise ValueError("Repeated GOES phase forecast date")
            choices = {}
            for delay in (45,165):
                scan = row["scans"].get(str(delay))
                if scan is None:
                    continue
                t0,t1,created = [pd.Timestamp(scan[name]) for name in ("scan_start","scan_end","created")]
                if (not all(x.tzinfo for x in (t0,t1,created))
                        or not t0<=t1<=created<=stamp-pd.Timedelta(minutes=delay)):
                    raise ValueError("Cloud-top phase observation missed its original cutoff")
                if t0<CUTOFF:
                    continue
                values = np.asarray([[scan[region][name] for name in PHASES] for region in REGIONS],dtype=float)
                if np.any(np.isfinite(values) & ((values<0)|(values>1))) or np.any(np.nansum(values,axis=1)>1.000001):
                    raise ValueError("Invalid GOES phase fractions")
                for i,region in enumerate(REGIONS):
                    stats = scan[region]
                    if stats["valid_count"]<.8*stats["sample_count"]:
                        values[i] = np.nan
                if np.isfinite(values).any():
                    choices[delay] = (int(created.timestamp()),values.ravel())
            self.phase[epoch] = choices

    def features(self, issues, minutes):
        if minutes!=45:
            raise ValueError("The registered phase experiment uses 45 minute observations")
        baseline, later, earlier = super().features(issues,minutes)
        absent = (-1,np.full(len(REGIONS)*len(PHASES),np.nan))
        relevant = [self.phase.get(t,{}) for t in issues]
        latest, last_values = zip(*(phase.get(45,absent) for phase in relevant))
        old, old_values = zip(*(phase.get(165,absent) for phase in relevant))
        x,y = np.asarray(last_values),np.asarray(old_values)
        return np.column_stack([baseline,x,y,x-y]),np.maximum(later,latest),np.maximum(earlier,old)


def main():
    p = front_risk.parser(__doc__)
    p.add_argument("--phase-data",type=Path,required=True)
    p.add_argument("--phase-source",type=Path,required=True)
    a = front_risk.arguments(p)
    if not a.gefs or not a.calibrate_risk_effect or a.frontal:
        p.error("Use the same calibrated four-member GEFS configuration as the control")
    digest = file_hash(a.phase_data)
    if json.loads(a.phase_source.read_text())["sha256"]!=digest:
        raise ValueError("Cloud phase input and original receipt differ")
    extension = {"cloud_phase_code":file_hash(Path(__file__)),"cloud_phase_original":digest,
                 "cloud_phase_source":file_hash(a.phase_source)}
    loader = partial(PhaseCloudArchive,phase_path=a.phase_data)
    with threadpool_limits(limits=a.threads):
        front_risk.run(a, ensemble_loader=partial(MemberWeather,member_count=4),
                       extra_signatures=extension,satellite_loader=loader)


if __name__=="__main__":
    main()
