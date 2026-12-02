"""Measure the predefined precipitation-gated risk correction on forward validation blocks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import day_analogue as day, front_risk, ndfd_model
from .goes_day_model import CloudArchive, design as weather_design
from .ndfd_rain_inputs import RainArchive
from .ndfd_rain_risk import ADDED_COLUMNS, RainRevision
from .run import file_hash, save_json

BLOCKS = (("2019-01-01", "2019-02-28"), ("2019-03-01", "2019-04-30"),
          ("2019-05-01", "2019-06-30"), ("2019-07-01", "2019-08-07"))


def summarize(mask, old, revised):
    if not mask.any():
        return {"observed_quarters": 0}
    a, b = [float(np.sum(f[mask] ** 2)) for f in (old, revised)]
    return {"observed_quarters": int(mask.sum()), "control_sse_kw2": a, "rain_sse_kw2": b,
            "control_rmse_kw": np.sqrt(a / mask.sum()), "rain_rmse_kw": np.sqrt(b / mask.sum())}


def compare(args):
    source = ndfd_model.Upstream(args)
    meter = day.library_meter(args.data)
    sat = CloudArchive(args.satellites)
    strict = RainArchive(args.rain, 45)
    high = RainRevision(args.gefs, args.prior_gefs, {45: strict})
    clock = front_risk.utc_seconds(source.inputs.site.time[source.inputs.site.cuts[0]:][:1])[0]
    catalog = day.catalogue(source, meter, clock, 30)
    issues = catalog["reference_issues"]
    ref = day.cube(source, meter, issues, 30)
    x, _, _ = front_risk.design(ref, None, high, source.bulletins, sat, issues, 4)
    point = ref["start"]
    positions = np.searchsorted(meter[0], point).clip(0, len(meter[0])-1)
    measured = np.where(meter[0][positions] == point, meter[1][positions], np.nan)
    local_day = day.clock(point[:, 0]).strftime("%Y-%m-%d").to_numpy()
    meteorology = weather_design(catalog["weather"], catalog["day"])
    (pop, amount), times = strict.lookup(np.repeat(issues, 96), point.ravel()+450)
    daylight = (ref["amplitude"] > .065) & np.isfinite(measured)
    triggered = ((pop[:, 0] >= 20.) | (amount[:, 0] >= 1.)).reshape(daylight.shape)
    physical = np.nan_to_num(ref["ratios"], nan=.8).clip(0,1.1) * ref["amplitude"]
    results = []
    wet_old, wet_new = [], []
    for start, end in BLOCKS:
        test = (local_day >= start) & (local_day <= end)
        if not test.any():
            raise ValueError("No observed dates in the preregistered development block")
        train = (local_day < start) & (issues + 900 + 96*900 <= issues[test][0])
        if train.sum() < 100:
            raise ValueError("Wet-period training and validation boundary overlaps")
        y = catalog["labels"][train]
        base = front_risk.train(meteorology[train], y)
        narrowed = {key: value[test] for key, value in ref.items() if isinstance(value,np.ndarray)}
        control = x[:, :, :-ADDED_COLUMNS]
        forecasts = []
        for fields in (control, x):
            model = front_risk.train(fields[train], y)
            options, _, _ = front_risk.candidates({"augmented":model, "weather_only":base},
                                                   fields[test], narrowed, physical[test])
            forecasts.append(options.risk_change_full.to_numpy().reshape(-1,96))
        old = 30. * (forecasts[0]-measured[test])
        active = triggered[test]
        new = 30. * (np.where(active, forecasts[1], forecasts[0])-measured[test])
        wet = active & daylight[test]
        wet_old.extend(old[wet])
        wet_new.extend(new[wet])
        results.append({"start": start, "end": end, "training_days": int(train.sum()), "validation_days": int(test.sum()),
                        "wet_forecast_days": int(wet.any(axis=1).sum()), "wet_eligible": summarize(wet, old, new),
                        "all_daylight": summarize(daylight[test], old, new)})
    counts = np.ones(len(wet_old),dtype=bool)
    args.output.mkdir(parents=True,exist_ok=True)
    save_json(args.output/"wet_pretest.json", {
        "chronological_results": results, "pooled_wet": summarize(counts, np.asarray(wet_old), np.asarray(wet_new)),
        "wet_definition": "midpoint solar amplitude >0.065 and issued roof PoP >=20 percent or QPF >=1 mm",
        "rain_source_sha256": strict.sha256, "code_sha256": file_hash(Path(__file__)),
        "latest_used_target_day": str(local_day.max()),
        "paired_original_model_structure": True, "official_test_scored": False,
    })


if __name__ == "__main__":
    p=front_risk.parser(__doc__)
    p.add_argument("--prior-gefs", required=True, type=Path)
    p.add_argument("--prior-source", required=True, type=Path)
    p.add_argument("--rain", required=True, type=Path)
    p.add_argument("--incumbent-risk-fit", required=True, type=Path)
    a=front_risk.arguments(p)
    if a.phase!="fit":
        p.error("The diagnostic only uses development dates")
    with threadpool_limits(limits=a.threads):
        compare(a)
