"""Compare the already-issued Stanford forecasts by observed day and reconstruct their midday sky forecast."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .coastal_weather import SITES
from .ndfd_inputs import GridSky


def read_product(folder):
    keys = ["zone", "issue_utc", "target_start_utc", "step"]
    frame = pd.read_csv(folder / "test_predictions.csv.gz")
    for name in ("issue_utc", "target_start_utc"):
        frame[name] = pd.to_datetime(frame[name], utc=True, format="mixed")
    return frame.set_index(keys, verify_integrity=True).sort_index()


def compare(root, output):
    product = Path("skippd_2019/d1")
    base = root / "evidence/coastal" / product
    new = root / "evidence/ndfd" / product
    receipt = json.loads((new / "ndfd_audit.json").read_text())
    if not receipt["previous_reproduced"] or receipt["delay_minutes"] != 30:
        raise ValueError("Expected the registered grid forecast paired with the coastal forecast")
    previous, issued = read_product(base), read_product(new)
    if not previous.index.equals(issued.index) or not previous.scored.equals(issued.scored):
        raise ValueError("Compared products use different forecast origins or windows")
    np.testing.assert_allclose(previous.observed, issued.observed, equal_nan=True, atol=1e-8, rtol=0)
    use = issued.scored & issued.observed.notna()
    rows = issued.loc[use].copy()
    rows["coastal_kw"] = previous.loc[use, "prediction"]
    rows = rows.reset_index()
    if len(rows) != receipt["scored_quarters"] or rows.target_start_utc.duplicated().any():
        raise ValueError("Unexpected first-day observations")
    sky = GridSky(root / "inputs/weather/NDFD")
    origin = rows.issue_utc.dt.as_unit("s").astype("int64").to_numpy()
    start = rows.target_start_utc.dt.as_unit("s").astype("int64").to_numpy()
    clouds, times = sky.lookup(origin, start + 450, receipt["delay_minutes"])
    for key, values in zip(("ndfd_wmo_utc", "ndfd_reference_utc", "ndfd_available_utc"), times.T):
        recovered = pd.to_datetime(values, unit="s", utc=True).where(values >= 0)
        stored = pd.DatetimeIndex(pd.to_datetime(rows[key], format="mixed", utc=True))
        if not np.array_equal(recovered.as_unit("s").asi8, stored.as_unit("s").asi8):
            raise ValueError(f"Reconstructed weather times differ from the issued {key}")
    rows["roof_cloud_pct"] = clouds[:, list(SITES).index("roof")] * 100
    local = rows.target_start_utc.dt.tz_convert("America/Los_Angeles")
    rows["day"] = local.dt.date
    rows["midday"] = local.dt.hour.between(11, 14)
    rows["coastal_error"] = (rows.coastal_kw - rows.observed) ** 2
    rows["grid_error"] = (rows.prediction - rows.observed) ** 2
    results = []
    for day, group in rows.groupby("day", sort=True):
        noon = group.loc[group.midday]
        before, after = group.coastal_error.sum(), group.grid_error.sum()
        results.append({"当地日期":day, "首日实测点":len(group),
                        "七地辐射平方误差和_kW2":before, "网格云量平方误差和_kW2":after,
                        "网格减七地平方误差和_kW2":after-before,
                        "11至15时实测点":len(noon), "同期有云量预报点":int(noon.roof_cloud_pct.notna().sum()),
                        "同期屋顶预报云量%":noon.roof_cloud_pct.mean(), "同期实测平均kW":noon.observed.mean(),
                        "同期七地辐射预测kW":noon.coastal_kw.mean(), "同期网格云量预测kW":noon.prediction.mean()})
    pd.DataFrame(results).to_csv(output, index=False, encoding="utf-8-sig", float_format="%.7f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    compare(options.root, options.output)
