"""Independently verify selected original GOES files using an explicit ellipsoid projection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np


def independent_geo(lat, lon, h, major, minor, centre):
    """Forward transform using the NOAA GOES-R fixed-grid ellipsoid formulas."""
    latitude = np.arctan((minor / major)**2 * np.tan(np.deg2rad(lat)))
    longitude = np.deg2rad(lon - centre)
    e2 = 1.0 - (minor / major)**2
    radius = minor / np.sqrt(1.0 - e2 * np.cos(latitude)**2)
    east = -radius * np.cos(latitude) * np.sin(longitude)
    north = radius * np.sin(latitude)
    near = h + major - radius * np.cos(latitude) * np.cos(longitude)
    return np.arcsin(-east / np.sqrt(near**2 + east**2 + north**2)), np.arctan2(north, near)


def numpy_axis(src, name):
    item = src[name]
    return item[:].astype(np.float64) * float(item.attrs["scale_factor"].item()) + float(item.attrs["add_offset"].item())


def verify_original(path, scan, regions):
    body = path.read_bytes()
    if len(body) != scan["bytes"] or hashlib.sha256(body).hexdigest() != scan["sha256"]:
        raise ValueError(f"Independent retrieval does not match {path.name}")
    with h5py.File(path) as original:
        cf_projection = original["goes_imager_projection"]
        params = [cf_projection.attrs[name].item() for name in (
            "perspective_point_height", "semi_major_axis", "semi_minor_axis", "longitude_of_projection_origin")]
        x, y = numpy_axis(original, "x"), numpy_axis(original, "y")
        flags = original["DQF"][:]
        cloud = original["BCM"][:]
        check = {}
        for name, (south, north, west, east) in regions.items():
            geometry = [(lat, lon) for lat in np.arange(south, north, .05)
                        for lon in np.arange(west, east, .05)]
            nearest = []
            for lat, lon in geometry:
                u, v = independent_geo(lat, lon, *params)
                if x.min() <= u <= x.max() and y.min() <= v <= y.max():
                    nearest.append((np.argmin(abs(y-v)), np.argmin(abs(x-u))))
            retained = [int(cloud[i, j]) for i, j in nearest if
                        int(flags[i, j]) == 0 and int(cloud[i, j]) in (0, 1)]
            actual = sum(retained) / len(retained) if len(retained) >= .8 * len(nearest) else None
            expected = scan[name]
            if (expected["fraction"], expected["good_count"], expected["sample_count"]) != (
                    actual, len(retained), len(nearest)):
                raise ValueError(f"Independent georeferencing differs at {path.name} {name}")
            check[name] = {"compared_points": len(nearest), "retrieved_cloud_fraction": actual}
        return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("verification_dir", type=Path)
    a = p.parse_args()
    content = json.loads(a.manifest.read_text())
    rows = {d["date"]:d for d in content["days"]}
    out = a.verification_dir
    out.mkdir(parents=True, exist_ok=True)
    receipts = []
    if "noaa-goes17" in content["source"]:
        samples = (("2019-05-07", "45"), ("2019-09-18", "90"), ("2019-10-27", "165"))
    else:
        samples = (("2018-01-01", "45"), ("2018-08-15", "90"), ("2019-09-18", "165"))
    for day,lag in samples:
        scan = rows[day]["scans"][lag]
        key = scan["key"]
        path = out / Path(key).name
        if not path.exists():
            with urlopen(content["source"]+key, timeout=40) as source:
                body = source.read()
            part = path.with_suffix(".part")
            part.write_bytes(body)
            os.replace(part, path)
        checks = verify_original(path, scan, content["regions"])
        receipts.append({"date": day, "lag": lag, "sha256": scan["sha256"],
                         "source": content["source"]+key, "regions": checks})
    (out / "checks.json").write_text(json.dumps(receipts, indent=2) + "\n")
    print(f"{len(receipts)} files and {sum(len(row['regions']) for row in receipts)} regions match",
          f"after comparing {sum(s['compared_points'] for r in receipts for s in r['regions'].values())} points")


if __name__ == "__main__":
    main()
