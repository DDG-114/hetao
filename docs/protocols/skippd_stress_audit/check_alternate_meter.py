"""Check already acquired public inventories for an independent Stanford meter."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path


def distance(lat, lon, reference=(37.427,-122.174)):
    a, b = radians(lat), radians(reference[0])
    c = sin((a-b)/2)**2 + cos(a)*cos(b)*sin(radians(lon-reference[1])/2)**2
    return 6371.0088*2*asin(sqrt(c))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("pvdaq", "cec-pdf", "output"):
        parser.add_argument("--"+key,required=True,type=Path)
    a = parser.parse_args()
    with a.pvdaq.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1862
    assert digest(a.pvdaq) == "54ddbd1ef044a7eb822ddf8bf3e53f319606598cc37b20d05c96b4631e03d65c"
    observed = []
    for r in rows:
        lat,lon = float(r["latitude"]),float(r["longitude"])
        label = " ".join(str(r[k] or "") for k in ("system_public_name","site_location"))
        observed.append({"source_id":r["system_id"],"source_label":label,
                         "distance_to_benchmark_camera_approx_km": distance(lat,lon),
                         "capacity_kw_dc": float(r["dc_capacity_kW"]) if r["dc_capacity_kW"] else None,
                         "first_published_timestamp": r["first_timestamp"],"last_published_timestamp":r["last_timestamp"]})
    observed.sort(key=lambda r:r["distance_to_benchmark_camera_approx_km"])
    matching = [r for r in observed if any(key in r["source_label"].casefold()
                                         for key in ("stanford","huang","94305"))]
    capacity = [r for r in observed if r["capacity_kw_dc"] is not None and 29 <= r["capacity_kw_dc"] <= 31]
    receipt = {"pvdaq": {"inventory_url":"https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv/systems_20250729.csv",
                         "sha256":digest(a.pvdaq),"records":len(rows),"direct_name_matches":matching,
                         "three_nearest_published_coordinates":observed[:3],
                         "nearest_29_to_31kw_systems":capacity[:3]},
               "california_csi": {"pdf_url":"https://www.californiadgstats.ca.gov/download/csi_interval_data/Raw_Dataset_Read-Me.pdf",
                                  "download_http_status":200,"bytes":a.cec_pdf.stat().st_size,"sha256":digest(a.cec_pdf),
                                  "metered_interval_program_start":2010,"metered_interval_program_through":2016,
                                  "newer_zipped_15min_series": "simulation-based published research data"},
               "same_stanford_meter_2019_nov_dec_recovered":False}
    a.output.write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
