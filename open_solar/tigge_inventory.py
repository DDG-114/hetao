"""Check the ECMWF TIGGE inventory for the original GEFCom period using public catalogue metadata."""
from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

CATALOGUE = "https://ecds.ecmwf.int/api/catalogue/v1/collections/tigge-forecasts"
FIELDS = ("total_cloud_cover", "surface_net_solar_radiation")
LEADS = tuple(range(48, 145, 6))
START = date(2012, 3, 30)
END = date(2014, 6, 30)


def retrieve(url):
    with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=90) as response:
        return response.read()


def check(catalogue, constraints, output):
    collection = json.loads(catalogue)
    if collection["id"] != "tigge-forecasts":
        raise ValueError("Unexpected ECMWF collection")
    url = next(link["href"] for link in collection["links"] if link["rel"] == "constraints")
    if Path(urlparse(url).path).stem != "constraints_" + hashlib.sha256(constraints).hexdigest():
        raise ValueError("ECMWF availability metadata differs from the collection's published digest")
    dates = [START + timedelta(days=i) for i in range((END - START).days + 1)]
    available = {}
    for row in json.loads(constraints):
        if "ecmwf" not in row["origin"] or "single_level" not in row["level_type"]:
            continue
        leads = {int(v) for v in row["leadtime_hour"]}.intersection(LEADS)
        fields = set(FIELDS).intersection(row["variable"])
        if not leads or not fields:
            continue
        valid_dates = [d for d in dates if str(d.year) in row["year"] and f"{d.month:02d}" in row["month"]
                       and f"{d.day:02d}" in row["day"]]
        for forecast in row["forecast_type"]:
            for hour in row["time"]:
                for variable in fields:
                    for day in valid_dates:
                        available.setdefault((forecast, hour, variable, day), set()).update(leads)
    result = []
    for forecast in ("control_forecast", "perturbed_forecast"):
        for hour in ("00:00", "12:00"):
            missing = [str(d) for d in dates if any(
                available.get((forecast, hour, variable, d), set()) != set(LEADS) for variable in FIELDS)]
            result.append({"forecast_type":forecast, "cycle_utc":hour,
                           "both_fields_and_all_leads_listed_on_days":len(dates) - len(missing), "unlisted_dates":missing})
    report = {"collection":CATALOGUE, "constraints":url, "constraints_sha256":hashlib.sha256(constraints).hexdigest(),
              "centre":"ecmwf","variables":list(FIELDS), "forecast_leads_hours":list(LEADS),
              "interval":[str(START),str(END)],"calendar_days":len(dates),"catalogue_coverage":result}
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue-file", type=Path)
    parser.add_argument("--constraints-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = args.catalogue_file.read_bytes() if args.catalogue_file else retrieve(CATALOGUE)
    source = next(link["href"] for link in json.loads(metadata)["links"] if link["rel"] == "constraints")
    rows = args.constraints_file.read_bytes() if args.constraints_file else retrieve(source)
    check(metadata, rows, args.output)
