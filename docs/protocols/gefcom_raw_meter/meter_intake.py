"""Verify the source, clock and value identity of received GEFCom solar meter exports."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import gzip
import io
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile
from zoneinfo import ZoneInfo


UTC = timezone.utc
SITE = {1: (641, "BMSOLx", 1560), 2: (642, "NAMPVx", 4940), 3: (643, "WOMPVx", 4000)}
GEFCOM_SHA256 = "2265b8df7604ab48a14e215045516c309998ac45db7d9464ca62cffc98269797"
GEFCOM_START = datetime(2012, 4, 1, tzinfo=UTC)
GEFCOM_END = datetime(2014, 7, 1, tzinfo=UTC)
FIRST_OFFICIAL_MONTH = datetime(2013, 4, 1, tzinfo=UTC)
REFERENCE_MEMBERS = [
    "Solar/Task 15/train15.csv",
    "Solar/Solution to Task 15/Solution to Task 15.csv",
]
CLOCKS = {"UTC": UTC, "AEST": timezone(timedelta(hours=10)), "Australia/Sydney": ZoneInfo("Australia/Sydney")}
WATTS = {"W": 1.0, "kW": 1000.0, "MW": 1000000.0}
WATT_HOURS = {"Wh": 1.0, "kWh": 1000.0, "MWh": 1000000.0}
HOUR_ROUNDING_TOLERANCE_W = 0.05000001


def digest(path):
    checksum = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def checked_file(directory, entry):
    file = (directory / entry["file"]).resolve()
    actual = digest(file)
    if actual != entry["sha256"]:
        raise ValueError(f"Source SHA-256 mismatch for {file.name}")
    return file, actual


def utc_stamp(text, clock):
    text = text.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    stamp = datetime.fromisoformat(text)
    if stamp.tzinfo is None or stamp.microsecond:
        raise ValueError(f"Expected whole-second ISO 8601 with an explicit offset: {text}")
    utc = stamp.astimezone(UTC)
    reconstructed = utc.astimezone(CLOCKS[clock])
    if reconstructed.utcoffset() != stamp.utcoffset():
        raise ValueError(f"UTC offset disagrees with documented {clock} clock: {text}")
    return utc, stamp.utcoffset(), reconstructed.fold


def read_reference(archive):
    checksum = digest(archive)
    if checksum != GEFCOM_SHA256:
        raise ValueError("Expected the SHA-256 of the original GEFCom2014 Solar V2 ZIP")
    reference = {zone: {} for zone in SITE}
    with ZipFile(archive) as zipped:
        for member in REFERENCE_MEMBERS:
            with zipped.open(member) as file:
                for row in csv.DictReader(io.TextIOWrapper(file, encoding="utf-8-sig")):
                    zone = int(row["ZONEID"])
                    end = datetime.strptime(row["TIMESTAMP"], "%Y%m%d %H:%M").replace(tzinfo=UTC)
                    watts = float(row["POWER"]) * SITE[zone][2]
                    if end in reference[zone] or not math.isfinite(watts):
                        raise ValueError(f"Inconsistent official label at zone {zone}, {end}")
                    reference[zone][end] = watts
    n = int((GEFCOM_END - GEFCOM_START).total_seconds() // 3600)
    hours = [GEFCOM_START + timedelta(hours=i) for i in range(1, n + 1)]
    if n != 19704 or any(sorted(labels) != hours for labels in reference.values()):
        raise ValueError("Expected the 19,704 UTC hour ends per zone")
    if any(abs(10 * watts - round(10 * watts)) > 1.0e-7 for labels in reference.values()
           for watts in labels.values()):
        raise ValueError("Official power values no longer have the verified 0.1 W precision")
    return {zone: [labels[hour] for hour in hours] for zone, labels in reference.items()}, checksum


def sample_spec(entry):
    cadence = entry["cadence_seconds"]
    if type(cadence) is not int or cadence <= 0 or 900 % cadence != 0:
        raise ValueError("Document a fixed native cadence in seconds that divides 15 minutes")
    clock = entry["clock"]
    if clock not in CLOCKS:
        raise ValueError("Document the acquisition clock as UTC, fixed AEST or Australia/Sydney")
    position = entry["timestamp_position"]
    if position not in {"interval_start", "interval_end"}:
        raise ValueError("Document whether each timestamp starts or ends the sample interval")
    method, unit = entry["measurement"], entry["unit"]
    if method in {"interval_mean_active_power", "active_power_point_with_documented_hold"} and unit in WATTS:
        factor = WATTS[unit]
    elif method == "active_energy_per_interval" and unit in WATT_HOURS:
        factor = WATT_HOURS[unit] * 3600 / cadence
    else:
        raise ValueError("Unsupported active power/energy quantities or missing unit definition")
    flags = entry["valid_qc_flags"]
    if not isinstance(flags, list) or not flags or not all(isinstance(x, str) for x in flags):
        raise ValueError("Document an explicit set of permitted source quality flags")
    return cadence, clock, position == "interval_end", factor, set(flags)


def read_meter(file, entry, window_start, window_end):
    cadence, clock, right_label, factor, valid_flags = sample_spec(entry)
    seconds = int((window_end - window_start).total_seconds())
    if seconds <= 0 or seconds % 900 or window_start.utcoffset() != timedelta(0):
        raise ValueError("An aligned positive UTC quarter-hour window is required")
    expected, steps = 900 // cadence, seconds // 900
    counts = [0] * steps
    sums = [0.0] * steps
    offsets, stats = Counter(), Counter()
    first, last, previous = None, None, None
    opener = gzip.open if file.suffix == ".gz" else open
    with opener(file, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["timestamp", "power", "qc"]:
            raise ValueError("Canonical CSV columns must be timestamp,power,qc")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed or truncated CSV at row {reader.line_num}")
            stamp, offset, fold = utc_stamp(row["timestamp"], clock)
            tick = int((stamp - window_start).total_seconds()) - cadence * right_label
            if tick % cadence != 0:
                raise ValueError(f"Off-grid sample at row {reader.line_num}: {row['timestamp']}")
            stats["source_rows"] += 1
            offsets[str(offset)] += 1
            stats["fall_back_second_fold_rows"] += fold
            if previous is not None and tick <= previous:
                kind = "Duplicate" if tick == previous else "Out-of-order or nonadjacent duplicate"
                raise ValueError(f"{kind} UTC interval at row {reader.line_num}: {row['timestamp']}")
            previous = tick
            if not 0 <= tick < seconds:
                stats["rows_outside_window"] += 1
                continue
            stats["expected_grid_slots_present"] += 1
            first = stamp if first is None else first
            last = stamp
            if row["qc"] not in valid_flags:
                stats["rejected_qc_samples"] += 1
                continue
            watts = float(row["power"]) * factor
            if not math.isfinite(watts):
                raise ValueError(f"Nonfinite power under accepted QC at row {reader.line_num}")
            index = tick // 900
            counts[index] += 1
            sums[index] += watts
    quarter = [value / expected if count == expected else None for value, count in zip(sums, counts)]
    info = {
        **stats,
        "source_clock": clock,
        "seen_utc_offsets": dict(offsets),
        "expected_raw_slots": seconds // cadence,
        "missing_raw_slots": seconds // cadence - stats["expected_grid_slots_present"],
        "expected_quarters": steps,
        "complete_quarters": sum(value is not None for value in quarter),
        "first_source_label_utc_inside_window": first.isoformat() if first else None,
        "last_source_label_utc_inside_window": last.isoformat() if last else None,
        "declared_measurement": entry["measurement"],
        "declared_raw_unit": entry["unit"],
        "declared_timestamp_position": entry["timestamp_position"],
        "declared_cadence_seconds": cadence,
    }
    return quarter, info


def compare(quarter, official, start, training_end):
    if len(quarter) != 4 * len(official):
        raise ValueError("Hourly reference must cover the entire validation window")
    groups = {name: Counter(expected_hours=0, missing_hours=0, comparable_hours=0, matched_hours=0)
              for name in ("through_training", "official_months")}
    extrema = {name: None for name in groups}
    examples = []
    for hour, exact in enumerate(official):
        hour_start = start + timedelta(hours=hour)
        group = "through_training" if hour_start < training_end else "official_months"
        stats = groups[group]
        stats["expected_hours"] += 1
        parts = quarter[4 * hour:4 * hour + 4]
        if None in parts:
            stats["missing_hours"] += 1
            continue
        received = math.fsum(parts) / 4
        error = abs(received - exact)
        stats["comparable_hours"] += 1
        extrema[group] = max(extrema[group] or 0, error)
        if error <= HOUR_ROUNDING_TOLERANCE_W:
            stats["matched_hours"] += 1
        elif len(examples) < 8:
            examples.append({"hour_end_utc": (hour_start + timedelta(hours=1)).isoformat(),
                             "received_w": received, "reference_w": exact})
    return {"tolerance_w": HOUR_ROUNDING_TOLERANCE_W, "periods": {
        name: {**stats, "maximum_absolute_error_w": extrema[name]} for name, stats in groups.items()
    }, "first_mismatch_examples": examples}


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False) as stream:
        temp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def official_intake(manifest, archive, output):
    manifest_bytes = manifest.read_bytes()
    specification = json.loads(manifest_bytes)
    if specification["provenance"] != "CSIRO_WERU_AUTHORIZED_ORIGINAL":
        raise ValueError("The official command requires authorized original CSIRO WERU data")
    if output.exists():
        raise ValueError("Choose a new output directory for an independent verification receipt")
    metadata, metadata_hash = checked_file(manifest.parent, specification["provider_metadata"])
    entries = specification["stations"]
    if len(entries) != len(SITE) or {entry["zone"] for entry in entries} != set(SITE):
        raise ValueError("Exactly one file for each original zone 1, 2 and 3 is required")
    reference, reference_hash = read_reference(archive)
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": 1, "requirement": "same-site original GEFCom power intervals",
               "hourly_archive_sha256": reference_hash, "hourly_truth_members": REFERENCE_MEMBERS,
               "validator_sha256": digest(Path(__file__)), "manifest_sha256": sha256(manifest_bytes).hexdigest(),
               "metadata_file": metadata.name, "provider_metadata_sha256": metadata_hash,
               "window_utc_left": GEFCOM_START.isoformat(), "window_utc_right": GEFCOM_END.isoformat(),
               "station_results": {}, "errors": {}, "input_gate_passed": False}
    profiles = {}
    for entry in entries:
        zone = entry["zone"]
        try:
            expected = SITE[zone]
            if (entry["station_id"], entry["stream_id"], entry["capacity_w"]) != expected:
                raise ValueError(f"Zone {zone} source ID or capacity disagrees with {expected}")
            meter, meter_hash = checked_file(manifest.parent, entry)
            quarter, info = read_meter(meter, entry, GEFCOM_START, GEFCOM_END)
            if digest(meter) != meter_hash:
                raise ValueError("Source bytes changed while verifying the meter export")
            results = compare(quarter, reference[zone], GEFCOM_START, FIRST_OFFICIAL_MONTH)
            receipt["station_results"][str(zone)] = {
                "station_id": entry["station_id"], "stream_id": entry["stream_id"],
                "capacity_w": entry["capacity_w"], "meter_sha256": meter_hash,
                **info, "hourly_identity": results,
            }
            if not all(period["matched_hours"] == period["expected_hours"]
                       for period in results["periods"].values()):
                raise ValueError("Incomplete or conflicting physical-hour comparison")
            profiles[zone] = quarter
        except (KeyError, OverflowError, OSError, TypeError, ValueError) as error:
            receipt["errors"][str(zone)] = str(error)
    if digest(metadata) != metadata_hash:
        receipt["errors"]["provider_metadata"] = "Source metadata changed during verification"
    if len(profiles) == len(SITE) and not receipt["errors"]:
        def write_quarters(stream):
            output_rows = csv.writer(stream)
            output_rows.writerow(["ZONEID", "station_id", "stream_id", "target_start_utc",
                                  "target_end_utc", "power_w", "capacity_w", "power_pu"])
            for zone, quarter in sorted(profiles.items()):
                station_id, stream_id, capacity = SITE[zone]
                for index, watts in enumerate(quarter):
                    left = GEFCOM_START + timedelta(minutes=15 * index)
                    right = left + timedelta(minutes=15)
                    output_rows.writerow([zone, station_id, stream_id, left.isoformat(), right.isoformat(),
                                          watts, capacity, watts / capacity])

        quarter_file = output / "verified_quarters.csv"
        atomic_write(quarter_file, write_quarters)
        receipt["verified_quarters_sha256"] = digest(quarter_file)
        receipt["input_gate_passed"] = True
    atomic_write(output / "receipt.json", lambda stream: json.dump(receipt, stream, indent=2))
    return receipt["input_gate_passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = official_intake(args.manifest, args.reference, args.output)
    print(args.output / "receipt.json")
    return 0 if result else 2


if __name__ == "__main__":
    raise SystemExit(main())
