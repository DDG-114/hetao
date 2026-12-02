"""Deterministic schema and time semantics smoke test; produces no GEFCom observations."""

import argparse
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from meter_intake import (
    CLOCKS, UTC, compare, digest, official_intake, read_meter, read_reference, utc_stamp,
)


CADENCE = 60
FOUR_HOURS = timedelta(hours=4)


def synthetic_rows(start, unit, timestamp_position):
    for minute in range(240):
        left = start + timedelta(minutes=minute)
        stamp = left + timedelta(seconds=CADENCE * (timestamp_position == "interval_end"))
        watts = 41.6 + (minute // 15) / 10
        value = watts if unit == "W" else watts / 60
        yield (stamp.astimezone(CLOCKS["Australia/Sydney"]).isoformat(), value, "good")


def csv_rows(path, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["timestamp", "power", "qc"])
        writer.writerows(rows)


def failure(code, text):
    try:
        code()
    except ValueError as error:
        assert text in str(error), str(error)
        return str(error)
    raise AssertionError(f"Did not catch {text}")


def measurement_test(root):
    file = root / "deterministic_mock.csv.gz"
    base = {"cadence_seconds": CADENCE, "clock": "Australia/Sydney",
            "timestamp_position": "interval_start", "measurement": "interval_mean_active_power",
            "unit": "W", "valid_qc_flags": ["good"]}
    fall = datetime(2020, 4, 4, 14, tzinfo=UTC)
    spring = datetime(2020, 10, 3, 14, tzinfo=UTC)
    rows = list(synthetic_rows(fall, "W", "interval_start"))
    csv_rows(file, rows)
    quarters, fall_info = read_meter(file, base, fall, fall + FOUR_HOURS)
    dates = [datetime.fromisoformat(row[0]) for row in rows]
    wall_clocks = [stamp.replace(tzinfo=None) for stamp in dates]
    assert len(set(wall_clocks)) == 180
    assert fall_info["fall_back_second_fold_rows"] == 60
    assert sorted(fall_info["seen_utc_offsets"]) == ["10:00:00", "11:00:00"]
    reference = [41.75, 42.15, 42.55, 42.95]
    hourly = compare(quarters, reference, fall, fall + timedelta(hours=2))
    assert all(row["matched_hours"] == 2 for row in hourly["periods"].values())

    spring_rows = list(synthetic_rows(spring, "Wh", "interval_end"))
    csv_rows(file, spring_rows)
    energy = {**base, "timestamp_position": "interval_end", "measurement": "active_energy_per_interval",
              "unit": "Wh"}
    spring_quarters, spring_info = read_meter(file, energy, spring, spring + FOUR_HOURS)
    assert all(abs(a - b) < 1e-11 for a, b in zip(spring_quarters, quarters))
    assert spring_info["complete_quarters"] == 16 and spring_info["missing_raw_slots"] == 0
    assert all(datetime.fromisoformat(row[0]).hour != 2 for row in spring_rows)

    seconds = {**base, "cadence_seconds": 1, "clock": "UTC",
               "measurement": "active_power_point_with_documented_hold", "unit": "kW"}
    second_rows = [
        ((fall + timedelta(seconds=offset)).isoformat(), 0.080 + (offset // 900) * 0.001, "good")
        for offset in range(1800)
    ]
    csv_rows(file, second_rows)
    two_quarters, seconds_info = read_meter(file, seconds, fall, fall + timedelta(minutes=30))
    assert seconds_info["missing_raw_slots"] == 0 and seconds_info["complete_quarters"] == 2
    assert all(abs(a - b) < 1e-10 for a, b in zip(two_quarters, [80, 81]))

    mostly_complete = rows[:]
    mostly_complete[17] = (rows[17][0], "", "bad")
    mostly_complete.pop(32)
    csv_rows(file, mostly_complete)
    incomplete, gap_info = read_meter(file, base, fall, fall + FOUR_HOURS)
    assert gap_info["rejected_qc_samples"] == gap_info["missing_raw_slots"] == 1
    assert gap_info["complete_quarters"] == 14
    assert compare(incomplete, reference, fall, fall + FOUR_HOURS)["periods"]["through_training"]["missing_hours"] == 1

    csv_rows(file, rows[:11] + [rows[10]] + rows[11:])
    duplicate = failure(lambda: read_meter(file, base, fall, fall + FOUR_HOURS), "Duplicate UTC interval")
    unordered = rows[:]
    unordered[11], unordered[12] = unordered[12], unordered[11]
    csv_rows(file, unordered)
    order = failure(lambda: read_meter(file, base, fall, fall + FOUR_HOURS), "Out-of-order")
    imaginary = failure(lambda: utc_stamp("2020-10-04T02:10:00+10:00", "Australia/Sydney"), "offset disagrees")
    missing_offset = failure(lambda: utc_stamp("2020-04-05T02:10:00", "Australia/Sydney"), "explicit offset")
    leaked = root / "should_not_exist"
    manifest = root / "synthetic_manifest.json"
    manifest.write_text(json.dumps({"provenance": "DETERMINISTIC_MOCK"}))
    gate = failure(lambda: official_intake(manifest, root / "unused.zip", leaked), "requires authorized original")
    assert not leaked.exists()
    return {
        "input_type": "deterministic synthetic data",
        "native_resolution_seconds": CADENCE,
        "fall_dst_test": fall_info,
        "spring_dst_test": spring_info,
        "one_second_kilowatt_test": seconds_info,
        "synthetic_hourly_reconciliation": hourly,
        "missing_and_invalid_quality_test": gap_info,
        "rejections": {"duplicate": duplicate, "out_of_order": order, "nonexistent_local_time": imaginary,
                       "ambiguous_time_without_offset": missing_offset, "official_gate_on_synthetic": gate},
        "official_quarters_emitted": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    run = parser.parse_args()
    with TemporaryDirectory() as temporary:
        results = measurement_test(Path(temporary))
    reference, archive_sha = read_reference(run.reference)
    results["official_reference_only"] = {
        "archive_sha256": archive_sha,
        "verified_hourly_labels_by_zone": {zone: len(labels) for zone, labels in reference.items()},
        "grid_precision_w": 0.1,
        "minimum_and_maximum_w_by_zone": {zone: [min(labels), max(labels)] for zone, labels in reference.items()},
        "raw_gefcom_meter_intervals_read": 0,
    }
    results["smoke_code_sha256"] = digest(Path(__file__))
    results["validator_code_sha256"] = digest(Path(__file__).with_name("meter_intake.py"))
    run.receipt.write_text(json.dumps(results, indent=2) + "\n")
    print(run.receipt)


if __name__ == "__main__":
    main()
