"""Expose the audited Stanford fourth-hour roof-geometry replay to the report."""

import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


EVIDENCE = Path("evidence/skippd_lead_shape/skippd_2019/4h")
REFERENCE = Path("references/skippd_lead_shape")
BASELINE = Path("evidence/regional/skippd_2019/4h/test_predictions.csv.gz")
METER = Path("inputs/skippd/raw_pv/2019_pv_raw.csv")
FORECAST = "test_predictions.csv.gz"
CAPACITY_TABLE = "Stanford屋顶几何形状两种容量逐月.csv"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def lead_shape_replays(root):
    """Yield the optional seven arguments for the benchmark report's record function."""
    root = Path(root)
    folder, reference = root / EVIDENCE, root / REFERENCE
    publication = reference / "publication.json"
    if not publication.is_file():
        return

    evidence_files = ("test.json", "audit.json", "audit_monthly.csv", FORECAST)
    reference_files = (
        "registration.md", "development.json", "frozen.json", "independent_formal_receipt.json",
        "raw_pair_audit.json", "lead_shape_4h.py", "verify_lead_shape.py", CAPACITY_TABLE,
    )
    paths = [EVIDENCE / name for name in evidence_files] + [REFERENCE / name for name in reference_files]
    paths.extend((METER, BASELINE))
    signed = read_json(publication)
    actual = {path.as_posix(): digest(root / path) for path in paths}
    if (signed["schema"] != 1 or signed["files"] != actual
            or signed["official_audit_code_sha256"] != digest(Path(__file__).with_name("audit.py"))):
        raise ValueError("Changed Stanford roof-shape publication files or scoring source")

    def sealed(folder, name):
        return actual[(folder / name).as_posix()]

    seal = read_json(reference / "frozen.json")
    dev = read_json(reference / "development.json")
    producer = read_json(reference / "independent_formal_receipt.json")
    paired = read_json(reference / "raw_pair_audit.json")
    audit = read_json(folder / "audit.json")
    test = read_json(folder / "test.json")
    selected = seal["selected"]
    independent = paired["exact_pair_checks"]
    forecast_hash = sealed(EVIDENCE, FORECAST)
    freeze_hash = sealed(REFERENCE, "frozen.json")
    if (
        seal["registration_sha256"] != sealed(REFERENCE, "registration.md")
        or seal["development_sha256"] != sealed(REFERENCE, "development.json")
        or seal["source_code_sha256"] != sealed(REFERENCE, "lead_shape_4h.py")
        or selected != dev["selected"] or not selected["qualifies"] or dev["formal_rows_opened"]
        or producer["freeze_sha256"] != freeze_hash or test["selection_sha256"] != freeze_hash
        or producer["output_prediction_sha256"] != forecast_hash or test["prediction_sha256"] != forecast_hash
        or paired["alternative_sha256"] != forecast_hash
        or producer["source_prediction_sha256"] != actual[BASELINE.as_posix()]
        or paired["baseline_sha256"] != actual[BASELINE.as_posix()]
        or paired["meter_sha256"] != actual[METER.as_posix()]
        or paired["verifier_sha256"] != sealed(REFERENCE, "verify_lead_shape.py")
    ):
        raise ValueError("Inconsistent Stanford roof-shape forecast provenance")

    if (
        test["capacity_kw"] != 30.0 or not producer["qualification"]
        or not producer["issue_shape_mean_preserved"]
        or not producer["unchanged_issue_timing_raw_meter_and_score_mask"]
        or not independent["unscored_steps_bit_equal"] or not independent["original_scoring_mask_exact"]
        or independent["maximum_mean_difference_kw"] > 1e-10
        or independent["issued_windows_with_verified_four_step_mean"] != audit["station_issues"]
        or independent["rows_checked"] != audit["station_issues"] * 16
        or audit["output_steps_per_issue"] != 16
        or not audit["raw_truth_verified"] or not audit["availability_verified_under_configured_lags"]
        or any(not isclose(audit[k], test[k], rel_tol=0, abs_tol=1e-8) for k in ("mae_accuracy", "rmse_accuracy"))
    ):
        raise ValueError("Incomplete raw-meter, fourth-hour, or issuance verification")

    capacity_scores = paired["scores_at_capacity_kw"]
    with (folder / "audit_monthly.csv").open(newline="") as stream:
        months = list(csv.DictReader(stream))
    available = {row["month"] for row in months if int(row["observed"])}
    if (len({row["month"] for row in months}) != len(months)
            or available != set(test["test_months"])
            or sum(int(row["expected"]) for row in months) != audit["expected_scoring_points"]
            or sum(int(row["observed"]) for row in months) != audit["observed_scoring_points"]):
        raise ValueError("Inconsistent Stanford monthly coverage")
    for row in months:
        month = row["month"]
        expected = independent["months"][month]
        if (int(row["expected"]), int(row["observed"])) != (expected["planned"], expected["observed"]):
            raise ValueError(f"Changed Stanford meter coverage in {month}")
        if month in available:
            score = capacity_scores["30.0"]["months"][month]["alternative"]
            if score < 95 or not isclose(float(row["rmse_accuracy"]), score, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Changed Stanford fourth-hour score in {month}")
    validation = tuple(mean(row[key] for row in selected["monthly"].values())
                       for key in ("mae_accuracy", "rmse_accuracy"))
    model = "原第4小时预测加屋顶几何形状订正（四点评分均值不变）"
    yield ("屋顶几何形状订正", "SKIPP’D", 2019, "4h", folder, model, validation)
