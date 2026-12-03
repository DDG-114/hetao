"""Report inputs for calendar-selected and preregistered half-transition replays."""
from __future__ import annotations

import csv
from functools import cache
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


CASES = (("utc", "4h"), ("utc", "d1"), ("local", "d1"))
BRANCHES = (("official_rolling", "official", "原赛逐月", 60, 0),
            ("delay_sensitivity", "delay", "原赛逐月输入延迟", 180, 3600))
FIXED = "transition_half"


def _read(path):
    return json.loads(path.read_text())


def _hash(stream):
    sha = sha256()
    for part in iter(lambda: stream.read(1024 * 1024), b""):
        sha.update(part)
    return sha.hexdigest()


def _digest(path):
    with path.open("rb") as stream:
        return _hash(stream)


def _meter_hashes(root):
    with ZipFile(root / "inputs/gefcom2014_solar/GEFCom2014-S_V2.zip") as archive:
        names = {task: f"Solar/Task {task}/train{task}.csv" for task in range(1, 16)}
        names[16] = "Solar/Solution to Task 15/Solution to Task 15.csv"
        hashes = {}
        for task, name in names.items():
            with archive.open(name) as stream:
                hashes[task] = _hash(stream)
    return hashes


def _validation(folder, cfg, registered):
    if any(block["last_training_meter"] > block["first_validation_issue"]
           or block["last_validation_meter"] > cfg["formal_embargo_cutoff"] for block in cfg["validation_blocks"]):
        raise ValueError(f"Historical validation exceeds the forecast cutoff in {folder}")
    labels = {block["block"] for block in cfg["validation_blocks"]}
    modes = registered["selection"]["candidate_order"]
    values = {mode: {} for mode in modes}
    with (folder / "calendar_validation.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            mode, block = row["candidate"], row["calendar_block"]
            if mode not in values or block not in labels or block in values[mode]:
                raise ValueError(f"Unexpected calendar validation row in {folder}")
            values[mode][block] = float(row["rmse_accuracy"])
    if any(set(months) != labels for months in values.values()):
        raise ValueError(f"Incomplete pre-formal validation in {folder}")
    eligible = {}
    if len(labels) >= registered["historical_eligibility"]["minimum_preformal_calendar_blocks"]:
        for mode in modes[1:]:
            delta = [values[mode][label] - values["online"][label] for label in labels]
            gain, wins = mean(delta), sum(v > 0 for v in delta)
            if (not isclose(gain, cfg["validation_gain_pp"][mode], rel_tol=0, abs_tol=2e-13)
                    or wins != cfg["positive_calendar_months"][mode]):
                raise ValueError(f"Historical accuracy differs from calendar freeze in {folder}")
            if gain >= registered["selection"]["required_mean_gain_pp"] and 2 * wins > len(labels):
                eligible[mode] = gain
    chosen = max(eligible, key=eligible.get) if eligible else "online"
    if chosen != cfg["candidate"]:
        raise ValueError(f"Calendar candidate differs from pre-formal selection in {folder}")
    return {mode: (None, mean(months.values()) if months else None) for mode, months in values.items()}


def _score_receipt(folder, seal, registration, observed, horizon):
    outcome = _read(folder / "test.json")
    audit = _read(folder / "audit.json")
    expected_steps = 4 if horizon == "4h" else 72
    if (outcome["selection_sha256"] != seal or outcome["registration_sha256"] != registration
            or not audit["raw_truth_verified"] or not audit["availability_verified_under_configured_lags"]
            or audit["observed_scoring_points"] != observed or audit["output_steps_per_issue"] != expected_steps
            or any(not isclose(outcome[k], audit[k], rel_tol=0, abs_tol=1e-4)
                   for k in ("mae_accuracy", "rmse_accuracy"))):
        raise ValueError(f"Original meter scoring or forecast horizon differs in {folder}")
    return outcome, audit


def transition_replays(root, titles):
    """Yield the report tuples for 90 calendar-selected and 90 fixed-arm products."""
    root = Path(root)
    calendar, fixed = (root / "evidence" / name for name in ("transition_scale", "transition_fixed"))
    selection_path = calendar / "selection.json"
    independent_manifest = fixed / "fixed_arm_manifest.json"
    if not selection_path.is_file() and not independent_manifest.is_file():
        return
    digest = cache(_digest)
    references = root / "references"
    registration_dir = root / "inputs/registrations"
    registered_path = registration_dir / "transition_scale.json"
    fixed_path = registration_dir / "transition_fixed.json"
    registered, arm_policy = _read(registered_path), _read(fixed_path)
    registered_id, fixed_id, seal = map(digest, (registered_path, fixed_path, selection_path))
    calendar_pair_path = references / "transition_scale/transition_paired.json"
    tail_pair_path = references / "prequential_tail/tail_paired.json"
    paired = _read(calendar_pair_path)
    arm_paired = _read(references / "transition_fixed/fixed_arm_paired.json")
    old_tail = _read(tail_pair_path)["cases"]
    choices, manifest = _read(selection_path), _read(independent_manifest)
    previous = root / "evidence/prequential_tail"
    online = root / "evidence/online_bias"
    snapshot = digest(references / "issue_blend/baseline_snapshot.sha256")
    keys = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
            for clock, horizon in CASES for task in range(1, 16)}
    formal = {f"{phase}/{clock}/{horizon}/{task}" for _, phase, _, _, _ in BRANCHES
              for clock, horizon in CASES for task in range(1, 16)}
    products = {f"{clock}/{branch}/gefcom_task_{task:02d}/{horizon}" for branch, _, _, _, _ in BRANCHES
                for clock, horizon in CASES for task in range(1, 16)}
    if (set(choices) != keys or paired["history_verified"] != len(keys) or paired["formal_verified"] != len(formal)
            or set(paired["cases"]) != formal or paired["frozen_selection_sha256"] != seal
            or paired["registration_sha256"] != registered_id or paired["source_snapshot_sha256"] != snapshot
            or paired["previous_tail_audit_sha256"] != digest(tail_pair_path)
            or paired["station_month_sha256"] != digest(references / "transition_scale/transition_station_months.csv")):
        raise ValueError("Incomplete signed calendar-selected transition archive")
    if (arm_policy["arm_id"] != FIXED or FIXED not in registered["selection"]["candidate_order"]
            or arm_policy["calendar_selection_sha256"] != seal or arm_policy["transition_registration_sha256"] != registered_id
            or arm_policy["calendar_paired_sha256"] != digest(calendar_pair_path)
            or arm_policy["previous_tail_paired_sha256"] != digest(tail_pair_path)
            or arm_policy["online_selection_sha256"] != digest(online / "selection.json")
            or manifest["policy"] != "fixed_pretest_arm" or manifest["fixed_arm"] != FIXED
            or manifest["registered_parent_selection_sha256"] != seal or manifest["fixed_arm_spec_sha256"] != fixed_id
            or manifest["calendar_pair_audit_sha256"] != digest(calendar_pair_path) or set(manifest["cases"]) != products
            or manifest["registered_candidate_runtime_sha256"] != digest(root / "source/transition_fixed/export_fixed_arm.py")
            or arm_paired["fixed_arm"] != FIXED or arm_paired["formal_cases"] != len(formal) or set(arm_paired["cases"]) != formal
            or arm_paired["exact_parent_calendar_selection_sha256"] != seal or arm_paired["fixed_spec_sha256"] != fixed_id
            or arm_paired["manifest_sha256"] != digest(independent_manifest)
            or arm_paired["calendar_pair_audit_sha256"] != digest(calendar_pair_path)
            or arm_paired["station_month_sha256"] != digest(references / "transition_fixed/fixed_arm_station_months.csv")):
        raise ValueError("Fixed half-transition arm differs from the original pre-registered candidate")
    meters = _meter_hashes(root)
    weather = root / "inputs/weather"
    weather_hashes = {"cfs_archive": digest(weather / "CFS_four/shortwave_cycles.npz"),
                      "jma_archive": digest(weather / "JMA_operational/australia_six_hourly.npz"),
                      "taf_archive": digest(weather / "YSCB_TAF/canberra_taf.npz")}
    model_code = digest(root / "source/transition_scale/transition_scale.py")
    upstream_code = digest(root / "source/prequential_tail/prequential_tail.py")
    for relative, checksum in choices.items():
        clock, group, horizon, _ = relative.split("/")
        task = int(group.rsplit("_", 1)[1])
        fit_path = calendar / relative
        config = _read(fit_path)
        old_history = _read(previous / relative)
        if (digest(fit_path) != checksum or config["model_code_sha256"] != model_code
                or config["upstream_source_sha256"] != upstream_code or config["registration_sha256"] != registered_id
                or config["prior_snapshot_sha256"] != snapshot or config["weather_sources"] != weather_hashes
                or config["model_sha256"] != digest(fit_path.parent / "ridge.json")
                or config["validation_sha256"] != digest(fit_path.parent / "calendar_validation.csv")
                or config["historical_predecessors"] != old_history["historical_predecessors"]
                or config["historical_predecessors"]["raw_meter"] != meters[task]
                or config["historical_predecessors"]["online_frozen"] != digest(online / relative)
                or config["historical_predecessors"]["online_forecast"] !=
                    digest(online / clock / group / horizon / "test_predictions.csv.gz")
                or config["formal_embargo_cutoff"] != config["formal_first_issue"] - 36 * 3600
                or config["last_refit_meter"] > config["formal_embargo_cutoff"]
                or config["first_refit_issue"] < config["previous_online_weight_last_meter"]):
            raise ValueError(f"Changed calendar fit, out-of-time history or raw meter in {fit_path.parent}")
        validation = _validation(fit_path.parent, config, registered)
        for branch, phase, label, taf_minutes, meter_seconds in BRANCHES:
            rel = Path(clock) / branch / group / horizon
            case = f"{phase}/{clock}/{horizon}/{task}"
            one, fixed_proof, original = paired["cases"][case], arm_paired["cases"][case], old_tail[case]
            derived_path = fixed / rel
            calendar_path = calendar / rel
            fixed_audit_path = derived_path / "fixed_arm_audit.json"
            forecast_hash = digest(calendar_path / "test_predictions.csv.gz")
            trace_hash = digest(calendar_path / "transition_scale_trace.csv.gz")
            online_hash = digest(online / rel / "test_predictions.csv.gz")
            tail_hash = digest(previous / rel / "test_predictions.csv.gz")
            fixed_hash = digest(derived_path / "test_predictions.csv.gz")
            meter = meters[task + 1]
            calendar_audit = _read(calendar_path / "transition_scale_audit.json")
            fixed_audit = _read(fixed_audit_path)
            _, scoring = _score_receipt(calendar_path, seal, registered_id, one["scored_observed"], horizon)
            fixed_result, fixed_scoring = _score_receipt(derived_path, seal, registered_id,
                                                        fixed_proof["observed_scoring_rows"], horizon)
            if ((online_hash, tail_hash) != (original["original_online_sha256"], original["output_prediction_sha256"])
                    or (online_hash, tail_hash, forecast_hash, trace_hash) != (one["exact_online_sha256"],
                        one["exact_prior_tail_sha256"], one["forecast_sha256"], one["weather_trace_sha256"])
                    or not one["unchanged_truth_and_masks"] or calendar_audit["output_sha256"] != forecast_hash
                    or calendar_audit["weather_trace_sha256"] != trace_hash or calendar_audit["signed_previous_tail_sha256"] != tail_hash
                    or calendar_audit["input_receipts"]["raw_meter"] != meter
                    or calendar_audit["input_receipts"]["online_forecast"] != online_hash
                    or calendar_audit["formal_first_issue"] != config["formal_first_issue"]
                    or calendar_audit["trained_until_meter"] != config["last_refit_meter"]
                    or calendar_audit["candidate"] != config["candidate"]):
                raise ValueError(f"Calendar forecast or raw-meter binding differs in {calendar_path}")
            if (digest(fixed_audit_path) != manifest["cases"][str(rel)] or fixed_audit["fixed_arm_spec_sha256"] != fixed_id
                    or fixed_result["fixed_arm_spec_sha256"] != fixed_id or fixed_result["fixed_arm"] != FIXED
                    or fixed_result["validation_selected_for_this_export"] is not False
                    or fixed_audit["forecast_sha256"] != fixed_hash or fixed_audit["meter_sha256"] != meter
                    or fixed_audit["previous_calendar_fit_sha256"] != checksum or not fixed_audit["applied_original_scored_values"]
                    or fixed_audit["unscored_policy"] != "exact_online_bias"
                    or fixed_audit["sources"] != {"online_forecast": online_hash, "calendar_forecast": forecast_hash,
                        "previous_tail_forecast": tail_hash, "already_frozen_candidate_trace": trace_hash, "calendar_fit": checksum}
                    or (fixed_hash, online_hash, forecast_hash, tail_hash, trace_hash, meter) != (
                        fixed_proof["forecast_sha256"], fixed_proof["online_sha256"], fixed_proof["calendar_sha256"],
                        fixed_proof["prequential_sha256"], fixed_proof["previous_weather_trace_sha256"], fixed_proof["meter_sha256"])
                    or fixed_scoring["expected_scoring_points"] != scoring["expected_scoring_points"]
                    or fixed_scoring["observed_scoring_points"] != scoring["observed_scoring_points"]
                    or fixed_proof["scoring_rows"] != fixed_audit["scored_rows"]
                    or fixed_proof["scoring_rows"] != fixed_scoring["expected_scoring_points"]
                    or fixed_proof["rows"] != fixed_scoring["station_issues"] * fixed_scoring["output_steps_per_issue"]
                    or fixed_proof["unscored_rows_preserved"] != fixed_proof["rows"] - fixed_proof["scoring_rows"]
                    or fixed_proof["taf_delay_minutes"] != taf_minutes or fixed_proof["incumbent_meter_delay_seconds"] != meter_seconds):
                raise ValueError(f"Fixed arm, product horizon or raw-meter binding differs in {derived_path}")
            suffix = titles[clock, horizon] + label
            yield "云况变化正则订正" + suffix, "GEFCom2014", task, horizon, calendar_path, config["candidate"], validation[config["candidate"]]
            yield "预登记半力度云况修正" + suffix, "GEFCom2014", task, horizon, derived_path, FIXED, validation[FIXED]
