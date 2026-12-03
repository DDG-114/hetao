"""Summarise audited exports, preserving separate protocols and task-level evidence."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1024*1024),b""):
            h.update(part)
    return h.hexdigest()


def write_csv(path, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def station_weather_comparison(root):
    study = root/"evidence/station_clock"
    if not (study/"selection.json").is_file():
        return []
    matrix = json.loads((study/"selection.json").read_text())
    clocks = ("previous", "midnight")
    keys = {f"{c}/gefcom_task_{t:02d}/d1/frozen.json" for c in clocks for t in range(1,16)}
    if set(matrix) != keys:
        raise ValueError("The 30 controlled station-weather selections are incomplete")
    seal = digest(study/"selection.json")
    registered = digest(root/"inputs/registrations/station_clock.md")
    pairs = json.loads((root/"references/station_clock/paired_outputs.json").read_text())
    by_split = {(r["split"],r["task"]):r for r in pairs["pairs"]}
    if (len(by_split)!=30 or pairs["paired_forecast_products"]!=30 or not pairs["identical_targets_meter_and_calibration_cutoff"]
            or pairs["power_issue_difference_hours"]!=1 or pairs["native_weather_difference_hours"]!=24):
        raise ValueError("Station weather was not paired for both clocks and all tasks")
    for key in keys:
        path = study/key
        config = json.loads(path.read_text())
        if (digest(path) != matrix[key] or config["inputs"]["registration"] != registered
                or config["inputs"]["clock"] != key.split("/")[0]
                or digest(path.parent/"validation_candidates.csv") != config["validation_sha256"]
                or any(digest(path.parent/name) != h for name,h in config["models"].items())):
            raise ValueError(f"Changed station-weather selection {path}")
    comparisons = []
    for task in range(1,16):
        for branch,label in (("", "任务测试段"),("official_rolling", "15 个不重复原赛月")):
            scores = []
            for clock in clocks:
                folder = study/clock/branch/f"gefcom_task_{task:02d}"/"d1"
                receipt = json.loads((folder/"station_clock_audit.json").read_text())
                native = json.loads((folder/"audit.json").read_text())
                pair = by_split[branch or "main",task]
                if (not native["raw_truth_verified"] or not native["availability_verified_under_configured_lags"]
                        or receipt["verified_original_cloud_and_radiation_rows"] != native["station_issues"]*72
                        or pair["issued_rows"] != native["station_issues"]*72 or pair["observed_first_day"] != native["observed_scoring_points"]
                        or pair[clock+"_sha256"] != digest(folder/"test_predictions.csv.gz")
                        or receipt["selection_sha256"] != seal or receipt["registration_sha256"] != registered
                        or receipt["mode"] != clock or receipt["same_day_forecast_by_competition_convention"] != (clock=="midnight")):
                    raise ValueError(f"Incomplete original weather and meter verification {folder}")
                with (folder/"audit_monthly.csv").open() as f:
                    scores.append({(r["zone"],r["month"]):r for r in csv.DictReader(f) if int(r["observed"])})
            older,newer = scores
            if set(older) != set(newer):
                raise ValueError("Station-weather clocks use different observed months")
            for k, old in older.items():
                new = newer[k]
                if old["observed"]!=new["observed"] or old["expected"]!=new["expected"]:
                    raise ValueError("Station-weather clocks cover different observation counts")
                a,b = float(old["rmse_accuracy"]),float(new["rmse_accuracy"])
                comparisons.append({"日期范围":label, "任务":task, "站点":k[0], "月份":k[1], "实测点数":int(old["observed"]),
                    "前夜23时MAE准确率%":old["mae_accuracy"], "前夜23时RMSE准确率%":a,
                    "原赛零点MAE准确率%":new["mae_accuracy"], "原赛零点RMSE准确率%":b,
                    "零点减前夜RMSE准确率百分点":b-a})
    return comparisons


def verify_ndfd_sources(root, frozen):
    weather = root / "inputs/weather/NDFD"
    native = root / "references/ndfd"
    receipt = json.loads((weather / "source.json").read_text())
    signed = frozen["inputs"]
    if (digest(weather / "stanford_ndfd.npz") != receipt["archive_sha256"]
            or receipt["archive_sha256"] != signed["ndfd_raw"]
            or digest(weather / "inventory.json") != receipt["inventory_sha256"]
            or digest(weather / "source.json") != signed["ndfd_source"]
            or digest(root / "inputs/registrations/ndfd.md") != signed["ndfd_registration"]
            or digest(root / "source/ndfd/ndfd.py") != receipt["code_sha256"]):
        raise ValueError("Issued sky grids differ from the frozen forecast inputs")
    checks = json.loads((native / "independent_checks.json").read_text())
    series = checks["checks"]
    originals = {row["file"] for row in series}
    study_sites = ("roof", "halfmoon", "foothills", "moffett", "sfo", "sanjose", "hayward")
    if (len(originals) != checks["original_bulletins"] or len(originals) != 5
            or len(series) != 35 or {(r["file"], r["site"]) for r in series} !=
            {(f, site) for f in originals for site in study_sites}
            or any(r["matched_times"] < 12 or r["maximum_difference_percentage_points"] > .001 for r in series)
            or sum(r["matched_times"] for r in series) != checks["matched_cloud_values"]):
        raise ValueError("Incomplete comparison with NOAA's independent grid-point series")
    for row in series:
        point = native / (row["file"] + "_" + row["site"] + ".csv")
        if (digest(point) != row["point_csv_sha256"]
                or digest(native / "native" / row["file"]) != row["native_source_sha256"]):
            raise ValueError(f"NOAA point series or original WMO bulletin changed for {point.name}")


def polar_source_hashes(root):
    weather = root / "inputs/weather/AURA"
    native = root / "references/radar"
    receipt = json.loads((weather / "source.json").read_text())
    checks = json.loads((native / "native_checks.json").read_text())
    transport = json.loads((native / "transport_check.json").read_text())
    data_hash = digest(weather / "canberra_echo.npz")
    records = receipt["archives"]
    sampled = [records[i * (len(records) - 1) // 26] for i in range(27)]
    expected_dates = {row["date"] for row in sampled if row["scans"]}
    if (data_hash != receipt["processed_sha256"] or checks["checked_zip_files"] != len(records)
            or checks["observed_scans"] != receipt["scans"] or checks["sampled_native_volumes"] != len(expected_dates)
            or {r["date"] for r in checks["checks"]} != expected_dates
            or checks["max_echo_fraction_difference"] > 2e-6
            or not transport["full_and_range_native_bytes_equal"] or not transport["all_twenty_features_equal"]):
        raise ValueError("Original radar gates or downloaded source members differ from the acquisition record")
    for name, checksum in receipt["acquisition_code_sha256"].items():
        if digest(root / "source/radar" / name) != checksum:
            raise ValueError(f"Polar radar extraction code differs for {name}")
    return {"radar_sha256": data_hash, "source.json": digest(weather / "source.json"),
            "radar_registration": digest(root / "inputs/registrations/radar.md")}


def sydney_weather_replays(root, titles):
    run = root/"evidence/sydney_taf"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    verification = root/"references/sydney_taf"
    weather = root/"inputs/weather/YSSY_TAF"
    source = root/"source/sydney_taf"
    incumbent = root/"evidence/canberra_taf"
    registration = digest(root/"inputs/registrations/sydney_taf.json")
    seal = digest(selection)
    manifest = json.loads((weather/"source.json").read_text())
    bindings = {key: digest(path) for key, path in {
        "sydney_manifest": weather/"source.json",
        "sydney_native_checks": verification/"native_checks.json",
        "sydney_data": weather/"sydney_taf.npz",
        "sydney_raw": weather/manifest["raw_file"],
        "sydney_ledger": weather/"taf_source_rows.jsonl",
        "sydney_merged_receipt": weather/"yssy_collection_receipt.json",
        "sydney_decoder": source/"aus_taf_stations.py",
        "sydney_code": source/"conditional_sydney.py",
        "taf_code": source/"gefcom_ir4.py",
        "sydney_incumbent_selection": incumbent/"selection.json",
    }.items()}
    bindings.update(sydney_registration=registration, taf_registration=registration)
    paired = json.loads((verification/"sydney_paired.json").read_text())
    choices = json.loads(selection.read_text())
    expected = {f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"
                for clock, product in titles for task in range(1,16)}
    if (set(choices) != expected or paired["checked_cases"] != len(expected)*3
            or len(paired["cases"]) != len(expected)*3 or not paired["all_new_predictions_exact_off_gate"]
            or paired["same_spec_control_model_sha256_exact"] != len(expected)
            or paired["sydney_selection_sha256"] != seal
            or paired["previous_canberra_selection_sha256"] != bindings["sydney_incumbent_selection"]
            or paired["registration_sha256"] != registration
            or paired["paired_station_month_csv_sha256"] != digest(verification/"sydney_paired_station_months.csv")):
        raise ValueError("Incomplete condition-gated Sydney replay or paired Canberra verification")
    for path, checksum in choices.items():
        clock, group, horizon, _ = path.split("/")
        task = int(group.rsplit("_",1)[1])
        freeze = run/path
        config = json.loads(freeze.read_text())
        prior_config = incumbent/path
        prior = json.loads(prior_config.read_text())
        validation = freeze.parent/"validation_candidates.csv"
        if (digest(freeze) != checksum or digest(validation) != config["validation_sha256"]
                or not config["refitted_canberra_trees_and_predictions_exact"]
                or config["inputs"]["sydney_paired_canberra_freeze"] != digest(prior_config)
                or config["models"]["sydney_yscb_control.joblib"] != prior["models"]["taf_at_station.joblib"]
                or any(config["inputs"][name] != value for name,value in bindings.items())
                or any(digest(freeze.parent/name) != value for name,value in config["models"].items())):
            raise ValueError(f"Unmatched source or frozen Canberra control in {freeze.parent}")
        with validation.open() as f:
            chosen, = [row for row in csv.DictReader(f) if float(row["weight"]) == config["sydney_weight"]]
        for branch, case, label, minutes in (
            ("", "original_test", "任务测试段", 60),
            ("official_rolling", "official_rolling", "原赛逐月", 60),
            ("delay_sensitivity", "delay_sensitivity", "原赛逐月延迟180分钟", 180),
        ):
            folder = run/clock/branch/group/horizon
            authority = incumbent/clock/branch/group/horizon
            checked = paired["cases"][f"{case}/{clock}/{horizon}/{task}"]
            audit = json.loads((folder/"band_audit.json").read_text())
            result = json.loads((folder/"test.json").read_text())
            if (result["selection_sha256"] != seal or result["registration_sha256"] != registration
                    or audit["sydney_delay_minutes"] != minutes or audit["taf_buffer_minutes"] != minutes
                    or audit["interval_receipt_delay_hours"] != 12 or not audit["taf_sources_replayed"]
                    or not audit["sydney_nongated_forecast_exact_match"] or not audit["sydney_recomputed_gate"]
                    or audit["sydney_gated_observed"] != checked["gate_rows"]
                    or checked["forecast_output_sha256"] != digest(folder/"test_predictions.csv.gz")
                    or checked["prior_forecast_sha256"] != digest(authority/"test_predictions.csv.gz")):
                raise ValueError(f"Unreadable Sydney and Canberra matched forecast in {folder}")
            yield ("悉尼来流条件"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(float(chosen["mae_accuracy"]),float(chosen["rmse_accuracy"])))


def online_bias_replays(root, titles):
    run = root/"evidence/online_bias"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    checks = root/"references/online_bias"
    source = root/"source/online_bias"
    baseline = root/"evidence/canberra_taf"
    registration = digest(root/"inputs/registrations/online_bias.md")
    seal = digest(selection)
    choices = json.loads(selection.read_text())
    paired = json.loads((checks/"paired.json").read_text())
    cases = {(r["clock"],r["horizon"],r["task"],r["branch"]):r for r in paired["cases"]}
    complete = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    if (set(choices) != complete or paired["paired_cases"] != 3*len(complete) or len(cases) != 3*len(complete)
            or paired["selection_sha256"] != seal
            or paired["station_months_sha256"] != digest(checks/"station_months.csv")):
        raise ValueError("Incomplete online correction freeze or paired forecast review")
    program = digest(source/"gefcom_online_bias.py")
    for path, checksum in choices.items():
        clock, group, horizon, _ = path.split("/")
        task = int(group.rsplit("_",1)[1])
        relative = Path(clock)/group/horizon
        traces = checks/"trace"/relative
        freeze = run/path
        config = json.loads(freeze.read_text())
        prerequisites = {
            "registration":registration, "calibration_source":program,
            "incumbent":digest(baseline/path),
            "validation_predictions":digest(traces/"validation.csv.gz"),
            "validation_trace_receipt":digest(traces/"validation.json"),
        }
        if (digest(freeze) != checksum or config["inputs"] != prerequisites
                or config["validation_sha256"] != digest(freeze.parent/"validation_candidates.csv")):
            raise ValueError(f"Online correction differs from the validated choices in {freeze.parent}")
        for case, branch, label, delay in (
            ("history","","任务测试段",0),
            ("official","official_rolling","原赛逐月",0),
            ("delay","delay_sensitivity","原赛逐月电表延迟60分钟",3600),
        ):
            folder = run/clock/branch/group/horizon
            prior = baseline/clock/branch/group/horizon/"test_predictions.csv.gz"
            check = cases[clock,horizon,task,case]
            receipt = json.loads((folder/"online_bias_audit.json").read_text())
            result = json.loads((folder/"test.json").read_text())
            if (result["selection_sha256"] != seal or result["registration_sha256"] != registration
                    or receipt["selection_sha256"] != seal or not receipt["completed_meter_only_verified"]
                    or not receipt["held_original_products_and_scoring_windows"] or not check["all_off_support_exact"]
                    or receipt["frozen_weight"] != config["weight"] or receipt["meter_delay_seconds"] != delay
                    or check["sampled_residual_recomputations"] <= 0 or check["meter_delay_seconds"] != delay
                    or receipt["changed_scored_observed"] != check["changed_observed_points"]
                    or digest(prior) != check["incumbent_sha256"] or receipt["paired_prior_forecast_sha256"] != check["incumbent_sha256"]
                    or digest(folder/"test_predictions.csv.gz") != check["new_sha256"] or receipt["output_sha256"] != check["new_sha256"]):
                raise ValueError(f"Unpaired online correction or changed power-data timing in {folder}")
            yield ("近月电表偏差订正"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(config["mae_accuracy"],config["rmse_accuracy"]))


def sensor_calibration_replays(root, titles):
    run = root/"evidence/mtsat_sensor"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    inputs = root/"inputs/weather"
    source = root/"source/mtsat_sensor"
    evidence = root/"references/mtsat_sensor"
    proofs = root/"references/mtsat_sensor_calibration"
    prior = root/"evidence/canberra_taf"
    registration = digest(root/"inputs/registrations/mtsat_sensor.json")
    comparisons = json.loads((evidence/"spacecraft_paired.json").read_text())
    signature = digest(selection)
    bindings = {key: digest(path) for key,path in {
        "sensor_calibration_code":source/"sensor_calibration.py",
        "taf_code":source/"gefcom_ir4.py",
        "sensor_previous_selection":prior/"selection.json",
        "sensor_ir4_archive":inputs/"MTSAT_IR4/canberra_brightness.npz",
        "sensor_visible_archive":inputs/"MTSAT_VISIBLE_EXTENDED/canberra_visible.npz",
        "sensor_ir4_manifest":inputs/"MTSAT_IR4/source.json",
        "sensor_visible_manifest":inputs/"MTSAT_VISIBLE_EXTENDED/source.json",
        "sensor_proof_boundary":proofs/"native_compare_edges.json",
        "sensor_proof_raw_comparison":proofs/"native_compare.json",
        "sensor_proof_cached_coverage":proofs/"backup_coverage_exact.json",
    }.items()}
    bindings.update(sensor_registration=registration,taf_registration=registration)
    choices = json.loads(selection.read_text())
    complete = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    if (set(choices) != complete or comparisons["matched_fit_cases"] != len(complete)
            or comparisons["independently_replayed_distinct_fit_cutoffs"] != 15
            or len(comparisons["cases"]) != 3*len(complete) or comparisons["checked_cases"] != 3*len(complete)
            or comparisons["new_selection_sha256"] != signature or comparisons["registration_sha256"] != registration
            or comparisons["prior_canberra_selection_sha256"] != bindings["sensor_previous_selection"]
            or comparisons["station_month_csv_sha256"] != digest(evidence/"spacecraft_station_months.csv")):
        raise ValueError("Incomplete MTSAT sensor replays or training calibration verification")
    for path, checksum in choices.items():
        clock,group,horizon,_ = path.split("/")
        task = int(group.rsplit("_",1)[1])
        frozen = run/path
        config = json.loads(frozen.read_text())
        if (digest(frozen) != checksum or config["inputs"]["sensor_paired_canberra_freeze"] != digest(prior/path)
                or any(config["inputs"][key] != v for key,v in bindings.items())
                or config["validation_sha256"] != digest(frozen.parent/"validation_candidates.csv")
                or config["radiometric_calibration_sha256"] != digest(frozen.parent/"radiometric_calibration.json")
                or any(digest(frozen.parent/key) != v for key,v in config["models"].items())):
            raise ValueError(f"Changed MTSAT calibration choice or original sources in {frozen.parent}")
        for branch, case, label, lag in (
            ("","original_test","任务测试段",90),
            ("official_rolling","official_rolling","原赛逐月",90),
            ("delay_sensitivity","delay_sensitivity","原赛逐月影像延迟180分钟",180),
        ):
            folder = run/clock/branch/group/horizon
            predecessor = prior/clock/("official_rolling" if lag == 180 else branch)/group/horizon
            paired = comparisons["cases"][f"{case}/{clock}/{horizon}/{task}"]
            audit = json.loads((folder/"band_audit.json").read_text())
            result = json.loads((folder/"test.json").read_text())
            if (result["selection_sha256"] != signature or result["registration_sha256"] != registration
                    or audit["interval_receipt_delay_hours"] != 12 or audit["taf_buffer_minutes"] != 60
                    or not audit["taf_sources_replayed"] or audit["verified_completion_buffer_minutes"] != 30
                    or audit["lag_minutes_after_completion"] != lag or paired["satellite_lag_minutes_after_completion"] != lag
                    or paired["ir4_1r_scored"] != audit["ir4_1r_scored"] or paired["vis_1r_scored"] != audit["vis_1r_scored"]
                    or paired["forecast_sha256"] != digest(folder/"test_predictions.csv.gz")
                    or paired["prior_canberra_forecast_sha256"] != digest(predecessor/"test_predictions.csv.gz")):
                raise ValueError(f"MTSAT forecast pairing and availability differ in {folder}")
            yield ("MTSAT逐星校准"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(config["mae_accuracy"],config["rmse_accuracy"]))


def issue_blend_replays(root, titles):
    run = root/"evidence/issue_blend"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    checks = root/"references/issue_blend"
    source = digest(root/"source/issue_blend/gefcom_issue_blend.py")
    registration = digest(root/"inputs/registrations/issue_blend.md")
    seal = digest(selection)
    snapshot = {path: checksum for checksum, path in
                (line.split("  ", 1) for line in (checks/"baseline_snapshot.sha256").read_text().splitlines())}
    choices = json.loads(selection.read_text())
    paired = json.loads((checks/"paired.json").read_text())
    cases = {(r["clock"],r["horizon"],r["task"],r["phase"]):r for r in paired["receipts"]}
    complete = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    if (set(choices) != complete or paired["checked_products"] != 2*len(complete)
            or len(cases) != 2*len(complete) or paired["selection_sha256"] != seal
            or paired["station_months_sha256"] != digest(checks/"station_months.csv")):
        raise ValueError("Incomplete forecast combination archive")

    def signed_inputs(bindings):
        return bindings and all(snapshot.get(path) == checksum == digest(root/path)
                                for path,checksum in bindings.items())

    for path,checksum in choices.items():
        clock,group,horizon,_ = path.split("/")
        task = int(group.rsplit("_",1)[1])
        freeze = run/path
        config = json.loads(freeze.read_text())
        training_end = datetime.fromisoformat(config["training_last_meter_utc"])
        validation_start = datetime.fromisoformat(config["validation_first_issue_utc"])
        history_end = datetime.fromisoformat(config["history_last_meter_utc"])
        if (digest(freeze) != checksum or config["selection_registered_sha256"] != registration
                or config["source_code_sha256"] != source or training_end > validation_start
                or config["model_sha256"] != digest(freeze.parent/"stack.joblib")
                or config["validation_sha256"] != digest(freeze.parent/"inner_validation.csv")
                or not signed_inputs(config["history_inputs"])):
            raise ValueError(f"Forecast combination differs from the frozen training in {freeze.parent}")
        for phase,branch,label in (
            ("formal","official_rolling","原赛逐月"),
            ("delay","delay_sensitivity","原赛逐月输入延迟"),
        ):
            folder = run/clock/branch/group/horizon
            prior = root/"evidence/online_bias"/clock/branch/group/horizon
            check = cases[clock,horizon,task,phase]
            audit = json.loads((folder/"combination_audit.json").read_text())
            result = json.loads((folder/"test.json").read_text())
            issue = datetime.fromisoformat(audit["first_issue_utc"])
            if (result["selection_sha256"] != seal or result["registration_sha256"] != registration
                    or audit["selection_sha256"] != seal or audit["stage"] != phase or history_end > issue
                    or audit["sealed_history_latest_meter_utc"] != config["history_last_meter_utc"]
                    or not audit["rule_frozen_before_first_issue"] or not audit["issue_and_scoring_keys_match"]
                    or not check["all_inputs_available_under_signed_parent_assumptions"]
                    or check["earliest_issue_utc"] != audit["first_issue_utc"]
                    or audit["prediction_sha256"] != check["digest"]
                    or check["digest"] != digest(folder/"test_predictions.csv.gz")
                    or audit["parent_prediction_sha256"] != check["parent_sha256"]
                    or check["parent_sha256"] != digest(prior/"test_predictions.csv.gz")
                    or not signed_inputs(audit["sources"])):
                raise ValueError(f"Unpaired forecast combination or changed issue time in {folder}")
            yield ("时间顺序融合"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(config["mae_accuracy"],config["rmse_accuracy"]))


def regional_residual_replays(root, titles):
    run = root/"evidence/regional_residual"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    checks = root/"references/regional_residual"
    source = root/"source/regional_residual"
    prior = root/"evidence/canberra_taf"
    registration = digest(root/"inputs/registrations/regional_residual.json")
    seal = digest(selection)
    prior_seal = digest(prior/"selection.json")
    choices = json.loads(selection.read_text())
    paired = json.loads((checks/"regional_paired.json").read_text())
    complete = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    bindings = {"regional_residual_registration":registration,"taf_registration":registration,
                "regional_residual_code":digest(source/"regional_residual.py"),
                "taf_code":digest(source/"gefcom_regional_residual_run.py"),
                "regional_canberra_selection":prior_seal}
    if (set(choices) != complete or paired["validated_fits"] != len(complete)
            or paired["validated_cases"] != 3*len(complete) or len(paired["cases"]) != 3*len(complete)
            or paired["regional_selection_sha256"] != seal or paired["canberra_selection_sha256"] != prior_seal
            or paired["registration_sha256"] != registration
            or paired["signed_station_month_csv"] != digest(checks/"regional_station_months.csv")):
        raise ValueError("Incomplete regional residual archive")
    for path,checksum in choices.items():
        clock,group,horizon,_ = path.split("/")
        task = int(group.rsplit("_",1)[1])
        freeze = run/path
        config = json.loads(freeze.read_text())
        if (digest(freeze) != checksum or any(config["inputs"][key] != value for key,value in bindings.items())
                or config["inputs"]["regional_paired_canberra_freeze"] != digest(prior/path)
                or config["validation_sha256"] != digest(freeze.parent/"validation_candidates.csv")
                or config["regional_rank_sha256"] != digest(freeze.parent/"regional_rank_fit.json")
                or any(digest(freeze.parent/key) != value for key,value in config["models"].items())):
            raise ValueError(f"Regional residual training differs from its freeze in {freeze.parent}")
        for branch,case,label,minutes in (
            ("","original_test","任务测试段",60),
            ("official_rolling","official_rolling","原赛逐月",60),
            ("delay_sensitivity","delay_sensitivity","原赛逐月机场延迟180分钟",180),
        ):
            folder = run/clock/branch/group/horizon
            predecessor = prior/clock/branch/group/horizon
            check = paired["cases"][f"{case}/{clock}/{horizon}/{task}"]
            audit = json.loads((folder/"band_audit.json").read_text())
            result = json.loads((folder/"test.json").read_text())
            if (result["selection_sha256"] != seal or result["registration_sha256"] != registration
                    or audit["taf_buffer_minutes"] != minutes or audit["interval_receipt_delay_hours"] != 12
                    or not audit["taf_sources_replayed"]
                    or check["regional_prediction_sha256"] != digest(folder/"test_predictions.csv.gz")
                    or check["matched_canberra_prediction_sha256"] != digest(predecessor/"test_predictions.csv.gz")
                    or check["weather_context_sha256"] != digest(folder/"regional_weather_inputs.csv.gz")):
                raise ValueError(f"Regional residual input clock or forecast pairing changed in {folder}")
            yield ("三站区域残差"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(config["mae_accuracy"],config["rmse_accuracy"]))


def cloud_context_replays(root, titles):
    run = root/"evidence/cloud_context"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    checks = root/"references/cloud_context"
    seal = digest(selection)
    registration = digest(root/"inputs/registrations/cloud_context.md")
    source = digest(root/"source/cloud_context/gefcom_cloud_context.py")
    image = digest(root/"inputs/weather/MTSAT/australia_motion.npz")
    choices = json.loads(selection.read_text())
    paired = json.loads((checks/"paired.json").read_text())
    records = {(r["clock"],r["horizon"],r["task"],r["phase"]):r for r in paired["receipts"]}
    expected = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    if (set(choices)!=expected or paired["validated_fits"]!=len(expected)
            or paired["checked_products"]!=2*len(expected) or len(records)!=2*len(expected)
            or paired["selection_sha256"]!=seal or paired["registration_sha256"]!=registration
            or paired["image_sha256"]!=image or paired["station_months_sha256"]!=digest(checks/"station_months.csv")):
        raise ValueError("Incomplete cloud-context replay verification")
    for key,checksum in choices.items():
        clock,group,horizon,_ = key.split("/")
        task = int(group.rsplit("_",1)[1])
        locked = run/key
        config = json.loads(locked.read_text())
        if (digest(locked)!=checksum or config["source_sha256"]!=source or config["image_sha256"]!=image
                or config["registration_sha256"]!=registration
                or config["last_training_meter"]>config["first_selection_issue"]
                or config["validation_sha256"]!=digest(locked.parent/"validation_candidates.csv")
                or config["model_sha256"]!=digest(locked.parent/"image.joblib")):
            raise ValueError(f"Cloud-context fit differs from the frozen model in {locked.parent}")
        for branch,label,minutes in (
            ("official_rolling","原赛逐月",120),("delay_sensitivity","原赛逐月影像延迟",210),
        ):
            folder = run/clock/branch/group/horizon
            prior = root/"evidence/online_bias"/clock/branch/group/horizon/"test_predictions.csv.gz"
            result = json.loads((folder/"test.json").read_text())
            audit = json.loads((folder/"cloud_context_audit.json").read_text())
            proof = records[clock,horizon,task,branch]
            if (result["selection_sha256"]!=seal or result["registration_sha256"]!=registration
                    or audit["image_sha256"]!=image or audit["selection_sha256"]!=seal
                    or audit["last_history_meter"]!=config["last_history_meter"]
                    or audit["last_history_meter"]>audit["first_issue_utc"]
                    or audit["scan_delay_minutes_including_completion"]!=minutes
                    or not audit["original_mask_preserved"] or proof["model"]!=config["candidate"]
                    or digest(folder/"test_predictions.csv.gz")!=proof["prediction_sha256"]
                    or audit["prediction_sha256"]!=proof["prediction_sha256"]
                    or audit["parent_prediction_sha256"]!=proof["parent_sha256"]
                    or digest(prior)!=proof["parent_sha256"]):
                raise ValueError(f"Unmatched cloud-context forecasts or input times in {folder}")
            yield ("卫星云区形态"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(config["mae_accuracy"],config["rmse_accuracy"]))


def cloud_error_replays(root, titles):
    run = root/"evidence/cloud_error"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    checks = root/"references/cloud_error"
    source = root/"source/cloud_error"
    prior = root/"evidence/canberra_taf"
    prior_seal = digest(prior/"selection.json")
    seal = digest(selection)
    registration = digest(root/"inputs/registrations/cloud_error.json")
    paired = json.loads((checks/"cloud_error_paired.json").read_text())
    choices = json.loads(selection.read_text())
    expected = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    if (set(choices)!=expected or paired["fit_cases"]!=len(expected)
            or paired["scoring_cases"]!=3*len(expected) or len(paired["cases"])!=3*len(expected)
            or paired["prior_sha256"]!=prior_seal or paired["selection_sha256"]!=seal
            or paired["registration_sha256"]!=registration
            or paired["station_month_sha256"]!=digest(checks/"cloud_error_station_months.csv")):
        raise ValueError("Incomplete signed cloud-error comparison")
    bindings = {"cloud_error_code":digest(source/"cloud_error.py"),
                "taf_code":digest(source/"gefcom_cloud_error_run.py"),
                "cloud_error_canberra_selection":prior_seal,
                "cloud_error_registration":registration,"taf_registration":registration}
    for key,checksum in choices.items():
        clock,group,horizon,_ = key.split("/")
        task = int(group.rsplit("_",1)[1])
        locked = run/key
        config = json.loads(locked.read_text())
        if (digest(locked)!=checksum or any(config["inputs"][name]!=value for name,value in bindings.items())
                or config["inputs"]["cloud_error_paired_canberra_freeze"]!=digest(prior/key)
                or config["validation_sha256"]!=digest(locked.parent/"validation_candidates.csv")
                or config["cloud_error_fit_sha256"]!=digest(locked.parent/"cloud_error_fit.json")
                or any(digest(locked.parent/name)!=value for name,value in config["models"].items())):
            raise ValueError(f"Cloud-error fit or reference changed in {locked.parent}")
        for branch,phase,label,minutes in (
            ("","original_test","任务测试段",60),
            ("official_rolling","official_rolling","原赛逐月",60),
            ("delay_sensitivity","delay_sensitivity","原赛逐月机场延迟180分钟",180),
        ):
            folder = run/clock/branch/group/horizon
            reference = prior/clock/branch/group/horizon/"test_predictions.csv.gz"
            check = paired["cases"][f"{phase}/{clock}/{horizon}/{task}"]
            weather = json.loads((folder/"band_audit.json").read_text())
            result = json.loads((folder/"test.json").read_text())
            if (result["selection_sha256"]!=seal or result["registration_sha256"]!=registration
                    or weather["taf_buffer_minutes"]!=minutes or weather["interval_receipt_delay_hours"]!=12
                    or not weather["taf_sources_replayed"] or not weather["same_cycle_native_window_verified"]
                    or check["new_prediction_sha256"]!=digest(folder/"test_predictions.csv.gz")
                    or check["old_prediction_sha256"]!=digest(reference)
                    or check["probability_trace_sha256"]!=digest(folder/"cloud_error_probabilities.csv.gz")):
                raise ValueError(f"Cloud-error weather clock, probabilities or forecast alignment changed in {folder}")
            yield ("云况大幅误差混合"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   config["candidate"],(config["mae_accuracy"],config["rmse_accuracy"]))


def amv_power_replays(root, titles):
    run = root/"evidence/amv_power"
    freeze = run/"freeze.json"
    if not freeze.is_file():
        return
    selection = digest(freeze)
    checks = root/"references/amv_power"
    dataset = root/"inputs/weather/GDAS_MTSAT_AMV/power12"
    registration = digest(root/"inputs/registrations/amv_power.md")
    source = digest(root/"source/amv_power/gefcom_amv_power.py")
    image = digest(root/"inputs/weather/MTSAT/australia_motion.npz")
    winds = digest(dataset/"formal_amv_winds.csv.gz")
    config = json.loads(freeze.read_text())
    pair = json.loads((checks/"paired.json").read_text())
    cases = {(r["stage"],r["task"]):r for r in pair["receipts"]}
    if (pair["validated_products"]!=45 or len(cases)!=45 or pair["freeze_sha256"]!=selection
            or pair["scoring_winds_sha256"]!=winds or pair["coefficient"]!=config["coefficient"]
            or pair["station_month_sha256"]!=digest(checks/"station_months.csv")
            or config["registration_sha256"]!=registration or config["source_sha256"]!=source
            or config["image_sha256"]!=image
            or config["development_winds_sha256"]!=digest(dataset/"development_amv_winds.csv.gz")
            or config["development_trace_sha256"]!=digest(run/"development_trace.csv.gz")
            or config["candidate_sha256"]!=digest(run/"development_candidates.csv")):
        raise ValueError("Incomplete GEFCom issued-AMV audit or changed training inputs")
    for name,checksum in config["upstream_history"].items():
        if digest(root/name)!=checksum:
            raise ValueError(f"Changed AMV upstream history {name}")
    with (run/"development_candidates.csv").open(newline="") as file:
        validation = next(row for row in csv.DictReader(file) if float(row["multiplier"])==config["chosen_multiplier"])
    for task in range(1,16):
        rel=Path(f"gefcom_task_{task:02d}","4h")
        for phase,branch,label,lag,buffer in (
            ("official_rolling","official_rolling","原赛逐月",7,120),
            ("amv_delay_sensitivity","official_rolling","原赛逐月报文延迟12小时",12,120),
            ("delay_sensitivity","delay_sensitivity","原赛逐月全链路延迟",12,210),
        ):
            folder=run/"utc"/phase/rel
            predecessor=root/"evidence/online_bias/utc"/branch/rel/"test_predictions.csv.gz"
            audit=json.loads((folder/"wind_audit.json").read_text())
            result=json.loads((folder/"test.json").read_text())
            proof=cases[phase,task]
            if (result["selection_sha256"]!=selection or result["registration_sha256"]!=registration
                    or audit["selection_sha256"]!=selection or audit["image_sha256"]!=image
                    or audit["wind_sha256"]!=winds or audit["coefficient"]!=config["coefficient"]
                    or audit["source_lag_hours"]!=lag or audit["minimum_image_age_minutes"]!=buffer
                    or audit["first_formal_issue_utc"]<=config["latest_selection_meter"]
                    or not audit["original_power_available"] or audit["parent_sha256"]!=proof["parent_sha256"]
                    or digest(predecessor)!=proof["parent_sha256"]
                    or audit["output_sha256"]!=proof["prediction_sha256"]
                    or digest(folder/"test_predictions.csv.gz")!=proof["prediction_sha256"]):
                raise ValueError(f"AMV availability, freeze or power comparison differs in {folder}")
            yield ("原始云运动定向订正"+titles["utc","4h"]+label,"GEFCom2014",task,"4h",folder,
                   f"{config['coefficient']:g}",(float(validation["mae_accuracy"]),float(validation["rmse_accuracy"])))


def prequential_tail_replays(root, titles):
    run = root/"evidence/prequential_tail"
    selection = run/"selection.json"
    if not selection.is_file():
        return
    checks = root/"references/prequential_tail"
    source = digest(root/"source/prequential_tail/prequential_tail.py")
    snapshot = digest(checks/"prior_snapshot.sha256")
    registration = digest(root/"inputs/registrations/prequential_tail.json")
    case_archive = root/"evidence/online_bias"
    seal = digest(selection)
    pair = json.loads((checks/"tail_paired.json").read_text())
    choices = json.loads(selection.read_text())
    cases = pair["cases"]
    expected = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    if (set(choices)!=expected or pair["historical_fits"]!=len(expected)
            or pair["formal_cases"]!=2*len(expected) or len(cases)!=2*len(expected)
            or pair["snapshot_sha256"]!=snapshot or pair["selection_sha256"]!=seal
            or pair["registration_sha256"]!=registration
            or pair["station_month_sha256"]!=digest(checks/"tail_station_months.csv")):
        raise ValueError("Incomplete signed prequential tail audit")
    for key,checksum in choices.items():
        clock,task_name,horizon,_ = key.split("/")
        task=int(task_name.rsplit("_",1)[1])
        rel=Path(task_name,horizon)
        freeze=run/key
        cfg=json.loads(freeze.read_text())
        if (digest(freeze)!=checksum or cfg["source_code_sha256"]!=source
                or cfg["registration_sha256"]!=registration or cfg["archive_snapshot_sha256"]!=snapshot
                or cfg["validation_sha256"]!=digest(freeze.parent/"selection_candidates.csv")
                or cfg["model_sha256"]!=digest(freeze.parent/"model.joblib")
                or cfg["history_embargo_utc"]!=cfg["formal_first_issue_utc"]-36*3600
                or cfg["historical_predecessors"]["online_frozen"]!=digest(case_archive/key)
                or cfg["historical_predecessors"]["online_forecast"]!=
                   digest(case_archive/clock/rel/"test_predictions.csv.gz")):
            raise ValueError(f"Prequential calibration differs from its archived forecast in {freeze.parent}")
        for branch,phase,label in (
            ("official_rolling","official","原赛逐月"),
            ("delay_sensitivity","delay","原赛逐月输入延迟"),
        ):
            folder=run/clock/branch/rel
            predecessor=case_archive/clock/branch/rel/"test_predictions.csv.gz"
            proof=cases[f"{phase}/{clock}/{horizon}/{task}"]
            audit=json.loads((folder/"prequential_tail_audit.json").read_text())
            exported=json.loads((folder/"test.json").read_text())
            training_clocks=(audit["train_latest_meter"],audit["calibration_latest_meter"],audit["selection_latest_meter"])
            if (exported["selection_sha256"]!=seal or exported["registration_sha256"]!=registration
                    or audit["candidate"]!=cfg["candidate"]
                    or audit["actual_first_formal_issue"]!=cfg["formal_first_issue_utc"]
                    or any(value is not None and value>cfg["history_embargo_utc"] for value in training_clocks)
                    or audit["input_receipts"]["online_forecast"]!=proof["original_online_sha256"]
                    or digest(predecessor)!=proof["original_online_sha256"]
                    or audit["forecast_sha256"]!=proof["output_prediction_sha256"]
                    or digest(folder/"test_predictions.csv.gz")!=proof["output_prediction_sha256"]
                    or audit["trace_sha256"]!=proof["weather_probability_trace_sha256"]
                    or digest(folder/"prequential_tail_trace.csv.gz")!=proof["weather_probability_trace_sha256"]):
                raise ValueError(f"Prequential calibration crossed a formal issue or changed forecasts in {folder}")
            yield ("样本外大幅误差校准"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   cfg["candidate"],(cfg["mae_accuracy"],cfg["rmse_accuracy"]))


def peer_envelope_replays(root, titles):
    run = root/"evidence/peer_envelope"
    live = run/"selection.json"
    if not live.is_file():
        return
    refs = root/"references/peer_envelope"
    code = digest(root/"source/peer_envelope/gefcom_peer_envelope.py")
    registration = digest(root/"inputs/registrations/peer_envelope.md")
    selection = digest(live)
    verified = json.loads((refs/"paired.json").read_text())
    fits = json.loads(live.read_text())
    expected = {f"{clock}/gefcom_task_{task:02d}/{horizon}/frozen.json"
                for clock,horizon in titles for task in range(1,16)}
    cases = {(r["clock"],r["horizon"],r["phase"],r["task"]):r for r in verified["cases"]}
    if (set(fits)!=expected or verified["checked_fits"]!=45 or verified["checked_exports"]!=90
            or len(cases)!=90 or verified["selection_sha256"]!=selection
            or verified["registration_sha256"]!=registration
            or verified["station_months_sha256"]!=digest(refs/"station_months.csv")):
        raise ValueError("Incomplete signed peer-meter replay")
    for key,checksum in fits.items():
        clock,group,horizon,_ = key.split("/")
        task=int(group.rsplit("_",1)[1])
        rel=Path(group,horizon)
        frozen=run/key
        config=json.loads(frozen.read_text())
        if (digest(frozen)!=checksum or config["source_sha256"]!=code or config["registration_sha256"]!=registration
                or config["validation_states_sha256"]!=digest(frozen.parent/"validation_states.csv.gz")
                or config["validation_sha256"]!=digest(frozen.parent/"validation_candidates.csv")
                or any(digest(root/name)!=value for name,value in config["history_input_sha256"].items())):
            raise ValueError(f"Changed historical peer-state evidence in {frozen.parent}")
        for branch,label,delay in (
            ("official_rolling","原赛逐月",0),("delay_sensitivity","原赛逐月电表延迟60分钟",3600),
        ):
            folder=run/clock/branch/rel
            prior=root/"evidence/online_bias"/clock/branch/rel/"test_predictions.csv.gz"
            case=cases[clock,horizon,branch,task]
            audit=json.loads((folder/"peer_audit.json").read_text())
            result=json.loads((folder/"test.json").read_text())
            if (result["selection_sha256"]!=selection or result["registration_sha256"]!=registration
                    or audit["selection_sha256"]!=selection or audit["power_delay_seconds"]!=delay
                    or audit["last_selection_meter"]!=config["last_history_meter"]
                    or audit["last_selection_meter"]>audit["first_formal_issue_utc"]
                    or not audit["original_power_available"] or case["model"]!=config["choice"]["candidate"]
                    or audit["prior_sha256"]!=case["parent_sha256"] or digest(prior)!=case["parent_sha256"]
                    or audit["output_sha256"]!=case["forecast_sha256"]
                    or digest(folder/"test_predictions.csv.gz")!=case["forecast_sha256"]):
                raise ValueError(f"Peer meter clock, model or original predictions differ in {folder}")
            choice=config["choice"]
            yield ("邻站电表状态"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                   choice["candidate"],(choice["mae_accuracy"],choice["rmse_accuracy"]))


def gfs_cloud_replays(root, titles):
    run = root/"evidence/gfs_cloud"
    live = run/"freeze.json"
    if not live.is_file():
        return
    refs=root/"references/gfs_cloud"
    weather=root/"inputs/weather/GFS_CANBERRA_BUFKIT"
    code=digest(root/"source/gfs_cloud/gefcom_gfs_cloud.py")
    registration=digest(root/"inputs/registrations/gfs_cloud.md")
    formal=digest(weather/"formal_cycle_index.csv")
    selection=digest(live)
    verified=json.loads((refs/"paired.json").read_text())
    fit=json.loads(live.read_text())
    cases={(r["clock"],r["horizon"],r["stage"],r["task"]):r for r in verified["receipts"]}
    if (verified["validated_fits"]!=3 or verified["checked_products"]!=90 or len(cases)!=90
            or verified["selection_sha256"]!=selection or verified["formal_index_sha256"]!=formal
            or verified["month_table_sha256"]!=digest(refs/"monthly.csv")
            or fit["source_sha256"]!=code or fit["registration_sha256"]!=registration
            or fit["development_index_sha256"]!=digest(weather/"development_cycle_index.csv")):
        raise ValueError("Incomplete historical GFS weather evidence")
    for clock,horizon in titles:
        config=fit["configurations"][f"{clock}_{horizon}"]
        development=run/"development"/f"{clock}_{horizon}"
        if (config["selection_sha256"]!=digest(development/"selection.csv")
                or config["trace_sha256"]!=digest(development/"supported_trace.csv.gz")
                or any(digest(root/name)!=value for name,value in config["history_inputs"].items())):
            raise ValueError(f"GFS fit inputs changed in {development}")
        for branch,label,delay in (
            ("official_rolling","原赛逐月",6),("delay_sensitivity","原赛逐月天气延迟12小时",12),
        ):
            for task in range(1,16):
                rel=Path(f"gefcom_task_{task:02d}",horizon)
                folder=run/clock/branch/rel
                parent=root/"evidence/online_bias"/clock/branch/rel/"test_predictions.csv.gz"
                case=cases[clock,horizon,branch,task]
                audit=json.loads((folder/"gfs_cloud_audit.json").read_text())
                result=json.loads((folder/"test.json").read_text())
                last=config["last_selection_meter"]
                if (result["selection_sha256"]!=selection or result["registration_sha256"]!=registration
                        or audit["signature"]!=selection or audit["primary_weather_delay"]!=delay
                        or audit["index_sha256"]!=formal or not audit["power_labels_verified"]
                        or (last is not None and last>=audit["first_issue"])
                        or case["selected"]!=config["choice"]["candidate"]
                        or audit["parent_sha256"]!=case["parent_sha256"] or digest(parent)!=case["parent_sha256"]
                        or audit["prediction_sha256"]!=case["prediction_sha256"]
                        or digest(folder/"test_predictions.csv.gz")!=case["prediction_sha256"]):
                    raise ValueError(f"GFS clocks, frozen choice or paired power differ in {folder}")
                choice=config["choice"]
                yield ("原始GFS三层云量"+titles[clock,horizon]+label,"GEFCom2014",task,horizon,folder,
                       choice["candidate"],(choice.get("mae_accuracy",""),choice.get("rmse_accuracy","")))


def main(root,public=None):
    details, monthly, files, groups = [], [], {}, {}
    order={"near":"1", "4h":"2", "d1":"3"}

    def record(protocol, ds, task, name, folder, frozen, validation):
        scores = json.loads((folder/"audit.json").read_text())
        if not (scores["raw_truth_verified"] and scores["availability_verified_under_configured_lags"]):
            raise ValueError(f"Incomplete verification in {folder}")
        a, r = scores["mae_accuracy"],scores["rmse_accuracy"]
        group = (protocol,ds,order[name],name)
        groups.setdefault(group,[]).append((a,r,scores["observed_scoring_points"],
                                            scores["expected_scoring_points"],validation))
        if name=="near":
            horizon="15 分钟" if ds=="SKIPP’D" else "1 小时"
        else:
            horizon="第 4 小时" if name=="4h" else "日前 D+1"
        common={"切分或复核":protocol,"数据集":ds,"任务或年份":task,"预测时域":horizon}
        details.append({**common,"验证MAE准确率%":validation[0],"验证RMSE准确率%":validation[1],
            "测试MAE准确率%":a,"测试RMSE准确率%":r,
            "有真值评分点":scores["observed_scoring_points"],"计划评分点":scores["expected_scoring_points"],
            "每次输出点数":scores["output_steps_per_issue"],"冻结模型":frozen,
            "预测文件":str((folder/"test_predictions.csv.gz").relative_to(root))})
        with (folder/"audit_monthly.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                monthly.append({**common,"电站":row["zone"],"月份":row["month"],"计划评分点":row["expected"],
                    "有真值评分点":row["observed"],"MAE准确率%":row["mae_accuracy"],
                    "RMSE准确率%":row["rmse_accuracy"]})

    for cov,label in (("calendar","主实验"),("available","观测区间切分")):
        mf=root/f"selection_{cov}.json"
        files[mf]=digest(mf)
        for d in json.loads(mf.read_text())["selection"]:
            key=root/"evidence"/d["variant"]/d["relative_freeze"]
            if digest(key)!=d["candidate_sha256"]:
                raise ValueError(f"Changed selection {key}")
            saved=json.loads(key.read_text())
            for model,ref in saved["model_digests"].items():
                if digest(key.parent/model)!=ref:
                    raise ValueError(f"Changed fitted model {model}")
            ds="SKIPP’D" if d["dataset"]=="skippd" else "GEFCom2014"
            record(label,ds,2019 if ds=="SKIPP’D" else d["task"],d["product"],key.parent,
                   d["candidate"],(d["validation_mae"],d["validation_rmse"]))
    june=root/"evidence/official_june/gefcom_task_15"
    for name in order:
        if (june/name/"audit.json").is_file():
            record("官方 2014-06 外推","GEFCom2014",15,name,june/name,"沿用任务 15 主实验",("",""))
    extension=root/"evidence/multiyear"
    for year in (2018,2019):
        folder=extension/f"skippd_{year}/d1"
        if (folder/"audit.json").is_file():
            saved=json.loads((folder/"frozen.json").read_text())
            record(f"多年历史追加 {year}","SKIPP’D",year,"d1",folder,saved["candidate"],
                   (saved["mae_accuracy"],saved["rmse_accuracy"]))
    flux=root/"evidence/shortwave/skippd_2019/d1"
    if (flux/"audit.json").is_file():
        saved=json.loads((flux/"frozen.json").read_text())
        record("区域辐射追加 2019","SKIPP’D",2019,"d1",flux,saved["candidate"],
               (saved["mae_accuracy"],saved["rmse_accuracy"]))
    hourly = root/"evidence/hourly/skippd_2019/d1"
    if (hourly/"audit.json").is_file():
        saved = json.loads((hourly/"frozen.json").read_text())
        timing = json.loads((hourly/"timing_audit.json").read_text())
        if (not timing["reproduced_original_forecast"] or timing["max_history_cutoff_lead_seconds"]>0 or
                any(digest(hourly/f)!=h for f,h in saved["models"].items())):
            raise ValueError("Stanford hourly irradiance or correction timing does not match its freeze")
        record("逐小时辐射与偏差校正","SKIPP’D",2019,"d1",hourly,saved["candidate"],
               (saved["mae_accuracy"],saved["rmse_accuracy"]))
    for method,label,variants in (
        ("taf","湾区机场低云预报",(("","",20),("延迟90分钟","delay90",90))),
        ("roof","历年屋顶晴空出力",(("", "",0),)),
        ("mos","邻近机场数值云量预报",(("", "",6),("延迟十二小时","delay12",12))),
        ("bounds","历史云况条件功率范围",(("", "",6),("延迟十二小时","delay12",12))),
        ("discussion","湾区预报员天气讨论",(("", "",30),("延迟两小时","delay120",120))),
        ("point","湾区逐点云况矩阵",(("", "",30),("延迟九十分钟","delay90",90))),
        ("coastal","海岸至内陆云况和辐射",(("", "",4),("延迟六小时","delay6",6))),
        ("ndfd","屋顶所在网格的数字云量预报",(("", "",30),("延迟九十分钟","delay90",90))),
        ("recent","午夜最新逐时辐射",(("","",4),("延迟六小时","delay6",6)))):
        parent=root/"evidence"/method
        freeze=parent/"skippd_2019/d1/frozen.json"
        if not freeze.is_file():
            continue
        saved=json.loads(freeze.read_text())
        if method == "ndfd":
            verify_ndfd_sources(root, saved)
        if (saved["validation_sha256"]!=digest(freeze.parent/"validation_candidates.csv") or
                any(digest(freeze.parent/f)!=h for f,h in saved["models"].items())):
            raise ValueError(f"Changed Stanford validation selection {method}")
        for extra,branch,delay in variants:
            folder=parent/branch/"skippd_2019/d1"
            audit_file="revision_audit.json" if method=="recent" else method+"_audit.json"
            timing=json.loads((folder/audit_file).read_text())
            sel=json.loads((folder/"test.json").read_text())["selection_sha256"]
            if not timing["previous_reproduced"] or sel!=digest(freeze):
                raise ValueError(f"Stanford incumbent or selection differs in {folder}")
            if method=="taf" and (timing["buffer_minutes"]!=delay or timing["minimum_bulletin_age_minutes"]<delay):
                raise ValueError(f"Invalid airport bulletin delay in {folder}")
            if method=="roof" and (datetime.fromisoformat(timing["latest_historical_interval_end_utc"])>
                    datetime.fromisoformat("2019-01-01T08:00:00+00:00") or timing["roof_rows"]!=timing["rows"]):
                raise ValueError("A rooftop power interval postdates the historical training period")
            if method=="recent" and (timing["delay_hours"]!=delay or (timing["minimum_short_cycle_age_hours"] is not None
                                            and timing["minimum_short_cycle_age_hours"]<delay)):
                raise ValueError(f"Short HRRR cycle missed the simulated release rule in {folder}")
            if method in ("mos","bounds") and (timing["delay_hours"]!=delay or timing["minimum_cycle_age_hours"]<delay or
                    timing["maximum_bracket_hours"]>3 or timing["scored_quarters_with_station_forecast"]<=0):
                raise ValueError(f"Station guidance or archive clock differs in {folder}")
            if method=="bounds" and (digest(freeze.parent/"historical_calibration.csv")!=saved["calibration_sha256"] or
                    datetime.fromisoformat(timing["historical_calibration_ends"])>datetime.fromisoformat("2019-01-01T08:00:00+00:00")):
                raise ValueError("Historical calibration exceeds the earlier power data period")
            if method=="discussion" and (timing["delay_minutes"]!=delay or timing["min_bulletin_age_minutes"]<delay or
                    timing["scored_with_valid_discussion"]<=0):
                raise ValueError("An archived forecast discussion missed its issue-time limit")
            if method=="point" and (timing["delay_minutes"]!=delay or timing["minimum_age_minutes"]<delay or
                    not timing["discussion_reproduced"] or timing["maximum_interpolation_hours"]!=3 or
                    timing["scored_with_point_forecast"]<=0 or saved["inputs"]["discussion_selection"]!=
                    digest(root/"evidence/discussion/skippd_2019/d1/frozen.json")):
                raise ValueError("The point matrix forecast time or predecessor differs")
            if method=="coastal" and (timing["delay_hours"]!=delay or timing["minimum_weather_age_hours"]<delay or
                    not timing["discussion_reproduced"] or timing["with_region"]<=0 or timing["with_regional_shortwave"]<=0
                    or saved["inputs"]["discussion_fit"]!=digest(root/"evidence/discussion/skippd_2019/d1/frozen.json")):
                raise ValueError("Coastal and preceding radiative forecast timing or weights differ")
            if method=="ndfd" and (timing["delay_minutes"]!=delay or timing["minimum_age_minutes"]<delay or
                    not timing["discussion_reproduced"] or timing["maximum_interpolation_hours"]!=3 or
                    timing["with_native_roof_forecast"]<=0 or saved["inputs"]["coastal_selection"]!=
                    digest(root/"evidence/coastal/skippd_2019/d1/frozen.json")):
                raise ValueError("NDFD native grids or the preceding coastal forecasts differ")
            record(label+extra,"SKIPP’D",2019,"d1",folder,saved["candidate"],(saved["mae_accuracy"],saved["rmse_accuracy"]))
    for method, label, lag_key, usual, timing_keys in (
        ("analogue", "日内云况相似日", "grid_delay_minutes", 30, ("evidence_cutoff_verified", "previous_reproduced")),
        ("goes_day", "起报前卫星云场", "delay_minutes", 45,
         ("raw_truth_and_forecast_clock_verified", "upstream_forecast_reproduced")),
    ):
        parent = root/"evidence"/method
        freeze = parent/"skippd_2019/d1/frozen.json"
        if not freeze.is_file():
            continue
        saved = json.loads(freeze.read_text())
        signed = saved["inputs"]
        old_export = root/"evidence/coastal/skippd_2019/d1/test_predictions.csv.gz"
        if (saved["validation_sha256"] != digest(freeze.parent/"validation_candidates.csv")
                or any(digest(freeze.parent/name) != code for name, code in saved["models"].items())
                or signed["model_implementation"] != digest(root/"source/analogue/day_analogue.py")
                or signed["analogue_registration"] != digest(root/"inputs/registrations/day_analogue.md")
                or signed["authoritative_coastal_export"] != digest(old_export)):
            raise ValueError(f"Changed Stanford forecast components in {freeze.parent}")
        if method == "goes_day" and (
                signed["satellite_catalogue"] != digest(root/"inputs/weather/GOES16/stanford_goes16_daily.json")
                or signed["satellite_method"] != digest(root/"source/goes_day/goes_day_model.py")
                or signed["satellite_registration"] != digest(root/"inputs/registrations/goes_day.md")):
            raise ValueError("Changed archived satellite inputs")
        for branch, buffer in (("", usual), ("delay90", 90)):
            folder = parent/branch/"skippd_2019/d1"
            clock_audit = "analogue_audit.json" if method == "analogue" else "satellite_audit.json"
            timing = json.loads((folder/clock_audit).read_text())
            selection = json.loads((folder/"test.json").read_text())["selection_sha256"]
            if timing[lag_key] != buffer or not all(timing[key] for key in timing_keys) or selection != digest(freeze):
                raise ValueError(f"Forecast timing or validation selection differs in {folder}")
            title = label + ("延迟九十分钟" if branch else "")
            record(title, "SKIPP’D", 2019, "d1", folder, saved["candidate"],
                   (saved["mae_accuracy"], saved["rmse_accuracy"]))
    for method, title in (("front_text","锋面低出力风险"), ("front_hrrr","HRRR锋面低出力风险"),
                          ("front_gefs","GEFS低出力风险"), ("front_combined","HRRR与GEFS低出力风险"),
                          ("front_gefs_calibrated","GEFS风险强度校准"),
                          ("front_combined_calibrated","HRRR与GEFS风险强度校准")):
        parent = root/"evidence"/method
        freeze = parent/"skippd_2019/d1/frozen.json"
        if not freeze.is_file():
            continue
        cfg = json.loads(freeze.read_text())
        signed = cfg["inputs"]
        source = root/"source/front_risk"
        inputs = root/"inputs/weather"
        if (cfg["validation_sha256"] != digest(freeze.parent/"validation_candidates.csv")
                or any(digest(freeze.parent/key) != h for key,h in cfg["models"].items())
                or signed["roof_frontal_code"] != digest(source/"front_risk.py")
                or signed["gefs_reader"] != digest(source/"gefs_risk_inputs.py")
                or signed["front_registration"] != digest(root/"inputs/registrations/front_risk.md")
                or signed["satellite_file"] != digest(inputs/"GOES16/stanford_goes16_daily.json")
                or signed["authoritative_coastal_export"] != digest(root/"evidence/coastal/skippd_2019/d1/test_predictions.csv.gz")):
            raise ValueError(f"Forecast sources changed in {parent}")
        uses_hrrr = method in ("front_hrrr","front_combined","front_combined_calibrated")
        uses_gefs = method not in ("front_text","front_hrrr")
        if signed["calibrate_risk_effect"] != method.endswith("_calibrated"):
            raise ValueError(f"Calibration switch differs in {parent}")
        for enabled, archive_key, receipt_key, path in (
            (uses_hrrr, "front_weather","front_weather_source",inputs/"HRRR_front/stanford_hrrr_front.npz"),
            (uses_gefs, "gefs_weather","gefs_source",inputs/"GEFS_front/stanford_gefs_front.npz"),
        ):
            if enabled:
                receipt = path.with_name("source.json")
                if (signed[archive_key] != digest(path) or signed[receipt_key] != digest(receipt)
                        or json.loads(receipt.read_text())["sha256"] != signed[archive_key]):
                    raise ValueError(f"HRRR or GEFS archive receipt is inconsistent in {parent}")
            elif signed[archive_key] is not None or signed[receipt_key] is not None:
                raise ValueError(f"An extra weather input appeared in {parent}")
        for branch, linger, wait in (("",4,0),("delay6",6,60)):
            folder = parent/branch/"skippd_2019/d1"
            clock_audit = json.loads((folder/"risk_audit.json").read_text())
            spec = json.loads((folder/"test.json").read_text())
            if (clock_audit["weather_delay_hours"] != linger or clock_audit["ensemble_receipt_buffer_minutes"] != wait
                    or clock_audit["used_weather"] != uses_hrrr or clock_audit["used_gefs"] != uses_gefs
                    or (uses_hrrr and clock_audit["points_with_new_weather"] <= 0)
                    or (uses_gefs and clock_audit["points_with_gefs"] <= 0)
                    or not clock_audit["reproduced_coastal_reference"] or not clock_audit["assumptions_checked"]
                    or spec["selection_sha256"] != digest(freeze)):
                raise ValueError(f"Weather availability or selection differs in {folder}")
            record(title+("延迟对照" if branch else ""),"SKIPP’D",2019,"d1",folder,cfg["candidate"],
                   (cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    members = (
        ("four_moments","GEFS四成员原特征",4,False,False,False),
        ("four_events","GEFS四成员事件比例",4,True,False,False),
        ("four_seasonal","GEFS四成员季节加权",4,True,True,False),
        ("all_moments","GEFS全成员原特征",21,False,False,False),
        ("all_events","GEFS全成员事件比例",21,True,False,False),
        ("all_seasonal","GEFS全成员季节加权",21,True,True,False),
        ("west_four","GOES西侧与GEFS四成员",4,False,False,True),
        ("west_all","GOES西侧与GEFS全成员",21,False,False,True),
    )
    for label,title,count,events,seasonal,west in members:
        experiment = root/"evidence"/f"gefs_member_{label}"
        path = experiment/"skippd_2019/d1"
        freeze = path/"frozen.json"
        if not freeze.exists():
            continue
        cfg = json.loads(freeze.read_text())
        signed = cfg["inputs"]
        source = root/"source/gefs_members"
        inputs = root/"inputs/weather"
        geodata = inputs/("GEFS_front" if count==4 else "GEFS_front21")
        archive = geodata/"stanford_gefs_front.npz"
        metadata = geodata/"source.json"
        satellite = inputs/("GOES_west_priority/stanford_goes_west_priority.json" if west else "GOES16/stanford_goes16_daily.json")
        registration = root/"inputs/registrations"/("goes_west.md" if west else "gefs_members.md")
        expected = {"member_count":count,"member_events":events,"seasonal_risk":seasonal,"calibrate_risk_effect":True,
                    "gefs_weather":digest(archive),"gefs_source":digest(metadata),
                    "gefs_reader":digest(source/"gefs_risk_inputs.py"),
                    "roof_frontal_code":digest(source/"front_risk.py"),"member_features":digest(source/"gefs_member_model.py"),
                    "front_registration":digest(registration),"satellite_file":digest(satellite)}
        if (json.loads(metadata.read_text())["sha256"] != expected["gefs_weather"]
                or any(signed[key] != value for key,value in expected.items())
                or cfg["validation_sha256"] != digest(path/"validation_candidates.csv")
                or any(digest(path/name) != h for name,h in cfg["models"].items())):
            raise ValueError(f"Changed member experiment or raw source in {experiment}")
        if west:
            merging = json.loads((satellite.parent/"selection.json").read_text())
            if (merging["merged_sha256"] != expected["satellite_file"]
                    or merging["east_sha256"] != digest(inputs/"GOES16/stanford_goes16_daily.json")
                    or merging["west_sha256"] != digest(inputs/"GOES17/stanford_goes17_daily.json")):
                raise ValueError("GOES-West priority files do not match their two originals")
        for branch,desc,minutes in (("","",0),("delay6","延迟对照",60)):
            folder = experiment/branch/"skippd_2019/d1"
            audit_info = json.loads((folder/"risk_audit.json").read_text())
            status = json.loads((folder/"test.json").read_text())
            if (not audit_info["used_gefs"] or not audit_info["assumptions_checked"]
                    or not audit_info["reproduced_coastal_reference"] or audit_info["points_with_gefs"] <= 0
                    or audit_info["ensemble_receipt_buffer_minutes"] != minutes
                    or status["selection_sha256"] != digest(freeze)):
                raise ValueError(f"Member eligibility or selection differs in {folder}")
            record(title+desc,"SKIPP’D",2019,"d1",folder,cfg["candidate"],
                   (cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    for variant, label, west, phase in (
        ("phase_east","东侧云掩膜加相态",False,True),
        ("phase_west","西侧云掩膜加相态",True,True),
        ("revision_east","GEFS前后时次订正",False,False),
        ("revision_west","西侧云图和GEFS时次订正",True,False),
        ("transmission_mean","连续日照透过率校准",True,False),
    ):
        root_run = root/"evidence"/variant
        path = root_run/"skippd_2019/d1"
        freeze = path/"frozen.json"
        if not freeze.exists():
            continue
        cfg = json.loads(freeze.read_text())
        signed = cfg["inputs"]
        inputs = root/"inputs/weather"
        continuous = variant == "transmission_mean"
        registration = root/"inputs/registrations"/(
            "transmission_mean.md" if continuous else "goes_phase.md" if phase else "gefs_revision.md")
        sat = inputs/("GOES_west_priority/stanford_goes_west_priority.json" if west else "GOES16/stanford_goes16_daily.json")
        code_dir = root/"source"/("goes_phase" if phase else "gefs_revision")
        expected = {"roof_frontal_code":digest(code_dir/"front_risk.py"),
                    "gefs_reader":digest(root/"source/gefs_members/gefs_risk_inputs.py"),
                    "front_registration":digest(registration),"satellite_file":digest(sat),
                    "gefs_weather":digest(inputs/"GEFS_front/stanford_gefs_front.npz"),"calibrate_risk_effect":True}
        if phase:
            archive = inputs/"GOES17_phase/stanford_goes17_phase_daily.json"
            expected.update(cloud_phase_code=digest(code_dir/"cloud_phase_risk.py"),
                            cloud_phase_original=digest(archive),cloud_phase_source=digest(archive.with_name("source.json")))
            primary = expected["cloud_phase_original"]
        else:
            archive = inputs/"GEFS_prior18/stanford_gefs_front.npz"
            expected.update(gefs_prior_cycle=digest(archive),gefs_prior_source=digest(archive.with_name("source.json")))
            if continuous:
                expected.update(
                    incumbent_risk_selection=digest(root/"evidence/revision_west/skippd_2019/d1/frozen.json"),
                    continuous_calibration_code=digest(root/"source/transmission_mean/transmission_mean.py"),
                )
            else:
                expected["revision_code"] = digest(code_dir/"gefs_revision.py")
            primary = expected["gefs_prior_cycle"]
        if (json.loads(archive.with_name("source.json").read_text())["sha256"] != primary
                or any(signed[k] != v for k,v in expected.items())
                or cfg["validation_sha256"] != digest(path/"validation_candidates.csv")
                or any(digest(path/n) != h for n,h in cfg["models"].items())):
            raise ValueError(f"Changed model or historical phase / GEFS input in {path}")
        for branch,desc,minutes in (("","",0),("delay6","延迟对照",60)):
            out = root_run/branch/"skippd_2019/d1"
            audit_info = json.loads((out/"risk_audit.json").read_text())
            status = json.loads((out/"test.json").read_text())
            if (not audit_info["used_gefs"] or not audit_info["assumptions_checked"]
                    or not audit_info["reproduced_coastal_reference"] or audit_info["points_with_gefs"] <= 0
                    or audit_info["ensemble_receipt_buffer_minutes"] != minutes or status["selection_sha256"] != digest(freeze)):
                raise ValueError(f"Changed GOES or GEFS availability check in {out}")
            record(label+desc,"SKIPP’D",2019,"d1",out,cfg["candidate"],(cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    gate = root/"evidence/gefs_amplitude_gate"
    gate_receipts = root/"references/gefs_amplitude_gate"
    freeze = gate_receipts/"freeze.json"
    if freeze.is_file():
        cfg = json.loads(freeze.read_text())
        pretest = json.loads((gate_receipts/"pretest_receipt.json").read_text())
        independent = json.loads((gate_receipts/"independent_receipt.json").read_text())
        stability = json.loads((gate_receipts/"delay_sensitivity.json").read_text())
        incumbent = root/"evidence/revision_west"
        gefs = root/"inputs/weather/GEFS_front"
        signed_files = {
            "training": gate_receipts/"development_daily_features.csv",
            "training_receipt": gate_receipts/"receipt.json",
            "incumbent_freeze": incumbent/"skippd_2019/d1/frozen.json",
            "gefs": gefs/"stanford_gefs_front.npz",
            "gefs_source": gefs/"source.json",
            "meter": root/"inputs/skippd/raw_pv/2019_pv_raw.csv",
            "pretest": gate_receipts/"pretest.csv.gz",
            "script": root/"source/gefs_amplitude_gate/scripts/official_tail.py",
        }
        seal = digest(freeze)
        if (cfg["file_sha256"] != {key: digest(path) for key, path in signed_files.items()}
                or cfg["pretest_receipt_sha256"] != digest(gate_receipts/"pretest_receipt.json")
                or not pretest["replay_allowed"]
                or not independent["extra_60_minute_buffer_exact_match"]
                or stability["different_prediction_rows"] != 0):
            raise ValueError("Changed calibration inputs or Stanford validation and delay replay")
        validation = tuple(mean(row["candidate"][key] for row in pretest["monthly"])
                           for key in ("mae_accuracy_pct", "rmse_accuracy_pct"))
        for branch, old_branch, label, minutes, receipt_name in (
            ("", "", "低辐照幅度订正", 0, "primary"),
            ("delay60", "delay6", "低辐照幅度订正延迟对照", 60, "delay60"),
        ):
            out = gate/branch/"skippd_2019/d1"
            prior = incumbent/old_branch/"skippd_2019/d1"
            published = json.loads((out/"official_receipt.json").read_text())
            checked = independent[receipt_name]
            if (published["frozen_model_sha256"] != seal
                    or json.loads((out/"test.json").read_text())["selection_sha256"] != seal
                    or published["source_predictions_sha256"] != digest(prior/"test_predictions.csv.gz")
                    or published["output_predictions_sha256"] != digest(out/"test_predictions.csv.gz")
                    or published["trigger_days_sha256"] != digest(out/"trigger_days.csv")
                    or published["first_quarter_receipt_sha256"] != digest(out/"first_quarter_receipt.csv.gz")
                    or published["product_rows"] != checked["frozen_product_rows"]
                    or published["buffer_minutes"] != minutes or not published["original_mask_and_rows_preserved"]
                    or not checked["off_gate_and_night_unchanged"] or not checked["later_two_days_unchanged"]):
                raise ValueError(f"Changed Stanford amplitude forecast or original measurement coverage in {out}")
            record(label,"SKIPP’D",2019,"d1",out,"GEFS第10百分位门控及50%幅度订正",validation)
    adaptive = root/"evidence/adaptive_day/skippd_2019/d1"
    freeze = adaptive/"frozen.json"
    if freeze.is_file():
        cfg = json.loads(freeze.read_text())
        signed = cfg["inputs"]
        clock_audit = json.loads((adaptive/"adaptive_audit.json").read_text())
        if (cfg["validation_sha256"] != digest(adaptive/"validation_candidates.csv")
                or signed["adaptive_registration"] != digest(root/"inputs/registrations/adaptive_day.md")
                or signed["adaptive_code"] != digest(root/"source/adaptive_day/adaptive_day.py")
                or any(h != digest(root/"evidence"/m/"skippd_2019/d1/test_predictions.csv.gz")
                       for m,h in signed["predecessor_exports"].items())
                or json.loads((adaptive/"test.json").read_text())["selection_sha256"] != digest(freeze)
                or not clock_audit["all_predecessors_reproduced"] or not clock_audit["online_history_time_verified"]):
            raise ValueError("Changed validation selection or historical updates in Stanford ensemble")
        record("历史误差动态组合","SKIPP’D",2019,"d1",adaptive,cfg["candidate"],
               (cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    cfs=root/"evidence/cfs"
    for folder in sorted(cfs.glob("gefcom_task_*/*")):
        if (folder/"audit.json").is_file():
            saved=json.loads((folder/"frozen.json").read_text())
            task=int(folder.parent.name.split("_")[-1])
            record("业务天气追加","GEFCom2014",task,folder.name,folder,saved["candidate"],
                   (saved["mae_accuracy"],saved["rmse_accuracy"]))
    for name in order:
        folder=cfs/"official_june/gefcom_task_15"/name
        if (folder/"audit.json").is_file():
            record("业务天气六月外推","GEFCom2014",15,name,folder,"沿用业务天气追加任务 15",("",""))
    panel = root/"evidence/panel"
    if (panel/"selection.json").exists():
        choices = json.loads((panel/"selection.json").read_text())
        if len(choices)!=45:
            raise ValueError("Incomplete set of frozen panel models")
        for relative, checksum in choices.items():
            frozen = panel/relative
            if digest(frozen)!=checksum:
                raise ValueError(f"Changed panel selection {frozen}")
            selected = json.loads(frozen.read_text())
            for file, expected in selected["models"].items():
                if digest(frozen.parent/file)!=expected:
                    raise ValueError(f"Changed panel estimator {file}")
            group, name = frozen.parent.parent.name, frozen.parent.name
            task = int(group.split("_")[-1])
            validation = selected["mae_accuracy"], selected["rmse_accuracy"]
            replays = [("场站与机场云况追加",panel),("机场观测延迟三小时",panel/"delay180"),
                       ("原赛逐月外推",panel/"official_rolling")]
            if task==15:
                replays.append(("场站云况六月外推",panel/"official_june"))
            for label, base in replays:
                folder = base/group/name
                timing = json.loads((folder/"airport_audit.json").read_text())
                if timing["min_observation_age_minutes"]<timing["buffer_minutes"]:
                    raise ValueError(f"Invalid archived airport timing for {folder}")
                record(label,"GEFCom2014",task,name,folder,selected["candidate"],validation)
    japan = root/"evidence/jma"
    if (japan/"selection.json").is_file():
        matrix = json.loads((japan/"selection.json").read_text())
        if len(matrix)!=45:
            raise ValueError("Incomplete set of Japanese operational-weather fits")
        for key,h in matrix.items():
            freeze = japan/key
            selected = json.loads(freeze.read_text())
            if (digest(freeze)!=h or digest(freeze.parent/"validation_candidates.csv")!=selected["validation_sha256"] or
                any(digest(freeze.parent/f)!=v for f,v in selected["models"].items())):
                raise ValueError(f"Changed JMA fit or validation record {freeze}")
            group,name = freeze.parent.parent.name,freeze.parent.name
            validation = selected["mae_accuracy"],selected["rmse_accuracy"]
            for label, base in (("日本业务预报追加",japan),("日本业务预报原赛逐月",japan/"official_rolling")):
                folder = base/group/name
                when = json.loads((folder/"jma_audit.json").read_text())
                if when["earliest_hours_from_archive_to_issue"]<0 or when["checked_cycle_delay_hours"]!=6:
                    raise ValueError(f"JMA archive availability failed in {folder}")
                record(label,"GEFCom2014",int(group.split("_")[-1]),name,folder,selected["candidate"],validation)
    satellite=root/"evidence/satellite"
    if (satellite/"selection.json").is_file():
        matrix=json.loads((satellite/"selection.json").read_text())
        expected={f"gefcom_task_{t:02d}/{k}/frozen.json" for t in range(1,16) for k in order}
        if set(matrix)!=expected:
            raise ValueError("Incomplete satellite validation matrix")
        for key,h in matrix.items():
            freeze=satellite/key
            selected=json.loads(freeze.read_text())
            if (digest(freeze)!=h or digest(freeze.parent/"validation_candidates.csv")!=selected["validation_sha256"]
                or any(digest(freeze.parent/f)!=v for f,v in selected["models"].items())):
                raise ValueError(f"Changed cloud-motion fit {freeze}")
            group,name=freeze.parent.parent.name,freeze.parent.name
            for label,branch,delay in (("卫星云图追加","",90),("卫星云图原赛逐月","official_rolling",90),
                                      ("卫星云图延迟三小时","delay180",180)):
                folder=satellite/branch/group/name
                timing=json.loads((folder/"satellite_audit.json").read_text())
                sel=json.loads((folder/"test.json").read_text())["selection_sha256"]
                if (sel!=digest(satellite/"selection.json") or not timing["paired_jma_reproduced"] or
                    timing["buffer_minutes"]!=delay or timing["minimum_age_minutes"] is None or
                    timing["minimum_age_minutes"]<delay or timing["checked_jma_cycle_hours"]!=6):
                    raise ValueError(f"Satellite forecast timing or preceding forecast differs in {folder}")
                record(label,"GEFCom2014",int(group.split("_")[-1]),name,folder,selected["candidate"],
                       (selected["mae_accuracy"],selected["rmse_accuracy"]))
    for method,label_base in (("radar","原始雷达回波"),("radar_area","双雷达逐扫描面积")):
        radar = root/"evidence"/method
        if not (radar/"selection.json").is_file():
            continue
        matrix = json.loads((radar/"selection.json").read_text())
        expected = {f"gefcom_task_{t:02d}/{k}/frozen.json" for t in range(1,16) for k in order}
        if set(matrix)!=expected:
            raise ValueError("Incomplete radar choice matrix")
        seal=digest(radar/"selection.json")
        native_hashes = polar_source_hashes(root) if method == "radar" else {}
        for key,h in matrix.items():
            freeze=radar/key
            cfg=json.loads(freeze.read_text())
            if any(cfg["inputs"].get(k) != h for k, h in native_hashes.items()):
                raise ValueError(f"Frozen radar model does not match the native sources in {key}")
            if (digest(freeze)!=h or cfg["validation_sha256"]!=digest(freeze.parent/"validation_candidates.csv") or
                    any(digest(freeze.parent/k)!=v for k,v in cfg["models"].items())):
                raise ValueError(f"Changed radar validation choice {key}")
            rel=Path(key).parent
            for label,base,delay in ((label_base,radar,30),(label_base+"原赛逐月",radar/"official_rolling",30),
                                     (label_base+"延迟一小时",radar/"delay60",60)):
                folder=base/rel
                checked=json.loads((folder/"radar_audit.json").read_text())
                if (json.loads((folder/"test.json").read_text())["selection_sha256"]!=seal or
                        not checked["previous_reproduced"] or checked["delay_minutes"]!=delay or
                        checked["minimum_radar_age_minutes"] is None or checked["minimum_radar_age_minutes"]<delay):
                    raise ValueError(f"Radar source timing or preceding forecast differs in {folder}")
                record(label,"GEFCom2014",int(rel.parent.name.split("_")[-1]),rel.name,folder,cfg["candidate"],
                       (cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    civil = root/"evidence/civil"
    if civil.is_dir():
        area = root/"evidence/radar_area"
        seal = digest(area/"selection.json")
        registered = digest(root/"inputs/registrations/civil.md")
        matrix = json.loads((area/"selection.json").read_text())
        for task in range(1,16):
            rel = Path(f"gefcom_task_{task:02d}")/"d1"
            frozen = area/rel/"frozen.json"
            if matrix[str(rel/"frozen.json")]!=digest(frozen):
                raise ValueError(f"Civil-time reference model changed for {rel}")
            selected = json.loads(frozen.read_text())
            for label,branch in (("东澳当地零点冻结重放",""),("东澳当地零点原赛逐月","official_rolling")):
                folder = civil/branch/rel
                timing = json.loads((folder/"civil_audit.json").read_text())
                result = json.loads((folder/"test.json").read_text())
                if (result["selection_sha256"]!=seal or result["registration_sha256"]!=registered
                        or timing["timezone"]!="Australia/Sydney" or timing["first_day_hours"]!=24
                        or not timing["actual_original_utc_reproduced"] or timing["with_target_jma"]>timing["scored_observed"]):
                    raise ValueError(f"Civil-time start, source coverage or selection differs for {folder}")
                record(label,"GEFCom2014",task,"d1",folder,selected["candidate"],("",""))
    enhanced = root/"evidence/civil_weather"
    if (enhanced/"selection.json").is_file():
        matrix = json.loads((enhanced/"selection.json").read_text())
        expected = {f"gefcom_task_{task:02d}/d1/frozen.json" for task in range(1,16)}
        seal = digest(enhanced/"selection.json")
        registered = digest(root/"inputs/registrations/civil_weather.md")
        if set(matrix)!=expected:raise ValueError("Incomplete local-weather model selection")
        for key,checksum in matrix.items():
            frozen = enhanced/key
            cfg = json.loads(frozen.read_text())
            if (digest(frozen)!=checksum or cfg["validation_sha256"]!=digest(frozen.parent/"validation_candidates.csv") or
                    any(digest(frozen.parent/k)!=v for k,v in cfg["models"].items())):
                raise ValueError(f"Changed extended-weather fit {frozen}")
            rel = Path(key).parent
            for label,branch in (("东澳当地零点多周期预报",""),("东澳当地零点多周期原赛逐月","official_rolling")):
                folder = enhanced/branch/rel
                timing = json.loads((folder/"weather_cycle_audit.json").read_text())
                result = json.loads((folder/"test.json").read_text())
                if (result["selection_sha256"]!=seal or result["registration_sha256"]!=registered or
                        timing["previous_civil_sha256"]!=digest(civil/branch/rel/"test_predictions.csv.gz") or
                        timing["extended_weather"]!=timing["target_00utc"]+timing["target_12utc"] or
                        timing["minimum_cycle_age_hours"]<6 or timing["minimum_publication_lead_hours"]<0):
                    raise ValueError(f"Unverified new business-cycle weather input {folder}")
                record(label,"GEFCom2014",int(rel.parent.name.split("_")[-1]),"d1",folder,cfg["candidate"],
                       (cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    operational = root/"evidence/operational"
    if (operational/"selection.json").is_file():
        cases = (("utc","near"),("utc","4h"),("utc","d1"),("local","d1"))
        matrix = json.loads((operational/"selection.json").read_text())
        expected = {f"{z}/gefcom_task_{task:02d}/{name}/frozen.json" for task in range(1,16) for z,name in cases}
        if set(matrix)!=expected:raise ValueError("Incomplete four-cycle model selection")
        sealed = digest(operational/"selection.json")
        for key,checksum in matrix.items():
            freeze = operational/key
            cfg = json.loads(freeze.read_text())
            if (digest(freeze)!=checksum or cfg["validation_sha256"]!=digest(freeze.parent/"validation_candidates.csv")
                    or any(digest(freeze.parent/k)!=v for k,v in cfg["models"].items())):
                raise ValueError(f"Changed four-cycle weather selection {key}")
            zone,group,product,_ = Path(key).parts
            rel = Path(group)/product
            prior = root/"evidence"/("radar_area" if zone=="utc" else "civil_weather")
            mainlabel = "UTC六小时更新业务预报" if zone=="utc" else "东澳当地六小时更新预报"
            for label,branch in ((mainlabel,""),(mainlabel+"原赛逐月","official_rolling")):
                folder = operational/zone/branch/rel
                timing = json.loads((folder/"operational_audit.json").read_text())
                result = json.loads((folder/"test.json").read_text())
                if (result["selection_sha256"]!=sealed or timing["previous_sha256"]!=digest(prior/branch/rel/"test_predictions.csv.gz")
                        or timing["minimum_release_buffer_hours"]!=6 or timing["covered"]!=sum(timing["by_cycle_utc"].values())
                        or timing["covered"]>timing["scoring_points"]):
                    raise ValueError(f"Four-cycle release times or paired reference differ {folder}")
                record(label,"GEFCom2014",int(group.rsplit("_",1)[1]),product,folder,cfg["candidate"],
                       (cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    titles = {("utc", "4h"): "第4小时", ("utc", "d1"): "UTC日前", ("local", "d1"): "当地日前"}
    positions = root/"evidence/station_position"
    for method, name, script in (
        ("station_position", "公开站点坐标", "point_weather.py"),
        ("cfs_shortwave", "NOAA多周期短波", "point_cfs.py"),
    ):
        study = root/"evidence"/method
        stamp = study/"selection.json"
        if not stamp.is_file():
            continue
        frozen = json.loads(stamp.read_text())
        expected = {f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"
                    for clock, product in titles for task in range(1, 16)}
        if set(frozen) != expected:
            raise ValueError(f"Incomplete validation selections in {study}")
        registration = digest(root/"inputs/registrations"/f"{method}.md")
        implementation = digest(root/"source"/method/script)
        seal = digest(stamp)
        branches = [("", "任务测试段"), ("official_rolling", "原赛逐月")]
        sources = {}
        if method == "cfs_shortwave":
            weather = root/"inputs/weather/CFS_four"
            sources = {"flux_archive": digest(weather/"shortwave_cycles.npz"),
                       "flux_manifest": digest(weather/"shortwave_source.json"),
                       "flux_inputs_code": digest(root/"source/cfs_shortwave/flux_inputs.py"),
                       "point_seal": digest(positions/"selection.json"), "primary_delay": 12}
            if json.loads((weather/"shortwave_source.json").read_text())["sha256"] != sources["flux_archive"]:
                raise ValueError("Changed compact NOAA weather input")
            branches.append(("delay_sensitivity", "原赛逐月延迟30小时"))
        for path, digest_expected in frozen.items():
            clock, group, horizon, _ = path.split("/")
            freeze = study/path
            cfg = json.loads(freeze.read_text())
            inputs = cfg["inputs"]
            if (digest(freeze) != digest_expected or cfg["validation_sha256"] != digest(freeze.parent/"validation_candidates.csv")
                    or inputs["point_registration"] != registration or inputs["point_code"] != implementation
                    or any(digest(freeze.parent/key) != h for key, h in cfg["models"].items())
                    or any(inputs[key] != h for key, h in sources.items())):
                raise ValueError(f"Changed forecast model in {freeze.parent}")
            for branch, protocol in branches:
                folder = study/clock/branch/group/horizon
                prior_branch = "official_rolling" if branch == "delay_sensitivity" else branch
                verified = json.loads((folder/"point_audit.json").read_text())
                parent = root/"evidence/operational"/clock/prior_branch/group/horizon/"test_predictions.csv.gz"
                result = json.loads((folder/"test.json").read_text())
                if (not verified["parent_points_match"] or verified["parent_prediction_sha256"] != digest(parent)
                        or verified["point_scored"] <= 0 or result["selection_sha256"] != seal):
                    raise ValueError(f"Changed paired forecasts in {folder}")
                if method == "cfs_shortwave":
                    exact = positions/clock/prior_branch/group/horizon/"test_predictions.csv.gz"
                    required = json.loads((folder/"audit.json").read_text())["observed_scoring_points"]
                    delay = 30 if branch == "delay_sensitivity" else 12
                    if (not verified["frozen_point_predictions_match"] or verified["frozen_point_prediction_sha256"] != digest(exact)
                            or verified["cfs_delay_hours"] != delay or verified["shortwave_current_cycle_utc"] != required):
                        raise ValueError(f"Missing CFS coverage, peer match, or weather delay in {folder}")
                record(name + titles[clock,horizon] + protocol, "GEFCom2014",
                       int(group.rsplit("_", 1)[1]), horizon, folder, cfg["candidate"],
                       (cfg["mae_accuracy"], cfg["rmse_accuracy"]))
    for variant, weather, channel, label, filename, driver, reader in (
        ("mtsat_ir4", "MTSAT_IR4", "ir4", "近红外云图", "canberra_brightness.npz", "ir4_experiment.py", "ir4_inputs.py"),
        ("mtsat_visible", "MTSAT_VISIBLE", "vis", "可见光云图", "canberra_visible.npz", "gefcom_ir4.py", "gefcom_ir4_inputs.py"),
        ("mtsat_visible_extended", "MTSAT_VISIBLE_EXTENDED", "vis", "扩展可见光云图", "canberra_visible.npz",
         "gefcom_ir4.py", "gefcom_ir4_inputs.py"),
        ("cfs_interval", "CFS_four", "interval", "CFS短波窗口", "shortwave_cycles.npz",
         "gefcom_ir4.py", "gefcom_interval_inputs.py"),
        ("cfs_atmosphere", "CFS_atmosphere", "atmosphere", "CFS长波水汽", "cfs_atmosphere.npz",
         "gefcom_ir4.py", "gefcom_atmosphere_inputs.py"),
        ("canberra_taf", "YSCB_TAF", "taf", "堪培拉机场预报", "canberra_taf.npz",
         "gefcom_ir4.py", "gefcom_aus_taf_inputs.py"),
    ):
        band = root/"evidence"/variant
        stamp = band/"selection.json"
        if not stamp.is_file():
            continue
        sources = root/"inputs/weather"/weather
        checks = root/"references"/variant
        uses_interval = channel in ("interval", "atmosphere", "taf")
        manifest = sources/("shortwave_source.json" if channel == "interval" else "source.json")
        band_source = json.loads(manifest.read_text())
        proof = sources/"taf_source_rows.jsonl" if channel == "taf" else checks/"native_checks.json"
        native = json.loads((checks/"native_checks.json").read_text())
        band_inputs = {f"{channel}_data": digest(sources/filename),
                       f"{channel}_manifest": digest(manifest),
                       f"{channel}_native_checks": digest(proof),
                       f"{channel}_registration": digest(root/"inputs/registrations"/(variant+".md")),
                       f"{channel}_code": digest(root/"source"/variant/driver),
                       f"{channel}_inputs": digest(root/"source"/variant/reader)}
        if uses_interval:
            band_inputs.update(interval_main_delay_hours=12, interval_sensitivity_delay_hours=30)
            if channel == "interval":
                valid_source = native["compact_sha256"] == band_inputs["interval_data"] and len(native["files"]) >= 12
            else:
                band_inputs["interval_clock_proof"] = digest(root/"references/cfs_interval/native_checks.json")
                if channel == "atmosphere":
                    reduced = root/"inputs/weather/CFS_four/shortwave_cycles.npz"
                    valid_source = (native["compact_sha256"] == band_inputs["atmosphere_data"]
                                    and native["compared_cells"] >= 500
                                    and band_source["shortwave_reference_sha256"] == digest(reduced))
                else:
                    band_inputs.update(taf_main_delay_minutes=60, taf_sensitivity_delay_minutes=180)
                    valid_source = (bool(native) and band_source["ledger_sha256"] == digest(proof)
                                    and band_source["raw_sha256"] == digest(sources/band_source["raw_file"])
                                    and band_source["parser_sha256"] == digest(root/"source/canberra_taf/aus_taf.py"))
        else:
            band_inputs[f"{channel}_latency_minutes"] = 90
            valid_source = band_source["matching_scans"] > 0 and bool(native)
        if variant == "mtsat_visible_extended":
            raw = root/"inputs/weather/MTSAT_VISIBLE/canberra_visible.npz"
            prior = json.loads(raw.with_name("source.json").read_text())
            extra = json.loads((checks/"additional_clock_checks.json").read_text())
            if band_source["previous_archive_sha256"] != digest(raw) or band_source["carried_scans"] != prior["matching_scans"] or not extra:
                raise ValueError("The expanded visible archive does not match its retained source and added scan receipts")
        archive_sha = band_source["npz_sha256"] if channel == "taf" else band_source["sha256"]
        if archive_sha != band_inputs[f"{channel}_data"] or not valid_source:
            raise ValueError("The extra forecast feature archive differs from its recorded source")
        table = json.loads(stamp.read_text())
        seal = digest(stamp)
        expected = {f"{clock}/gefcom_task_{task:02d}/{product}/frozen.json"
                    for clock, product in titles for task in range(1,16)}
        if set(table) != expected:
            raise ValueError("Incomplete forecast validation choices")
        for path, checksum in table.items():
            freeze = band/path
            clock,group,horizon,_ = path.split("/")
            cfs = root/"evidence/cfs_shortwave"/clock
            cfg = json.loads(freeze.read_text())
            if (digest(freeze) != checksum or cfg["validation_sha256"] != digest(freeze.parent/"validation_candidates.csv")
                    or any(cfg["inputs"][k] != v for k,v in band_inputs.items())
                    or cfg["inputs"]["cfs_baseline"] != digest(cfs/group/horizon/"frozen.json")
                    or any(digest(freeze.parent/k) != v for k,v in cfg["models"].items())):
                raise ValueError(f"Changed forecast inputs in {freeze.parent}")
            for replays,name in (("","任务测试段"),("official_rolling","原赛逐月"),("delay_sensitivity","原赛逐月延迟")):
                delay_test = replays == "delay_sensitivity"
                folder = band/clock/replays/group/horizon
                predecessor = cfs/("official_rolling" if delay_test else replays)/group/horizon/"test_predictions.csv.gz"
                coverage = json.loads((folder/"band_audit.json").read_text())
                result = json.loads((folder/"test.json").read_text())
                if uses_interval:
                    lag = 30 if delay_test and channel != "taf" else 12
                    correct_timing = (coverage["interval_receipt_delay_hours"] == lag
                                      and coverage["same_cycle_native_window_verified"])
                    if channel == "atmosphere":
                        correct_timing &= coverage["atmosphere_receipt_delay_hours"] == lag
                    if channel == "taf":
                        minutes = 180 if delay_test else 60
                        correct_timing &= (coverage["taf_buffer_minutes"] == minutes and coverage["taf_sources_replayed"]
                                           and coverage["taf_archive_sha256"] == archive_sha)
                    if delay_test:
                        name += "180分钟" if channel == "taf" else "30小时"
                else:
                    lag = 180 if delay_test else 90
                    correct_timing = (coverage[f"{channel}_buffer_minutes"] == lag
                                      and coverage["minimum_available_scan_age_minutes"] >= lag)
                    name += "180分钟" if delay_test else ""
                if (not coverage["paused_cfs_baseline_exact_match"] or coverage["cfs_baseline_sha256"] != digest(predecessor)
                        or not correct_timing or coverage[f"{channel}_scored"] <= 0 or result["selection_sha256"] != seal):
                    raise ValueError(f"Forecast coverage or paired times are invalid in {folder}")
                record(label+titles[clock,horizon]+name,"GEFCom2014",int(group.rsplit("_",1)[1]),horizon,
                       folder,cfg["candidate"],(cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    for replay in sydney_weather_replays(root, titles):
        record(*replay)
    for replay in online_bias_replays(root, titles):
        record(*replay)
    for replay in sensor_calibration_replays(root, titles):
        record(*replay)
    for replay in issue_blend_replays(root, titles):
        record(*replay)
    for replay in regional_residual_replays(root, titles):
        record(*replay)
    for replay in cloud_context_replays(root, titles):
        record(*replay)
    for replay in cloud_error_replays(root, titles):
        record(*replay)
    for replay in amv_power_replays(root, titles):
        record(*replay)
    for replay in prequential_tail_replays(root, titles):
        record(*replay)
    for replay in peer_envelope_replays(root, titles):
        record(*replay)
    for replay in gfs_cloud_replays(root, titles):
        record(*replay)
    from .transition_scale_report import transition_replays
    from .skippd_shape_report import lead_shape_replays
    for replay in transition_replays(root, titles):
        record(*replay)
    for replay in lead_shape_replays(root):
        record(*replay)
    for variant, label, archive_name, prefix, member_key, member_count in (
        ("jma_eps1", "日本月集合", "canberra_jma_eps.npz", "eps", "ensemble_members", 50),
        ("jma_epsw", "日本周集合", "canberra_epsw.npz", "epsw", "sampled_members", 11),
    ):
        eps = root/"evidence"/variant
        lock = eps/"selection.json"
        if not lock.is_file():
            continue
        source = root/"inputs/weather"/variant.upper()
        code = root/"source"/variant
        weather = {"eps_data":digest(source/archive_name),"eps_manifest":digest(source/"source.json"),
                   "eps_native_checks":digest(root/"references"/variant/"native_checks.json"),
                   "eps_registration":digest(root/"inputs/registrations"/(variant+".md")),
                   "eps_inputs":digest(code/(prefix+"_inputs.py")),
                   "eps_code":digest(code/(prefix+"_experiment.py")),"eps_minimum_buffer_hours":6}
        if variant == "jma_epsw":
            weather["shared_engine"] = digest(root/"source/jma_eps1/eps_experiment.py")
        if json.loads((source/"source.json").read_text())["sha256"]!=weather["eps_data"]:
            raise ValueError("JMA ensemble archive digest differs")
        matrix = json.loads(lock.read_text())
        keys = {f"{clock}/gefcom_task_{task:02d}/{name}/frozen.json"
                for clock,name in titles for task in range(1,16)}
        if set(matrix)!=keys:
            raise ValueError("Incomplete JMA ensemble validation matrix")
        for path,checksum in matrix.items():
            clock,group,name,_ = path.split("/")
            previous = root/"evidence/cfs_shortwave"/clock
            freeze = eps/path
            cfg = json.loads(freeze.read_text())
            if (digest(freeze)!=checksum or cfg["validation_sha256"]!=digest(freeze.parent/"validation_candidates.csv")
                    or any(cfg["inputs"][key]!=h for key,h in weather.items())
                    or cfg["inputs"]["cfs_baseline"]!=digest(previous/group/name/"frozen.json")
                    or any(digest(freeze.parent/key)!=h for key,h in cfg["models"].items())):
                raise ValueError(f"Changed JMA ensemble model in {freeze.parent}")
            for branch,description,hours in (("","任务测试段",6),("official_rolling","原赛逐月",6),
                                             ("delay_sensitivity","原赛逐月延迟24小时",24)):
                folder = eps/clock/branch/group/name
                paired_branch = "official_rolling" if hours==24 else branch
                earlier = previous/paired_branch/group/name/"test_predictions.csv.gz"
                audit_info = json.loads((folder/"eps_audit.json").read_text())
                summary = json.loads((folder/"test.json").read_text())
                counted = json.loads((folder/"audit.json").read_text())["observed_scoring_points"]
                if (not audit_info["frozen_cfs_baseline_exact_match"] or audit_info["cfs_baseline_sha256"]!=digest(earlier)
                        or audit_info["minimum_buffer_hours"]!=hours or audit_info[member_key]!=member_count
                        or audit_info["scored_with_eps"]!=counted or min(audit_info["forecast_age_hours_quantiles"])<0
                        or summary["selection_sha256"]!=digest(lock)):
                    raise ValueError(f"Changed JMA availability or paired evaluation in {folder}")
                record(label+titles[clock,name]+description,"GEFCom2014",int(group.rsplit("_",1)[1]),name,
                       folder,cfg["candidate"],(cfg["mae_accuracy"],cfg["rmse_accuracy"]))
    sequence = root/"evidence/sequence"
    if (sequence/"selection.json").is_file():
        matrix = json.loads((sequence/"selection.json").read_text())
        expected = {f"gefcom_task_{task:02d}/{name}/frozen.json" for task in range(1,16) for name in order}
        if set(matrix)!=expected:
            raise ValueError("Incomplete sequence validation matrix")
        seal = digest(sequence/"selection.json")
        for key,checksum in matrix.items():
            freeze = sequence/key
            cfg = json.loads(freeze.read_text())
            if (digest(freeze)!=checksum or digest(freeze.parent/"validation_candidates.csv")!=cfg["validation_sha256"] or
                    any(digest(freeze.parent/k)!=v for k,v in cfg["models"].items())):
                raise ValueError(f"Changed direct forecast fit {freeze}")
            rel = Path(key).parent
            name = rel.name
            validation = cfg["mae_accuracy"],cfg["rmse_accuracy"]
            for label,base,prior in (("PPT历史窗口直接预测",sequence,satellite),
                    ("PPT历史窗口原赛逐月",sequence/"official_rolling",satellite/"official_rolling")):
                folder = base/rel
                checked = json.loads((folder/"sequence_audit.json").read_text())
                if (checked["paired_source_sha256"]!=digest(prior/rel/"test_predictions.csv.gz") or
                        json.loads((folder/"test.json").read_text())["selection_sha256"]!=seal or
                        checked["history_hours"]!={"near":24,"4h":48,"d1":240}[name] or
                        checked["training_output_hours"]!={"near":1,"4h":4,"d1":24}[name] or
                        not checked["all_inputs_at_issue"] or (name=="d1" and not (folder/"slide7_24h.csv.gz").is_file())):
                    raise ValueError(f"Direct output, clock or paired reference differs in {folder}")
                record(label,"GEFCom2014",int(rel.parent.name.split("_")[-1]),name,folder,cfg["candidate"],validation)
    summary=[]
    for (protocol,ds,_,name),rows in sorted(groups.items()):
        threshold=96 if name=="near" else 95
        a,r=(mean(x[i] for x in rows) for i in (0,1))
        horizon=({"near":"15 分钟" if ds=="SKIPP’D" else "1 小时","4h":"第 4 小时","d1":"日前 D+1"})[name]
        threshold_scores=[x for x in rows if x[1]>=threshold and (name!="near" or x[0]>=97)]
        summary.append({"切分或复核":protocol,"数据集":ds,"预测时域":horizon,"任务数":len(rows),
            "测试MAE准确率%":round(a,5),"测试RMSE准确率%":round(r,5),
            "RMSE门槛%":threshold,"RMSE超出门槛百分点":round(r-threshold,5),
            "短临MAE门槛%":97 if name=="near" else "",
            "短临MAE达标任务数":sum(x[0]>=97 for x in rows) if name=="near" else "",
            "达到该时域全部数值门槛的任务数":len(threshold_scores),
            "有真值评分点":sum(x[2] for x in rows),"计划评分点":sum(x[3] for x in rows),
            "分辨率": "实测 15 分钟" if ds=="SKIPP’D" else "实测 1 小时，PPT 小时实验"})
    write_csv(root/"验收汇总.csv",summary)
    write_csv(root/"逐任务成绩.csv",details)
    write_csv(root/"逐站逐月成绩.csv",monthly)
    clocks = station_weather_comparison(root)
    if clocks:
        write_csv(root/"GEFCom原赛天气发布时间对照.csv",clocks)
    if public is not None:
        public.mkdir(parents=True,exist_ok=True)
        if clocks:
            write_csv(public/"GEFCom原赛天气发布时间对照.csv",clocks)
        write_csv(public/"验收汇总.csv",summary)
        by_contest=[r for r in monthly if r["数据集"]=="GEFCom2014" and (r["切分或复核"].startswith(("NOAA多周期短波","近红外云图","可见光云图","扩展可见光云图","CFS短波窗口","CFS长波水汽","堪培拉机场预报","悉尼来流条件","近月电表偏差订正","MTSAT逐星校准","日本月集合","日本周集合","时间顺序融合","三站区域残差","卫星云区形态","云况大幅误差混合","原始云运动定向订正","样本外大幅误差校准","邻站电表状态","原始GFS三层云量","云况变化正则订正","预登记半力度云况修正"))
                    and "原赛逐月" in r["切分或复核"] or r["切分或复核"] in
                    ("原赛逐月外推","公开站点坐标第4小时原赛逐月","公开站点坐标UTC日前原赛逐月","公开站点坐标当地日前原赛逐月","日本业务预报原赛逐月","卫星云图原赛逐月","PPT历史窗口原赛逐月","原始雷达回波原赛逐月","双雷达逐扫描面积原赛逐月","东澳当地零点原赛逐月","东澳当地零点多周期原赛逐月","UTC六小时更新业务预报原赛逐月","东澳当地六小时更新预报原赛逐月"))]
        by_stanford=[r for r in monthly if r["数据集"]=="SKIPP’D" and r["任务或年份"]==2019 and
                     r["预测时域"]=="日前 D+1" and r["切分或复核"]!="观测区间切分"]
        for file,rows in (("GEFCom原赛逐站逐月.csv",by_contest),("Stanford日前逐月.csv",by_stanford)):
            if rows:
                write_csv(public/file,rows)
    for folder in (root/"evidence",root/"inputs",root/"references",root/"source"):
        for path in folder.rglob("*"):
            if path.is_file() and not path.name.startswith("."):
                files[path]=digest(path)
    for path in root.glob("*.csv"):
        files[path]=digest(path)
    (root/"证据文件.sha256").write_text("".join(f"{h}  {p.relative_to(root)}\n" for p,h in sorted(files.items())))
    print(f"{len(details)} audited products, {len(monthly)} station-month records, {len(files)} evidence files")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--public",type=Path,help="Also export compact shareable aggregate and monthly scores")
    args=parser.parse_args()
    main(args.root,args.public)
