from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import argparse
import json
import sys

import torch

from . import campaign
from .data import DeviceData, TASKS, prepare
from .models import FAMILIES
from .plan import Trial, make_plan, save_plan
from .training import indices, load_arrays, score

DEADLINE = "2026-12-02T12:00:00+08:00"


def runtime_args(p):
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--until", default=DEADLINE, help="ISO 8601 deadline with explicit offset")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--expect", default="H100", help="Required case-insensitive substring in the GPU name")
    p.add_argument("--memory-target", type=float, default=.9)
    p.add_argument("--min-batch", type=int, default=32)
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--keep", type=int, default=2, help="Best retained checkpoints per worker and scoring scope")
    p.add_argument("--reserve-seconds", type=int, default=45)
    p.add_argument("--checkpoint-seconds", type=int, default=300)
    p.add_argument("--sample-limit", type=int, default=0, help="Smoke tests only. 0 uses all eligible samples.")
    p.add_argument("--cpu", action="store_true", help="Run the smoke plan without CUDA")


def cli(argv=None):
    p = argparse.ArgumentParser(prog="python -m pv_sweep")
    sub = p.add_subparsers(dest="action", required=True)
    prepare_cmd = sub.add_parser("prepare", help="Read source files and make a training cache")
    prepare_cmd.add_argument("--source", "--archive", required=True, type=Path)
    prepare_cmd.add_argument("--raw", type=Path, help="Original solar-station XLSX directory for a loose CSV source")
    prepare_cmd.add_argument("--cache", required=True, type=Path)
    prepare_cmd.add_argument("--split", choices=("common", "site"), default="common")
    prepare_cmd.add_argument("--allow-cleaned", action="store_true", help="Enable diagnostic-only runs without raw workbooks")

    plan = sub.add_parser("plan", help="Freeze independently runnable training trials")
    plan.add_argument("--preset", choices=("h100", "pilot", "smoke"), default="h100")
    plan.add_argument("--output", required=True, type=Path)
    plan.add_argument("--issue-lag", type=int, default=0, help="D+1 context cutoff offset before midnight in quarters")
    plan.add_argument("--limit", type=int, default=0)
    plan.add_argument("--seed", action="append", type=int)
    plan.add_argument("--family", action="append", choices=FAMILIES)
    plan.add_argument("--task", action="append", choices=TASKS)
    plan.add_argument("--batch-ceiling", type=int, default=0, help="Override per-trial ceiling for a new plan")

    launch = sub.add_parser("launch", help="One independent worker on each local GPU")
    runtime_args(launch)
    launch.add_argument("--devices", help="Comma-separated nvidia-smi indices or full GPU UUIDs")
    launch.add_argument("--telemetry-seconds", type=int, default=10)
    worker = sub.add_parser("worker", help="One lane, used directly by a scheduler")
    runtime_args(worker)
    worker.add_argument("--rank", type=int, help="Default comes from SLURM_PROCID")
    worker.add_argument("--telemetry-seconds", type=int, default=0, help="Per-worker GPU telemetry for Slurm")

    check = sub.add_parser("check-gpus", help="Inspect the requested GPU allocation")
    check.add_argument("--workers", type=int, default=12)
    check.add_argument("--devices")
    check.add_argument("--expect", default="H100")

    report = sub.add_parser("telemetry", help="Read existing telemetry, aggregate by physical UUID")
    report.add_argument("--run", required=True, type=Path)
    select = sub.add_parser("select", help="Freeze winners on validation and export the leaderboard")
    select.add_argument("--run", required=True, type=Path)
    evaluate = sub.add_parser("evaluate", help="Read the test split with the previously frozen winners")
    evaluate.add_argument("--run", required=True, type=Path)
    evaluate.add_argument("--dataset", required=True, type=Path)
    evaluate.add_argument("--device", default="cpu")
    evaluate.add_argument("--include-sites", action="store_true")
    evaluate.add_argument("--export-predictions", action="store_true", help="Write issued and valid times for all steps")

    base = sub.add_parser("baseline", help="Measure the history-only references with the same scorer")
    base.add_argument("--dataset", required=True, type=Path)
    base.add_argument("--split", choices=("val", "test"), default="val")
    base.add_argument("--issue-lag", type=int, default=0)
    base.add_argument("--station", type=int)
    base.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    if args.action in {"launch", "worker"}:
        if not .1 < args.memory_target <= .98 or min(args.workers, args.min_batch, args.cpu_threads, args.keep,
                                                      args.checkpoint_seconds) < 1:
            p.error("Invalid memory target, worker count, or batch/checkpoint limits")
        if min(args.sample_limit, args.reserve_seconds, args.telemetry_seconds) < 0:
            p.error("Sample, cutoff reserve, and telemetry intervals cannot be negative")
    if args.action == "launch" and args.telemetry_seconds < 1:
        p.error("Local telemetry interval must be at least one second")
    if args.action in {"plan", "baseline"} and args.issue_lag < 0:
        p.error("Issue lag cannot be negative")
    return args


def main(argv=None):
    args = cli(argv)
    if args.action == "prepare":
        prepare(args.source, args.cache, args.raw, args.split, args.allow_cleaned)
    elif args.action == "plan":
        if args.limit < 0 or args.batch_ceiling < 0:
            raise ValueError("Plan limits cannot be negative")
        trials = make_plan(args.preset, args.issue_lag, args.seed or (42, 77, 123, 2027))
        trials = [t for t in trials if (not args.family or t.family in args.family) and (not args.task or t.task in args.task)]
        if args.batch_ceiling:
            capped = [replace(t, max_batch=args.batch_ceiling) for t in trials]
            trials = list({t.key: t for t in capped}.values())
        trials = trials[:args.limit] if args.limit else trials
        if not trials:
            raise ValueError("No experiment matches the given filters")
        if args.output.exists():
            raise FileExistsError(f"A plan already exists at {args.output}; generate a new path for plan changes")
        save_plan(args.output, trials)
        print(f"trials={len(trials)} families={len({x.family for x in trials})} output={args.output}")
    elif args.action == "check-gpus":
        print(json.dumps(campaign.select_gpus(args.devices, args.workers, args.expect), indent=2))
    elif args.action == "launch":
        campaign.launch(args)
    elif args.action == "worker":
        campaign.worker(args)
    elif args.action == "telemetry":
        print(json.dumps(campaign.telemetry_report(args.run), indent=2))
    elif args.action == "select":
        scored, winners = campaign.select(args.run)
        print(f"validated_trials={scored} frozen_winners={winners}")
    elif args.action == "evaluate":
        result = campaign.evaluate(args, Trial)
        print(json.dumps({k: {x: v[x] for x in ("rmse_accuracy", "mae_accuracy", "windows")} for k, v in result.items()}, indent=2))
    elif args.action == "baseline":
        torch.set_num_threads(4)
        device = torch.device(args.device)
        arr = load_arrays(args.dataset)
        data = DeviceData(arr, device)
        table = {}
        for task in ("15min", "4h", "d1"):
            for residual in ("yesterday", "climate", "smart", "blend"):
                spec = Trial(task, "dense", residual=residual, station=args.station,
                             issue_lag=args.issue_lag if task == "d1" else 0)
                w = indices(arr, spec, args.split, device)
                r = score(None, data, w, arr, spec, batch_size=512)
                table[f"{task}|{residual}"] = {k: r[k] for k in ("rmse_accuracy", "mae_accuracy", "windows")}
        print(json.dumps(table, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
