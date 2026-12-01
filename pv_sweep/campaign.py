from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import csv
import fcntl
import gc
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import torch

from .data import DeviceData
from .plan import load_plan
from .training import Stop, fit_trial, load_arrays, replay, write_json

GPU_FIELDS = ["index", "uuid", "name", "memory.used", "memory.total", "utilization.gpu", "power.draw",
              "power.limit", "temperature.gpu"]
GPU_COLUMNS = ["index", "uuid", "name", "memory_mib", "memory_total_mib", "util_gpu_pct", "power_w",
               "power_limit_w", "temp_c"]


def parse_deadline(value):
    dt = datetime.fromisoformat(value)
    if dt.utcoffset() is None:
        raise ValueError("--until needs a timezone, for example 2026-12-02T12:00:00+08:00")
    return dt.timestamp()


def gpu_snapshot():
    result = subprocess.run(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True, timeout=15)
    rows = [[x.strip() for x in line] for line in csv.reader(result.stdout.splitlines())]
    if not rows:
        raise RuntimeError("nvidia-smi returned no GPUs")
    return [dict(zip(GPU_COLUMNS, row, strict=True)) for row in rows]


def select_gpus(devices, count, expected):
    available = gpu_snapshot()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        allowed = visible.split(",")
        available = [g for g in available if any(x and (g["index"] == x or g["uuid"].startswith(x)) for x in allowed)]
    if devices:
        chosen = []
        for item in devices.split(","):
            match = [g for g in available if item in (g["index"], g["uuid"])]
            if len(match) != 1:
                raise ValueError(f"GPU {item} was not found in the visible allocation")
            chosen.append(match[0])
    else:
        chosen = [g for g in available if expected.lower() in g["name"].lower()][:count]
    if len(chosen) != count or len({g["uuid"] for g in chosen}) != count:
        raise ValueError(f"Expected {count} distinct accessible GPUs, found {len(chosen)}")
    if any(expected.lower() not in g["name"].lower() for g in chosen):
        raise ValueError(f"Every selected GPU must match --expect {expected!r}")
    return chosen


def sample_telemetry(path, uuids=None):
    rows = [g for g in gpu_snapshot() if uuids is None or g["uuid"] in uuids]
    header = not path.exists() or path.stat().st_size == 0
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with path.open("a", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=["time_utc", "host", *GPU_COLUMNS])
        if header:
            w.writeheader()
        w.writerows({"time_utc": stamp, "host": socket.gethostname(), **g} for g in rows)


def telemetry_report(root):
    groups = defaultdict(list)
    for p in sorted(root.glob("telemetry*.csv")):
        with p.open(newline="") as stream:
            for row in csv.DictReader(stream):
                groups[row["uuid"]].append(row)

    def values(rows, key):
        return [float(r[key]) for r in rows if r.get(key, "").replace(".", "", 1).isdigit()]

    def mean(x):
        return round(float(np.mean(x)), 2) if x else None

    summary = []
    for uuid, rows in sorted(groups.items()):
        util = values(rows, "util_gpu_pct")
        power = values(rows, "power_w")
        mem = values(rows, "memory_mib")
        limits = values(rows, "power_limit_w")
        total = values(rows, "memory_total_mib")
        power_ratio = [100 * float(r["power_w"]) / float(r["power_limit_w"]) for r in rows
                       if values([r], "power_w") and values([r], "power_limit_w") and float(r["power_limit_w"]) > 0]
        summary.append({"gpu": uuid, "host": rows[-1]["host"], "name": rows[-1]["name"], "samples": len(rows),
                        "mean_util_pct": mean(util), "samples_at_least_90_pct": mean([100 * (u >= 90) for u in util]),
                        "mean_power_w": mean(power), "peak_power_w": max(power, default=None),
                        "mean_configured_limit_w": mean(limits), "mean_power_pct_of_limit": mean(power_ratio),
                        "peak_memory_mib": max(mem, default=None),
                        "memory_total_mib": max(total, default=None)})
    return summary


def worker_gpu_uuid(device):
    properties = torch.cuda.get_device_properties(device)
    own = str(getattr(properties, "uuid", "")).removeprefix("GPU-").lower()
    candidates = gpu_snapshot()
    by_property = [g["uuid"] for g in candidates if own and g["uuid"].removeprefix("GPU-").lower() == own]
    if len(by_property) == 1:
        return by_property[0]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    exact = [g["uuid"] for g in candidates if visible.startswith("GPU-") and g["uuid"].startswith(visible)]
    if len(exact) == 1:
        return exact[0]
    processes = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"],
                               check=True, capture_output=True, text=True, timeout=15)
    matches = [row[1].strip() for row in csv.reader(processes.stdout.splitlines())
               if len(row) >= 2 and row[0].strip() == str(os.getpid())]
    if len(set(matches)) == 1:
        return matches[0]
    raise RuntimeError("Could not map the visible CUDA device to a physical GPU UUID")


@contextmanager
def worker_telemetry(root, rank, device, interval):
    if device.type != "cuda" or not interval:
        yield
        return
    try:
        uuid = worker_gpu_uuid(device)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"telemetry unavailable for worker {rank}: {error}", file=sys.stderr, flush=True)
        yield
        return
    done = threading.Event()

    def gather():
        while not done.is_set():
            try:
                sample_telemetry(root / f"telemetry-worker-{rank:02d}.csv", {uuid})
            except (OSError, subprocess.SubprocessError) as error:
                print(f"telemetry worker {rank}: {error}", file=sys.stderr, flush=True)
            done.wait(interval)

    thread = threading.Thread(target=gather, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout=16)


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def lock(path, nonblocking=False):
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield


def verify_campaign(run, dataset, plan, workers, sample_limit):
    if not dataset.is_file() or not plan.is_file():
        raise FileNotFoundError("Prepare the dataset cache and experiment plan before launching")
    run.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset_sha256": _sha(dataset), "plan_sha256": _sha(plan), "workers": workers,
                "sample_limit": sample_limit}
    path = run / "campaign.json"
    with lock(run / ".campaign.lock"):
        if path.is_file() and json.loads(path.read_text()) != manifest:
            raise ValueError("This run directory is bound to a different plan, data cache, or worker count")
        if not path.exists():
            write_json(path, manifest)


def _validation_rank(row):
    m = row["validation"]
    return m.get("ranking_score", m["rmse_accuracy"])


def prune_weights(lane, keep):
    groups = defaultdict(list)
    for p in lane.glob("*/summary.json"):
        if not (p.parent / "best.pt").is_file():
            continue
        row = json.loads(p.read_text())
        if row.get("validation") and row.get("status") == "complete":
            groups[(row["spec"]["task"], row["spec"]["station"])].append((p, row))
    for rows in groups.values():
        rows.sort(key=lambda x: _validation_rank(x[1]), reverse=True)
        for p, _ in rows[keep:]:
            (p.parent / "best.pt").unlink(missing_ok=True)


def worker(args):
    rank = args.rank if args.rank is not None else int(os.environ["SLURM_PROCID"])
    if rank not in range(args.workers):
        raise ValueError("Worker rank is outside the campaign size")
    stop = Stop(parse_deadline(args.until), args.reserve_seconds)
    stop.install()
    verify_campaign(args.run, args.dataset, args.plan, args.workers, args.sample_limit)
    lane = args.run / f"worker-{rank:02d}"
    lane.mkdir(exist_ok=True)
    device = torch.device("cpu" if args.cpu else "cuda:0")
    torch.set_num_threads(args.cpu_threads)
    if not args.cpu:
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Each GPU worker requires exactly one visible CUDA GPU")
        device_name = torch.cuda.get_device_name(0)
        if args.expect.lower() not in device_name.lower() or " mig " in device_name.lower() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"Expected one {args.expect} with BF16, found {torch.cuda.get_device_name(0)}")
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
        torch.cuda.set_per_process_memory_fraction(args.memory_target, device)
    arrays = load_arrays(args.dataset)
    data = DeviceData(arrays, device)
    trials = load_plan(args.plan)[rank::args.workers]
    with lock(lane / ".worker.lock", nonblocking=True), worker_telemetry(args.run, rank, device, args.telemetry_seconds):
        print(f"worker={rank} host={socket.gethostname()} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} plans={len(trials)}",
              flush=True)
        for spec in trials:
            if stop.requested():
                break
            out = lane / spec.key
            summary = out / "summary.json"
            if summary.exists() and json.loads(summary.read_text())["status"] in {"complete", "failed"}:
                continue
            write_json(lane / "current.json", {"key": spec.key, "status": "running", "time": time.time(),
                                              "max_batch": spec.max_batch, "task": spec.task})
            try:
                fit_options = (args.memory_target, args.min_batch, args.checkpoint_seconds, args.sample_limit)
                retry = False
                try:
                    fit_trial(arrays, data, spec, out, stop, *fit_options)
                except torch.cuda.OutOfMemoryError:
                    retry = not stop.requested()
                    if not retry:
                        raise
                if retry:
                    gc.collect()
                    torch.cuda.empty_cache()
                    ceiling = max(args.min_batch, spec.max_batch // 3)
                    print(f"{spec.key} memory fallback, new batch ceiling {ceiling}", flush=True)
                    fit_trial(arrays, data, spec, out, stop, *fit_options, batch_ceiling=ceiling)
                prune_weights(lane, args.keep)
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                out.mkdir(exist_ok=True)
                (out / "error.log").write_text(traceback.format_exc())
                print(f"{spec.key} failed: {exc}", flush=True)
                write_json(summary, {"key": spec.key, "status": "failed", "validation": None,
                                     "spec": spec.__dict__, "error": str(exc)[:800]})
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        write_json(lane / "current.json", {"status": "stopped" if stop.requested() else "queue_exhausted",
                                          "time": time.time()})


def _worker_command(args, rank):
    cmd = [sys.executable, "-u", "-m", "pv_sweep", "worker", "--dataset", str(args.dataset.resolve()),
           "--run", str(args.run.resolve()), "--plan", str(args.plan.resolve()), "--workers", str(args.workers),
           "--rank", str(rank), "--until", args.until, "--expect", args.expect]
    for name in ("memory_target", "min_batch", "cpu_threads", "keep", "reserve_seconds", "checkpoint_seconds", "sample_limit"):
        cmd.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    if args.cpu:
        cmd.append("--cpu")
    return cmd


def launch(args):
    stop = Stop(parse_deadline(args.until))
    if stop.requested():
        raise ValueError("The requested deadline has already passed")
    verify_campaign(args.run, args.dataset, args.plan, args.workers, args.sample_limit)
    cards = [] if args.cpu else select_gpus(args.devices, args.workers, args.expect)
    if cards:
        write_json(args.run / "allocation.json", cards)
    stop.install()
    children, logs = {}, []
    next_sample = 0
    try:
        for rank in range(args.workers):
            env = dict(os.environ, OMP_NUM_THREADS=str(args.cpu_threads), OPENBLAS_NUM_THREADS=str(args.cpu_threads),
                       CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="" if args.cpu else cards[rank]["uuid"])
            stream = (args.run / f"worker-{rank:02d}.log").open("ab")
            logs.append(stream)
            children[rank] = subprocess.Popen(_worker_command(args, rank), env=env, stdout=stream, stderr=subprocess.STDOUT)
        while any(p.poll() is None for p in children.values()) and not stop.requested():
            if cards and time.monotonic() >= next_sample:
                try:
                    sample_telemetry(args.run / "telemetry.csv", {g["uuid"] for g in cards})
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"telemetry: {error}", file=sys.stderr, flush=True)
                next_sample = time.monotonic() + args.telemetry_seconds
            time.sleep(1)
    finally:
        for p in children.values():
            if p.poll() is None:
                p.terminate()
        for p in children.values():
            try:
                p.wait(timeout=180)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for stream in logs:
            stream.close()
    terminal = {k: p.returncode for k, p in children.items()}
    write_json(args.run / "launch_result.json", terminal)
    print(f"worker_exit_codes={terminal}", flush=True)
    if any(terminal.values()):
        raise SystemExit(1)


def select(run):
    with ExitStack() as stack:
        for lane in sorted(run.glob("worker-*")):
            if lane.is_dir():
                stack.enter_context(lock(lane / ".worker.lock", nonblocking=True))
        return _select(run)


def _select(run):
    full = []
    for p in run.glob("worker-*/*/summary.json"):
        row = json.loads(p.read_text())
        # A trial with at least one completed validation pass remains usable at the cutoff.
        if row.get("validation"):
            full.append({**row, "relative_dir": str(p.parent.relative_to(run)),
                         "checkpoint_retained": (p.parent / "best.pt").is_file()})
    full.sort(key=lambda r: (r["spec"]["task"], r["spec"]["station"] or 0, -_validation_rank(r), r["key"]))
    winners = {}
    for row in full:
        spec = row["spec"]
        if row["checkpoint_retained"]:
            label = f"{spec['task']}|{spec['station'] if spec['station'] is not None else 'all'}"
            winners.setdefault(label, {"relative_dir": row["relative_dir"], "key": row["key"], "spec": spec})
    with (run / "validation_leaderboard.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["task", "station", "family", "key", "status", "epoch", "rmse_accuracy", "mae_accuracy",
                    "ranking_score", "effective_batch", "peak_allocated_mib", "checkpoint_retained"])
        for r in full:
            spec, m = r["spec"], r["validation"]
            w.writerow([spec["task"], spec["station"] or "all", spec["family"], r["key"], r["status"], r["best_epoch"],
                        m["rmse_accuracy"], m["mae_accuracy"], _validation_rank(r), r["effective_batch"],
                        r["peak_allocated_mib"], r["checkpoint_retained"]])
    path = run / "selected.json"
    if path.exists() and winners != json.loads(path.read_text()):
        raise ValueError("A different model selection is already frozen. Use a separate campaign for a new test.")
    if winners:
        write_json(path, winners)
    return len(full), len(winners)


def evaluate(args, trial_type):
    manifest = json.loads((args.run / "campaign.json").read_text())
    if manifest["dataset_sha256"] != _sha(args.dataset):
        raise ValueError("Evaluation cache does not match the campaign cache")
    if manifest["sample_limit"]:
        raise ValueError("The supervised test report requires a full campaign, without --sample-limit")
    selected = json.loads((args.run / "selected.json").read_text())
    arrays = load_arrays(args.dataset)
    device = torch.device(args.device)
    torch.set_num_threads(4)
    data = DeviceData(arrays, device)
    answer = {}
    for label, row in selected.items():
        if not args.include_sites and not label.endswith("|all"):
            continue
        checkpoint = args.run / row["relative_dir"] / "best.pt"
        export = (args.run / f"forecasts-{label.replace('|', '-')}.csv.gz") if args.export_predictions else None
        answer[label] = {"key": row["key"], **replay(arrays, data, trial_type(**row["spec"]), checkpoint,
                                                    forecast_path=export)}
    if not answer:
        raise ValueError("No selected models for this evaluation scope")
    write_json(args.run / "test_report.json", answer)
    return answer
