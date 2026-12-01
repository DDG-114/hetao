from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import csv
import gc
import gzip
import json
import math
import signal
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import DeviceData, TASKS, window_index
from .models import Forecast


def write_json(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_checkpoint(path: Path, state):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


class Stop:
    def __init__(self, until, reserve=0):
        self.until = until
        self.reserve = reserve
        self.signal = False

    def install(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
            signal.signal(sig, self._notify)

    def _notify(self, *_):
        self.signal = True

    def requested(self):
        return self.signal or time.time() + self.reserve >= self.until


def load_arrays(path):
    with np.load(path, allow_pickle=False) as d:
        return dict(d)


def amp(device):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def forward(model, batch, device):
    with amp(device):
        return model(batch.past, batch.future, batch.baseline, batch.site)


def objective(pred, batch, task, loss):
    _, first, last = TASKS[task]
    error = pred.float() - batch.target
    mask = batch.observed
    squared = error.square()
    all_mse = (squared * mask).sum() / mask.sum().clamp_min(1)
    if loss == "uniform":
        return all_mse
    score_error = error[:, first:last]
    score_mask = mask[:, first:last]
    if loss == "huber":
        huber = F.huber_loss(score_error, torch.zeros_like(score_error), delta=.08, reduction="none")
        focused = (huber * score_mask).sum() / score_mask.sum().clamp_min(1)
    else:
        focused = (score_error.square() * score_mask).sum() / score_mask.sum().clamp_min(1)
    value = .3 * all_mse + .7 * focused
    if loss == "ramp" and last - first > 1:
        ramp_mask = score_mask[:, 1:] & score_mask[:, :-1]
        value = value + .2 * (torch.diff(score_error, dim=1).square() * ramp_mask).sum() / ramp_mask.sum().clamp_min(1)
    if loss == "energy":
        value = value + .25 * ((score_error * score_mask).sum(1) / score_mask.sum(1).clamp_min(1)).square().mean()
    return value


def indices(arrays, spec, split, device, sample_limit=0):
    windows = window_index(arrays, spec.task, split, spec.history, spec.stride, spec.issue_lag,
                           spec.midnight_train, spec.station)
    if sample_limit and len(windows) > sample_limit:
        windows = windows[np.linspace(0, len(windows) - 1, sample_limit, dtype=int)]
    return torch.as_tensor(windows, device=device)


def make_batch(data, windows, spec):
    return data.batch(windows, spec.history, spec.horizon, spec.issue_lag, spec.features, spec.residual)


@torch.inference_mode()
def score(model, data, windows, arrays, spec, batch_size, stop=None):
    _, first, last = TASKS[spec.task]
    months_n = len(arrays["month_keys"])
    dim = len(arrays["site_ids"]) * months_n
    totals = torch.zeros((3, dim), dtype=torch.float64, device=data.device)
    if model is not None:
        model.eval()
    for part in windows.split(batch_size):
        if stop and stop.requested():
            return None
        batch = make_batch(data, part, spec)
        pred = batch.baseline if model is None else forward(model, batch, data.device).clamp(0, 1.1)
        error = (pred - batch.target)[:, first:last].reshape(-1).double()
        groups = (batch.site[:, None] * months_n + batch.month.long())[:, first:last].reshape(-1)
        totals[0].scatter_add_(0, groups, error.square())
        totals[1].scatter_add_(0, groups, error.abs())
        totals[2].scatter_add_(0, groups, torch.ones_like(error))
    sse, sae, count = totals.cpu().numpy()
    records = []
    for i in np.flatnonzero(count):
        k, m = divmod(int(i), months_n)
        r = math.sqrt(sse[i] / count[i])
        a = sae[i] / count[i]
        if not (math.isfinite(r) and math.isfinite(a)):
            raise FloatingPointError("Non-finite validation results")
        records.append(dict(site=int(arrays["site_ids"][k]), month=str(arrays["month_keys"][m]),
                            count=int(count[i]), rmse_mw=r * float(arrays["caps"][k]),
                            rmse_accuracy=100 * (1 - r), mae_accuracy=100 * (1 - a)))
    sites = sorted(set(x["site"] for x in records))
    macro = {metric: float(np.mean([np.mean([x[metric] for x in records if x["site"] == k]) for k in sites]))
             for metric in ("rmse_accuracy", "mae_accuracy")}
    return {**macro, "windows": len(windows), "sites": sites, "site_months": records}


def create_model(data, arrays, spec, sample):
    example = make_batch(data, sample, spec)
    return Forecast(spec, example.past.shape[-1], example.future.shape[-1], len(arrays["site_ids"])).to(data.device)


def choose_batch(model, data, windows, spec, target, min_batch, batch_ceiling=None):
    cap = min(len(windows), spec.max_batch, batch_ceiling or spec.max_batch)
    if data.device.type != "cuda":
        return cap
    minimum = min(cap, min_batch)
    _, total = torch.cuda.mem_get_info(data.device)
    adam_state = 3 * sum(p.numel() * p.element_size() for p in model.parameters())

    def try_batch(size):
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(data.device)
        batch = make_batch(data, windows[:size], spec)
        objective(forward(model, batch, data.device), batch, spec.task, spec.loss).backward()
        torch.cuda.synchronize(data.device)
        peak = torch.cuda.max_memory_allocated(data.device)
        return peak + adam_state, peak

    while True:
        peak, active = math.inf, math.inf
        try:
            peak, active = try_batch(cap)
        except torch.cuda.OutOfMemoryError:
            pass
        finally:
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
        if math.isfinite(peak) and (peak <= total * target or cap == minimum):
            print(f"batch_probe chosen={cap} training_peak_mib={active // 2**20} budget_ratio={target:.2f}", flush=True)
            return cap
        if cap == minimum:
            raise torch.cuda.OutOfMemoryError(f"Minimum configured batch ({minimum}) did not fit")
        cap = max(minimum, int(cap * .67))


def fit_trial(arrays, data, spec, out: Path, stop, memory_target=.88, min_batch=32,
              checkpoint_seconds=300, sample_limit=0, batch_ceiling=None):
    out.mkdir(parents=True, exist_ok=True)
    device = data.device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(spec.seed)
    train = indices(arrays, spec, "train", device, sample_limit)
    valid = indices(arrays, spec, "val", device, sample_limit)
    model = create_model(data, arrays, spec, train[:1])
    adam = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=1e-4, fused=device.type == "cuda")
    latest = out / "resume.pt"
    best_metrics, best_epoch, epoch, offset = None, 0, 0, 0
    last_saved = time.monotonic()
    if latest.is_file():
        saved = torch.load(latest, map_location=device, weights_only=True)
        if saved["key"] != spec.key or saved["sample_limit"] != sample_limit or saved["train_size"] != len(train):
            raise ValueError("Resume checkpoint belongs to a different trial or dataset")
        model.load_state_dict(saved["model"])
        adam.load_state_dict(saved["optimizer"])
        epoch, offset, size = saved["epoch"], saved["offset"], saved["batch_size"]
        if batch_ceiling is not None:
            size = min(size, batch_ceiling)
        best_metrics, best_epoch = saved["best_metrics"], saved["best_epoch"]
        # The best file can be newer than the resume file after an abrupt interruption.
        disk_best = out / "validation.json"
        if disk_best.is_file():
            info = json.loads(disk_best.read_text())
            if best_metrics is None or info["metrics"]["ranking_score"] > best_metrics["ranking_score"]:
                best_metrics, best_epoch = info["metrics"], info["epoch"]
        torch.set_rng_state(saved["rng"].cpu())
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(), device)
        del saved
    else:
        size = choose_batch(model, data, train, spec, memory_target, min_batch, batch_ceiling)
        torch.manual_seed(spec.seed)
    eval_size = max(1, min(512, size))

    def snapshot():
        save_checkpoint(latest, {"key": spec.key, "model": model.state_dict(), "optimizer": adam.state_dict(),
                                 "batch_size": size, "epoch": epoch, "offset": offset,
                                 "best_metrics": best_metrics, "best_epoch": best_epoch,
                                 "sample_limit": sample_limit, "train_size": len(train),
                                 "rng": torch.get_rng_state(),
                                 "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None})

    while epoch < spec.epochs and not stop.requested():
        model.train()
        perm_rng = torch.Generator(device=device).manual_seed(spec.seed + 9176 * (epoch + 1))
        order = torch.randperm(len(train), generator=perm_rng, device=device)
        batches = 0
        while offset < len(train) and not stop.requested():
            end = min(offset + size, len(train))
            batch = make_batch(data, train[order[offset:end]], spec)
            adam.zero_grad(set_to_none=True)
            loss = objective(forward(model, batch, device), batch, spec.task, spec.loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            adam.step()
            offset = end
            batches += 1
            if device.type == "cuda" and batches % 32 == 0:
                # Bound outstanding kernels so the deadline check follows actual GPU progress.
                torch.cuda.synchronize(device)
            now = time.monotonic()
            if now - last_saved >= checkpoint_seconds and not stop.requested():
                snapshot()
                last_saved = time.monotonic()
                write_json(out / "progress.json", {"epoch": epoch + 1, "offset": offset, "train_windows": len(train)})
        if offset < len(train) or stop.requested():
            break
        metrics = score(model, data, valid, arrays, spec, eval_size, stop)
        if metrics is None:
            break
        epoch += 1
        offset = 0
        print(f"{spec.key} epoch={epoch} val_rmse_acc={metrics['rmse_accuracy']:.4f} batch={size}", flush=True)
        rank = (min(metrics["rmse_accuracy"] - 96, metrics["mae_accuracy"] - 97)
                if spec.task == "15min" else metrics["rmse_accuracy"])
        old = best_metrics.get("ranking_score", -math.inf) if best_metrics else -math.inf
        if rank > old:
            metrics["ranking_score"] = rank
            best_metrics, best_epoch = metrics, epoch
            save_checkpoint(out / "best.pt", {"model": model.state_dict(), "key": spec.key, "epoch": best_epoch})
            write_json(out / "validation.json", {"epoch": best_epoch, "metrics": best_metrics})

    complete = epoch == spec.epochs
    if not complete:
        snapshot()
    result = dict(key=spec.key, spec=asdict(spec), status="complete" if complete else "interrupted",
                  epochs_completed=epoch, best_epoch=best_epoch, validation=best_metrics,
                  effective_batch=size, train_windows=len(train), validation_windows=len(valid),
                  peak_allocated_mib=torch.cuda.max_memory_allocated(device) // 2**20 if device.type == "cuda" else None)
    write_json(out / "summary.json", result)
    if complete:
        latest.unlink(missing_ok=True)
    return result


@torch.inference_mode()
def export_forecasts(path, model, data, windows, arrays, spec):
    """Export every forecast step, including the second and third days of the 72-hour product."""
    model.eval()
    _, first, last = TASKS[spec.task]
    temporary = path.with_name(path.name + ".tmp")
    offsets = np.arange(spec.horizon)
    with gzip.open(temporary, "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["site_id", "issue_time_beijing", "last_input_time_beijing", "valid_time_beijing",
                         "lead_step", "pred_mw", "actual_mw", "in_scoring_window"])
        for part in windows.split(256):
            batch = make_batch(data, part, spec)
            score_mask = batch.observed.cpu().numpy()
            predicted = forward(model, batch, data.device).clamp(0, 1.1).cpu().numpy()
            yt = batch.target.cpu().numpy()
            sites, starts = part.cpu().numpy().T
            valid = arrays["times"][sites[:, None], starts[:, None] + offsets].astype("datetime64[m]").astype(str)
            cutoff = arrays["times"][sites, starts] - 15 * spec.issue_lag
            issue = cutoff.astype("datetime64[m]").astype(str)
            previous = (cutoff - 15).astype("datetime64[m]").astype(str)
            for k, s in enumerate(sites):
                cap = float(arrays["caps"][s])
                site = int(arrays["site_ids"][s])
                writer.writerows((site, issue[k], previous[k], valid[k, h], h + 1, round(float(predicted[k, h]) * cap, 6),
                                  round(float(yt[k, h]) * cap, 6) if score_mask[k, h] else "", int(first <= h < last))
                                 for h in range(spec.horizon))
    temporary.replace(path)


def replay(arrays, data, spec, checkpoint, split="test", sample_limit=0, forecast_path=None):
    windows = indices(arrays, spec, split, data.device, sample_limit)
    model = create_model(data, arrays, spec, windows[:1])
    state = torch.load(checkpoint, map_location=data.device, weights_only=True)
    if state["key"] != spec.key:
        raise ValueError("Checkpoint key does not match the selected trial")
    model.load_state_dict(state["model"])
    result = score(model, data, windows, arrays, spec, 256)
    if forecast_path is not None:
        export_forecasts(forecast_path, model, data, windows, arrays, spec)
    return result
