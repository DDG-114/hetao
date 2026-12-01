from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import random

from .data import TASKS
from .models import FAMILIES

GPU_FIRST = ("tcn_attn", "cross_patch", "multi_patch", "patch", "mixer", "tcn", "inverted", "dense",
             "hierarchical", "gru", "lstm", "spectral", "decomp")


@dataclass(frozen=True)
class Trial:
    task: str
    family: str
    history: int = 288
    features: str = "dedup"
    residual: str = "blend"
    loss: str = "lead"
    width: int = 384
    depth: int = 4
    patch: int = 16
    dropout: float = .1
    lr: float = 3e-4
    epochs: int = 12
    max_batch: int = 4096
    stride: int = 4
    seed: int = 42
    issue_lag: int = 0
    midnight_train: bool = False
    station: int | None = None
    clip: str = "range"

    @property
    def horizon(self):
        return TASKS[self.task][0]

    @property
    def key(self):
        identity = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return f"{self.task}-{self.family}-{sha256(identity.encode()).hexdigest()[:12]}"


def make_plan(preset, issue_lag=0, seeds=(42, 77, 123, 2027)):
    if preset == "smoke":
        return [Trial(task, f, history=96, width=16, depth=1, patch=8, epochs=1, max_batch=16,
                      stride=96, issue_lag=issue_lag if task == "d1" else 0)
                for f, task in product(FAMILIES, ("4h", "d1"))]
    if preset == "pilot":
        return [Trial(task, f, width=128, depth=2, epochs=8, max_batch=512,
                      issue_lag=issue_lag if task == "d1" else 0)
                for f, task in product(GPU_FIRST, ("4h", "d1"))]
    if preset != "h100":
        raise ValueError(f"Unknown preset {preset}")

    # First wave covers both tasks across six substantial backbones with one job per GPU.
    first_wave = [Trial(task, f, history=672, width=512, depth=5, epochs=18, max_batch=8192,
                        stride=1 if task == "4h" else 4, seed=seeds[0], issue_lag=issue_lag if task == "d1" else 0)
                  for f, task in product(GPU_FIRST[:6], ("4h", "d1"))]
    configs = list(first_wave)
    choices = [(288, 256, 3, 16, 4096, 12), (672, 512, 5, 16, 8192, 18),
               (672, 768, 6, 24, 8192, 16), (1344, 512, 5, 32, 8192, 12)]
    designs = [("power", "direct", "uniform"), ("dedup", "blend", "lead"),
               ("dedup", "smart", "lead"), ("ramps", "blend", "ramp"),
               ("ramps", "yesterday", "lead"), ("full", "blend", "lead"),
               ("dedup", "climate", "lead"), ("dedup", "direct", "lead"),
               ("ramps", "blend", "huber"), ("dedup", "blend", "energy")]
    for f, task, model, method, seed, rate in product(GPU_FIRST, ("4h", "d1"), choices, designs, seeds, (1e-4, 3e-4)):
        history, width, depth, patch, batch, ep = model
        features, residual, loss = method
        if f in {"gru", "lstm"} and depth > 4:
            depth, batch, ep = 3, min(batch, 4096), min(ep, 12)
        configs.append(Trial(task, f, history, features, residual, loss, width, depth, patch,
                             .1, rate, ep, batch, 1 if task == "4h" else 4,
                             seed, issue_lag if task == "d1" else 0))
    for task, f, station, design, seed in product(("4h", "d1"), GPU_FIRST[:5], range(1, 9), designs[1:5], seeds[:2]):
        feat, resid, loss = design
        configs.append(Trial(task, f, 288, feat, resid, loss, width=384, depth=4, epochs=16,
                             station=station, seed=seed, issue_lag=issue_lag if task == "d1" else 0))
    # Explicit ablations for the reporting tasks. Build other configurations before opening the test split.
    for spec in first_wave:
        configs.extend(replace(spec, clip=clip, stride=1 if midnight else stride, midnight_train=midnight)
                       for clip, stride, midnight in product(("range", "daylight"), (4, 12),
                                                            (False, True) if spec.task == "d1" else (False,)))
        configs.extend(replace(spec, dropout=dropout) for dropout in (.0, .2))
    for f, seed in product(GPU_FIRST[:6], seeds[:2]):
        configs.append(Trial("15min", f, width=256, depth=3, max_batch=4096, epochs=8, seed=seed, loss="huber"))
    unique = {x.key: x for x in configs}
    ordered = [unique.pop(x.key) for x in first_wave]
    rest = list(unique.values())
    random.Random(314159).shuffle(rest)
    return ordered + rest


def save_plan(path: Path, trials):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps([asdict(t) for t in trials], separators=(",", ":")) + "\n")
    staged.replace(path)


def load_plan(path: Path):
    trials = [Trial(**row) for row in json.loads(path.read_text())]
    if not trials or len({t.key for t in trials}) != len(trials):
        raise ValueError("Plan must contain nonempty unique trials")
    return trials
