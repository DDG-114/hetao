"""Add the historically issued Canberra aerodrome forecast to GEFCom inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .aus_taf import CanberraTAF, FIELDS
from .features import windows
from .run import file_hash

MAIN_DELAY = 60
SENSITIVITY_DELAY = 180
FIELDS_UTC = ("release", "issued", "start", "end")


class IssuedTAF:
    def __init__(self, folder):
        source = json.loads((folder / "source.json").read_text())
        path = folder / "canberra_taf.npz"
        self.digest = file_hash(path)
        decoder = Path(__file__).with_name("aus_taf.py")
        if (source["npz_sha256"] != self.digest or source["parser_sha256"] != file_hash(decoder)
                or file_hash(folder / "taf_source_rows.jsonl") != source["ledger_sha256"]
                or file_hash(folder / source["raw_file"]) != source["raw_sha256"]):
            raise ValueError("Canberra TAF forecast or its original messages and receipt differ")
        self.archive = CanberraTAF(path)


class TAFInputs:
    def __init__(self, interval, archive, delay):
        self.interval, self.archive, self.delay = interval, archive, delay
        self.base = interval.base

    def build(self, name, split, mode):
        meta, x, refs = self.interval.build(name, split, mode)
        issue, target, _ = windows(self.base.s, name, split, mode)
        start = self.base.unix[target]
        values, timing = self.archive.archive.lookup(self.base.unix[issue], start, start + 3600, self.delay)
        for key in FIELDS_UTC:
            stamps = timing[key]
            meta[f"taf_{key}_utc"] = pd.to_datetime(stamps, unit="s", utc=True).where(stamps >= 0)
        meta["taf_original_source_row"] = timing["source_rows"]
        prepared = pd.DataFrame(values, columns=[f"taf_{field}" for field in FIELDS], index=x.index)
        return meta, pd.concat([x, prepared], axis=1), refs


def check_export(frame, origin, delay, archive):
    target = pd.to_datetime(frame.target_start_utc, utc=True, format="mixed")
    seconds = origin.astype("datetime64[s, UTC]").astype("int64").to_numpy()
    starts = target.astype("datetime64[s, UTC]").astype("int64").to_numpy()
    _, independently = archive.archive.lookup(seconds, starts, starts + 3600, delay)
    for key in FIELDS_UTC:
        raw = pd.to_datetime(frame[f"taf_{key}_utc"], utc=True, format="mixed")
        expected = independently[key]
        expected = pd.Series(pd.to_datetime(expected, unit="s", utc=True)).where(expected >= 0)
        if not raw.equals(expected):
            raise ValueError("Recomputed TAF publication or valid time differs from the issued output")
    source_row = independently["source_rows"]
    if not np.array_equal(frame.taf_original_source_row, source_row):
        raise ValueError("Raw aerodrome forecast row differs from the archived original")
    observed = frame.scored & frame.observed.notna()
    coverage = observed & (source_row >= 0)
    return {"taf_buffer_minutes":delay, "taf_scored":int(coverage.sum()),
            "taf_sources_replayed":True, "taf_scored_observed":int(observed.sum()),
            "taf_archive_sha256":archive.digest}
