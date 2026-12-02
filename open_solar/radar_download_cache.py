"""Acquire registered AURA scans with resumable public HTTP ranges for slower connections."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import time
from tempfile import TemporaryDirectory

import numpy as np
import requests

from . import radar
from .radar_subset import slice_day
from .run import file_hash


def cached_response(url, status, headers, content=b""):
    response = requests.Response()
    response.url = url
    response.status_code = status
    response.headers.update(headers)
    response._content = content
    response._content_consumed = True
    return response


class RangeSession(requests.Session):
    """Resume only the bytes still missing from the identical published ZIP range."""

    def __init__(self, store):
        super().__init__()
        self.store = store

    def directory_info(self, url):
        folder = self.store / url.rsplit("/", 1)[-1]
        folder.mkdir(exist_ok=True, parents=True)
        record = folder / "source.json"
        if record.is_file():
            result = json.loads(record.read_text())
            if result["url"] != url:
                raise ValueError("Another archive has the same filename")
            return folder, result["size"]
        # A one-byte request verifies both the object size and ranged access.
        for attempt in range(5):
            try:
                with super().get(url, headers={"Accept-Encoding":"identity", "Range":"bytes=0-0"},
                                 timeout=(50, 100)) as response:
                    response.raise_for_status()
                    match = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status_code != 206 or not match or len(response.content) != 1:
                        raise ValueError("NCI did not return the requested first byte")
                    total = int(match[1])
                    info = {"url":url, "size":total, "last_modified":response.headers.get("Last-Modified")}
                tmp = record.with_suffix(".tmp")
                tmp.write_text(json.dumps(info) + "\n")
                tmp.replace(record)
                return folder, total
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("Archive size unavailable")

    def head(self, url, **kwargs):
        _, size = self.directory_info(url)
        return cached_response(url, 200, {"Content-Length":str(size)})

    def get(self, url, **kwargs):
        folder, total = self.directory_info(url)
        match = re.fullmatch(r"bytes=(\d+)-(\d+)", kwargs["headers"]["Range"])
        if not match:
            raise ValueError("Expected a closed byte range")
        first, last = map(int, match.groups())
        if not 0 <= first <= last < total:
            raise ValueError("Requested range lies outside the official archive")
        partial = folder / f"{first}-{last}.part"
        length = last - first + 1
        have = partial.stat().st_size if partial.exists() else 0
        if have > length:
            raise ValueError("Cached range is larger than the original")
        if have < length:
            start = first + have
            headers = {"Range":f"bytes={start}-{last}", "Accept-Encoding":"identity"}
            with super().get(url, headers=headers, timeout=(50, 110), stream=True) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{last}/{total}":
                    raise ValueError("Returned bytes do not match the requested original archive")
                expected_length = last - start + 1
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) != expected_length:
                    raise ValueError("Returned length differs from the requested remaining bytes")
                written = 0
                with partial.open("ab") as stream:
                    for chunk in response.iter_content(65536):
                        written += len(chunk)
                        if written > expected_length:
                            stream.truncate(have)
                            raise ValueError("Returned bytes exceed the registered archive range")
                        stream.write(chunk)
        if partial.stat().st_size != length:
            raise ValueError("Incomplete byte range, saved for resumption")
        return cached_response(url, 206, {"Content-Range":f"bytes {first}-{last}/{total}"},
                               partial.read_bytes())


def collect(original, staging, start, end, workers, simultaneous_days):
    for name in ("original", "selected", "days", "ranges"):
        (staging / name).mkdir(parents=True, exist_ok=True)
    catalog, _ = radar.catalogue(original)
    def install_session():
        radar.THREAD.http = RangeSession(staging / "ranges")
    def acquire(item, pool):
        day, url = item
        out = original / "days" / (day.strftime("%Y%m%d") + ".npz")
        existing = original / "original" / url.rsplit("/", 1)[-1]
        if out.is_file() or existing.is_file():
            return
        record = slice_day(staging, day, url, pool)
        print(record["date"], record["scans"], "native scans", flush=True)
    items = sorted(((d,u) for d,u in catalog.items() if start <= d <= end), reverse=True)
    with ThreadPoolExecutor(workers, initializer=install_session) as transfer, \
            ThreadPoolExecutor(simultaneous_days, initializer=install_session) as days:
        jobs = {days.submit(acquire, item, transfer):item[0] for item in items}
        failed = []
        for job in as_completed(jobs):
            try:
                job.result()
            except (requests.RequestException, OSError, ValueError) as error:
                failed.append(jobs[job])
                print(jobs[job], str(error), flush=True)
        if failed:
            raise RuntimeError(f"Missing {len(failed)} dates, saved ranges can be resumed")


def install(original, staging):
    if original.resolve() == staging.resolve():
        raise ValueError("Separate completed and staging directories are required for installation")
    installed = matched = 0
    for record_file in sorted((staging / "selected").glob("*.json")):
        record = json.loads(record_file.read_text())
        day = date.fromisoformat(record["date"]).strftime("%Y%m%d")
        zip_name = Path(record["url"]).name
        if record_file.name != day + ".json" or record["storage"] != "selected":
            raise ValueError("Invalid staged radar source receipt")
        volume = Path("selected") / zip_name
        features = Path("days") / (day + ".npz")
        receipt = Path("selected") / record_file.name
        if (file_hash(staging / volume) != record["sha256"]
                or file_hash(staging / features) != record["extracted_sha256"]):
            raise ValueError(f"Staged radar download differs for {day}")
        complete_zip = original / "original" / zip_name
        if (original / receipt).is_file() or complete_zip.is_file():
            if (original / receipt).is_file():
                previous = json.loads((original / receipt).read_text())
                if previous["source_member_sha256"] != record["source_member_sha256"]:
                    raise ValueError(f"Official scan bytes differ between transport paths on {day}")
            if (original / features).is_file():
                with np.load(original / features) as existing, np.load(staging / features) as recovered:
                    for name in ("stop", "member", "echo"):
                        np.testing.assert_array_equal(existing[name], recovered[name])
            matched += 1
            continue
        # Publish the verified receipt last, so a retry can finish a partially installed day.
        for relative in (volume, features, receipt):
            dest = original / relative
            dest.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=dest.parent) as temp:
                tmp = Path(temp) / dest.name
                try:
                    os.link(staging / relative, tmp)
                except OSError:
                    shutil.copyfile(staging / relative, tmp)
                tmp.replace(dest)
        installed += 1
    print(f"{installed} verified radar days installed, {matched} duplicates checked", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Existing NCI catalog and completed native days")
    parser.add_argument("--staging", type=Path, required=True, help="Separate directory for resumed ranges and native days")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--install-only", action="store_true", help="Install completed days after other download writers finish")
    parser.add_argument("--end", type=date.fromisoformat, default=date.max)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--concurrent-days", type=int, default=2)
    a = parser.parse_args()
    if a.install_only:
        install(a.archive, a.staging)
    elif a.start is None or a.start > a.end:
        parser.error("Supply a start date on or before the end of the requested range")
    else:
        collect(a.archive, a.staging, a.start, a.end, a.workers, a.concurrent_days)
