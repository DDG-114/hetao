"""Compare the public VIS crop with independent calibration of three CEReS native acquisitions."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re
import tarfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import pearsonr, spearmanr

from open_solar.mtsat_visible import LAT, LON, crop_visible
from open_solar.run import file_hash, save_json
from open_solar.satellite import HOST, ROOT


START = datetime(1858, 11, 17, tzinfo=timezone.utc)
STAMPS = ("201204190032", "201304010032", "201403150032")
NATIVE_GRID_SIZE = 12000
NATIVE_NORTH_CENTER = 59.995
NATIVE_WEST_CENTER = 85.005
NATIVE_STEP = 0.01
STATIONS = (
    (-35-16/60-30/3600, 149+6/60+49/3600),
    (-35-23/60-32/3600, 149+4/60+1/3600),
    (-35-32/60, 149+9/60),
)


def source_file(path, stamp, top, bottom, left, right):
    tables, clocks, segments = [], [], []
    counts = None
    with tarfile.open(path, "r:bz2") as archive:
        for member in archive:
            name = Path(member.name).name
            if name == f"IMG_DK01VIS_{stamp}.geoss":
                if member.size != NATIVE_GRID_SIZE**2*2:
                    raise ValueError("Incorrect CEReS full-disk 16-bit raster length")
                file = archive.extractfile(member)
                file.seek(top*NATIVE_GRID_SIZE*2)
                raw = file.read((bottom-top)*NATIVE_GRID_SIZE*2)
                counts = np.frombuffer(raw, dtype=">u2").reshape(-1, NATIVE_GRID_SIZE)[:, left:right].copy()
            elif (segment := re.fullmatch(rf"hdr_vis_{stamp}_(\d{{3}})\.txt", name)) is not None:
                contents = archive.extractfile(member).read().decode("ascii")
                if any(key not in contents for key in ("GEOS(145.00)", "_NAME:=VISIBLE", "_UNIT:=ALBEDO(%)")):
                    raise ValueError("Missing MTSAT-2 VIS navigation, source name, or units")
                segments.append(int(segment[1]))
                tables.append(re.findall(r"^(\d+):=(-?\d+\.\d+)$", contents, re.M))
                clocks.extend(float(v) for v in re.findall(r"TIME:=(\d+\.\d+)", contents))
    if counts is None or sorted(segments) != list(range(1, 11)) or len(clocks) != 560 or any(t != tables[0] for t in tables):
        raise ValueError("Expected ten matching source segments and their line clocks")
    lookup = np.asarray(tables[0], dtype=float)
    if not np.array_equal(lookup, [[0, -0.1], [1023, 100.0], [65535, 100.0]]) or not np.all((counts <= 1023) | (counts == 65535)):
        raise ValueError("Invalid MTSAT-2 VIS native sample calibration or byte order")
    start, end = [START + timedelta(days=stamp) for stamp in (min(clocks), max(clocks))]
    nominal = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    if not nominal-timedelta(minutes=2) <= start <= nominal <= end <= nominal+timedelta(minutes=40):
        raise ValueError("The native full-disk scan does not match the displayed time")
    return counts, lookup[:2], start, end, len(clocks)


def check_axes(jpg):
    with Image.open(jpg) as visual:
        image = np.asarray(visual)
    if any(np.mean(image[300:3550, col].max(axis=1) < 20) < .9 for col in (606, 1787, 2968)):
        raise ValueError("Unexpected visible longitudes on the annotated raster")
    if any(np.mean(image[row, 450:3400].max(axis=1) < 20) < .9 for row in (2827, 3270)):
        raise ValueError("Unexpected visible latitudes on the annotated raster")


def production_crop(raw_jpeg, stamp, archived):
    calculated = crop_visible(raw_jpeg)
    if archived is None:
        return calculated
    nominal = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    path = archived/(nominal.date().isoformat()+".npz")
    with np.load(path, allow_pickle=False) as data:
        rows = np.flatnonzero(data["scan"] == int(nominal.timestamp()))
        if len(rows) != 1:
            raise ValueError("Expected one exact original scene in the production archive")
        k = rows[0]
        if data["sha256"][k] != sha256(raw_jpeg).hexdigest() or int(data["lengths"][k]) != len(raw_jpeg):
            raise ValueError("Production archive uses a different original JPEG")
        saved = data["image"][k]
    if saved.dtype != np.uint8 or saved.shape != calculated.shape:
        raise ValueError("Production archive has an unexpected compact crop grid")
    return saved


def compare(folder, stamp, receipt, export, archived):
    source = folder/f"{stamp}.vis.tar.bz2"
    jpg = folder/f"MTSAT2-145E-{stamp}UTC-VIS.jpg"
    for path in (source, jpg):
        if receipt and path.stat().st_size != receipt[stamp][path.name]["size"]:
            raise ValueError("Native acquisition or JPEG has wrong FTP transfer size")
    raw_jpeg = jpg.read_bytes()
    projected = production_crop(raw_jpeg, stamp, archived)
    check_axes(jpg)
    y = (NATIVE_NORTH_CENTER-LAT)/NATIVE_STEP
    x = (LON-NATIVE_WEST_CENTER)/NATIVE_STEP
    top, bottom = int(y.min())-32, int(y.max())+33
    left, right = int(x.min())-32, int(x.max())+33
    counts, lookup, first, last, clock_count = source_file(source, stamp, top, bottom, left, right)
    good = counts <= 1023
    albedo = np.where(good, np.interp(counts, lookup[:, 0], lookup[:, 1]), 0)
    filter_sigma = 6.8
    transformed = np.maximum(albedo, 0)**0.3
    smoothed = [
        gaussian_filter(arr, filter_sigma) / np.maximum(gaussian_filter(good.astype(float), filter_sigma), 1e-8)
        for arr in (albedo, transformed)
    ]
    yy, xx = np.meshgrid(y-top, x-left, indexing="ij")
    observed = map_coordinates(good.astype(float), [yy, xx], order=1) > .995
    valid = observed & (projected != 255)
    grayscale = projected[valid].astype(float)
    native_albedo, gamma_albedo = [map_coordinates(arr, [yy, xx], order=1) for arr in smoothed]
    physical = native_albedo[valid]
    ranks = float(spearmanr(physical, grayscale).statistic)
    linear = float(pearsonr(physical, grayscale).statistic)
    nonlinear = float(pearsonr(gamma_albedo[valid], grayscale).statistic)
    if valid.mean() < .95 or ranks < .93 or linear < .88:
        raise ValueError("The shipped visible crop failed the calibrated native regional cross-check")
    stations = []
    for latitude, longitude in STATIONS:
        row, col = [int(round(v)) for v in (
            (NATIVE_NORTH_CENTER-latitude)/NATIVE_STEP-top, (longitude-NATIVE_WEST_CENTER)/NATIVE_STEP-left
        )]
        i, j = int(np.argmin(abs(LAT-latitude))), int(np.argmin(abs(LON-longitude)))
        if not good[row, col] or not valid[i, j]:
            raise ValueError("Missing visible validation at an exact GEFCom station")
        stations.append({"latitude": latitude, "longitude": longitude, "native_count": int(counts[row, col]),
                         "native_albedo_percent": float(albedo[row, col]), "crop_albedo_percent": float(native_albedo[i, j]),
                         "crop_visible_brightness": int(projected[i, j])})
    if export is not None:
        export.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(export/(stamp+".npz"), brightness=projected, native_smoothed_albedo=native_albedo, lat=LAT, lon=LON, valid=valid)
    native_directory = ROOT.removesuffix("/quicklooks")
    return {"stamp":stamp,"observed_first_line_utc":first.isoformat(),"observed_last_line_utc":last.isoformat(),
            "scan_clock_samples":clock_count,"source_segments":10,"raw_size_bytes":source.stat().st_size,
            "raw_url":f"ftp://{HOST}/{native_directory}/{stamp[:6]}/{source.name}","raw_sha256":file_hash(source),
            "display_size_bytes":len(raw_jpeg),"display_url":f"ftp://{HOST}/{ROOT}/{stamp[:6]}/{jpg.name}",
            "display_sha256":sha256(raw_jpeg).hexdigest(),"crop_grid_shape":list(projected.shape),
            "crop_values_sha256":sha256(projected.tobytes(order="C")).hexdigest(),"valid_crop_cells":int(valid.sum()),
            "native_calibrated_grid_centres":[NATIVE_NORTH_CENTER,NATIVE_WEST_CENTER],"native_resolution_degrees":NATIVE_STEP,
            "native_albedo_endpoints":[[0,-0.1],[1023,100]],"native_missing_code":65535,
            "linear_pearson":linear,"monotonic_spearman":ranks,"empirical_albedo_power_0_3_pearson":nonlinear,"stations":stations}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--transfer-receipt", type=Path)
    p.add_argument("--compact-samples", type=Path)
    p.add_argument("--crop-archives", type=Path, help="Existing daily archive produced by the designated crop runtime")
    p.add_argument("stamps", nargs="*", default=STAMPS)
    args = p.parse_args()
    ftp_stats = json.loads(args.transfer_receipt.read_text()) if args.transfer_receipt else None
    results = []
    for stamp in args.stamps:
        row = compare(args.folder, stamp, ftp_stats, args.compact_samples, args.crop_archives)
        results.append(row)
        print(stamp, row["valid_crop_cells"], row["monotonic_spearman"], row["empirical_albedo_power_0_3_pearson"], flush=True)
    save_json(args.output, {"band":"VIS", "samples":results, "display_dimensions":[3731,3992],
                            "crop_function_sha256":sha256(inspect.getsource(crop_visible).encode()).hexdigest(),
                            "checked_compact_archive":args.crop_archives is not None})
