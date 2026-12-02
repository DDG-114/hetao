"""Collect selected daylight MTSAT-2 VIS displays on the Canberra grid."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from ftplib import error_perm
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from .data import sun_position
from .run import file_hash, save_json
from .satellite import HOST, ROOT, retrieve

LAT = np.arange(-32., -38.501, -.075)
LON = np.arange(144.5, 153.501, .075)
UTC_HOURS = (0, 2, 5, 21, 23)
FORMAT = 'MTSAT2-145E-{stamp}UTC-VIS.jpg'


def crop_visible(raw):
    # Axes on this VIS layout were checked against the calibrated native full disk.
    x = 163.125 + (LON - 85.) * 29.525
    y = 169. + (60. - LAT) * (443. / 15.)
    left, right = int(x.min()) - 8, int(x.max()) + 9
    top, bottom = int(y.min()) - 8, int(y.max()) + 9
    with Image.open(BytesIO(raw)) as image:
        if image.size != (3731, 3992) or image.format != 'JPEG' or not raw.endswith(b'\xff\xd9'):
            raise ValueError(f'Unexpected MTSAT-2 VIS display {image.size}')
        rgb = np.asarray(image.crop((left, top, right, bottom)).convert('RGB'), dtype=np.int16)
    rows, cols = np.mgrid[top:bottom, left:right]
    keep = (rgb.max(axis=2) - rgb.min(axis=2)) < 14
    for line in (606, 1196.5, 1787, 2377.5, 2968, 3558.5):
        keep &= np.abs(cols - line) > 2
    for line in np.arange(169, 3714.01, 443):
        keep &= np.abs(rows - line) > 2
    smoothing = gaussian_filter(keep.astype(np.float32), 2.)
    projected = gaussian_filter(np.where(keep, rgb[:, :, 0], 0).astype(np.float32), 2.)
    coordinates = np.meshgrid(y - top, x - left, indexing='ij')
    support = map_coordinates(smoothing, coordinates, order=1)
    grey = map_coordinates(projected, coordinates, order=1) / np.maximum(support, 1e-6)
    return np.where(support > .12, np.rint(np.clip(grey, 0, 255) * (254. / 255.)), 255).astype(np.uint8)


def read_scene(stamp):
    utc = datetime.fromtimestamp(int(stamp), timezone.utc)
    remote = f'{ROOT}/{utc:%Y%m}/' + FORMAT.format(stamp=utc.strftime('%Y%m%d%H%M'))

    def download(ftp):
        buffer = BytesIO()
        try:
            ftp.retrbinary('RETR ' + remote, buffer.write, blocksize=262144)
        except error_perm as error:
            if str(error).startswith('550'):
                return None
            raise
        return buffer.getvalue()

    raw = retrieve(download)
    if raw is None:
        return np.full((len(LAT), len(LON)), 255, dtype=np.uint8), '', 0
    return crop_visible(raw), sha256(raw).hexdigest(), len(raw)


def collect_day(job):
    path, stamps = job
    if path.is_file():
        with np.load(path, allow_pickle=False) as previous:
            if np.array_equal(stamps, previous['scan']):
                return path
        raise ValueError(f'Existing VIS day has different scan times: {path.name}')
    results = [read_scene(stamp) for stamp in stamps]
    frames, hashes, lengths = zip(*results)
    partial = path.with_suffix('.part.npz')
    np.savez_compressed(partial, scan=stamps, image=np.stack(frames),
                        sha256=np.asarray(hashes), lengths=np.asarray(lengths, dtype=np.int64))
    partial.replace(path)
    return path


def collect(reference, output, start, end, jobs, hours=UTC_HOURS, previous=None):
    with np.load(reference, allow_pickle=False) as data:
        scans = data['scan']
    clocks = pd.to_datetime(scans, unit='s', utc=True)
    date_strings = clocks.strftime('%Y-%m-%d')
    planned = ((date_strings >= start.isoformat()) & (date_strings <= end.isoformat())
               & clocks.hour.isin(hours) & (sun_position(clocks, 0, -35.39, 149.10)[2] >= .08))
    image = np.full((len(scans), len(LAT), len(LON)), 255, dtype=np.uint8)
    known_hashes = np.full(len(scans), '', dtype='U64')
    known_lengths = np.zeros(len(scans), dtype=np.int64)
    if previous is not None:
        with np.load(previous, allow_pickle=False) as seed:
            if (str(seed["band"]) != "VIS" or not np.array_equal(seed["scan"], scans)
                    or not np.array_equal(seed["lat"], LAT) or not np.array_equal(seed["lon"], LON)):
                raise ValueError("The earlier VIS archive has a different band, time axis or grid")
            carried = planned & (seed["lengths"] > 0)
            image[carried], known_hashes[carried], known_lengths[carried] = (
                seed["image"][carried], seed["sha256"][carried], seed["lengths"][carried])
    initial_count = int((known_lengths > 0).sum())
    initial_bytes = int(known_lengths.sum())
    requested = planned & (known_lengths == 0)
    days = output / 'days'
    days.mkdir(parents=True, exist_ok=True)
    daily = [(days/(stamp + '.npz'), scans[requested & (date_strings == stamp)])
             for stamp in sorted(set(date_strings[requested]))]
    if not daily and initial_count == 0:
        raise ValueError('No complete daylight IR1 scan times in the requested period')
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for index, cache in enumerate(pool.map(collect_day, daily), 1):
            with np.load(cache, allow_pickle=False) as values:
                rows = np.searchsorted(scans, values['scan'])
                image[rows], known_hashes[rows], known_lengths[rows] = (
                    values['image'], values['sha256'], values['lengths'])
            if index % 25 == 0 or index == len(daily):
                print(index, len(daily), int((known_lengths > 0).sum()), flush=True)
    valid = known_lengths > 0
    if not valid.any() or np.any(valid & (image.reshape(len(scans), -1).min(axis=1) == 255)):
        raise ValueError('The selected record set has missing grid values in whole returned scenes')
    out = output/'canberra_visible.npz'
    partial = out.with_suffix('.part.npz')
    np.savez_compressed(partial, scan=scans, image=image, sha256=known_hashes, lengths=known_lengths,
                        lat=LAT, lon=LON, band='VIS')
    partial.replace(out)
    save_json(output/'source.json', {
        'band': 'VIS', 'sha256': file_hash(out), 'ir1_reference_sha256': file_hash(reference),
        'source': f'ftp://{HOST}/{ROOT}', 'first_requested_date': str(start), 'last_requested_date': str(end),
        'planned_daylight_scans': int(planned.sum()), 'matching_scans': int(valid.sum()),
        'missing_planned_scans': clocks[planned & ~valid].astype(str).tolist(),
        'full_disk_utc_hours': list(hours), 'min_sine_solar_elevation': .08,
        'display_pixels': [3731, 3992], 'spatial_grid_degrees': .075,
        'values': 'visible display brightness on the documented 8-bit scale',
        'downloaded_bytes': int(known_lengths.sum()),
        'additional_downloaded_bytes': int(known_lengths.sum()) - initial_bytes,
        'carried_scans': initial_count,
        'previous_archive_sha256': file_hash(previous) if previous else None,
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start', type=date.fromisoformat, default='2012-03-30')
    parser.add_argument('--end', type=date.fromisoformat, default='2014-06-30')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--utc-hours', type=int, choices=range(24), nargs='+', default=UTC_HOURS)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    if args.jobs < 1 or args.start > args.end:
        parser.error('Choose a positive reader count and chronological dates')
    collect(args.reference, args.output, args.start, args.end, args.jobs,
            tuple(sorted(set(args.utc_hours))), args.previous)
