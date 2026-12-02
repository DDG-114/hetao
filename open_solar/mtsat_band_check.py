"""Check the calibrated IR4 display against raw CEReS gridded data and original scan clocks."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import tarfile

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from open_solar.run import file_hash, save_json
from open_solar.satellite import HOST, crop, retrieve
from .mtsat_band import LAT, LON


def fetch(remote, dest):
    if not dest.is_file():
        temp = dest.with_suffix(".part")
        def receive(ftp):
            with temp.open("wb") as out:
                ftp.retrbinary("RETR "+remote,out.write,blocksize=256*1024)
        retrieve(receive)
        temp.replace(dest)


def check(folder, cache, stamp):
    month = stamp[:6]
    root = "pub/MTSAT-2/gridded_V2.0"
    raw = folder/(stamp+".ir.tar.bz2")
    jpg = "MTSAT2-145E-"+stamp+"UTC-IR4.jpg"
    display = cache/"images"/month/jpg
    if not display.is_file():
        display = folder/jpg
        fetch(f"{root}/quicklooks/{month}/{jpg}",display)
    fetch(f"{root}/{month}/{raw.name}",raw)
    segments, times, image = [], [], None
    with tarfile.open(raw,"r|bz2") as archive:
        for item in archive:
            name = Path(item.name).name
            if name == f"IMG_DK01IR4_{stamp}.geoss":
                image = np.frombuffer(archive.extractfile(item).read(),dtype=">u2").reshape(3000,3000)
            elif name.startswith("hdr_ir4_") and name.endswith(".txt"):
                header = archive.extractfile(item).read().decode("ascii")
                if "_UNIT:=KELVIN" not in header:
                    raise ValueError("Missing radiometric units")
                segments.append(re.findall(r"^([0-9]+):=([0-9.]+)",header,re.M))
                times.extend(float(v) for v in re.findall(r"TIME:=([0-9.]+)",header))
    if image is None or len(segments)!=10 or not segments[0] or any(s!=segments[0] for s in segments[1:]) or not times:
        raise ValueError("Missing full disk or inconsistent calibration")
    counts, kelvin = np.asarray(segments[0],dtype=float).T
    if not np.all(np.diff(counts)>0):
        raise ValueError("Nonmonotone original count table")
    # Pixel centres of the 0.04-degree equidistant CEReS map. Keep a margin for resampling.
    yy,xx = (59.98-LAT)/.04,(LON-85.02)/.04
    top,bottom = int(yy.min())-16,int(yy.max())+17
    left,right = int(xx.min())-16,int(xx.max())+17
    box = image[top:bottom,left:right]
    good = (box>=counts[0])&(box<=counts[-1])
    weight = gaussian_filter(good.astype(float),3.4)
    degrees = np.clip(np.interp(box,counts,kelvin),200,300)
    smooth = gaussian_filter(np.where(good,degrees,0.),3.4)/np.maximum(weight,1e-8)
    coords = np.meshgrid(yy-top,xx-left,indexing="ij")
    original = map_coordinates(smooth,coords,order=1)
    region = crop(display.read_bytes(), LAT, LON)
    ok = (region!=255)&(map_coordinates(weight,coords,order=1)>.95)
    from_display = 300-region[ok].astype(float)*100/254.
    difference = from_display-original[ok]
    origin = datetime(1858,11,17,tzinfo=timezone.utc)
    nominal = datetime.strptime(stamp,"%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    end = origin+timedelta(days=max(times))
    if not nominal-timedelta(minutes=5) < end < nominal+timedelta(minutes=90) or not ok.any():
        raise ValueError("Unavailable or incomplete original reference")
    return {"nominal_utc":nominal.isoformat(),"first_line_utc":(origin+timedelta(days=min(times))).isoformat(),
        "last_line_utc":end.isoformat(),"scan_records":len(times),"source":"ftp://"+HOST+"/"+root+"/"+month+"/"+raw.name,
        "raw_sha256":file_hash(raw),"display_sha256":file_hash(display),"region_cells":region.size,
        "matched_cells":int(ok.sum()),"mae_kelvin":float(np.mean(np.abs(difference))),
        "rmse_kelvin":float(np.sqrt(np.mean(difference**2))),"pearson":float(np.corrcoef(from_display,original[ok])[0,1])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    rows=[check(folder,folder,stamp) for stamp in ("201304010032","201304011232","201304012332","201401010032")]
    save_json(folder/"native_checks.json",{"band":"IR4","scope":"calibrated native CEReS temperatures and recorded end times for original full disk scans","samples":rows})
    for row in rows:
        print(row["nominal_utc"], row["last_line_utc"], row["matched_cells"], row["mae_kelvin"], row["pearson"])
