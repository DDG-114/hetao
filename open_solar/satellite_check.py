"""Check the calibrated IR1 display against raw CEReS gridded data and original scan clocks."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
import tarfile

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .run import file_hash, save_json
from .satellite import HOST, LAT, LON, crop, retrieve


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
    jpg = "MTSAT2-145E-"+stamp+"UTC-IR1.jpg"
    display = cache/"images"/month/jpg
    if not display.is_file():
        display = folder/jpg
        fetch(f"{root}/quicklooks/{month}/{jpg}",display)
    fetch(f"{root}/{month}/{raw.name}",raw)
    segments, times, image = [], [], None
    with tarfile.open(raw,"r|bz2") as archive:
        for item in archive:
            name = Path(item.name).name
            if name == f"IMG_DK01IR1_{stamp}.geoss":
                image = np.frombuffer(archive.extractfile(item).read(),dtype=">u2").reshape(3000,3000)
            elif name.startswith("hdr_ir1_") and name.endswith(".txt"):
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
    region = crop(display.read_bytes())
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


def verify_inventory(cache,folder):
    source=cache/"australia_ir1.npz"
    with np.load(source) as data:
        times,hashes,fields=data["scan"],data["hashes"],data["image"]
    if len(times)!=len(hashes) or len(times)!=len(fields) or not np.all(np.diff(times)>0):
        raise ValueError("Invalid cropped archive inventory")
    checks=0
    for i,(unix,expected) in enumerate(zip(times,hashes)):
        dt=datetime.fromtimestamp(int(unix),timezone.utc)
        file=cache/"images"/dt.strftime("%Y%m")/(f"MTSAT2-145E-{dt:%Y%m%d%H%M}UTC-IR1.jpg")
        if file_hash(file)!=str(expected):
            raise ValueError(f"Original image checksum differs: {file.name}")
        if i%379==0 or i+1==len(times):
            np.testing.assert_array_equal(crop(file.read_bytes()),fields[i])
            checks+=1
    save_json(folder/"image_integrity.json",{"images_checked":len(times),"exact_crops_recomputed":checks,
        "ir_archive_sha256":file_hash(source),"crop_sampling":"every 379th chronological image and the last image"})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--stamps",nargs="+",default=["201206010032","201207010032","201305010032"])
    p.add_argument("--verify-inventory",action="store_true",help="Check every retained JPEG against the regional archive")
    args=p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    rows=[check(args.folder,args.cache,stamp) for stamp in args.stamps]
    save_json(args.folder/"grayscale_validation.json",{"scope":"native map clipped to 200..300 K, smoothed to display resolution",
        "clock":"actual scan line times from each archived HRIT header; receiver time not logged","samples":rows})
    if args.verify_inventory:
        verify_inventory(args.cache,args.folder)
