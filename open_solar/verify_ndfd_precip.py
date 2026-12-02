"""Verify native precipitation compact values, timing, and byte receipts independently."""
from datetime import datetime, time, timedelta, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import eccodes as ec
import numpy as np

CHECK_DAYS = ("2018-08-15","2018-12-01","2019-03-15")
TZ = ZoneInfo("America/Los_Angeles")
NATIVE_HEADER = re.compile(rb"\b(Y[DI][QU][A-Z]\d\d KWBN \d{6})\s*$")
FIELD_FILES = (("stanford_ndfd_precip.npz",45),("stanford_ndfd_precip_delay105.npz",105))


def digest(data):
    return sha256(data).hexdigest()


def packet(original, expected_sha):
    cursor = 0
    while (start:=original.find(b"GRIB",cursor)) >= 0:
        size = int.from_bytes(original[start+8:start+16],"big")
        end = start+size
        block = original[start:end]
        if digest(block) == expected_sha:
            header = NATIVE_HEADER.search(original[cursor:start])
            assert header and block[-4:]==b"7777"
            return header[1].decode(),block
        cursor = end
    raise ValueError("The message is absent from the proven original object")


def independent_fields(raw, record, kind, sites):
    header,body = packet(raw,record["message_sha256"])
    assert header==record["native_wmo"]
    h=ec.codes_new_from_message(body)
    try:
        assert [ec.codes_get(h,k) for k in ("discipline","parameterCategory","parameterNumber")] == [0,1,8]
        hours = 12 if kind=="pop" else 6
        assert ec.codes_get(h,"productDefinitionTemplateNumber") == (9 if kind=="pop" else 8)
        assert ec.codes_get(h,"lengthOfTimeRange") == hours
        assert ec.codes_get(h,"indicatorOfUnitForTimeRange") == 1
        if kind=="pop":
            assert ec.codes_get(h,"probabilityType") == 1
            assert ec.codes_get(h,"scaledValueOfUpperLimit")==254
            assert ec.codes_get(h,"scaleFactorOfUpperLimit")==3
        for p,target in (("data","reference_utc"),("validity","interval_end_utc")):
            src = [ec.codes_get(h,p+k) for k in ("Date","Time")]
            stamp=int(datetime.strptime(f"{src[0]:08d}{src[1]:04d}","%Y%m%d%H%M").replace(tzinfo=timezone.utc).timestamp())
            assert stamp==record[target]
        assert record["interval_start_utc"] == record["interval_end_utc"]-hours*3600
        return [float(ec.codes_grib_find_nearest(h,*sites[z])[0]["value"]) for z in sites]
    finally:
        ec.codes_release(h)


def verify(output, base):
    receipt = json.loads((output/"source.json").read_text())
    inv=(output/"inventory.json.gz").read_bytes()
    assert digest(inv)==receipt["inventory_sha256"]
    inventory={ (r["cycle"],r["grid"]):r for r in json.loads(gzip.decompress(inv)) }
    raw_checked = {}
    metadata_checked = 0
    values_checked, samples, distinct = 0, [], set()
    for filename, delay in FIELD_FILES:
        p=output/filename
        assert digest(p.read_bytes())==receipt["outputs"][filename]["sha256"]
        with np.load(p,allow_pickle=False) as z:
            a={name:z[name] for name in z.files}
        assert a["publication_safety_minutes"]==delay
        for i, cycle in enumerate(a["cycle"]):
            day = datetime.fromtimestamp(int(cycle),timezone.utc).date()
            issue = int(datetime.combine(day-timedelta(days=1),time(23,45),TZ).timestamp())
            assert issue==a["issue_utc"][i]
            for g, grid in enumerate(a["grids"]):
                inv_day=inventory[(int(cycle),str(grid))]
                for kind,result_name,period in (("pop","pop_pct",12),("qpf","qpf_mm",6)):
                    end_leads = a[kind+"_end_lead_h"]
                    assert np.array_equal(a[kind+"_start_lead_h"],end_leads-period)
                    objects={r["sha256"]:r for r in inv_day["objects"] if "sha256" in r}
                    for t, lead in enumerate(end_leads):
                        idx=(i,g,t)
                        values=a[result_name][idx]
                        v = inv_day["slots"][str(delay)][kind].get(str(lead))
                        if v is None:
                            assert np.isnan(values).all()
                            assert a[kind+"_available_utc"][idx]==-1
                            continue
                        for name in ("object_utc","wmo_utc","reference_utc","available_utc","interval_start_utc",
                                     "interval_end_utc","native_interval_h","message_sha256","object_sha256","grid_sha256"):
                            assert a[kind+"_"+name][idx]==v[name]
                        assert v["available_utc"]==max(v["object_utc"],v["wmo_utc"],v["reference_utc"])
                        assert v["available_utc"]+delay*60<=issue
                        assert v["interval_end_utc"]==int(cycle)+int(lead)*3600
                        assert v["interval_end_utc"]-v["interval_start_utc"]==period*3600
                        assert v["native_interval_h"]==period
                        obj=objects[v["object_sha256"]]
                        assert obj["object_utc"]==v["object_utc"]
                        np.testing.assert_allclose(values,np.asarray(v["values"],np.float32),rtol=0,atol=0)
                        metadata_checked+=1
                        if str(day) not in CHECK_DAYS or int(lead) not in (18,24):
                            continue
                        check_key=(obj["sha256"],v["message_sha256"])
                        if check_key in distinct:
                            continue
                        distinct.add(check_key)
                        if obj["sha256"] not in raw_checked:
                            blob=(base/"raw"/obj["url"].rsplit("/",1)[-1]).read_bytes()
                            assert len(blob)==obj["bytes"] and digest(blob)==obj["sha256"]
                            raw_checked[obj["sha256"]]=blob
                        places={z:receipt["sites"][z] for z in a["sites"]}
                        original=independent_fields(raw_checked[obj["sha256"]],v,kind,places)
                        expected=np.asarray(original,np.float32)
                        expected[(expected<0)|(expected>(100 if kind=="pop" else 1000))]=np.nan
                        np.testing.assert_allclose(expected,values,rtol=0,atol=1e-6)
                        values_checked+=len(original)
                        samples.append(dict(date=str(day),grid=str(grid),delay=delay,kind=kind,end_lead_h=int(lead),
                                            roof_value=float(values[0]),**obj))
    if not samples:
        raise ValueError("No preregistered independent pretest samples were found")
    return dict(independently_checked_original_objects=len(raw_checked),checked_native_points=values_checked,
                checked_slot_metadata=metadata_checked,archive_folder=str(output),samples=samples)


if __name__=="__main__":
    done=verify(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(done,indent=2,allow_nan=False))
