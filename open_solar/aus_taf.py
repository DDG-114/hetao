"""Archive and query Canberra Airport's as-issued aerodrome forecasts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

UTC = timezone.utc
YSCB = (-35.3106, 149.1970)
CLOUD = {"FEW": .1875, "SCT": .4375, "BKN": .75, "OVC": 1., "VV": 1.}
BASE_FIELDS = ("cloud_5000ft", "cloud_reported", "ceiling_kft", "cavok", "wind_e", "wind_n",
               "wind_speed_kt", "visibility_km", "rain", "fog", "thunder")
FIELDS = BASE_FIELDS + ("change_cloud_5000ft", "change_cloud_reported", "change_probability",
                        "change_rain_probability", "hours_since_issue", "hours_left_valid")
SOURCE = "https://www.ogimet.com/cgi-bin/gettafor"
HEADER = re.compile(r"^(?:TAF(?:\s+(AMD|COR))?\s+)?YSCB(?:\s+(\d{6})Z)?\s+(.*)$")
VALID = re.compile(r"^(\d{4})/(\d{4})\s+(.*)$")
GROUP = re.compile(r"(?<!\S)(FM\s*(\d{6})|"
                   r"(PROB(?:30|40)(?:\s+(?:TEMPO|INTER))?|TEMPO|INTER|BECMG)\s+(\d{4})/(\d{4}))(?=\s|$)")
DECODED_FIELDS = ("cloud_5000ft", "cloud_reported", "rain")


def filehash(path):
    with Path(path).open("rb") as f:
        return sha256(f.read()).hexdigest()


def decode_clock(token, anchor, *, minute=False):
    day, hour = int(token[:2]), int(token[2:4])
    minutes = int(token[4:6]) if minute else 0
    if day < 1 or hour > (23 if minute else 24) or minutes > 59:
        raise ValueError("Invalid encoded clock")
    possible = []
    for offset in (-1, 0, 1):
        month = anchor.year * 12 + anchor.month - 1 + offset
        try:
            start = datetime(month // 12, month % 12 + 1, day, tzinfo=UTC)
        except ValueError:
            continue
        possible.append(start + timedelta(hours=hour, minutes=minutes))
    if not possible:
        raise ValueError("Invalid encoded calendar day")
    return min(possible, key=lambda t: abs(t-anchor))


def epoch(stamp):
    return int(stamp.timestamp())


def conditions(text, partial=False):
    layer = re.findall(r"(?<!\S)(FEW|SCT|BKN|OVC|VV)(\d{3}|///)(?:CB|TCU)?(?=\s|$)", text)
    clear_below_threshold = bool(re.search(r"\b(?:SKC|CLR|NSC|NCD|CAVOK)\b", text))
    cloud_present = bool(layer) or clear_below_threshold
    covered = [CLOUD[k] for k, h in layer if h == "///" or int(h) <= 50]
    amount = max((CLOUD[k] for k, _ in layer), default=0.) if cloud_present else np.nan
    low = max(covered, default=0.) if cloud_present else np.nan
    ceiling = [int(h) / 10 for k, h in layer if h != "///" and k in ("BKN", "OVC", "VV")]
    ceiling = min(ceiling, default=40.) if cloud_present else np.nan
    c = float(bool(re.search(r"\bCAVOK\b", text))) if cloud_present else np.nan
    wind = re.search(r"(?<!\S)(\d{3}|VRB)(\d{2,3})(?:G\d{2,3})?KT(?=\s|$)", text)
    e, n, speed = np.nan, np.nan, np.nan
    if wind:
        speed = int(wind[2])
        if wind[1] != "VRB":
            bearing = np.deg2rad(int(wind[1]))
            e, n = -speed * np.sin(bearing), -speed * np.cos(bearing)
    vis = re.search(r"(?<!\S)(\d{4})(?:[NSEW]{1,2})?(?=\s|$)", text)
    km = min(10., int(vis[1]) / 1000) if vis else (10. if c == 1 else np.nan)
    if vis and int(vis[1]) == 9999:
        km = 10.
    rain = bool(re.search(r"(?<!\S)[+-]?(?:FZ|SH|TS)?(?:RA|DZ|GR|GS)(?=\s|$)", text))
    fog = bool(re.search(r"(?<!\S)(?:(?:FZ|MI|BC|PR)?FG|BR)(?=\s|$)", text))
    thunder = bool(re.search(r"(?<!\S)[+-]?(?:VC)?TS(?:RA|GR|GS)?(?=\s|$)", text))
    present = rain or fog or thunder or c == 1 or bool(re.search(r"\bNSW\b", text))
    wx = (float(rain), float(fog), float(thunder)) if present or not partial else (np.nan,)*3
    return np.array([low, amount, ceiling, c, e, n, speed, km, *wx], dtype=np.float32)


def parse(archive, exact):
    body = " ".join(exact.upper().rstrip("=").split())
    head = HEADER.fullmatch(body)
    if head is None:
        raise ValueError("Bad station or missing bulletin header")
    issue = decode_clock(head[2], archive, minute=True) if head[2] else archive
    if abs((issue-archive).total_seconds()) > 2 * 86400:
        raise ValueError("Issue code cannot be tied to archive day")
    release = epoch(max(archive, issue))
    text = head[3]
    row = {"archive": epoch(archive), "issue": epoch(issue), "release": release,
           "variant": head[1] or "routine", "message_sha256": sha256(exact.encode("ascii")).hexdigest(),
           "start": -1, "end": -1, "base": [], "change": []}
    valid = VALID.fullmatch(text)
    if text in {"NIL", "CNL"} or valid and valid[3] in {"NIL", "CNL"}:
        return {**row, "status": text if valid is None else valid[3]}
    if valid is None or head[2] is None:
        raise ValueError("Bad source validity group")
    start = decode_clock(valid[1], issue)
    end = decode_clock(valid[2], start)
    if not start < end <= start + timedelta(hours=36):
        raise ValueError("TAF validity must be positive and within 36 hours")
    middle = re.split(r"\bRMK\b", valid[3], maxsplit=1)[0].strip()
    groups = list(GROUP.finditer(middle))
    base_conditions = middle[:groups[0].start()].strip() if groups else middle
    if not base_conditions:
        raise ValueError("Missing initial conditions")
    base = [(epoch(start), False, conditions(base_conditions))]
    change = []
    bad_group = 0
    for i, g in enumerate(groups):
        stop = groups[i+1].start() if i+1<len(groups) else len(middle)
        kind = g[3]
        text = middle[g.end():stop].strip()
        if kind is None:
            point = decode_clock(g[2], start, minute=True)
            if start <= point < end:
                base.append((epoch(point), False, conditions(text)))
            else:
                bad_group += 1
            continue
        begin = decode_clock(g[4], start)
        finish = decode_clock(g[5], begin)
        if not begin < finish or begin >= end or finish <= start:
            bad_group += 1
            continue
        fields = conditions(text, partial=True)
        if kind == "BECMG" and finish < end:
            base.append((epoch(finish), True, fields))
        weight = .3 if kind.startswith("PROB30") else .4 if kind.startswith("PROB40") else .5
        features = fields[[BASE_FIELDS.index(k) for k in DECODED_FIELDS]]
        change.append((epoch(max(begin,start)), epoch(min(finish,end)), weight, features))
    ordering = {}
    for when, carry, vector in sorted(base, key=lambda x: x[0]):
        if carry and ordering:
            vector = np.where(np.isfinite(vector), vector, tuple(ordering.values())[-1])
        ordering[when] = vector
    if not np.isfinite(ordering[epoch(start)][:2]).all():
        row["initial_cloud_missing"] = True
    return {**row, "status": "usable", "start": epoch(start), "end": epoch(end),
            "bad_group": bad_group, "base": list(ordering.items()), "change": change}


def rows(source):
    with source.open(encoding="ascii", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != ["ESTACION", "ANO", "MES", "DIA", "HORA", "MINUTO", "PARTE"]:
            raise ValueError("Only the canonical raw bulletin response is accepted")
        for line, record in enumerate(reader, 2):
            if len(record) != 7 or record[0] != "YSCB":
                raise ValueError(f"Invalid source response at line {line}")
            archive = datetime(*(int(s) for s in record[1:6]),tzinfo=UTC)
            try:
                result = parse(archive, record[6])
            except ValueError as exc:
                result = {"archive": epoch(archive), "issue": -1, "release": epoch(archive), "variant": "unknown",
                          "status": "unparsed", "error": str(exc), "start": -1, "end": -1, "base": [], "change": [],
                          "message_sha256": sha256(record[6].encode("ascii")).hexdigest()}
            yield {"row": line, **result}


def seal(source, output):
    all_rows = list(rows(source))
    by_release = defaultdict(dict)
    for row in all_rows:
        by_release[row["release"]][row["message_sha256"]] = row
    base_offsets = [0]
    changes_offsets = [0]
    base_time, base_weather, change_values, change_time, selected = [], [], [], [], []
    counts = Counter()
    for stamp, matching in sorted(by_release.items()):
        objects = list(matching.values())
        if len(objects) > 1:
            chosen = {**objects[-1], "status": "conflict", "start": -1, "end": -1, "base": [], "change": []}
        else:
            chosen = objects[0]
        counts[chosen["status"]] += 1
        selected.append(chosen)
        for when, values in chosen["base"]:
            base_time.append(when)
            base_weather.append(values)
        for lo, hi, probability, values in chosen["change"]:
            change_time.append((lo, hi))
            change_values.append([probability, *values])
        base_offsets.append(len(base_time))
        changes_offsets.append(len(change_time))
    output.mkdir(parents=True, exist_ok=True)
    npz = output/"canberra_taf.npz"
    np.savez_compressed(npz, station="YSCB", location=YSCB, fields=FIELDS,
                        release=[v["release"] for v in selected], start=[v["start"] for v in selected],
                        end=[v["end"] for v in selected], source_rows=[v["row"] for v in selected],
                        issued=[v["issue"] for v in selected], archive=[v["archive"] for v in selected],
                        hashes=[v["message_sha256"] for v in selected], base_offsets=np.array(base_offsets),
                        base_time=np.array(base_time), base_weather=np.array(base_weather, dtype=np.float32),
                        change_offsets=np.array(changes_offsets), change_time=np.array(change_time),
                        change_weather=np.array(change_values, dtype=np.float32))
    ledger = output/"taf_source_rows.jsonl"
    with ledger.open("w") as f:
        for row in all_rows:
            lean = {k:v for k,v in row.items() if k not in ("base", "change")}
            lean["base_groups"], lean["change_groups"] = len(row["base"]), len(row["change"])
            f.write(json.dumps(lean, separators=(",",":")) + "\n")
    discrep = [r for r in all_rows if r["issue"] != r["archive"] and r["issue"]>=0]
    def iso(value):
        return datetime.fromtimestamp(value, UTC).isoformat()
    summary = {
        "raw_source": SOURCE, "request": {"icao":"YSCB","begin":"201203260000","end":"201406302359","lang":"eng","header":"yes"},
        "raw_file":source.name,"raw_sha256":filehash(source),"raw_bytes":source.stat().st_size,
        "npz_sha256":filehash(npz), "ledger_sha256":filehash(ledger), "parser_sha256":filehash(__file__),
        "records":len(all_rows), "records_by_status":dict(Counter(r["status"] for r in all_rows)),
        "unique_release_records":len(selected), "release_selected_by_status":dict(counts),
        "source_days":len({r["archive"]//86400 for r in all_rows}),
        "earliest_archive":iso(min(r["archive"] for r in all_rows)), "latest_archive":iso(max(r["archive"] for r in all_rows)),
        "coordinate": {"latitude":YSCB[0],"longitude":YSCB[1],"authority":"Australian Bureau of Meteorology site 070351"},
        "clock_difference": {"mismatched_labels":len(discrep),
            "archive_earlier":sum(v["issue"]>v["archive"] for v in discrep),
            "archive_later":sum(v["issue"]<v["archive"] for v in discrep),
            "largest_archive_early_minutes":max((v["issue"]-v["archive"])/60 for v in discrep),
            "largest_archive_late_minutes":max((max(0,v["archive"]-v["issue"])/60 for v in discrep), default=0)},
        "clock_rule":"max(raw TAF DDHHMMZ in UTC, CSV UTC), then 60-minute availability; 180-minute sensitivity",
        "clock_limit":"The original repository has no independent receipt timestamp. The two target-lag buffers are assumptions.",
        "unknown_group_times":sum(r.get("bad_group",0) for r in all_rows),
        "initial_cloud_missing":sum(r.get("initial_cloud_missing",False) for r in all_rows),
        "forecast_fields":FIELDS,
        "eligibility":"A single version must cover the whole scored hour. A latest NIL, CNL, unresolved or conflicting version blocks older versions. An overlapping old version may cover time before a newer report valid-from.",
        "source_rows_hash_exact_policy":"SHA256 of raw message cell encoded in ASCII, including original terminator and internal whitespace",
    }
    (output/"source.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


class CanberraTAF:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["station"]) != "YSCB" or tuple(archive["fields"]) != FIELDS:
                raise ValueError("Invalid Canberra Weather forecast cache")
            self.data = {k: archive[k] for k in archive}
        if np.any(np.diff(self.data["release"])<=0):
            raise ValueError("Forecast clock index must be strictly chronological")

    def lookup(self, issue, target_start, target_end, delay_minutes=60):
        issue = np.asarray(issue,dtype=np.int64)
        target_start = np.asarray(target_start,dtype=np.int64)
        target_end = np.asarray(target_end,dtype=np.int64)
        if delay_minutes < 1 or np.any(target_start<issue) or np.any(target_end<=target_start):
            raise ValueError("Invalid evaluation windows or clock buffer")
        cut = issue-delay_minutes*60
        a = self.data
        idx = np.searchsorted(a["release"], cut, side="right")-1
        def eligible(rows):
            safe = rows.clip(0)
            return (rows>=0)&(a["start"][safe]>=0)&(a["start"][safe]<=target_start)&(a["end"][safe]>=target_end)
        valid = eligible(idx)
        earlier = (idx>=1)&(a["start"][idx.clip(0)] > target_start) & ~valid
        while earlier.any():
            idx[earlier] -= 1
            candidate = eligible(idx)
            valid |= earlier & candidate
            earlier &= (idx>=1)&(a["start"][idx.clip(0)]>target_start)&~valid
        vals = np.full((len(issue),len(FIELDS)), np.nan, dtype=np.float32)
        chosen = np.full(len(issue),-1,dtype=np.int64)
        midpoint = target_start+(target_end-target_start)//2
        nbase = len(BASE_FIELDS)
        for row in np.unique(idx[valid]):
            dest = np.flatnonzero(valid & (idx==row))
            left,right = a["base_offsets"][row:row+2]
            effective = np.searchsorted(a["base_time"][left:right], midpoint[dest], side="right")-1
            if left == right or (effective<0).any():
                raise ValueError("Unexpected source condition window")
            vals[dest,:nbase]=a["base_weather"][left+effective]
            vals[dest,nbase:nbase+4]=0
            c0,c1 = a["change_offsets"][row:row+2]
            for ci in range(c0,c1):
                start,end = a["change_time"][ci]
                affected = dest[(midpoint[dest]>=start)&(midpoint[dest]<end)]
                w, low, high, rain = a["change_weather"][ci]
                candidate = np.nan_to_num([low,high,w,rain*w], nan=0.)
                vals[affected,nbase:nbase+4]=np.maximum(vals[affected,nbase:nbase+4],candidate)
            vals[dest,-2]=(issue[dest]-a["issued"][row])/3600.
            vals[dest,-1]=(a["end"][row]-midpoint[dest])/3600.
            chosen[dest]=row
        ids=chosen.clip(0)
        if np.any(valid & ((a["release"][ids]>cut)|(a["issued"][ids]>cut)|(a["start"][ids]>target_start)|(a["end"][ids]<target_end))):
            raise ValueError("TAF information clock or valid period leaked")
        clocks={k:np.where(valid,a[k][ids],-1) for k in ("release","issued","start","end","source_rows")}
        return vals,clocks


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    print(json.dumps(seal(args.source,args.output),indent=2))
