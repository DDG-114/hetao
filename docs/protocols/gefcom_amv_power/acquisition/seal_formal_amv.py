"""Seal the predeclared official-date weather input and list transport/validation gaps."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
from io import StringIO
import csv
import gzip
import json
import time
from acquire_amv import B_DATES, REGISTRATION, ROOT
from aggregate_amv import ROW_FIELDS, csv_bytes, publish

EXPECTED=tuple(sorted(B_DATES))


def attempt():
    acquisition=ROOT/'acquisition.json'
    aggregate=ROOT/'features_receipt.json'
    if not acquisition.is_file() or not aggregate.is_file():
        return False
    network=json.loads(acquisition.read_bytes())
    manifest=json.loads(aggregate.read_bytes())
    if not manifest['acquisition_sealed']:
        return False
    registration_sha=sha256((ROOT/'registration.json').read_bytes()).hexdigest()
    if registration_sha!=network['registration_sha256'] or registration_sha!=manifest['registration_sha256']:
        raise ValueError('Formal acquisition/decoder/registration identity mismatch')
    exact_sources={x['date']:x for x in network['cycles'] if x['date'] in EXPECTED}
    if set(exact_sources)!=set(EXPECTED):
        raise ValueError('Terminal acquisition does not enumerate all registered official dates')
    available={x['date']:x for x in manifest['complete_cycles'] if x['date'] in EXPECTED}
    failures={x['date']:x['error'] for x in manifest['failed_cycles'] if x['date'] in EXPECTED}
    failures.update({day:src['error'] for day,src in exact_sources.items() if 'error' in src})
    if set(available).intersection(failures) or (set(available)|set(failures))!=set(EXPECTED):
        raise ValueError('Formal date membership does not agree with terminal source and decoder statuses')
    current=(ROOT/'amv_winds.csv.gz').read_bytes()
    if sha256(current).hexdigest()!=manifest['sha256']['amv_winds.csv.gz']:
        return False
    source=csv.DictReader(StringIO(gzip.decompress(current).decode()))
    if tuple(source.fieldnames)!=ROW_FIELDS:
        raise ValueError('Unified output changed signed wind columns')
    rows=[]
    counts=Counter()
    for row in source:
        cycle=datetime.fromisoformat(row['cycle_utc'])
        day=cycle.strftime('%Y%m%d')
        if day not in EXPECTED:
            continue
        if day not in available or cycle.hour!=12:
            raise ValueError(f'Unexpected source in official rows: {day}')
        issue=cycle.replace(hour=23)
        assert datetime.fromisoformat(row['available_7h_utc'])<=issue<datetime.fromisoformat(row['available_12h_utc'])
        counts[day]+=1
        rows.append(row)
    proof=[]
    for day,item in sorted(available.items()):
        native=exact_sources[day]
        if counts[day]!=item['accepted_wind_rows'] or item['native_messages_sha256']!=native['original_messages_sha256']:
            raise ValueError(f'Official date count or native SHA mismatch: {day}')
        proof.append({'date':day,'stage':native['stage'],'accepted_winds':counts[day],'archive_url':native['archive_url'],
                     'original_messages_sha256':native['original_messages_sha256'],
                     'original_span_sha256':native['original_span_sha256'],'original_prefix_sha256':native['original_prefix_sha256'],
                     'native_receipt_sha256':sha256((ROOT/'cycles'/day/'receipt.json').read_bytes()).hexdigest()})
    body=gzip.compress(csv_bytes(rows,ROW_FIELDS),mtime=0)
    raw_sha=publish('formal_amv_winds.csv.gz',body)
    obj={'registration_sha256':registration_sha,'terminal_acquisition_sha256':sha256(acquisition.read_bytes()).hexdigest(),
         'cohort':'B formal April 2013 to June 2014','requested_dates':list(EXPECTED),
         'available_dates':sorted(available),'fallback_only':{d:failures[d] for d in sorted(failures)},
         'valid_native_zero_wind_dates':[d for d in sorted(available) if counts[d]==0],
         'accepted_wind_rows':len(rows),'wind_artifact':'formal_amv_winds.csv.gz','wind_artifact_sha256':raw_sha,
         'source_proof':proof,'power_outputs_read':False,
         'issue_clock':'Same-UTC-date 23:00 uses the +7h scenario only; +12h lands on next UTC date.'}
    receipt_sha=publish('formal_receipt.json',(json.dumps(obj,indent=2)+'\n').encode())
    print('formal_sealed',len(available),'fallback',len(failures),'winds',len(rows),raw_sha,receipt_sha,flush=True)
    return True


if __name__=='__main__':
    until=time.monotonic()+640
    while time.monotonic()<until:
        if attempt():
            break
        time.sleep(3)
    else:
        raise TimeoutError('Terminal official-month source/decoder did not seal within follow window')
