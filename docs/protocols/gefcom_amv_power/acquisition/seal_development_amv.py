"""Seal the pre-April development weather independently of official-month progress."""
from datetime import datetime
from hashlib import sha256
from io import StringIO
import csv
import gzip
import json
import time

from acquire_amv import A_NEW, A_SIGNED, ROOT
from aggregate_amv import ROW_FIELDS, csv_bytes, publish

EXPECTED=tuple(sorted((*A_SIGNED,*A_NEW)))


def attempt():
    acquisition=ROOT/'acquisition.json'
    checkpoint=ROOT/'acquisition_checkpoint.json'
    ledger=acquisition if acquisition.is_file() else checkpoint
    if not ledger.is_file():
        return False
    sources={x['date']:x for x in json.loads(ledger.read_bytes())['cycles'] if x['date'] in EXPECTED}
    if set(sources)!=set(EXPECTED):
        return False
    features=ROOT/'features_receipt.json'
    if not features.is_file():
        return False
    record=json.loads(features.read_bytes())
    available={x['date']:x for x in record['complete_cycles'] if x['date'] in EXPECTED}
    failed={x['date']:x['error'] for x in record['failed_cycles'] if x['date'] in EXPECTED}
    for day,src in sources.items():
        if 'error' in src:
            failed[day]=src['error']
    if (set(available)|set(failed))!=set(EXPECTED):
        return False
    if set(available)&set(failed):
        raise ValueError('Development date marked accepted and fallback-only')
    current=(ROOT/'amv_winds.csv.gz').read_bytes()
    if sha256(current).hexdigest()!=record['sha256']['amv_winds.csv.gz']:
        return False
    read=csv.DictReader(StringIO(gzip.decompress(current).decode()))
    if tuple(read.fieldnames)!=ROW_FIELDS:
        raise ValueError('Unified output changed signed wind columns')
    rows=[]
    counts={key:0 for key in available}
    for row in read:
        when=datetime.fromisoformat(row['cycle_utc'])
        key=when.strftime('%Y%m%d')
        if key in EXPECTED and key not in available:
            raise ValueError(f'Unexpected development wind on fallback-only date {key}')
        if key not in available:
            continue
        issue=when.replace(hour=23)
        assert when.hour==12 and datetime.fromisoformat(row['available_7h_utc'])<=issue<datetime.fromisoformat(row['available_12h_utc'])
        counts[key]+=1
        rows.append(row)
    for day,c in counts.items():
        if c!=available[day]['accepted_wind_rows'] or available[day]['native_messages_sha256']!=sources[day]['original_messages_sha256']:
            raise ValueError(f'Development count or native source SHA differs for {day}')
    data=gzip.compress(csv_bytes(rows,ROW_FIELDS),mtime=0)
    wind_sha=publish('development_amv_winds.csv.gz',data)
    out={'registration_sha256':record['registration_sha256'],'cohort':'A development before 2013-04-01',
         'requested_dates':list(EXPECTED),'available_dates':sorted(available),
         'fallback_only':{k:failed[k] for k in sorted(failed)},'accepted_wind_rows':len(rows),
         'wind_artifact':'development_amv_winds.csv.gz','wind_artifact_sha256':wind_sha,
         'source_proof':[{'date':day,'wind_rows':counts[day],'native_messages_sha256':sources[day]['original_messages_sha256'],
                         'native_receipt_sha256':sha256((ROOT/'cycles'/day/'receipt.json').read_bytes()).hexdigest(),
                         'phase':sources[day]['stage']} for day in sorted(available)],
         'power_outputs_read':False,
         'issue_clock':'12Z native cycle +7h eligible; +12h ineligible for same-date 23Z under the declared release scenarios'}
    body=(json.dumps(out,indent=2)+'\n').encode()
    receipt_sha=publish('development_receipt.json',body)
    print('development_sealed',len(available),'fallback',len(failed),'winds',len(rows),wind_sha,receipt_sha,flush=True)
    return True


if __name__=='__main__':
    deadline=time.monotonic()+560
    while time.monotonic()<deadline:
        if attempt():
            break
        time.sleep(3)
    else:
        raise TimeoutError('Development source/decoder phases did not seal within the follow window')
