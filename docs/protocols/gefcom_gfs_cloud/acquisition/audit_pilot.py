"""Audit weather-only GFS native files and their fixed acquisition receipts."""
from collections import Counter
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
import csv
import json
import re
import sys

P = Path(sys.argv[1])
def check(path,digest):
    data=path.read_bytes()
    assert sha256(data).hexdigest()==digest,path
    return data

def dt(value):
    return datetime.fromisoformat(value)

receipt=json.loads((P/'acquisition.json').read_text())
registered=json.loads(check(P/'registration.json',receipt['registration_sha256']))
samples=registered['date_phases_ordered']
expected={(day,hour):phase for phase,days in samples.items() for day in days for hour in registered['cycles_utc']}
assert len(expected)==148
all_cycle_data=[]
state_by_phase={}
slightly_outside=[]
mtimes={}
for group in ['development','formal']:
    cohort=json.loads(check(P/(group+'_receipt.json'),receipt[group+'_receipt_sha256']))
    index=check(P/cohort['cycle_index'],cohort['cycle_index_sha256'])
    surface=check(P/cohort['surface'],cohort['surface_sha256'])
    index_rows=list(csv.DictReader(index.decode().splitlines()))
    aggregator=list(csv.DictReader(surface.decode().splitlines()))
    assert len(index_rows)==len(cohort['cycle_receipts']) and len(aggregator)==cohort['surface_rows']
    for item,row in zip(cohort['cycle_receipts'],index_rows):
        cycle=dt(item['cycle_utc'])
        day,hour=item['date'],cycle.strftime('%H')
        assert item['registered_phase']==expected.pop((day,hour))
        assert row['status']==item['status'] and row['cycle_utc']==item['cycle_utc']
        assert row['raw_sha256']==item.get('raw_sha256','')
        assert row['archive_mtime_utc']==item.get('archive_mtime_utc','')
        current=P/'native'/f'canberra_{day}_{hour}z.receipt.json'
        assert item==json.loads(current.read_text())
        path=P/item['native_path']
        raw=check(path,item['raw_sha256'])
        assert len(raw)==item['raw_bytes']
        content=raw.decode('ascii').replace('\r\n','\n')
        assert f'STNM = 949260 TIME = {day[2:]}/{hour}00' in content
        assert len(re.findall(r'^STIM =\s*\d+',content,re.M))==61
        header=item['archive_http_headers']['last-modified']
        mtime=parsedate_to_datetime(header)
        assert cycle<=mtime<=cycle+timedelta(days=1)
        mtimes[(day,hour)]=(mtime-cycle).total_seconds()/3600
        if item['status']=='available':
            assert item['same_day_mtime_verified'] and dt(item['archive_mtime_utc'])==mtime
            assert dt(item['replay_plus6_utc'])==cycle+timedelta(hours=6)
            assert dt(item['replay_plus12_utc'])==cycle+timedelta(hours=12)
            assert len(item['lead_h'])==61
        else:
            rows=re.split(r'^949260\s+',content.split('STN YYMMDD/HHMM',1)[1],flags=re.M)
            keys=rows[0].split()
            for raw_row in rows[1:]:
                stamp,*values=raw_row.split()
                assert len(keys)==len(values)
                pair={k:float(v) for k,v in zip(keys,values)}
                lead=(datetime.strptime(stamp,'%y%m%d/%H%M')-cycle.replace(tzinfo=None)).total_seconds()/3600
                for k in ('LCLD','MCLD','HCLD'):
                    if not (0<=pair[k]<=100 or pair[k]==-9999):
                        slightly_outside.append({'date':day,'cycle_utc_hour':hour,'lead_h':lead,'cloud_field':k,'value':pair[k]})
        state=state_by_phase.setdefault(item['registered_phase'],Counter())
        state[item['status']]+=1
        all_cycle_data.append((day,hour,item['status'],item['raw_sha256']))
assert not expected
assert len(all_cycle_data)==148
report={'verified_native_objects':len(all_cycle_data),'status_by_phase':state_by_phase,
        'immutable_register_sha256':receipt['registration_sha256'],'original_archive_mtime_delay_min_h':min(mtimes.values()),
        'original_archive_mtime_delay_max_h':max(mtimes.values()),'raw_native_validation_failures':slightly_outside,
        'qualification':'The recorded Last-Modified is historical Iowa archive object metadata and is interpreted as a conservative availability floor alongside the fixed cycle lag.'}
(P/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
