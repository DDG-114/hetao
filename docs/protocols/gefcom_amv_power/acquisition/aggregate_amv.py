"""Produce chronological raw-count and AMV aggregates from fixed operational cycles."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import fmean
import time
import earth2bufr
from acquire_amv import A_NEW, A_SIGNED, B_DATES, CYCLE_HOUR, DATES, REGISTRATION, ROOT
from extract_mtsat_amv import distance_km, PLATFORMS

RADII = (350,500,800)
BANDS = {252:'IR',242:'VIS',250:'WV'}
LAYERS = ('high','middle','low')
CLOCKS = ('cycle_utc','available_7h_utc','available_12h_utc')
ROW_FIELDS = (*CLOCKS,'observed_utc','dhr_hours','satellite_id','satellite','band','layer','lat','lon','pressure_hpa',
              'u_mps','v_mps','wqm','distance_km','source_message_byte_offset','source_subset_index','report_id')
FEATURE_FIELDS = (*CLOCKS,'radius_km','band','layer','count','mean_lat','mean_lon','mean_pressure_hpa',
                  'mean_u_mps','mean_v_mps','mean_dhr_hours','latest_observed_utc')
UTC = timezone.utc
INDEX_FIELDS=('date_utc','sample_group','requested_source','cycle_utc','issue_23utc','available_7h_utc',
              'available_12h_utc','eligible_7h_replay','eligible_12h_replay','status','accepted_winds',
              'native_receipt_sha256','transport_or_validation_detail')


def read_cycle(folder, receipt):
    file=folder/'satwnd.bufr'
    if sha256(file.read_bytes()).hexdigest()!=receipt['original_messages_sha256']:
        raise ValueError(f'Category 105 bytes do not match the source receipt {folder.name}')
    offsets=json.loads((folder/'frame_offsets.json').read_bytes())
    headers=earth2bufr.get_metadata(file).messages
    expected=datetime.fromisoformat(receipt['cycle'])
    target=[x for x in headers if x.data_category==105]
    if len(offsets)!=len(headers) or len(target)!=receipt['category_105_frames']:
        raise ValueError(f'Wrong number of native frames {folder.name}')
    if expected.hour!=CYCLE_HOUR:
        raise ValueError(f'Wrong paired experiment forecast cycle {folder.name}')
    for x in target:
        ref=datetime(x.year,x.month,x.day,x.hour,x.minute,tzinfo=UTC)
        if ref!=expected or (x.edition,x.center,x.sub_center)!=(3,7,3):
            raise ValueError(f'Unexpected operational cycle or origin in {folder.name}')
    clocks={'cycle_utc':expected.isoformat(),'available_7h_utc':(expected+timedelta(hours=7)).isoformat(),
            'available_12h_utc':(expected+timedelta(hours=12)).isoformat()}
    obs={}
    with earth2bufr.open_bufr(file) as source:
        for batch in source.iter_batches(data_category_filter=[105],messages_per_batch=128):
            for raw in earth2bufr.flatten_batch(batch).to_pylist():
                if raw['SAID'] not in PLATFORMS or raw['TYP'] not in BANDS:
                    continue
                fields=('XOB','YOB','DHR','POB','UOB','VOB','WQM','SID')
                if any(raw[k] is None for k in fields) or not 0<=raw['WQM']<=2:
                    continue
                pressure=raw['POB']; dhr=raw['DHR']
                if not -3.0001<=dhr<=3.0001 or not 0<pressure<=1100:
                    raise ValueError(f'Invalid original DHR/pressure in accepted wind {folder.name}')
                distance=distance_km(raw['YOB'],raw['XOB'])
                if distance>RADII[-1]:
                    continue
                observed=expected+timedelta(seconds=round(dhr*3600))
                layer='high' if pressure<400 else 'middle' if pressure<700 else 'low'
                band=BANDS[int(raw['TYP'])]
                sat=int(raw['SAID'])
                item={**clocks,'observed_utc':observed.isoformat(),'dhr_hours':dhr,'satellite_id':sat,
                     'satellite':PLATFORMS[sat],'band':band,'layer':layer,'lat':raw['YOB'],'lon':raw['XOB'],
                     'pressure_hpa':pressure,'u_mps':raw['UOB'],'v_mps':raw['VOB'],'wqm':int(raw['WQM']),
                     'distance_km':distance,'source_message_byte_offset':offsets[int(raw['_source_message_index'])][0],
                     'source_subset_index':int(raw['_source_subset_index']),'report_id':raw['SID']}
                key=sat,band,item['report_id'],dhr,item['lat'],item['lon'],pressure
                existing=obs.get(key)
                if existing is not None and existing['wqm']==item['wqm'] and (existing['u_mps'],existing['v_mps'])!=(item['u_mps'],item['v_mps']):
                    raise ValueError(f'Conflicting source winds for {key!r}')
                if existing is None or item['wqm']<existing['wqm']:
                    obs[key]=item
    points=sorted(obs.values(),key=lambda x:(x['observed_utc'],x['source_message_byte_offset'],x['source_subset_index']))
    aggregate=[]
    for radius in RADII:
        for band in BANDS.values():
            for layer in LAYERS:
                group=[p for p in points if p['distance_km']<=radius and (p['band'],p['layer'])==(band,layer)]
                row={**clocks,'radius_km':radius,'band':band,'layer':layer,'count':len(group)}
                if group:
                    for key in ('lat','lon','pressure_hpa','u_mps','v_mps','dhr_hours'):
                        row['mean_'+key]=fmean(p[key] for p in group)
                    row['latest_observed_utc']=max(p['observed_utc'] for p in group)
                aggregate.append(row)
    return points,aggregate


def csv_bytes(rows, fields):
    out=StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def publish(name, data):
    destination=ROOT/name
    temp=destination.with_name(destination.name+'.tmp')
    temp.write_bytes(data)
    temp.replace(destination)
    return sha256(data).hexdigest()


def cycle_index(cycles):
    status=ROOT/'acquisition.json'
    checkpoint=ROOT/'acquisition_checkpoint.json'
    source=status if status.is_file() else checkpoint
    current={}
    if source.is_file():
        current={d['date']:d for d in json.loads(source.read_bytes())['cycles']}
    result=[]
    for day in DATES:
        cycle=datetime.strptime(day,'%Y%m%d').replace(hour=CYCLE_HOUR,tzinfo=UTC)
        issue=cycle.replace(hour=23)
        timings={h:cycle+timedelta(hours=h) for h in (7,12)}
        completed=cycles.get(day,{})
        transport=current.get(day,{})
        value=completed.get('value')
        reason=completed.get('error') or transport.get('error')
        legal=value is not None and not reason
        registration_type='A_signed_reuse' if day in A_SIGNED else 'A_new_thursday' if day in A_NEW else transport.get('stage','B_fixed_tuesday')
        state='available' if legal else 'fallback_only' if reason or status.is_file() else 'pending'
        if state=='fallback_only' and not reason:
            reason='no validated source rows at acquisition seal'
        receipt_path=ROOT/'cycles'/day/'receipt.json'
        result.append({'date_utc':cycle.date().isoformat(),'sample_group':'B' if day in B_DATES else 'A',
             'requested_source':registration_type,'cycle_utc':cycle.isoformat(),'issue_23utc':issue.isoformat(),
             **{f'available_{h}h_utc':v.isoformat() for h,v in timings.items()},
             **{f'eligible_{h}h_replay':int(legal and v<=issue) for h,v in timings.items()},
             'status':state,'accepted_winds':len(value[1]) if legal else '',
             'native_receipt_sha256':sha256(receipt_path.read_bytes()).hexdigest() if legal else '',
             'transport_or_validation_detail':reason or ''})
    return result


def save(cycles):
    points=[]
    aggregates=[]
    accepted=[]
    failures=[]
    for day in DATES:
        if day not in cycles:
            continue
        result=cycles[day]
        if 'error' in result:
            failures.append(result)
            continue
        source,raw,features=result['value']
        points.extend(raw)
        aggregates.extend(features)
        accepted.append({'date':day,'sample_group':'B' if day in B_DATES else 'A','accepted_wind_rows':len(raw),'archive_url':source['archive_url'],
             'source_receipt':f'cycles/{day}/receipt.json','native_messages_sha256':source['original_messages_sha256'],
             'raw_rows_source_channel_count':{band:sum(p['band']==band for p in raw) for band in BANDS.values()}})
    registry=cycle_index(cycles)
    hashes={'cycle_index.csv':publish('cycle_index.csv',csv_bytes(registry,INDEX_FIELDS)),
            'amv_winds.csv.gz':publish('amv_winds.csv.gz',gzip.compress(csv_bytes(points,ROW_FIELDS),mtime=0)),
            'amv_features.csv':publish('amv_features.csv',csv_bytes(aggregates,FEATURE_FIELDS))}
    status={'registration_sha256':sha256((ROOT/'registration.json').read_bytes()).hexdigest(),
            'acquisition_sealed':(ROOT/'acquisition.json').is_file(),
            'cohort_counts':{group:{state:sum(r['sample_group']==group and r['status']==state for r in registry)
                for state in ('available','fallback_only','pending')} for group in ('A','B')},
            'expected_cycles':list(DATES),'complete_cycles':accepted,'failed_cycles':failures,'wind_rows':len(points),
            'feature_rows':len(aggregates),'sha256':hashes,'pressure_layers_hpa':{'high':'<400','middle':'400 to <700','low':'>=700'},
            'quality':'Original MTSAT JMA wind UOB/VOB, WQM<=2. No background/analysis variables.',
            'availability':'GDAS assimilation cycle +7 h or +12 h under explicit timing scenarios, not individually measured publication clocks.',
            'source_scope':'The Category 105 sorted contiguous span is checked against exact frame headers and two later origin probes. Exact received native byte spans are retained for independent linkage of every compact frame.'}
    publish('features_receipt.json',(json.dumps(status,indent=2)+'\n').encode())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow-seconds',type=int,default=0)
    duration=parser.parse_args().follow_seconds
    end=time.monotonic()+duration
    cycles={}
    while True:
        sealed=(ROOT/'acquisition.json').exists()
        changes=False
        for day in DATES:
            if day in cycles:
                continue
            folder=ROOT/'cycles'/day
            receipt=folder/'receipt.json'
            if not receipt.is_file():
                continue
            try:
                obj=json.loads(receipt.read_bytes())
            except json.JSONDecodeError:
                continue
            try:
                raw,features=read_cycle(folder,obj)
                cycles[day]={'value':(obj,raw,features)}
                print(day,'decoded',len(raw),'winds',flush=True)
            except Exception as exc:
                cycles[day]={'date':day,'error':repr(exc)}
                print(day,'decode error',repr(exc),flush=True)
            changes=True
        if sealed or time.monotonic()>=end or len(cycles)==len(DATES):
            save(cycles)
            break
        if changes:
            save(cycles)
        time.sleep(5)
