"""Verify staged 12 UTC AMVs field-by-field against the captured native bytes."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from collections import Counter
import gzip
import json
import math
import earth2bufr
from acquire_amv import A_NEW,A_SIGNED,B_DATES,ROOT,DATES,CYCLE_HOUR


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def radius_from_canberra(lat, lon):
    latitude0, longitude0 = math.radians(-35.3106), math.radians(149.1970)
    phi, lam = math.radians(float(lat)), math.radians(float(lon))
    dot = math.sin(phi) * math.sin(latitude0) + math.cos(phi) * math.cos(latitude0) * math.cos(lam-longitude0)
    return 6371 * math.acos(min(1, max(-1, dot)))


if __name__=='__main__':
    status=json.loads((ROOT/'features_receipt.json').read_bytes())
    for file,digest in status['sha256'].items():
        assert checksum(ROOT/file)==digest
    acquisition=json.loads((ROOT/'acquisition.json').read_bytes())
    registration=checksum(ROOT/'registration.json')
    assert registration==acquisition['registration_sha256']==status['registration_sha256']
    assert status['acquisition_sealed']
    assert acquisition['fixed_cycles']==status['expected_cycles']==list(DATES)
    requested=set(DATES)
    decoded={x['date']:x for x in status['complete_cycles']}
    obtained={x['date']:x for x in acquisition['cycles'] if 'error' not in x}
    with (ROOT/'cycle_index.csv').open(newline='') as index_file:
        cycle_index=list(csv.DictReader(index_file))
    assert len(cycle_index)==len(requested)==74
    observed_index=set()
    for row in cycle_index:
        cycle=datetime.fromisoformat(row['cycle_utc'])
        day=cycle.strftime('%Y%m%d')
        assert day in requested and day not in observed_index and cycle.hour==CYCLE_HOUR
        observed_index.add(day)
        assert row['sample_group']==('B' if day in B_DATES else 'A')
        assert datetime.fromisoformat(row['issue_23utc'])==cycle.replace(hour=23)
        useful=day in decoded
        assert row['eligible_7h_replay']==str(int(useful)) and row['eligible_12h_replay']=='0'
        assert datetime.fromisoformat(row['available_7h_utc'])==cycle+timedelta(hours=7)
        assert datetime.fromisoformat(row['available_12h_utc'])==cycle+timedelta(hours=12)
        assert row['status']==('available' if useful else 'fallback_only')
        if useful:
            assert day in obtained and int(row['accepted_winds'])==decoded[day]['accepted_wind_rows']
            assert row['native_receipt_sha256']==checksum(ROOT/'cycles'/day/'receipt.json')
        else:
            assert row['transport_or_validation_detail'] and not row['native_receipt_sha256']
    a_receipt=json.loads((ROOT/'development_receipt.json').read_bytes())
    a_expected=set(A_NEW)|set(A_SIGNED)
    assert set(a_receipt['requested_dates'])==a_expected
    assert set(a_receipt['available_dates'])==a_expected.intersection(decoded)
    assert set(a_receipt['fallback_only'])==a_expected.difference(decoded)
    assert a_receipt['registration_sha256']==registration
    assert checksum(ROOT/'development_amv_winds.csv.gz')==a_receipt['wind_artifact_sha256']
    with gzip.open(ROOT/'development_amv_winds.csv.gz','rt',newline='') as a_file:
        a_rows=list(csv.DictReader(a_file))
    with gzip.open(ROOT/'amv_winds.csv.gz','rt',newline='') as handle:
        points=list(csv.DictReader(handle))
    assert a_rows==[x for x in points if datetime.fromisoformat(x['cycle_utc']).strftime('%Y%m%d') in a_expected]
    assert Counter(datetime.fromisoformat(x['cycle_utc']).strftime('%Y%m%d') for x in a_rows)==Counter({x['date']:x['wind_rows'] for x in a_receipt['source_proof']})
    aggregates=list(csv.DictReader((ROOT/'amv_features.csv').open(newline='')))
    groups={}
    native_expected={}
    identified=set()
    for row in points:
        cycle=datetime.fromisoformat(row['cycle_utc'])
        assert cycle.hour==CYCLE_HOUR==12 and cycle.strftime('%Y%m%d') in DATES
        when=datetime.fromisoformat(row['observed_utc'])
        assert (when-cycle).total_seconds()==round(float(row['dhr_hours'])*3600)
        assert when<=datetime.fromisoformat(row['available_7h_utc'])==cycle+timedelta(hours=7)
        issue=cycle.replace(hour=23)
        assert datetime.fromisoformat(row['available_12h_utc'])==cycle+timedelta(hours=12)
        assert datetime.fromisoformat(row['available_7h_utc']) <= issue < datetime.fromisoformat(row['available_12h_utc'])
        pressure=float(row['pressure_hpa'])
        assert row['layer']==('high' if pressure<400 else 'middle' if pressure<700 else 'low')
        distance=radius_from_canberra(row['lat'],row['lon'])
        assert math.isclose(distance,float(row['distance_km']),rel_tol=0,abs_tol=0.00001)
        assert 0<=int(row['wqm'])<=2 and distance<=800
        key=tuple(row[k] for k in ('cycle_utc','satellite_id','band','report_id','lat','lon','dhr_hours','pressure_hpa'))
        assert key not in identified
        identified.add(key)
        position=int(row['source_message_byte_offset']),int(row['source_subset_index'])
        native_expected.setdefault(cycle.strftime('%Y%m%d'),{})[position]=row
        for radius in (350,500,800):
            if distance<=radius:
                groups.setdefault((row['cycle_utc'],radius,row['band'],row['layer']),[]).append(row)
    for row in aggregates:
        key=row['cycle_utc'],int(row['radius_km']),row['band'],row['layer']
        raw=groups.pop(key,[])
        assert len(raw)==int(row['count'])
        if raw:
            for field in ('lat','lon','pressure_hpa','u_mps','v_mps','dhr_hours'):
                assert float(row['mean_'+field])==fmean(float(p[field]) for p in raw)
        else:
            assert row['mean_u_mps']==''
    assert not groups and len(points)==status['wind_rows'] and len(aggregates)==status['feature_rows']
    receipts={}
    for item in status['complete_cycles']:
        date=item['date']; c=ROOT/'cycles'/date
        receipt=json.loads((c/'receipt.json').read_bytes())
        compact=(c/'satwnd.bufr').read_bytes()
        assert sha256(compact).hexdigest()==receipt['original_messages_sha256']
        prefix=(c/'original_prefix.bin').read_bytes()
        span=(c/'original_span.bin').read_bytes()
        assert sha256(prefix).hexdigest()==receipt['original_prefix_sha256']
        assert sha256(span).hexdigest()==receipt['original_span_sha256']
        first=receipt['original_span_offset']
        for retrieved in receipt['source_ranges']:
            lo,hi=retrieved['start'],retrieved['end']+1
            saved=prefix[lo:hi] if hi<=len(prefix) else span[lo-first:hi-first] if 0<=lo-first and hi-first<=len(span) else None
            if saved is not None:
                assert sha256(saved).hexdigest()==retrieved['sha256']
        mapping=(c/'frame_offsets.json').read_bytes()
        assert sha256(mapping).hexdigest()==receipt['frame_offsets_sha256']
        offsets=json.loads(mapping)
        frames=[]
        for o,n in offsets:
            original=prefix[o:o+n] if o+n<=len(prefix) else span[o-first:o+n-first]
            assert original.startswith(b'BUFR') and original.endswith(b'7777') and len(original)==n
            assert original[16] in (11,105)
            frames.append(original)
        assert b''.join(frames)==compact
        expected=native_expected.get(date,{}).copy()
        all_admissible=set()
        with earth2bufr.open_bufr(c/'satwnd.bufr') as reader:
            for batch in reader.iter_batches(data_category_filter=[105],messages_per_batch=128):
                for row in earth2bufr.flatten_batch(batch).to_pylist():
                    original_fields=('SAID','TYP','SID','XOB','YOB','DHR','POB','UOB','VOB','WQM')
                    if (row['SAID'] in (171,172) and row['TYP'] in (242,250,252)
                        and all(row[key] is not None for key in original_fields) and 0<=row['WQM']<=2
                        and radius_from_canberra(row['YOB'],row['XOB'])<=800):
                        all_admissible.add(tuple(row[key] for key in original_fields[:7]))
                    index=offsets[int(row['_source_message_index'])][0],int(row['_source_subset_index'])
                    linked=expected.pop(index,None)
                    if linked is None:
                        continue
                    for raw,published in (('SAID','satellite_id'),('DHR','dhr_hours'),('YOB','lat'),('XOB','lon'),
                            ('POB','pressure_hpa'),('UOB','u_mps'),('VOB','v_mps'),('WQM','wqm')):
                        assert float(row[raw])==float(linked[published])
                    assert row['SID']==linked['report_id']
                    assert {252:'IR',242:'VIS',250:'WV'}[int(row['TYP'])]==linked['band']
        assert not expected, (date,len(expected))
        assert len(all_admissible)==len(native_expected.get(date,{})), (date,len(all_admissible))
        receipts[date]={'receipt_sha256':checksum(c/'receipt.json'),'frame_offsets_sha256':sha256(mapping).hexdigest(),
            'native_subset_sha256':checksum(c/'satwnd.bufr'),'original_prefix_sha256':sha256(prefix).hexdigest(),
            'original_span_sha256':sha256(span).hexdigest(),'joined_observation_rows':len(native_expected.get(date,{}))}
    final={'registration_sha256':registration,'cohort_counts':status['cohort_counts'],
           'development_seal_sha256':checksum(ROOT/'development_receipt.json'),'development_winds_sha256':a_receipt['wind_artifact_sha256'],
           'fallback_dates':[d['date_utc'] for d in cycle_index if d['status']=='fallback_only'],
           'feature_group_rows':len(aggregates),'accepted_wind_rows':len(points),'source_and_offsets':receipts,
           'source_note':'All selected Type105 frames linked to exact retained original range bytes and all output winds reread.',
           'anti_leakage_clock':'Same-date 23 UTC includes 12 UTC +7 h but precedes 12 UTC +12 h.',
           'staged_table_hashes':status['sha256']}
    (ROOT/'verification.json').write_text(json.dumps(final,indent=2)+'\n')
    print(f'Verified {len(receipts)} cycle subsets, {len(points)} linked original rows and {len(aggregates)} independent aggregates.')
