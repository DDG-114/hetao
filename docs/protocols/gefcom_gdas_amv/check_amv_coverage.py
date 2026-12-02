"""Bounded GEFCom pretest check of as-ingested NOAA/JMA AMV coverage."""
import concurrent.futures
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
import threading
import time

import earth2bufr
from extract_mtsat_amv import distance_km, PLATFORMS

ROOT = Path(__file__).parent
DATES = ('20130305', '20130312', '20130319', '20130326')
UTC = timezone.utc
NAMES = 'IR', 'VIS', 'WV'
BANDS = {252:'IR', 242:'VIS', 250:'WV'}
LOCAL = ZoneInfo('Australia/Sydney')
SERVERS = ('https://dtn-pas.denv.nrp.internet2.edu:8443',
           'https://ncar.nationalresearchplatform.org:8443',
           'https://osdf-director.osg-htc.org')
CHUNK = 2**21
STAGE_LIMIT = 140
STOP = threading.Event()
FAILED = set()
LOCK = threading.Lock()


def request_block(path, start, stop, preferred, expected_size=None):
    order = tuple(dict.fromkeys((preferred,*SERVERS)))
    errors=[]
    for attempt,host in enumerate(order, 1):
        if STOP.is_set():
            break
        url=host+path
        try:
            request=Request(url,headers={'Range':f'bytes={start}-{stop}','User-Agent':'Mozilla/5.0'})
            with urlopen(request,timeout=11) as response:
                data=response.read(stop-start+2)
                actual=response.headers.get('Content-Range','')
                prefix=f'bytes {start}-{stop}/'
                if (response.status!=206 or len(data)!=stop-start+1 or not actual.startswith(prefix)):
                    raise ValueError(f'HTTP {response.status}, reported range {actual!r}, {len(data)} bytes')
                size=int(actual.removeprefix(prefix))
                if expected_size is not None and size!=expected_size:
                    raise ValueError(f'Object size changed to {size}, expected {expected_size}')
                return data,{'range':[start,stop],'size':size,'sha256':sha256(data).hexdigest(),
                    'fetched_from':response.geturl(),'if_matched_etag':response.headers.get('ETag'),
                    'past_attempt_errors':errors}
        except Exception as exc:
            errors.append({'attempt':attempt,'mirror':host,'error':repr(exc)})
    raise RuntimeError(json.dumps({'range':[start,stop],'attempts':errors}))


def download_day(day, transfers):
    observed_url = f'/ncar/gdex/d337000/prepnr/2013/prepbufr.gdas.{day}00.nr'
    ready=ROOT/f'prepbufr.gdas.{day}00.nr'
    preliminary=ROOT/f'{day}_source.json'
    if ready.is_file() and preliminary.is_file():
        source=json.loads(preliminary.read_bytes())
        if sha256(ready.read_bytes()).hexdigest()!=source['original_sha256']:
            raise ValueError(f'Mismatch in existing original bytes {ready.name}')
        return ready,source
    i= DATES.index(day)
    initial=ROOT/f'{day}_initial_range.bin'
    if initial.is_file():
        part=initial.read_bytes()
        receipt=json.loads((ROOT/f'{day}_initial_range.json').read_bytes())
        if sha256(part).hexdigest()!=receipt['sha256']:
            raise ValueError(f'Bad SHA256 for the cached initial byte range {day}')
    else:
        part,receipt=request_block(observed_url,0,8191,SERVERS[i%len(SERVERS)])
    expected=receipt['size']
    offset=part.find(b'BUFR',0,12)
    native_len=int.from_bytes(part[offset+4:offset+7],'big')
    blocked=offset==4 and int.from_bytes(part[:4],'big')==native_len+8
    if not ((offset==0 or blocked) and part[offset+7]==3 and len(part)==8192 and 10_000_000<=expected<=60_000_000):
        raise ValueError(f'Wrong object signature or size for {day}: {expected}, header={part[:12].hex()}')
    path=ready.with_suffix('.in-progress')
    with path.open('w+b') as destination:
        destination.truncate(expected)
        os.pwrite(destination.fileno(),part,0)
        def store_range(start, stop, preferred):
            data,audit=request_block(observed_url,start,stop,preferred,expected)
            if os.pwrite(destination.fileno(),data,start)!=len(data):
                raise OSError(f'Incomplete file write at {start} for {day}')
            return audit
        jobs=[]
        # Limit parallel file ranges to reduce load on the public cache.
        for idx,start in enumerate(range(8192,expected,CHUNK)):
            stop=min(start+CHUNK,expected)-1
            preferred=SERVERS[(i+idx)%len(SERVERS)]
            jobs.append(transfers.submit(store_range,start,stop,preferred))
        audits=[receipt]
        try:
            for future in concurrent.futures.as_completed(jobs,timeout=STAGE_LIMIT):
                audits.append(future.result())
        except Exception:
            for future in jobs: future.cancel()
            concurrent.futures.wait(jobs)
            raise
    audits.sort(key=lambda k:k['range'][0])
    if (audits[-1]['range'][1]!=expected-1 or
            any(a['range'][1]+1!=b['range'][0] for a,b in zip(audits,audits[1:]))):
        raise ValueError(f'Archive has an incomplete native byte span {day}')
    path.rename(ready)
    source={'archive_url':SERVERS[-1]+observed_url,'original_bytes':expected,
            'original_sha256':sha256(ready.read_bytes()).hexdigest(),'original_source_ranges':audits,
            'first_native_bufr_message_offset':offset,'original_contains_fortran_blocking':blocked}
    preliminary.write_text(json.dumps(source,indent=2)+'\n')
    return ready,source


def check_coverage(file, day):
    cycle=datetime.strptime(day+'00','%Y%m%d%H').replace(tzinfo=UTC)
    publication=cycle+timedelta(hours=7)
    by_radius={distance:{k:0 for k in NAMES} for distance in (350,500)}
    good_times=set()
    spacecraft=set()
    total=0
    duplicate=0
    seen=set()
    all_data=earth2bufr.get_metadata(file).messages
    category=[m for m in all_data if m.data_category==105]
    if not category or any((m.year,m.month,m.day,m.hour,m.minute,m.edition,m.center,m.sub_center)!=
            (cycle.year,cycle.month,cycle.day,cycle.hour,0,3,7,3) for m in category):
        raise ValueError(f'Invalid operational data frame headers in {file.name}')
    with earth2bufr.open_bufr(file) as reader:
        for batch in reader.iter_batches(data_category_filter=[105], messages_per_batch=128):
            rows=earth2bufr.flatten_batch(batch).to_pylist()
            for row in rows:
                sat=row['SAID']
                if sat not in PLATFORMS or row['TYP'] not in BANDS:
                    continue
                keys=('UOB','VOB','WQM','YOB','XOB','DHR','SID','POB')
                if any(row[key] is None for key in keys):
                    continue
                spacecraft.add(PLATFORMS[int(sat)])
                total+=1
                dhr=row['DHR']
                if not -3.0001<=dhr<=3.0001:
                    raise ValueError(f'Observation outside GDAS six-hour window at {day}: {dhr}')
                if not 0<=row['WQM']<=2:
                    continue
                distance=distance_km(row['YOB'],row['XOB'])
                if distance>500:
                    continue
                fingerprint=tuple(row[k] for k in ('SAID','TYP',*keys))
                if fingerprint in seen:
                    duplicate+=1
                    continue
                seen.add(fingerprint)
                channel=BANDS[int(row['TYP'])]
                for r,counts in by_radius.items():
                    if distance<=r:
                        counts[channel]+=1
                good_times.add(cycle+timedelta(seconds=round(dhr*3600)))
    return {'cycle_utc':cycle.isoformat(), 'assumed_usable_utc':publication.isoformat(),
        'assumed_usable_sydney':publication.astimezone(LOCAL).isoformat(),
        'reference_window':'assumed cycle+7h availability; DHR provides observation time, no historical public-release receipt',
        'first_native_satwnd_frame_offset':category[0].offset,'satwnd_message_count':len(category),
        'first_native_satwnd_frame_sha256':sha256(file.read_bytes()[category[0].offset:category[0].offset+category[0].size_bytes]).hexdigest(),
        'spacecraft':sorted(spacecraft),'worldwide_mtsat_observation_rows':total,
        'deduplicated_inside500_rows':duplicate,'wqm_le2_by_radius_km_and_channel':by_radius,
        'report_observation_times_within_500km_utc':[d.isoformat() for d in sorted(good_times)]}


def work(day, network):
    try:
        file,source=download_day(day,network)
        facts=check_coverage(file,day)
        out={'date':day,'file':file.name,'source':source,'observations':facts}
        print(day,facts['wqm_le2_by_radius_km_and_channel'],source['original_sha256'],flush=True)
        return out
    except Exception as exc:
        with LOCK:
            FAILED.add(day)
            if len(FAILED)>=2:
                STOP.set()
        print(day,repr(exc),flush=True)
        return {'date':day,'error':repr(exc)}


if __name__=='__main__':
    started=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(8) as network, concurrent.futures.ThreadPoolExecutor(4) as cycles:
        outcomes=list(cycles.map(lambda day:work(day,network),DATES))
    report={'scope':'fixed four March 2013 00 UTC operational cycles; data availability only',
         'reference_location':{'latitude':-35.3106,'longitude':149.1970},
         'satellite_codes':PLATFORMS,'source_record_types':BANDS,'outcomes':outcomes,
         'elapsed_seconds':round(time.monotonic()-started,2),'candidate_dates':list(DATES)}
    (ROOT/'amv_pretest_march2013.json').write_text(json.dumps(report,indent=2)+'\n')
