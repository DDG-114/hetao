"""Acquire the predeclared 74 two-cycle Iowa State operational forecast days."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as ExecutorTimeout
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import csv
import io
import json
import sys
import time
import traceback

from canberra_bufkit import HOURS, HOST, STATION, parse

BASE = Path(__file__).resolve().parent
PILOT = BASE / 'power_pilot'
FILES = PILOT / 'native'
AMV = Path(sys.argv[1])
BUDGET = 480
WORKERS = 2
MAX_BYTES = 590_000
MAX_ATTEMPTS = 2

def digest(data):
    return sha256(data).hexdigest()

def atom(path, data):
    temporary = path.with_suffix(path.suffix + '.writing')
    temporary.write_bytes(data)
    temporary.replace(path)
    return digest(data)

def json_file(path, obj):
    return atom(path,(json.dumps(obj,indent=2)+'\n').encode())

def url(day,hour):
    return f'{HOST}/{day[:4]}/{day[4:6]}/{day[6:]}/bufkit/{hour}/gfs/gfs3_{STATION}.buf'

def receive(day,hour,phase,deadline):
    address=url(day,hour)
    start=time.monotonic()
    cycle=datetime.strptime(day+hour,'%Y%m%d%H').replace(tzinfo=timezone.utc)
    stem=f'canberra_{day}_{hour}z'
    native=FILES/(stem+'.buf')
    stamp=FILES/(stem+'.receipt.json')
    info={'date':day,'cycle_utc':cycle.isoformat(),'registered_phase':phase,'url':address}
    errors=[]
    for attempt in range(MAX_ATTEMPTS):
        if deadline-time.monotonic()<1:
            errors.append('fixed wall budget exhausted')
            break
        try:
            request=Request(address,headers={'User-Agent':'Operational weather forecast archive reproduction/1.0'})
            with urlopen(request,timeout=min(8,deadline-time.monotonic())) as source:
                header={k.lower():v for k,v in source.headers.items() if k.lower() in ('last-modified','date','etag','content-type','content-length','server')}
                body=source.read(MAX_BYTES+1)
                status=source.status
                address_effective=source.geturl()
            assert status==200 and len(body)<=MAX_BYTES and len(body)==int(header.get('content-length',len(body)))
            if deadline-time.monotonic()<0:
                errors.append('response completed after fixed budget')
                break
            sha=atom(native,body)
            info.update(archive_http_headers=header,http_status=status,archive_effective_url=address_effective,
                        raw_bytes=len(body),raw_sha256=sha,native_path=str(native.relative_to(PILOT)))
            try:
                parsed,rows=parse(body,day,hour)
            except (AssertionError,ValueError,IndexError,TypeError,AttributeError) as bad:
                info.update(status='native_validation_failure',validation_error=repr(bad),
                            parser_assertion=traceback.format_exc().splitlines()[-3:])
                break
            archive_mtime=parsedate_to_datetime(header['last-modified']) if header.get('last-modified') else None
            mtime_allowed=archive_mtime is not None and cycle<=archive_mtime<=cycle+timedelta(days=1)
            info.update(parsed)
            info.update(status='available',archive_mtime_utc=archive_mtime.isoformat() if archive_mtime else None,
                        same_day_mtime_verified=mtime_allowed,
                        archive_mtime_delay_hours=round((archive_mtime-cycle).total_seconds()/3600,6) if archive_mtime else None,
                        replay_plus6_utc=(cycle+timedelta(hours=6)).isoformat(),
                        replay_plus12_utc=(cycle+timedelta(hours=12)).isoformat(),
                        attempts=attempt+1,elapsed_seconds=round(time.monotonic()-start,3),transient_errors=errors)
            json_file(stamp,info)
            return info,rows
        except (OSError,HTTPError,AssertionError,ValueError) as exc:
            errors.append(repr(exc))
            if isinstance(exc,HTTPError) and exc.code in (400,404,410):
                break
            if attempt+1<MAX_ATTEMPTS:
                wait=1.3
                if isinstance(exc,HTTPError) and exc.headers.get('Retry-After','').isdigit():
                    wait=max(wait,min(12,int(exc.headers['Retry-After'])))
                time.sleep(min(wait,max(0,deadline-time.monotonic())))
    info.setdefault('status','transport_gap')
    info.update(elapsed_seconds=round(time.monotonic()-start,3),transient_errors=errors)
    json_file(stamp,info)
    return info,[]

def put_csv(path, rows, fieldnames):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fieldnames,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return atom(path,stream.getvalue().encode())

FIELDS=('date','registered_phase','cycle_utc','status','url','native_path','raw_sha256','raw_bytes',
        'archive_mtime_utc','same_day_mtime_verified','archive_mtime_delay_hours','replay_plus6_utc','replay_plus12_utc',
        'grid_lat','grid_lon','grid_elevation_m','max_lead_h')

def seal(name, results):
    indexes=[{k:item.get(k,'') for k in FIELDS} for item,_ in results]
    index_name=name+'_cycle_index.csv'
    index_sha=put_csv(PILOT/index_name,indexes,FIELDS)
    records=[row for _,rows in results for row in rows]
    surface_name=name+'_surface.csv'
    columns=list(records[0]) if records else ['cycle_utc','valid_utc','lead_h']
    output_sha=put_csv(PILOT/surface_name,records,columns)
    receipt={'cohort':name,'nominal_cycles':len(results),'available_cycles':sum(bool(rows) for _,rows in results),
             'cycles_with_native_historical_mtime':sum(item.get('same_day_mtime_verified',False) for item,_ in results),
             'missing_cycles':[item for item,rows in results if not rows],
             'cycle_index':index_name,'cycle_index_sha256':index_sha,'surface':surface_name,'surface_sha256':output_sha,
             'surface_rows':len(records),'cycle_receipts':[item for item,_ in results],
             'scope':'Weather inputs only; no power labels or forecast scores.'}
    sha=json_file(PILOT/(name+'_receipt.json'),receipt)
    print('cohort_sealed',name,receipt['available_cycles'],'/',len(results),sha,flush=True)
    return sha

def budget_gap(day,hour,phase):
    return ({'date':day,'registered_phase':phase,'url':url(day,hour),'status':'budget_gap',
             'cycle_utc':datetime.strptime(day+hour,'%Y%m%d%H').replace(tzinfo=timezone.utc).isoformat(),
             'transient_errors':['fixed wall budget exhausted before acceptance']},[])

if __name__=='__main__':
    PILOT.mkdir(exist_ok=True)
    FILES.mkdir(exist_ok=True)
    data=AMV.read_bytes()
    assert digest(data)=='a0506343ff3d4a85d0f2280ab742ed70fc8e77d93bd780a9c218909e8a62ab1e'
    old=json.loads(data)
    dev=sorted(old['development_A_signed']+old['development_A_new_thursdays'])
    b_days=old['official_B_tuesdays_by_occurrence']
    assert len(dev)==29 and all(len(b_days[str(i)])==15 for i in (1,2,3))
    dates={'A_development':dev,**{f'B_tuesday_{i}':b_days[str(i)] for i in (1,2,3)}}
    assert len({d for group in dates.values() for d in group})==74
    assert not (PILOT/'registration.json').exists(), 'Pilot registration already sealed'
    reg={'source_study_registration_sha256':digest(data),'date_phases_ordered':dates,'cycles_utc':list(HOURS),
         'cycle_calendar_policy':'The exact 29 A and 45 B dates fixed in the prior AMV power study. 00 and 12 UTC only.',
         'location_station':STATION,'request_workers':WORKERS,'requests_per_cycle_cap':MAX_ATTEMPTS,
         'wall_budget_seconds':BUDGET,'raw_url_template':HOST+'/{YYYY}/{MM}/{DD}/bufkit/{HH}/gfs/gfs3_949260.buf',
         'availability_policy':'Record original historical MTArchive HTTP Last-Modified separately from current HTTP Date. Also retain cycle +6h and +12h replay clocks. No later power data is used by acquisition.'}
    reg_sha=json_file(PILOT/'registration.json',reg)
    print('registration_sealed',reg_sha,flush=True)
    start=time.monotonic()
    deadline=start+BUDGET
    overall={}
    for phase,days in dates.items():
        cases=[(day,hour) for day in days for hour in HOURS]
        phase_results=[]
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            submitted=[pool.submit(receive,day,hour,phase,deadline) for day,hour in cases]
            for (day,hour),future in zip(cases,submitted):
                try:
                    item=future.result(timeout=max(0,deadline-time.monotonic()))
                except ExecutorTimeout:
                    future.cancel()
                    item=budget_gap(day,hour,phase)
                phase_results.append(item)
                case=item[0]
                print('cycle',day,hour,case['status'],case.get('archive_mtime_utc'),flush=True)
        overall[phase]=phase_results
        print('phase_done',phase,sum(bool(rows) for _,rows in phase_results),'/',len(cases),
              round(time.monotonic()-start,3),flush=True)
        if phase.startswith('A_'):
            a_sha=seal('development',phase_results)
    b_results=[item for phase,items in overall.items() if phase.startswith('B_') for item in items]
    b_sha=seal('formal',b_results)
    end={'registration_sha256':reg_sha,'development_receipt_sha256':a_sha,'formal_receipt_sha256':b_sha,
         'elapsed_seconds':round(time.monotonic()-start,3),
         'accepted_per_phase':{phase:sum(bool(rows) for _,rows in rows_by_case) for phase,rows_by_case in overall.items()},
         'requested_cycles':148}
    print('pilot_sealed',json_file(PILOT/'acquisition.json',end),end,flush=True)
