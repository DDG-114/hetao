"""Read fixed Iowa State MTArchive GFS BUFKIT station forecasts."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import argparse
import csv
import json
import re
import time

ROOT = Path(__file__).parent
HOST = 'https://mtarchive.geol.iastate.edu'
STATION = '949260'
FIXED = ('20121218','20130815','20140515')
HOURS = ('00','12')
SURFACE_RE = re.compile(r'^STN YYMMDD/HHMM\s+(.+)', re.M)
CYCLE_RE = re.compile(r'^STID\s*=\s*STNM\s*=\s*(\d+)\s+TIME\s*=\s*(\d{6}/\d{4})\s*$', re.M)
STIM_RE = re.compile(r'^STIM\s*=\s*(\d+)\s*$', re.M)
LOCATION_RE = re.compile(r'^SLAT\s*=\s*([-.0-9]+)\s+SLON\s*=\s*([-.0-9]+)\s+SELV\s*=\s*([-.0-9]+)', re.M)

def parse_date(value):
    return datetime.strptime(value,'%y%m%d/%H%M').replace(tzinfo=timezone.utc)

def make_case(day,hour):
    return day,hour

def url(day,hour):
    return f"{HOST}/thredds/fileServer/mtarchive/{day[:4]}/{day[4:6]}/{day[6:]}/bufkit/{hour}/gfs/gfs3_{STATION}.buf"

def parse(body,day,hour):
    source=body.decode('ascii').replace('\r\n','\n')
    cycle=datetime.strptime(day+hour,'%Y%m%d%H').replace(tzinfo=timezone.utc)
    model_times=CYCLE_RE.findall(source)
    leads=list(map(int,STIM_RE.findall(source)))
    assert model_times and model_times[0][0]==STATION and parse_date(model_times[0][1])==cycle
    assert len(model_times)==len(leads) and len(set(leads))==len(leads) and leads[0]==0
    assert all(station==STATION and parse_date(timestamp)==cycle+timedelta(hours=lead)
               for (station,timestamp),lead in zip(model_times,leads))
    assert set(range(0,49,3))<=set(leads)
    location_values=LOCATION_RE.findall(source)
    assert len(set(location_values))==1 and len(location_values)==len(leads)
    latitude,longitude,elevation=map(float,location_values[0])
    assert -35.8<latitude<-35.0 and 148.5<longitude<149.6
    surface=source.split(SURFACE_RE.search(source)[0],1)[1].splitlines()
    levels=SURFACE_RE.search(source)[1].split()
    line_start=re.compile(r'^'+STATION+r'\s+(\d{6}/\d{4})\s*')
    raw_rows=[]
    for line in surface:
        if line_start.match(line):
            m=line_start.match(line)
            raw_rows.append((m[1],line[m.end():].split()))
        elif line.strip():
            if raw_rows:
                raw_rows[-1][1].extend(line.split())
            else:
                levels.extend(line.split())
    assert len(raw_rows)==len(leads)
    assert {'LCLD','MCLD','HCLD','T2MS','Q2MS','TD2M','P03M'}<=set(levels)
    records=[]
    for (timestamp,values),lead in zip(raw_rows,leads):
        target=parse_date(timestamp)
        assert target==cycle+timedelta(hours=lead) and len(values)==len(levels)
        numeric={v:float(x) for v,x in zip(levels,values)}
        assert all(numeric[v]==-9999 or 0<=numeric[v]<=100 for v in ('LCLD','MCLD','HCLD'))
        records.append(dict(cycle_utc=cycle.isoformat(),valid_utc=target.isoformat(),lead_h=lead,**numeric))
    return (dict(station=STATION,cycle_utc=cycle.isoformat(),grid_lat=latitude,grid_lon=longitude,grid_elevation_m=elevation,
                 min_lead_h=min(leads),max_lead_h=max(leads),lead_h=leads,
                 profile_fields=re.search(r'^SNPARM\s*=\s*(.+)$',source,re.M)[1].strip().split(';'),
                 profile_index_fields=re.search(r'^STNPRM\s*=\s*(.+)$',source,re.M)[1].strip().split(';'),
                 surface_fields=levels,
                 direct_shortwave=any(x in levels for x in ('DSWRF','DSWR','SWDOWN','SWGDN','RSDS','SSRD')),
                 cloud_layers_present=('LCLD','MCLD','HCLD')),records)

def fetch(day,hour,root,cache,prior,attempts):
    source_url=url(day,hour)
    label=f'file-{day}-{hour}-{STATION}'
    target=root/f'canberra_{day}_{hour}z.buf'
    errors=[]
    for attempt in range(attempts):
        try:
            if attempt==0 and cache and (ROOT/f'{label}.body').is_file():
                matched=prior.get(label,{})
                body=(ROOT/f'{label}.body').read_bytes()
                assert sha256(body).hexdigest()==matched['sha256']
                headers=matched['headers']
                result_code=matched['status']
            else:
                with urlopen(Request(source_url,headers={'User-Agent':'Historical NWP point-data reproducibility check/1.0'}),timeout=9) as response:
                    result_code=response.status
                    headers={k.lower():v for k,v in response.headers.items() if k.lower() in ('last-modified','date','etag','content-type','content-length')}
                    body=response.read(590000)
                assert result_code==200 and len(body)<590000 and len(body)==int(headers.get('content-length',len(body)))
            info,rows=parse(body,day,hour)
            target.write_bytes(body)
            info.update(date=day,cycle=hour,url=source_url,status=result_code,bytes=len(body),sha256=sha256(body).hexdigest(),artifact=target.name,
                        headers=headers,transient_errors=errors)
            print(day,hour,'available',info['max_lead_h'],len(body),flush=True)
            return info,rows
        except (HTTPError,OSError,ValueError,AssertionError) as error:
            errors.append(str(error))
            if isinstance(error,HTTPError) and error.code in (400,404,410):
                break
            if attempt+1<attempts:
                wait=1.25+attempt
                if isinstance(error,HTTPError) and error.headers.get('Retry-After','').isdigit():
                    wait=min(12,max(wait,int(error.headers['Retry-After'])))
                time.sleep(wait)
    print(day,hour,'gap',errors,flush=True)
    return dict(date=day,cycle=hour,url=source_url,error=errors),[]

def first_tuesdays():
    days=[]
    for year in (2012,2013,2014):
        for month in range(1,13):
            if (2012,12)<=(year,month)<=(2014,6):
                start=date(year,month,1)
                first=start+timedelta(days=(calendar_tuesday()-start.weekday())%7)
                days.append(first.strftime('%Y%m%d'))
    assert len(days)==19
    return days

def calendar_tuesday():
    return 1

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scope',choices=('fixed','first_tuesday'))
    parser.add_argument('--attempts',type=int,default=3)
    options=parser.parse_args()
    root=ROOT/('fixed_fixture' if options.scope=='fixed' else 'coverage_first_tuesday')
    root.mkdir(exist_ok=True)
    days=FIXED if options.scope=='fixed' else first_tuesdays()
    cases=[make_case(d,h) for d in days for h in HOURS]
    registry={'dates':list(days),'cycles_utc':list(HOURS),'station':STATION,'maximum_workers':2,'attempts_cap':options.attempts,
        'scope':options.scope,'issue_note':'BUFKIT embeds UTC initialization/valid clocks. HTTP Date is the current retrieval date and cannot be treated as historical operational publication. Require historical per-cycle clock or replay a conservative lag.'}
    (root/'registration.json').write_text(json.dumps(registry,indent=2)+'\n')
    prior={r['label']:r for r in json.loads((ROOT/'iowa_receipts.json').read_text()) if r.get('status')==200}
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        retrieved=list(pool.map(lambda pair:fetch(*pair,root,options.scope=='fixed',prior,options.attempts),cases))
    elapsed=round(time.monotonic()-start,3)
    receipt={'registration':registry,'elapsed_seconds':elapsed,'available':sum(bool(rows) for _,rows in retrieved),
             'requested':len(cases),'source':[info for info,_ in retrieved]}
    (root/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    all_rows=[row for _,rows in retrieved for row in rows]
    if all_rows:
        with (root/'surface_preview.csv').open('w',newline='') as out:
            writer=csv.DictWriter(out,fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
    print(receipt['available'],receipt['requested'],elapsed,flush=True)
