"""Read all 18 original daily-extension headers and extract complete net solar GRIB1 messages."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date,datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path
from urllib.request import Request,urlopen
from zoneinfo import ZoneInfo
import json
import math
import re

import eccodes

ROOT=Path(__file__).parent/'ecmwf_extension_proof'
ROOT.mkdir(exist_ok=True)
ARCH='https://osdf-director.osg-htc.org/ncar/gdex/d113000/extension'
NATIVE=6553708
COUNT=18
SIZE=NATIVE*COUNT
DAYS=('20121218','20130815','20140515')
LOCAL=ZoneInfo('Australia/Sydney')
SITES={'Black Mountain':(-35.275,149.113),'Namadgi':(-35.392,149.067),'Wombat Hill':(-35.534,149.155)}

def range_get(url, request_range, limit):
    request=Request(url,headers={'Range':'bytes='+request_range})
    with urlopen(request,timeout=35) as response:
        assert response.status==206
        headers={k.lower():v for k,v in response.headers.items() if k.lower() in ('date','last-modified','etag','content-range','content-type','server')}
        raw=response.read(limit+1)
        effective=response.geturl()
    assert len(raw)<=limit
    return raw,headers,effective

def digest(data):
    return sha256(data).hexdigest()

def elevation_dot(time,lat,lon):
    ref=math.radians(360/365*(time.timetuple().tm_yday-1+(time.hour-12)/24))
    eqtime=229.18*(0.000075+0.001868*math.cos(ref)-0.032077*math.sin(ref)-0.014615*math.cos(2*ref)-0.040849*math.sin(2*ref))
    sun=0.006918-0.399912*math.cos(ref)+0.070257*math.sin(ref)-0.006758*math.cos(2*ref)+0.000907*math.sin(2*ref)-0.002697*math.cos(3*ref)+0.00148*math.sin(3*ref)
    angle=math.radians((time.hour*60+time.minute+0.5+eqtime+4*lon)/4-180)
    lat=math.radians(lat)
    return math.sin(lat)*math.sin(sun)+math.cos(lat)*math.cos(sun)*math.cos(angle)

def daylight(native_start,native_end,forecast_date):
    first=datetime.combine(forecast_date,datetime.min.time(),tzinfo=LOCAL)
    last=datetime.combine(forecast_date+timedelta(days=1),datetime.min.time(),tzinfo=LOCAL)
    start=first.astimezone(timezone.utc)
    stop=last.astimezone(timezone.utc)
    window=[]
    now=start
    while now<stop:
        sun=elevation_dot(now,*SITES['Black Mountain'])
        if sun>0:
            window.append((now,sun,native_start<=now<native_end))
        now+=timedelta(minutes=1)
    keep=[v for v in window if v[2]]
    return dict(target_local_date=forecast_date.isoformat(),issue_utc=start.isoformat(),
                dawn_local=window[0][0].astimezone(LOCAL).isoformat(),last_sunlit_minute_local=window[-1][0].astimezone(LOCAL).isoformat(),
                daylight_minutes=len(window),window_overlap_daylight_minutes=len(keep),
                overlap_sin_elevation_fraction=round(sum(v[1] for v in keep)/sum(v[1] for v in window),4),
                anchor_availability_hours=[6,12],
                eligible_at_issue_plus6=native_start-timedelta(hours=6)<=start,
                eligible_at_issue_plus12=native_start<=start)

def inspect(day):
    url=f'{ARCH}/od_toga_fc_sfc_{day}.regn640.grb'
    raw,header,effective=range_get(url,','.join(f'{n*NATIVE}-{n*NATIVE+79}' for n in range(COUNT)),20_000)
    match=re.search(r'boundary="?([^;" ]+)',header['content-type'])
    parts=raw.split(b'\r\n--'+match[1].encode())
    fields=[]
    for i,part in enumerate(parts[1:-1]):
        line,body=part.split(b'\r\n\r\n',1)
        span=re.search(rb'Content-range: bytes (\d+)-(\d+)/(\d+)',line,re.I)
        assert tuple(map(int,span.groups()))==(i*NATIVE,i*NATIVE+79,SIZE)
        assert body.startswith(b'GRIB') and body[7]==1 and len(body)==80 and int.from_bytes(body[4:7],'big')==NATIVE
        p=body[8:]
        cycle=datetime((p[24]-1)*100+p[12],*p[13:17],tzinfo=timezone.utc)
        assert cycle.strftime('%Y%m%d%H')==day+'12' and p[4]==98
        fields.append(dict(message=i,offset=i*NATIVE,bytes=NATIVE,center=p[4],table=p[3],parameter=p[8],
                     unit_of_time=p[17],P1=p[18],P2=p[19],TRI=p[20],reference_utc=cycle.isoformat(),
                     header_sha256=digest(body),first_80_bytes_hex=body.hex()))
    assert len(fields)==COUNT and {x['TRI'] for x in fields}=={5}
    print(day,'true native fields',[(row['parameter'],row['P1'],row['P2'],row['TRI']) for row in fields],flush=True)
    candidates=[x for x in fields if x['table']==128 and x['parameter'] in (164,169,176)]
    count_summary=[]
    for selected in candidates:
        count_summary.append(decode_candidate(day,selected,url))
    return {'date':day,'url':url,'total_original_object_bytes':SIZE,'header_response':header,
            'header_effective_url':effective,'header_response_sha256':digest(raw),'all_headers':fields,
            'selected':count_summary,'historical_publication_receipt':None}

def decode_candidate(day,selected,url):
    start=selected['offset']
    message,response,redir=range_get(url,f'{start}-{start+NATIVE-1}',NATIVE)
    assert response['content-range']==f'bytes {start}-{start+NATIVE-1}/{SIZE}'
    assert message.startswith(b'GRIB') and message.endswith(b'7777') and digest(message[:80])==selected['header_sha256']
    filename=ROOT/(day+f'_p{selected["parameter"]}.grb')
    filename.write_bytes(message)
    gid=eccodes.codes_new_from_message(message)
    required=('edition','centre','paramId','name','shortName','units','dataDate','dataTime','stepType','stepRange','startStep','endStep','validityDate','validityTime','gridType','Ni','Nj')
    decoded={k:eccodes.codes_get(gid,k) for k in required}
    values={}
    for site,(lat,lon) in SITES.items():
        nearest=eccodes.codes_grib_find_nearest(gid,lat,lon)[0]
        values[site]={k:float(nearest[k]) for k in ('lat','lon','value','distance')}
        values[site]['mean_W_m2_for_24h']=round(values[site]['value']/86400,3)
    eccodes.codes_release(gid)
    ref=datetime.fromisoformat(selected['reference_utc'])
    begin=ref+timedelta(hours=selected['P1'])
    end=ref+timedelta(hours=selected['P2'])
    second=ref.astimezone(LOCAL).date()+timedelta(days=1)
    third=second+timedelta(days=1)
    parsed={'date':day,'url':url,'selection':selected,'message_url_effective':redir,'message_http_headers':response,'artifact':filename.name,
           'message_sha256':digest(message),'decoded':decoded,'values_by_site':values,
           'valid_start_utc':begin.isoformat(),'valid_end_utc':end.isoformat(),
           'local_day_overlap':[daylight(begin,end,d) for d in (second,third)],
           'historical_publication_receipt':None,
           'coverage_method':'One-minute geometric center above horizon and positive sine-elevation weights. This is daylight geometry, not measured irradiance.'}
    print(day,decoded,values,parsed['local_day_overlap'],parsed['message_sha256'],flush=True)
    return parsed

with ThreadPoolExecutor(max_workers=2) as pool:
    observations=list(pool.map(inspect,DAYS))
(ROOT/'native_receipts.json').write_text(json.dumps(observations,indent=2)+'\n')
