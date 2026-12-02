"""Acquire original Category 105 PREPBUFR messages in a bounded weekly pilot."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen
import json
import time

ROOT = Path(__file__).parent
DATES = tuple(f'{y}{m:02}{d:02}' for y,m,days in (
    (2012,11,(6,13,20,27)),(2013,1,(8,15,22,29)),(2013,2,(5,12,19,26)),(2013,3,(5,12,19,26))) for d in days)
HOSTS = ('https://ncar.nationalresearchplatform.org:8443','https://dtn-pas.denv.nrp.internet2.edu:8443',
         'https://osdf-director.osg-htc.org')
CHUNK = 2**21
CAT = 105


def inspect_frames(raw, absolute_start=0):
    cursor=0
    while (i:=raw.find(b'BUFR',cursor))!=-1:
        n=int.from_bytes(raw[i+4:i+7],'big')
        end=i+n
        if (n<24 or end>len(raw) or raw[i+7]!=3 or raw[i+12:i+14]!=bytes((3,7)) or raw[end-4:end]!=b'7777'):
            cursor=i+4
            continue
        yield raw[i+16],i+absolute_start,n,raw[i:end]
        cursor=end


def consecutive(numbers):
    return all(p<=q for p,q in zip(numbers,numbers[1:]))


class Source:
    def __init__(self, date):
        self.date=date
        self.path=f'/ncar/gdex/d337000/prepnr/{date[:4]}/prepbufr.gdas.{date}00.nr'
        self.url=HOSTS[-1]+self.path
        self.ranges=[]
        self.size=None
        self.deadline=time.monotonic()+95
        control=ROOT.parent/'amv-pretest-march2013'/f'prepbufr.gdas.{date}00.nr'
        self.local_bytes=control.read_bytes() if control.is_file() else None
        self.original_full_sha256=None
        if self.local_bytes is not None:
            self.original_full_sha256=sha256(self.local_bytes).hexdigest()
            receipt=json.loads(control.with_name(date+'_source.json').read_bytes())
            if receipt['original_sha256']!=self.original_full_sha256:
                raise ValueError(f'{control.name} mismatched accepted fixture digest')
            self.size=len(self.local_bytes)

    def read(self, lo, hi):
        if self.local_bytes is not None:
            data=self.local_bytes[lo:hi+1]
            self.ranges.append({'start':lo,'end':hi,'sha256':sha256(data).hexdigest(),'mirror':'verified_full_local_control'})
            return data
        errors=[]
        for host in HOSTS:
            if time.monotonic()>=self.deadline:
                break
            try:
                req=Request(host+self.path,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'Mozilla/5.0'})
                with urlopen(req,timeout=9) as reply:
                    raw=reply.read(hi-lo+2)
                    span=reply.headers.get('Content-Range','')
                    expected=f'bytes {lo}-{hi}/'
                    if reply.status!=206 or not span.startswith(expected) or len(raw)!=hi-lo+1:
                        raise ValueError(f'HTTP {reply.status}, {span}, length {len(raw)}')
                    total=int(span[len(expected):])
                    if self.size is not None and total!=self.size:
                        raise ValueError(f'Original size changed from {self.size} to {total}')
                    self.size=total
                    self.ranges.append({'start':lo,'end':hi,'sha256':sha256(raw).hexdigest(),'mirror':reply.geturl(),
                        'retry_errors':errors})
                    return raw
            except Exception as exc:
                errors.append(f'{host} {exc!r}')
        if hi-lo+1>1024*1024 and time.monotonic()<self.deadline:
            mid=(lo+hi)//2
            return self.read(lo,mid)+self.read(mid+1,hi)
        raise RuntimeError(f'{self.date}, original byte range {lo}-{hi}, {errors}')


def snapshot(date):
    started=time.monotonic()
    base=ROOT/'cycles'/date
    done=base/'receipt.json'
    if done.exists():
        saved=json.loads(done.read_text())
        if sha256((base/'satwnd.bufr').read_bytes()).hexdigest()!=saved['original_messages_sha256']:
            raise ValueError(f'Cached category output digest mismatch on {date}')
        return saved
    source=Source(date)
    prefix=source.read(0,65535)
    header=list(inspect_frames(prefix))
    tables=[r for r in header if r[0]==11]
    if not tables or not any(r[0]!=11 for r in header):
        raise ValueError(f'Original embedded DX dictionaries not complete on {date}')
    offsets={}
    def block(i):
        if i not in offsets:
            start=i*CHUNK
            offsets[i]=source.read(start,min(start+CHUNK,source.size)-1)
        return offsets[i]
    i=1
    while True:
        initial=[r[0] for r in inspect_frames(block(i))]
        if not initial:
            raise ValueError(f'No complete native frames in locating block {i}')
        if CAT in initial or i==0:
            if initial[0]>=CAT and i>0:
                i-=1
            break
        i+=1 if initial[-1]<CAT else -1
        if not 0<=i<(source.size+CHUNK-1)//CHUNK:
            raise ValueError('Unable to bracket Category 105')
    j=i
    while True:
        later=[r[0] for r in inspect_frames(block(j))]
        if later and later[-1]>CAT:
            break
        j+=1
        if j*CHUNK>=source.size:
            raise ValueError('No original data category after SATWND')
    aggregate=b''.join(block(k) for k in range(i,j+1))
    frames=list(inspect_frames(aggregate,i*CHUNK))
    values=[r[0] for r in frames if r[0]!=11]
    selected=[r for r in frames if r[0]==CAT]
    if not selected or not consecutive(values) or not any(c<CAT for c in values) or not any(c>CAT for c in values):
        raise ValueError(f'No sorted Category 105 span with adjacent categories on {date}')
    if any(q[1]-p[1]-p[2]>20 for p,q in zip(selected,selected[1:])):
        raise ValueError(f'Discontinuous Category 105 original extent on {date}')
    guards=[]
    source_end=selected[-1][1]+selected[-1][2]
    for lo in sorted({max(j*CHUNK,min(source.size-24576,x)) for x in (source.size*3//4,source.size-24576)}):
        types=[r[0] for r in inspect_frames(source.read(lo,lo+24575),lo)]
        if lo>source_end and (not types or min(types)<=CAT or not consecutive(types)):
            raise ValueError(f'Native sort guard failed after the Category 105 extent at {date}/{lo}: {types}')
        guards.append({'range_start':lo,'categories':sorted(set(types))})
    original=bytearray()
    frame_offsets=[]
    for category,offset,n,raw in [*tables,*selected]:
        frame_offsets.append([offset,n])
        original.extend(raw)
    base.mkdir(parents=True,exist_ok=True)
    (base/'satwnd.bufr').write_bytes(original)
    (base/'frame_offsets.json').write_text(json.dumps(frame_offsets,separators=(',',':'))+'\n')
    result={'date':date,'cycle':datetime.strptime(date,'%Y%m%d').replace(tzinfo=timezone.utc).isoformat(),
        'archive_url':source.url,'original_object_bytes':source.size,'full_object_sha256':source.original_full_sha256,
        'original_category_105_extent':[selected[0][1],source_end-1],'dictionary_count':len(tables),
        'category_105_frames':len(selected),'source_class_order_sampled':sorted(set(values)),'post_span_guards':guards,
        'original_messages_sha256':sha256(original).hexdigest(),'original_messages_bytes':len(original),
        'source_ranges':source.ranges,'source_read_bytes':sum(v['end']-v['start']+1 for v in source.ranges),
        'seconds':round(time.monotonic()-started,3)}
    done.write_text(json.dumps(result,indent=2)+'\n')
    return result


def work(day):
    try:
        output=snapshot(day)
        print(day,'ok',output['category_105_frames'],output['source_read_bytes'],output['original_object_bytes'],output['seconds'],flush=True)
        return output
    except Exception as exc:
        print(day,'error',repr(exc),flush=True)
        return {'date':day,'error':repr(exc)}


if __name__=='__main__':
    started=time.monotonic()
    # One request at a time per worker, two network workers total.
    with ThreadPoolExecutor(2) as workers:
        results=list(workers.map(work,DATES))
    output={'fixed_cycles':list(DATES),'elapsed_seconds':round(time.monotonic()-started,3),'cycles':results}
    (ROOT/'acquisition.json').write_text(json.dumps(output,indent=2)+'\n')
