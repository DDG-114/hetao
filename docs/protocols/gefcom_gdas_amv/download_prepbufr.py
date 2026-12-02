import concurrent.futures,json,os,pathlib,time,urllib.request,hashlib
p=pathlib.Path(__file__).parent
base='/ncar/gdex/d337000/prepnr/2013/prepbufr.gdas.2013111406.nr'
servers=['https://dtn-pas.denv.nrp.internet2.edu:8443','https://ncar-cache.nationalresearchplatform.org:8443','https://osdf-director.osg-htc.org','https://osdf-director.osg-htc.org/api/v1.0/director/origin']
total=29187728
length=2**21

def part(i):
 lo=i*length; hi=min(lo+length,total)-1
 output=p/f'part_prep_{i:03}.bin'; expected=hi-lo+1
 if output.is_file() and output.stat().st_size==expected:
  return {'index':i,'range':[lo,hi],'resume_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
 for attempt in range(2):
  for server in servers:
   try:
    req=urllib.request.Request(server+base,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'Mozilla/5.0'})
    with urllib.request.urlopen(req,timeout=14) as r:
     val=r.read(expected+1)
     if r.status!=206 or len(val)!=expected or r.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{total}':
      raise ValueError((r.status,len(val),r.headers.get('Content-Range')))
     output.write_bytes(val)
     print(i,len(val),r.url,flush=True)
     return {'index':i,'range':[lo,hi],'source':r.url,'sha256':hashlib.sha256(val).hexdigest()}
   except Exception as e: last=e
 raise RuntimeError((i,repr(last)))

if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(8) as pool: rows=list(pool.map(part,range((total+length-1)//length)))
 dest=p/'prepbufr.gdas.2013111406.nr'
 with dest.open('wb') as d:
  for i in range(len(rows)): d.write((p/f'part_prep_{i:03}.bin').read_bytes())
 assert dest.stat().st_size==total
 (p/'prepbufr_range_receipts.json').write_text(json.dumps({'url':'https://osdf-director.osg-htc.org'+base,'original_bytes':total,'full_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'ranges':rows},indent=2)+'\n')
