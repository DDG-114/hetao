"""Audit original NCEP GDAS categories and the signal from JMA satellite winds."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from collections import Counter
import json
import earth2bufr

ROOT = Path(__file__).parent
RAW = ROOT/'prepbufr.gdas.2013111406.nr'
FIXTURE = ROOT/'canberra_mtsat_amv_20131114_06.json'
ARCHIVE = 'https://osdf-director.osg-htc.org/ncar/gdex/d337000/prepnr/2013/prepbufr.gdas.2013111406.nr'
CYCLE = datetime(2013,11,14,6,tzinfo=timezone.utc)
AIRPORT = (-35.3106,149.1970)
PLATFORMS = {171:'MTSAT-1R',172:'MTSAT-2'}
TYPES = {242:'visible cloud drift',250:'water-vapor imager',252:'longwave infrared cloud drift'}


def distance_km(lat,lon):
    dy,dx=radians(lat-AIRPORT[0]),radians(lon-AIRPORT[1])
    return 2*6371*asin(sqrt(sin(dy/2)**2 + cos(radians(lat))*cos(radians(AIRPORT[0]))*sin(dx/2)**2))


def source_frames(path):
    raw=path.read_bytes()
    frames=[]
    for frame in earth2bufr.get_metadata(path).messages:
        original=raw[frame.offset:frame.offset+frame.size_bytes]
        if not (original[:4]==b'BUFR' and original[-4:]==b'7777'):
            raise ValueError('Invalid original BUFR frame boundaries')
        frames.append(frame)
    return raw,frames


def normalize(row):
    obstime=CYCLE+timedelta(seconds=round(row['DHR']*3600))
    return {'id':row['SID'],'satellite':PLATFORMS[int(row['SAID'])],
            'observation':TYPES.get(int(row['TYP']),str(row['TYP'])),'observation_utc':obstime.isoformat(),
            'lat':row['YOB'],'lon':row['XOB'],'distance_km':round(distance_km(row['YOB'],row['XOB']),2),
            'pressure_hpa':row['POB'],'u_mps':row['UOB'],'v_mps':row['VOB'],'wqm':int(row['WQM']),
            'source_message_index':int(row['_source_message_index']),'source_subset_index':int(row['_source_subset_index'])}


if __name__=='__main__':
    raw,frames=source_frames(RAW)
    observed=[]
    total=0
    with earth2bufr.open_bufr(RAW) as handle:
        for batch in handle.iter_batches(data_category_filter=[105],messages_per_batch=128):
            flat=earth2bufr.flatten_batch(batch)
            for row in flat.to_pylist():
                total+=1
                if row['SAID'] in PLATFORMS and row['UOB'] is not None and row['VOB'] is not None:
                    if not all(row[k] is not None for k in ('XOB','YOB','DHR','WQM')):
                        continue
                    observed.append(normalize(row))
    observed.sort(key=lambda x:x['distance_km'])
    within=[v for v in observed if v['distance_km']<=350]
    selected=within if within else observed[:6]
    frame_ids=sorted({r['source_message_index'] for r in selected})
    by_index={f.source_message_index:f for f in frames}
    messages=[]
    dictionaries=[f for f in frames if f.data_category==11]
    out=bytearray()
    for frame in [*dictionaries,*[by_index[n] for n in frame_ids]]:
        earliest=datetime(frame.year,frame.month,frame.day,frame.hour,frame.minute,tzinfo=timezone.utc) if frame.data_category==105 else None
        assert earliest is None or earliest==CYCLE
        original=raw[frame.offset:frame.offset+frame.size_bytes]
        out.extend(original)
        messages.append({'source_message_index':frame.source_message_index,'original_byte_offset':frame.offset,
             'length':len(original),'sha256':sha256(original).hexdigest(),'centre':frame.center,
              'subcentre':frame.sub_center,'edition':frame.edition,'data_category':frame.data_category,'subsets':frame.subsets})
    target=ROOT/'canberra_mtsat_amv_native_messages.bufr'
    target.write_bytes(out)
    counts=Counter((v['satellite'],v['observation']) for v in observed)
    note={'source':ARCHIVE,'original_file_bytes':len(raw),'original_file_sha256':sha256(raw).hexdigest(),
          'assimilation_cycle_utc':CYCLE.isoformat(), 'raw_sample_sha256':sha256(out).hexdigest(),
          'observational_type':'original as-ingested JMA AMV fields inside NCEP operational PREPBUFR, no forward forecast lead',
          'timing':'DHR gives observation relative to analysis cycle. Historical standalone per-report receipt was not present. GDAS conventional cutoff is cycle plus 6h. Operational receiving timing can use a conservative extra release margin as a sensitivity only, or use direct WMO receipts when available.',
          'all_category_105_rows':total,'mtsat_coverage_counts':{str(k):v for k,v in counts.items()},'within_350km':len(within),
          'region_nearest_sample':selected,'sample_original_message_receipts':messages}
    FIXTURE.write_text(json.dumps(note,indent=2)+'\n')
    print('all SATWND',total,'MTSAT',len(observed),'within 350km',len(within),'first three',selected[:3],'raw sha',sha256(out).hexdigest())
