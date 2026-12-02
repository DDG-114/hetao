"""Verify staged AMV outputs, timing and byte fidelity against full March controls."""
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from collections import Counter
from statistics import fmean
import gzip
import json
import math
from acquire_amv import ROOT, DATES


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


if __name__=='__main__':
    status=json.loads((ROOT/'features_receipt.json').read_bytes())
    for file,digest in status['sha256'].items():
        assert checksum(ROOT/file)==digest
    with gzip.open(ROOT/'amv_winds.csv.gz','rt',newline='') as handle:
        points=list(csv.DictReader(handle))
    aggregates=list(csv.DictReader((ROOT/'amv_features.csv').open(newline='')))
    groups={}
    identified=set()
    for row in points:
        cycle=datetime.fromisoformat(row['cycle_utc'])
        assert cycle.strftime('%Y%m%d') in DATES
        when=datetime.fromisoformat(row['observed_utc'])
        assert (when-cycle).total_seconds()==round(float(row['dhr_hours'])*3600)
        assert when<=datetime.fromisoformat(row['available_7h_utc'])==cycle+timedelta(hours=7)
        assert datetime.fromisoformat(row['available_12h_utc'])==cycle+timedelta(hours=12)
        pressure=float(row['pressure_hpa'])
        assert row['layer']==('high' if pressure<400 else 'middle' if pressure<700 else 'low')
        latitude0,longitude0=math.radians(-35.3106),math.radians(149.1970)
        lat,lon=math.radians(float(row['lat'])),math.radians(float(row['lon']))
        dot=math.sin(lat)*math.sin(latitude0)+math.cos(lat)*math.cos(latitude0)*math.cos(lon-longitude0)
        distance=6371*math.acos(min(1,max(-1,dot)))
        assert math.isclose(distance,float(row['distance_km']),rel_tol=0,abs_tol=0.00001)
        assert 0<=int(row['wqm'])<=2 and distance<=800
        key=tuple(row[k] for k in ('cycle_utc','satellite_id','band','report_id','lat','lon','dhr_hours','pressure_hpa'))
        assert key not in identified
        identified.add(key)
        for radius in (350,500,800):
            if distance<=radius:
                groups.setdefault((row['cycle_utc'],radius,row['band'],row['layer']),[]).append(row)
    controls={}
    for row in aggregates:
        key=row['cycle_utc'],int(row['radius_km']),row['band'],row['layer']
        raw=groups.pop(key,[])
        assert len(raw)==int(row['count'])
        if raw:
            for field in ('lat','lon','pressure_hpa','u_mps','v_mps','dhr_hours'):
                assert float(row['mean_'+field])==fmean(float(p[field]) for p in raw)
        else:
            assert row['mean_u_mps']==''
        if row['cycle_utc'].startswith('2013-03'):
            number=controls.setdefault(row['cycle_utc'][:10],Counter())
            number[int(row['radius_km']),row['band']]+=int(row['count'])
    assert not groups and len(points)==status['wind_rows'] and len(aggregates)==status['feature_rows']
    fixture_base=ROOT.parent/'amv-pretest-march2013'
    original=json.loads((fixture_base/'amv_pretest_march2013.json').read_bytes())
    receipts={}
    for item in status['complete_cycles']:
        date=item['date']; c=ROOT/'cycles'/date
        receipt=json.loads((c/'receipt.json').read_bytes())
        compact=(c/'satwnd.bufr').read_bytes()
        assert sha256(compact).hexdigest()==receipt['original_messages_sha256']
        radius=controls.get(date[:4]+'-'+date[4:6]+'-'+date[6:])
        if radius is not None:
            reference=next(x for x in original['outcomes'] if x['date']==date)
            for distance,counts in reference['observations']['wqm_le2_by_radius_km_and_channel'].items():
                assert counts=={kind:radius[int(distance),kind] for kind in ('IR','VIS','WV')}
            whole=(fixture_base/reference['file']).read_bytes()
            assert sha256(whole).hexdigest()==reference['source']['original_sha256']
            expected=b''.join(whole[o:o+n] for o,n in json.loads((c/'frame_offsets.json').read_bytes()))
            assert expected==compact
        receipts[date]={'receipt_sha256':checksum(c/'receipt.json'),'frame_offsets_sha256':checksum(c/'frame_offsets.json'),
            'native_subset_sha256':checksum(c/'satwnd.bufr'),'checked_against_full_original':radius is not None}
    final={'feature_group_rows':len(aggregates),'accepted_wind_rows':len(points),'control_cycles':list(controls),
          'source_and_offsets':receipts,'staged_table_hashes':status['sha256']}
    (ROOT/'verification.json').write_text(json.dumps(final,indent=2)+'\n')
    print(f'Verified {len(receipts)} cycle subsets, {len(points)} raw rows, {len(aggregates)} feature rows, {len(controls)} full control archives.')
