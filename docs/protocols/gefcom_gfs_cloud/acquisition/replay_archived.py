"""Read archived BUFKIT originals and recreate the two weather tables offline."""
from hashlib import sha256
from pathlib import Path
import csv
import json
import sys

from canberra_bufkit import parse

KIT = Path(__file__).resolve().parent

def rebuild(index, archive, output):
    with index.open(newline='') as source:
        cycles=list(csv.DictReader(source))
    result=[]
    missing=0
    for case in cycles:
        path=archive/case['native_path']
        data=path.read_bytes()
        if sha256(data).hexdigest()!=case['raw_sha256'] or len(data)!=int(case['raw_bytes']):
            raise ValueError(f'Original bytes differ from the index for {case["cycle_utc"]}')
        expected=case['status']=='available'
        try:
            facts,rows=parse(data,case['date'],case['cycle_utc'][11:13])
        except AssertionError:
            if expected:
                raise
            missing+=1
            continue
        if not expected:
            raise ValueError(f'A frozen fallback unexpectedly passed for {case["cycle_utc"]}')
        for field in ('grid_lat','grid_lon','grid_elevation_m','max_lead_h'):
            if float(case[field])!=float(facts[field]):
                raise ValueError(f'{field} differs from the index for {case["cycle_utc"]}')
        result.extend(rows)
    with output.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(result[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    return {'nominal_cycles':len(cycles),'available_cycles':len(cycles)-missing,
            'rows':len(result),'sha256':sha256(output.read_bytes()).hexdigest()}

if __name__=='__main__':
    archive=Path(sys.argv[1])
    output=Path(sys.argv[2])
    output.mkdir(parents=True,exist_ok=True)
    verification={}
    for cohort in ('development','formal'):
        verification[cohort]=rebuild(KIT/(cohort+'_cycle_index.csv'),archive,output/(cohort+'_surface.csv'))
    print(json.dumps(verification,indent=2))
