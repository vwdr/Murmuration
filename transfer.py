"""Standalone renderer interchange. Pure standard library, no PyTorch dependency."""
import argparse
import csv
import gzip
import json
from pathlib import Path


def export_positions(source,destination):
    src = Path(source)
    opener = gzip.open if src.suffix=='.gz' else open
    with opener(src,'rt') as f:
        m = json.load(f)
    if m.get('schema')!='murmuration.flight.1':
        raise ValueError('Unknown mission format')
    with open(destination,'w',newline='') as out:
        w = csv.writer(out,lineterminator='\n')
        w.writerow(['seconds','vehicle','x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s','mass_kg'])
        for frame in m['frames']:
            for i,(r,v,mass) in enumerate(zip(frame['offset_m'],frame['velocity_m_s'],
                                               frame['mass_kg'],strict=True)):
                # Right-handed ECI +Z points at the target. Use left-handed Y up.
                w.writerow([frame['time_s'],i+1,r[0],r[2],r[1],v[0],v[2],v[1],mass])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('destination')
    args = p.parse_args()
    export_positions(args.source,args.destination)
