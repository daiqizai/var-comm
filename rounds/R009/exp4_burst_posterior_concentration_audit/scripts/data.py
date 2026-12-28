"""Read the pinned development manifest and only its station files."""
from pathlib import Path
import gzip
import hashlib
import json
import re
import numpy as np

DIGEST = '55e3f48374594afe5e623cd59870dcf9d86e55b2a19589249f26c0f0b3da6031'
DAYS = np.cumsum([0,31,28,31,30,31,30,31,31,30,31,30])
AA1 = re.compile(rb'AA101([0-9]{4})')
CHANNELS = ['TMP_C', 'DEW_C', 'SLP_hPa', 'AA1_precip_mm']


def spans(b):
    return np.flatnonzero(np.diff(np.r_[False, b, False])).reshape(-1, 2)


def grid(blob):
    # UTC hour buckets. Prefer routine hourly METAR, then latest minute per field.
    x = np.full((8760, 4), np.nan)
    ranks = np.full(x.shape, -1, dtype=int)
    for line in gzip.decompress(blob).splitlines():
        if line[15:19] != b'2023':
            continue
        t = 24 * (DAYS[int(line[19:21])-1]+int(line[21:23])-1)+int(line[23:25])
        rank = 60*(line[41:46] == b'FM-15')+int(line[25:27])
        aa = AA1.search(line[105:].split(b'REM',1)[0])
        for c,raw in enumerate((line[87:92],line[93:98],line[99:104],aa[1] if aa else b'')):
            if raw in (b'', b'+9999', b'99999', b'9999') or ranks[t,c] > rank:
                continue
            x[t,c], ranks[t,c] = int(raw)/10, rank
    missing = np.isnan(x)
    for c in range(4):
        for a,b in spans(missing[:,c]):
            if a and b < 8760 and b-a <= 3:
                x[a:b,c] = np.linspace(x[a-1,c],x[b,c],b-a+2)[1:-1]
    return x, missing


def read(local):
    local = Path(local)
    raw = (local/'splits/R009/dev_only/exp4_dev_manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError('Unexpected development manifest')
    manifest = json.loads(raw)
    seen = set()
    out = {}
    for role in ('dev_train', 'dev_eval'):
        stations = manifest[role+'_stations']
        assert len(stations) == 32
        out[role] = []
        for i,entry in enumerate(stations):
            assert entry['role']==role and entry['station_id'] not in seen
            seen.add(entry['station_id'])
            path = local/entry['rel_gz']
            assert not path.is_symlink() and path.resolve().is_relative_to(local.resolve())
            blob = path.read_bytes()
            if hashlib.sha256(blob).hexdigest() != entry['sha256']:
                raise ValueError('Station checksum mismatch')
            x,missing = grid(blob)
            wins = [(s,x[s:s+336]) for s in range(0,8760-335,672)
                    if np.isfinite(x[s:s+336]).all()]
            out[role].append((i,wins,dict(index=i, valid_starts=[s for s,_ in wins],
                             missing=missing.sum(0).tolist(), residual=np.isnan(x).sum(0).tolist())))
    return out


def events(x):
    return tuple((int(a),int(b-a),float(x[a:b,3].max())) for a,b in spans(x[:,3]>=1))


def fronts(x):
    d = np.abs(x[6:]-x[:-6])
    return (d[:,2]>=6)|(d[:,0]>=8)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir',required=True)
    for name,stations in read(parser.parse_args().local_dir).items():
        xs = [x for _,wins,_ in stations for _,x in wins]
        print(name,len(xs),[len(w) for _,w,_ in stations])
        print('empty',[info for _,w,info in stations if not w])
        e = [v for x in xs for v in events(x)]
        print('events',len(e),'duration',max(d for a,d,p in e),'per window',max(map(lambda x: len(events(x)),xs)))
        print(np.percentile(np.vstack(xs),[0,5,50,95,100],axis=0))
