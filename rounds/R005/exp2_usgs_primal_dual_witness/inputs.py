"""Pinned dev-only input, disjoint PRNG streams and paired stationary losses."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import numpy as np

DEV_HASH = 'ad7178f77496f47999a4ea7a3585e73bcf8eec0d07c9fc696b9a9fb112408806'
PRIOR, TEST, CHANNEL, BOOT = 500217, 811293, 712991, 172356
SIZES = (16, 32, 64, 96)
CHANNELS = ('IID', 'GE4')
BUDGETS = (32, 16, 64)


def arguments():
    p = argparse.ArgumentParser()
    for name in ('manifest', 'data', 'raw'):
        p.add_argument('--'+name, type=Path, required=True)
    return p.parse_args()


def tiles(args):
    path = args.manifest
    assert path.name == 'exp2_usgs_dem_dev_manifest.json' and path.parent.name == 'dev_only'
    assert not path.is_symlink()
    doc = path.read_bytes()
    if hashlib.sha256(doc).hexdigest() != DEV_HASH:
        raise ValueError('Unexpected dev manifest')
    m = json.loads(doc)
    assert m['split'] == 'dev' and len(set(r['cell'] for r in m['regions'])) == len(m['regions']) == 12
    spec = m['subtile_spec']
    for region in m['regions']:
        f = args.data/region['npy_file']
        assert not f.is_symlink() and f.parent == args.data
        z = np.load(io.BytesIO(f.read_bytes()), allow_pickle=False)
        assert z.dtype == np.float32 and z.shape == (512, 512)
        assert hashlib.sha256(z.tobytes()).hexdigest() == region['sha256']
        assert np.isfinite(z).all() and z.min() > -500 and z.max() < 9000
        assert abs(z.min()-region['min_m']) < .002 and abs(z.max()-region['max_m']) < .002
        used = np.zeros_like(z, bool)
        for index, (i, j) in enumerate(spec['primary_128_offsets']+[spec['sensitivity_256_offset']]):
            n = 128 if index < 4 else 256
            if n == 128:
                assert not used[i:i+n, j:j+n].any()
                used[i:i+n, j:j+n] = True
            yield region['cell']+'_'+str(index), z[i:i+n, j:j+n].copy()


def levels(a, b):
    return float(a)+(float(b)-float(a))*(np.arange(2, 9)/10)


def bins(z, ab):
    return np.searchsorted(levels(*ab), z, side='left').astype(np.uint8)


def windows(tile, n, seed, count=80):
    rng = np.random.default_rng([seed, *tile.encode()])
    result, positions = [], set()
    for i in range(count):
        h, w = SIZES[i//4 % 4], SIZES[i % 4]
        while True:
            x, y = int(rng.integers(n-h+1)), int(rng.integers(n-w+1))
            if (x, y) not in positions:
                break
        positions.add((x, y))
        result.append((x, y, x+h, y+w))
    return np.array(result, np.int32)


def traces(tile):
    rng = np.random.default_rng([CHANNEL, *tile.encode()])
    uniform = rng.random((2, 8, 64))
    lost = uniform < .2
    for i in range(1, 64):
        lost[1, :, i] = uniform[1, :, i] < np.where(lost[1, :, i-1], .75, .0625)
    return [[sum(int(flag) << i for i, flag in enumerate(row)) for row in g] for g in lost]
