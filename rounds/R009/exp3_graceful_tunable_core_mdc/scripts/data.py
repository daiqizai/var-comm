"""Pinned dev-only input and zero-state causal prediction."""
import hashlib
import io
import json
from pathlib import Path
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, lfilter
from scipy.linalg import solve_toeplitz

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/dev.json').read_text())
N, K, RATE = CFG['window'], CFG['lpc_order'], CFG['sample_rate']
assert (N, K, RATE) == (3648, 12, 16000)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def manifest(root):
    rel = Path('splits/R009/dev_only/exp3_dev_manifest.json')
    p = root / rel
    assert p.resolve() == p
    b = p.read_bytes()
    assert sha(b) == CFG['manifest_sha256']
    d = json.loads(b)
    assert d['split'] == 'dev_only' and d['experiment'] == CFG['experiment']
    clips = d['clips']
    assert Counter(c['fold'] for c in clips) == {i: 96 for i in range(1, 5)}
    assert len({c['sha256'] for c in clips}) == len(clips)
    sources = {}
    for c in clips:
        f, s, cat = c['fold'], c['src_file'], c['category']
        assert c['role'] == {1:'dev_train', 2:'dev_train', 3:'dev_cal', 4:'dev_eval'}[f]
        assert cat in CFG['positive'] + CFG['negative']
        assert c['cohort'] == ('impulsive_positive' if cat in CFG['positive']
                               else 'stationary_negative_control')
        assert sources.setdefault(s, (f, cat)) == (f, cat)
        assert s.isdigit() and c['filename'].startswith(f'{f}-{s}-')
        path = Path(c['rel_wav'])
        assert not path.is_absolute() and '..' not in path.parts
        assert path.name == c['filename'] and path.suffix == '.wav'
        assert path.parts[0] == 'datasets' and path.parent.name == 'audio'
    return clips


def audio(root, c):
    assert c['fold'] in (1, 2, 3, 4)
    p = root / c['rel_wav']
    assert p.resolve() == p and p.name.startswith(str(c['fold']) + '-')
    b = p.read_bytes()
    assert sha(b) == c['sha256']
    rate, x = wavfile.read(io.BytesIO(b))
    assert x.dtype == np.int16 and len(x) == 5 * rate
    x = x.astype(float) / 32768
    if x.ndim == 2:
        x = x.mean(1)
    x = resample_poly(x, RATE, rate)
    assert x.shape == (5*RATE,)
    return x


def fit_lpc(waves):
    ac = np.array([sum(x[k:] @ x[:len(x)-k] for x in waves) for k in range(K+1)])
    a = solve_toeplitz(ac[:-1], ac[1:])
    assert max(abs(np.roots(np.r_[1., -a]))) < 1
    return np.r_[1., -a]


@dataclass
class Clip:
    info: dict
    start: int
    x: np.ndarray
    v: np.ndarray


def window(c, x, filt):
    energy = np.r_[0., np.cumsum(x*x)]
    i = int(np.argmax(energy[N:] - energy[:-N]))
    x = x[i:i+N].copy()
    v = lfilter(filt, [1.], x)
    assert np.allclose(lfilter([1.], filt, v), x) and v.std() > 0
    return Clip(c, i, x, v)
