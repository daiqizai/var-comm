"""Read only manifest-authorized pairs. EDF headers and TALs use standard Python."""
import hashlib
import json
import os
from pathlib import Path
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import periodogram

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/protocol.json').read_text())
STAGE = dict(W=0, **{'1': 1, '2': 2, '3': 3, '4': 3, 'R': 4})
CHANNELS = ['EEG Fpz-Cz', 'EEG Pz-Oz', 'EOG horizontal']


def read_edf(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    first, size, n = raw[:256], int(raw[184:192]), int(raw[252:256])
    pos, fields = 256, []
    for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
        fields.append([raw[i:i+width].decode('ascii').strip()
                       for i in range(pos, pos+n*width, width)])
        pos += n * width
    count = int(first[236:244])
    assert pos == size and len(raw)-size == 2*count*sum(map(int, fields[8]))
    return fields, count, float(first[244:252]), raw[size:]


def hypnogram(data, rec):
    fields, _, _, tal = data
    assert fields[0] == ['EDF Annotations']
    full_labels = np.full(rec['n_epochs_original_night'], -1, dtype=int)
    for event in tal.rstrip(b'\0').split(b'\0'):
        stamp, *texts = event.split(b'\x14')
        if b'\x15' not in stamp:
            continue
        start, duration = map(float, stamp.split(b'\x15'))
        for label in filter(None, texts):
            if label in (b'Movement time', b'Sleep stage ?'):
                continue
            assert label.startswith(b'Sleep stage ') and start % 30 == duration % 30 == 0
            full_labels[int(start/30):int((start+duration)/30)] = STAGE[label.decode().split()[-1]]
    offset = rec['record_offset_epochs']
    assert 0 <= offset <= len(full_labels)-rec['n_epochs_total']
    return full_labels[offset:offset+rec['n_epochs_total']]


def features(data, rec):
    f, n, seconds, payload = data
    ns = list(map(int, f[8]))
    assert n == rec['n_epochs_total'] == CFG['window'] and seconds == 30
    assert 2*sum(ns) == rec['record_bytes']
    assert hashlib.sha256(payload).hexdigest() == rec['raw_payload_sha256']
    samples = np.frombuffer(payload, dtype='<i2').reshape(n, sum(ns))
    eeg, extra = [], []
    for name in CHANNELS:
        j = f[0].index(name)
        assert ns[j] == 3000 and f[2][j] == 'uV'
        a, b, lo, hi = (float(f[k][j]) for k in (3, 4, 5, 6))
        p = sum(ns[:j])
        x = a + (samples[:, p:p+3000].astype(float)-lo)*((b-a)/(hi-lo))
        freq, psd = periodogram(x, fs=100, window='hann', axis=1)
        edges = CFG['EOG_Hz' if name.startswith('EOG') else 'EEG_Hz']
        power = [np.log10(psd[:, (freq >= left) & (freq < right)].sum(1)/30+1e-6)
                 for left, right in zip(edges, edges[1:])]
        sd = x.std(1)
        norm = (x-x.mean(1)[:, None])/(sd[:, None]+1e-9)
        kurt = np.log1p((norm**4).mean(1))
        if name.startswith('EOG'):
            peaks = np.abs(norm) > 3
            count = (peaks[:, 1:] & ~peaks[:, :-1]).sum(1)
            eog = np.column_stack(power + [np.log1p(count), kurt, sd])
        else:
            band = (freq >= .5) & (freq < 30)
            lf = np.log10(freq[band])
            v = lf-lf.mean()
            slope = np.log10(psd[:, band]+1e-6) @ v / (v@v)
            eeg.extend(power)
            extra.extend([slope, np.log10(sd**2+1e-6), kurt,
                          (np.diff(np.signbit(norm), axis=1)).mean(1)])
    return np.column_stack(eeg+extra), eog


def extract(job):
    base, rec = job
    sid = rec['subject_id']
    assert re.fullmatch('SC4[0-9]{2}', sid)
    def get(key, suffix):
        name = rec[key+'_file']
        assert re.fullmatch(sid+'[A-Z0-9]{3}-'+suffix+r'\.edf', name)
        path = base / name
        assert not path.is_symlink()
        return read_edf(path, rec[key+'_sha256'])
    y = hypnogram(get('hypnogram', 'Hypnogram'), rec)
    x, e = features(get('psg', 'PSG-W384'), rec)
    sleep = int(((y >= 1) & (y <= 4)).sum())
    assert sleep == rec['non_wake_sleep_epochs_in_window']
    indices = np.arange(rec['inbed_start_epoch'], rec['inbed_end_epoch'])
    indices = indices[y[indices] >= 0]
    assert len(indices) == rec['valid_inbed_epochs']
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
    return dict(id=sid, sleep=sleep, valid=len(indices),
                segments=[(x[i], e[i], y[i]) for i in runs if len(i)])


def load(workers):
    root = Path(os.environ['R010_LOCAL_ROOT']).resolve(strict=True)
    manifest = root / 'splits/R010/dev_only/exp1_dev_manifest.json'
    assert manifest.resolve() == manifest
    content = manifest.read_bytes()
    meta = json.loads(content)
    assert meta['experiment'] == CFG['experiment'] and meta['dataset_id'] == 'DS-039'
    assert meta['data_rel_dir'] == 'datasets/r010_raw/sleep_edfx_sc78'
    base = root / meta['data_rel_dir']
    assert base.resolve() == base
    ids = set()
    for part, n in CFG['subjects'].items():
        assert len(meta[part]) == n
        ids.update(rec['subject_id'] for rec in meta[part])
    assert len(ids) == 48
    with ProcessPoolExecutor(workers) as pool:
        data = {part: list(pool.map(extract, [(base, r) for r in meta[part]]))
                for part in CFG['subjects']}
    return data, hashlib.sha256(content).hexdigest()
