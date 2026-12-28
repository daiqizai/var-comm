"""Manifest firewall, verified FLAC reads and deterministic utterance statistics."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from scipy.fft import dct, rfft, irfft
import soundfile as sf

SPLITS = dict(dev_train=30, dev_cal=12, dev_eval=34, cross_gender_diag=10)


def manifest():
    root = Path(os.environ['R010_LOCAL_ROOT']).resolve(strict=True)
    raw = (root / 'splits/R010/dev_only/exp2_dev_manifest.json').read_bytes()
    doc = json.loads(raw)
    assert doc['experiment'] == 'R010-EXP2' and doc['dataset_id'] == 'DS-040'
    assert doc['data_rel_dir'] == 'datasets/r010_raw/librispeech_nonds010'
    base = root / doc['data_rel_dir']
    assert base.resolve() == base
    jobs, ids, utterances, hashes, pairs = [], set(), set(), set(), set()
    trial_count = 0
    for split, n in SPLITS.items():
        assert len(doc[split]) == n
        groups = []
        for p in doc[split]:
            assert p['pair_id'] not in pairs
            pairs.add(p['pair_id'])
            groups.append(p['gender_a'] + p['gender_b'])
            assert len(p['trials']) == 16
            trial_count += 16
            for side in 'ab':
                s = p['speaker_' + side]
                sid = s['speaker_id']
                assert sid.isdecimal() and sid not in ids and s['gender'] == p['gender_' + side]
                ids.add(sid)
                allowed = ['train-clean-100']
                if split == 'dev_eval':
                    allowed += ['test-clean', 'dev-other', 'test-other']
                assert s['subset'] in allowed
                chapters = {}
                for u in s['utterances']:
                    uid, ch = u['utt_id'], u['chapter_id']
                    assert ch.isdecimal() and uid.startswith(f'{sid}-{ch}-')
                    assert uid.split('-')[-1].isdecimal() and uid.count('-') == 2
                    assert u['rel_path'] == f"{s['subset']}/{sid}/{ch}/{uid}.flac"
                    assert uid not in utterances and u['sha256'] not in hashes
                    utterances.add(uid)
                    hashes.add(u['sha256'])
                    chapters[uid] = ch
                jobs.append((base, s['utterances']))
                for t in p['trials']:
                    a, b = (t[f'term{i}_utt_{side}'] for i in (1, 2))
                    assert a != b and (chapters[a] != chapters[b]) == t['cross_chapter_' + side]
                    pi, pj = t['slot_perm_term1'], t['slot_perm_term2']
                    assert pi in (0, 1) and pj in (0, 1) and pi ^ pj == t['true_relative_binding_B']
        expected = ['FM'] * n if split == 'cross_gender_diag' else ['FF', 'MM'] * (n // 2)
        assert sorted(groups) == sorted(expected)
    assert len(ids) == 172
    audit = dict(manifest_sha256=sha256(raw).hexdigest(), distinct_speakers=len(ids),
                 unique_flac=len(hashes), distinct_pairs=len(pairs),
                 trials_checked=trial_count, duplicate_across_terminals=0)
    return {k: doc[k] for k in SPLITS}, jobs, audit


FREQ = np.fft.rfftfreq(512, 1 / 16000)
EDGES = 700 * (np.geomspace(1 + 50/700, 1 + 7800/700, 26) - 1)
RAMP = (FREQ[None] - EDGES[:-1, None]) / np.diff(EDGES)[:, None]
MEL = np.maximum(0., np.minimum(RAMP[:-1], 1 - RAMP[1:])).T
MEL /= MEL.sum(0)


def pitch(x):
    # Normalized correlation of overlapping windows. Bias toward the first strong peak.
    lag = np.arange(40, 269)
    ac = irfft(abs(rfft(x, 1024))**2, 1024)[:, lag]
    e = np.c_[np.zeros(len(x)), np.cumsum(x*x, axis=1)]
    ac /= np.sqrt(e[:, 512-lag] * (e[:, -1:] - e[:, lag]) + 1e-20)
    peaks = (ac[:, 1:-1] >= ac[:, :-2]) & (ac[:, 1:-1] > ac[:, 2:])
    quality = np.where(peaks, ac[:, 1:-1] - .00055*lag[1:-1], -1.)
    j = quality.argmax(1) + 1
    i = np.arange(len(x))
    voiced = ac[i, j] > .36
    mid = ac[i, j]
    shift = .5*(ac[i, j-1]-ac[i, j+1]) / np.minimum(-1e-8, ac[i, j-1]+ac[i, j+1]-2*mid)
    hz = 16000 / (lag[j] + np.clip(shift, -.5, .5))
    q = np.percentile(hz[voiced] if voiced.any() else hz, [10, 25, 50, 75, 90])
    return np.array([np.log(q[2]), voiced.mean(), q[3]-q[1], *q[[0, 1, 3, 4]], mid.mean()])


def features(wav):
    frames = np.lib.stride_tricks.sliding_window_view(wav, 512)[::160]
    frames = frames - frames.mean(1, keepdims=True)
    power = (frames**2).mean(1)
    x = frames[power > np.percentile(power, 95)*.00316]
    assert len(x) > 2
    spectrum = abs(rfft(x * np.hanning(512)))**2
    logmel = np.log(spectrum @ MEL + 1e-10)
    mf = dct(logmel, type=2, norm='ortho')[:, :20]
    delta = np.gradient(mf, axis=0)
    centroid = spectrum @ FREQ / spectrum.sum(1)
    high = FREQ >= 2000
    vtl = spectrum[:, high] @ FREQ[high] / spectrum[:, high].sum(1)
    slope = logmel[:, -6:].mean(1) - logmel[:, 6:12].mean(1)
    # Physical observation has two rows (level and temporal modulation), 24 bands each.
    target = np.r_[logmel.mean(0), logmel.std(0)]
    v = np.r_[pitch(x), np.median(vtl), centroid.mean(), centroid.std(), vtl.std(),
              slope.mean(), slope.std(), mf.mean(0), mf.std(0), delta.mean(0), delta.std(0),
              target, np.diff(logmel, axis=0).std(0)]
    assert np.isfinite(v).all()
    return v, target


def extract_speaker(job):
    base, records = job
    out = {}
    for u in records:
        path = base / u['rel_path']
        assert path.resolve(strict=True) == path
        raw = path.read_bytes()
        assert len(raw) == u['bytes'] and sha256(raw).hexdigest() == u['sha256']
        wav, sr = sf.read(BytesIO(raw))
        assert sr == 16000 and wav.ndim == 1
        out[u['utt_id']] = (*features(wav), u['transcript'].split())
    return out


def extract(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return {key: row for part in pool.map(extract_speaker, jobs) for key, row in part.items()}
