"""Extract features from the allowlisted dev manifest and fit calibrated heads."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import warnings

import numpy as np
import scipy
from scipy.fft import dct, rfft, irfft
from scipy.io import wavfile
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT/'configs/protocol.json').read_text())
BASE = Path('datasets/r009_raw/speech_commands_v002/extracted_8cmd')
F = np.fft.rfftfreq(512, 1/16000)
EDGES = 700 * (np.geomspace(1, 1 + 8000/700, 34) - 1)
RAMPS = (F[:,None] - EDGES[:-1]) / np.diff(EDGES)
MEL = np.maximum(0, np.minimum(RAMPS[:,:-1], 1 - RAMPS[:,1:]))
PINK = 1 / np.sqrt(np.maximum(1, np.arange(8001)))
WIN = np.hanning(400)


def extract(item):
    path, expected, speaker = item
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == expected
    sr, a = wavfile.read(BytesIO(raw))
    assert sr == 16000 and a.ndim == 1 and a.dtype == np.int16
    pad = max(0, sr-len(a))
    offset = max(0, (len(a)-sr)//2)
    x = np.pad(a[offset:offset+sr].astype(float)/32768, (pad//2, pad-pad//2))
    key = f"{C['seed']}|{speaker}|{path.name}".encode()
    rng = np.random.default_rng(int.from_bytes(sha256(key).digest()[:8], 'little'))
    white = rng.normal(size=sr)
    pink = irfft(rfft(rng.normal(size=sr))*PINK)
    noise = white/white.std() + (pink-pink.mean())/pink.std()
    noise *= np.linalg.norm(x)/np.linalg.norm(noise)
    waves = np.stack([x if s == 'clean' else x + noise*10**(-int(s[:-2])/20)
                      for s in C['snr']])
    frames = np.lib.stride_tricks.sliding_window_view(waves, 400, axis=1)[:,::160]
    power = abs(rfft(frames*WIN, n=512))**2
    logmel = np.log(power @ MEL + 1e-10)
    mfcc = dct(logmel, norm='ortho', axis=-1)[:,:,:13]
    static = np.concatenate([logmel, mfcc], axis=2)
    delta = np.gradient(static, axis=1)
    all_frames = np.concatenate([static, delta, np.gradient(delta, axis=1)], axis=2)
    stats = [fn(seg, axis=1) for seg in np.array_split(all_frames, 3, axis=1)
             for fn in (np.mean, np.std)]
    peak = np.log(np.max(np.mean(frames**2, axis=2), axis=1, keepdims=True)+1e-10)
    return np.concatenate(stats + [peak], axis=1)


def read_dev(local):
    data = (local/'splits/R009/dev_only/exp1_dev_manifest.json').read_bytes()
    d = json.loads(data)
    assert d['split'] == 'dev_only' and d['experiment'] == 'R009-EXP1'
    assert d['classes'] == C['classes']
    assert [d['hazard_mapping'][x] for x in C['classes']] == C['g']
    pairs = d['dev_eval_pairs']
    assert [p['pair_id'] for p in pairs] == [f'DEV_EVAL_PAIR_{i:02}' for i in range(40)]
    ev = [p[k] for p in pairs for k in ('speaker_a','speaker_b')]
    assert set(ev) == set(d['dev_eval_speakers'])
    roles = ['dev_train','dev_cal','dev_eval']
    groups = [d['dev_train_speakers'], d['dev_cal_speakers'], ev]
    speakers = sum(groups, [])
    assert list(map(len, groups)) == [120,40,80] and len(set(speakers)) == 240
    ids = {s:i for i,s in enumerate(speakers)}
    items, labels, who = [], [], []
    seen = set()
    for u in d['utterances']:
        s, k = u['speaker_id'], u['class_idx']
        assert s in groups[roles.index(u['role'])]
        assert u['hazard_bit'] == C['g'][k] and u['class_name'] == C['classes'][k]
        rel = Path(u['rel_wav'])
        assert rel.parent == BASE/C['classes'][k] and rel.name.startswith(s+'_nohash_')
        assert rel.suffix == '.wav' and rel not in seen
        seen.add(rel)
        path = local/rel
        assert path.resolve() == path
        items.append((path, u['sha256'], s))
        labels.append(k)
        who.append(ids[s])
    assert len(set(zip(labels,who))) == 240*8
    return items, np.array(labels), np.array(who), sha256(data).hexdigest()


def fit(x, y, train, cal, keep):
    model = MLPClassifier(random_state=C['seed'], **C['network'])
    with warnings.catch_warnings():
        # The epoch budget is fixed in advance.
        warnings.filterwarnings('ignore', category=ConvergenceWarning)
        model.fit(x[train], y[train])
    assert model.n_iter_ == C['network']['max_iter']
    z = x[keep]
    for w, b in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        z = np.maximum(0, z @ w + b)
    z = z @ model.coefs_[-1] + model.intercepts_[-1]
    if z.shape[1] == 1:
        z = np.column_stack((np.zeros(len(z)), z))
    assert np.allclose(softmax(z[:64],axis=1), model.predict_proba(x[keep][:64]))
    logits, targets = z[cal[keep]], y[cal]
    def nll(log_t):
        a = logits/np.exp(log_t)
        return np.mean(logsumexp(a,axis=1)-a[np.arange(len(a)),targets])
    opt = minimize_scalar(nll, bounds=(-8,8), method='bounded')
    assert opt.success and opt.fun <= nll(0)+1e-9
    t = np.exp(opt.x)
    return softmax(z/t,axis=1), dict(T=float(t), nll_raw=float(nll(0)), nll=float(opt.fun))


def train_and_predict(local, jobs):
    items, y, who, digest = read_dev(local.resolve())
    print('Validated dev records', len(items), flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        x = np.stack(list(pool.map(extract, items, chunksize=16)))
    print('Features', x.shape, flush=True)
    g = np.array(C['g'])
    rand = np.random.default_rng(C['partition_seed']).permutation(g)
    assert 0 < rand[:4].sum() < 4
    ns = len(C['snr'])
    train, cal, keep = [np.repeat(mask, ns) for mask in
                        (who<120, (who>=120)&(who<160), who>=120)]
    x = x.reshape(len(train),-1)
    x = StandardScaler().fit(x[train]).transform(x)
    info = dict(manifest_sha256=digest, features=x.shape[1], g_rand=rand.tolist(),
                recordings=dict(train=int(train.sum()//ns),cal=int(cal.sum()//ns),
                                eval=int((who>=160).sum())), speakers=[120,40,80],
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__)
    pools = {}
    for key, target in [('P8',y), ('P2',g[y]), ('P2rand',rand[y])]:
        p, info[key] = fit(x, np.repeat(target,ns), train, cal, keep)
        pools[key] = p.reshape(-1,ns,p.shape[1])
        print(key, info[key], flush=True)
    return dict(**pools, y=y[who>=120], who=who[who>=120]-120, info=info)
