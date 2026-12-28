"""Fit all signal models on training speakers only. No external weights."""
from collections import Counter
import base64
import hashlib
import json
import zlib

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax


def eigen(c):
    vals, v = np.linalg.eigh(c)
    v *= np.sign(v[np.abs(v).argmax(0), np.arange(v.shape[1])])
    return vals[::-1], v[:, ::-1]


def covariances(x, n):
    grouped = x.reshape(-1, n, x.shape[1])
    means = grouped.mean(1)
    residual = (grouped - means[:, None]).reshape(x.shape)
    return np.cov(means.T), np.cov(residual.T)


def fisher(x, n):
    _, pca = eigen(np.cov(x.T))
    pca = pca[:, :96]
    b, w = covariances(x @ pca, n)
    _, lda = eigh(b, w + .12 * np.eye(len(w)) * np.trace(w)/len(w))
    return pca, lda[:, ::-1][:, :40]


def fit_scalar(z, n, same):
    # Smooth agreement of two independent signs from distinct utterances of each speaker.
    i, j = np.where(np.triu(same, 1))
    d = z.reshape(-1, n, z.shape[1])
    diff = d[i] - d[j, ::-1]
    v = np.eye(z.shape[1])[0]
    for step in range(120):
        a = 2 + .02*step
        h = np.tanh(a*(diff @ v))
        grad = (h.sum(1, keepdims=True)-h) * (1-h*h)
        v += .15*a*(diff*grad[..., None]).mean((0, 1))/(n-1)
        v /= np.linalg.norm(v)
    return v


def contrastive(x, skip, n, same, cfg):
    rng = np.random.default_rng(cfg['training_seed'])
    weights = [rng.normal(size=(x.shape[1], 96)) / np.sqrt(x.shape[1]),
               np.zeros(96), rng.normal(size=(96, 32)) * .03, np.zeros(32)]
    m, v = [np.zeros_like(w) for w in weights], [np.zeros_like(w) for w in weights]
    anchor = np.arange(len(x))
    speaker = anchor // n
    # The positive branch always observes another utterance. In-batch negatives
    # comprise every different training speaker of the same gender.
    for t in range(1, cfg['network_steps']+1):
        h = np.tanh(x @ weights[0] + weights[1])
        raw = skip + h @ weights[2] + weights[3]
        norm = np.linalg.norm(raw, axis=1, keepdims=True)
        y = raw / norm
        pos = speaker*n + (anchor + rng.integers(1, n, len(x))) % n
        neg = np.arange(len(same))*n + rng.integers(n, size=len(same))
        mask = same[speaker] & (speaker[:, None] != np.arange(len(same)))
        scores = np.where(mask, y @ y[neg].T, -np.inf)
        logits = np.c_[(y*y[pos]).sum(1)-.1, scores] / .12
        # Backpropagate softmax margin loss plus positive squared distance.
        grad = softmax(logits, axis=1)
        grad[:, 0] -= 1
        grad /= .12
        grad[:, 0] -= .5
        dy = grad[:, :1]*y[pos] + grad[:, 1:] @ y[neg]
        np.add.at(dy, pos, grad[:, :1]*y)
        dy[neg] += grad[:, 1:].T @ y
        dr = (dy - (dy*y).sum(1, keepdims=True)*y) / (norm*len(x))
        dh = (dr @ weights[2].T) * (1-h*h)
        for j, g in enumerate([x.T @ dh, dh.sum(0), h.T @ dr, dr.sum(0)]):
            m[j] = .9*m[j] + .1*g
            v[j] = .999*v[j] + .001*g*g
            weights[j] -= .002*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    return dict(zip(('w1', 'b1', 'w2', 'b2'), weights))


def embed(x, z, model):
    r = z[:, :32] + np.tanh(x @ model['w1'] + model['b1']) @ model['w2'] + model['b2']
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def fit(train, data, cfg):
    speakers = [p['speaker_'+a] for p in train for a in 'ab']
    n = len(speakers[0]['utterances'])
    assert len(speakers) == 60 and all(len(s['utterances']) == n for s in speakers)
    gender = np.array([s['gender'] for s in speakers])
    same = gender[:, None] == gender
    x, mel, words = zip(*(data[u['utt_id']] for s in speakers for u in s['utterances']))
    count = Counter(w for seq in words for w in seq)
    vocab = sorted(count, key=lambda w: (-count[w], w))[:2046]
    mean, std = np.mean(x, 0), np.std(x, 0).clip(1e-10)
    x = (x-mean)/std
    pca, lda = fisher(x, n)
    z = x @ pca @ lda
    scale = z.std(0)
    z /= scale
    order = fit_scalar(z[:, :12], n, same)
    net = contrastive(x, z[:, :32], n, same, cfg)
    y = embed(x, z, net)
    _, axis = eigen(np.cov(y.T))
    net.update(axis=axis, emb_std=(y @ axis).std(0))

    # Progressive KLT bit planes. Greedily halve the largest residual scale.
    eig, basis = eigen(np.cov(np.array(mel).T))
    sd = np.sqrt(eig)
    alloc = np.zeros(len(sd), int)
    planes = []
    for _ in range(67*8):
        j = np.argmax(np.where(alloc < 20, sd * 2.**(-alloc), -1))
        planes.append([int(j), int(alloc[j])])
        alloc[j] += 1
    b, w = covariances((np.array(mel)-np.mean(mel, 0)) @ basis / sd, n)
    ident = np.eye(len(b))
    # Difference-vector Gaussian log likelihood ratio with regularization.
    metric = np.linalg.inv(w+.10*ident) - np.linalg.inv(w+2*b+.10*ident)
    return dict(mean=mean, std=std, pca=pca, lda=lda, scale=scale, order=order,
                mel_center=np.mean(mel, 0), mel_sd=sd, basis=basis, planes=planes,
                metric=metric, vocab=vocab, **net)


def transform(data, model):
    x, mel, words = zip(*data.values())
    x = (x-model['mean'])/model['std']
    z = x @ model['pca'] @ model['lda'] / model['scale']
    y = embed(x, z, model) @ model['axis'] / model['emb_std']
    return x, z, y, (mel-model['mel_center']) @ model['basis'] / model['mel_sd']


def freeze(model, path):
    # Embed compact canonical array bytes so verification never requires re-fitting.
    records = {}
    for k, val in sorted(model.items()):
        if isinstance(val, np.ndarray):
            raw = val.astype('<f8').tobytes()
            rec = dict(shape=list(val.shape), f64le_zlib=base64.b64encode(zlib.compress(raw, 9)).decode())
        else:
            raw = json.dumps(val, sort_keys=True, separators=(',', ':')).encode()
            rec = dict(value=val)
        records[k] = dict(sha256=hashlib.sha256(raw).hexdigest(), **rec)
    path.write_text(json.dumps(records, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n')
    assert path.stat().st_size < 1400000
    frozen = restore(path)
    for k, val in model.items():
        if isinstance(val, np.ndarray):
            assert np.array_equal(val, frozen[k])
        else:
            assert val == frozen[k]
    return frozen


def restore(path):
    frozen = {}
    for k, rec in json.loads(path.read_text()).items():
        if 'shape' in rec:
            raw = zlib.decompress(base64.b64decode(rec['f64le_zlib']))
            frozen[k] = np.frombuffer(raw, '<f8').reshape(rec['shape'])
        else:
            frozen[k] = rec['value']
            raw = json.dumps(frozen[k], sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(raw).hexdigest() == rec['sha256']
    return frozen
