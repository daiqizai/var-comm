"""Sender geometry, invariant features and train-only parameter estimates."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, cdist
from scipy.special import softmax
from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def surface(raw, digest):
    assert sha256(raw).hexdigest() == digest
    lines = raw.partition(b"OFF")[2].splitlines()
    if b'#' in raw:
        lines = [line.partition(b'#')[0] for line in lines]
    lines = [s for s in lines if s.strip()]
    nv, nf = map(int, lines[0].split()[:2])
    verts = np.fromstring(b' '.join(lines[1:nv+1]), sep=' ').reshape(nv, -1)[:, :3]
    lo, hi = verts.min(0), verts.max(0)
    norm = (verts - .5*(lo+hi)) / (.5*(hi-lo).max())
    assert np.max(np.abs(norm)) <= 1+1e-10
    norm = norm.clip(-1, 1)
    faces = lines[nv+1:nv+1+nf]
    assert len(faces) == nf
    if all(f.lstrip().startswith(b'3 ') for f in faces) and len(faces[0].split()) == 4:
        tri = np.fromstring(b' '.join(faces), dtype=int, sep=' ').reshape(nf, 4)[:, 1:]
    else:
        triangles = []
        for line in faces:
            face = list(map(int, line.split()))
            triangles.extend((face[1], face[j], face[j+1]) for j in range(2, face[0]))
        tri = np.asarray(triangles)
    assert tri.min() >= 0 and tri.max() < nv
    a, b, c = norm[tri].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    rng = np.random.default_rng(int(sha256(('SURF::'+digest).encode()).hexdigest(), 16))
    idx = rng.choice(len(area), 1024, p=area/area.sum())
    u, v = rng.random((2, 1024, 1))
    r = np.sqrt(u)
    ref = (1-r)*a[idx] + r*((1-v)*b[idx] + v*c[idx])
    assert ref.shape == (1024, 3) and np.max(np.abs(ref)) <= 1
    return ref


def fps(ref):
    # Extra three samples used only by the enlarged fixed wire budget.
    chosen = []
    far = np.argmax(np.sum((ref-ref.mean(0))**2, axis=1))
    dist = np.full(len(ref), np.inf)
    for _ in range(67):
        chosen.append(far)
        diff = ref-ref[far]
        dist = np.minimum(dist, np.einsum('ij,ij->i', diff, diff))
        far = dist.argmax()
    q = np.rint((ref[chosen]+1)*127.5).astype(np.uint8)
    assert len(set(chosen)) == 67 and np.max(np.abs(q/127.5-1-ref[chosen])) <= 1/255+1e-12
    return q


def canonical(q):
    return q[np.lexsort(q.T[::-1])]


def mesh(job):
    base, cache, item = job
    digest = item['raw_sha256']
    path = cache / ('surf_v1_'+digest+'.npy')
    if not path.exists():
        src = base / item['rel_path']
        assert src.resolve().is_relative_to(base.resolve()) and src.suffix == '.off'
        ref = surface(src.read_bytes(), digest)
        np.save(path, ref)
    ref = np.load(path, allow_pickle=False)
    return ref, fps(ref)


def load_split(root, manifest, split, cache):
    items = manifest[split]
    base = root/manifest['data_rel_dir']
    assert manifest['dataset_id'] == 'DS-041' and base.resolve().is_relative_to((root/'datasets').resolve())
    with ProcessPoolExecutor(4) as pool:
        refs, qs = zip(*pool.map(mesh, [(base, cache, x) for x in items], chunksize=3))
    y = np.array([x['class_idx'] for x in items])
    assert np.all(np.bincount(y, minlength=10) > 0)
    return np.array(refs), np.array(qs), y


def phi(pts):
    """Features use public coordinates and are independent of point order."""
    x = canonical(pts)
    center = x.mean(0)
    z = x-center
    span = np.ptp(x, axis=0)
    eig = np.linalg.eigvalsh(z.T@z/len(x))[::-1].clip(0)
    octant = (z >= 0) @ np.array([4, 2, 1])
    def hist(values, bins, width):
        return np.bincount((values*bins/width).astype(int).clip(0, bins-1),
                           minlength=bins)/len(x)
    radial = np.linalg.norm(z, axis=1)
    pairs = pdist(x) if len(x) > 1 else np.zeros(1)
    features = [center, span, eig, eig/(eig.sum()+1e-9),
                np.bincount(octant, minlength=8)/len(x), hist(radial, 12, 1.8),
                np.quantile(pairs, np.linspace(.05, .95, 11)),
                np.quantile(x, [.05, .25, .5, .75, .95], axis=0).ravel()]
    for axis in range(3):
        features.append(hist(x[:, axis]+1, 10, 2))
        features.append(hist(np.linalg.norm(np.delete(z, axis, 1), axis=1), 8, 1.5))
    return np.concatenate(features)


def train_model(qs, y):
    ordered = np.stack([canonical(q[:64]).ravel() for q in qs])
    x = ordered/127.5-1
    mu = x.mean(0)
    _, s, vt = np.linalg.svd(x-mu, full_matrices=False)
    model = dict(mean=mu, basis=vt, scale=np.maximum(3.5*s/np.sqrt(len(x)-1), 1e-6),
                 prior=np.bincount(y)/len(y))
    for kind, key in [('low', ordered % 16), ('high', ordered >> 4)]:
        table = []
        for i in range(16):
            match = key == i
            n = match.sum(0)
            table.append(np.where(n, (x*match).sum(0)/np.maximum(n, 1), mu))
        model[kind] = np.array(table)
    feats = np.stack([phi(p/127.5-1) for q in qs for p in (q[:64], q[:64:2], q[1:64:2])])
    labels = np.repeat(y, 3)
    scaler = StandardScaler().fit(feats)
    z = scaler.transform(feats)
    lr = LogisticRegression(alpha=10., max_iter=1500).fit(z, labels)
    model.update(offset=scaler.mean_, std=scaler.scale_, lr=lr.coef_, bias=lr.intercept_, support=z)
    # Multiclass RBF kernel ridge scores, with a cal-selected softmax temperature.
    kernel = np.exp(-cdist(z, z, 'sqeuclidean')/z.shape[1])
    model['dual'] = solve(kernel+.05*np.eye(len(z)), np.eye(10)[labels], assume_a='pos')
    return model


def logits(feats, f):
    z = (feats-f['offset'])/f['std']
    lr = z@f['lr'].T+f['bias']
    rbf = np.exp(-cdist(z, f['support'], 'sqeuclidean')/z.shape[1])@f['dual']
    return lr, rbf


def choose_classifier(qs, y, f):
    feats = np.stack([phi(p/127.5-1) for q in qs for p in (q[:64], q[:64:2], q[1:64:2])])
    y3 = np.repeat(y, 3)
    lr, rbf = logits(feats, f)
    trials = []
    for mix in [0., .25, .5, .75, 1.]:
        for temp in [.65, 1., 1.5, 2.]:
            p = softmax(((1-mix)*lr + mix*10*rbf)/temp, axis=1)
            trials.append(dict(mix=mix, temperature=temp,
                               accuracy=float(np.mean(p.argmax(1)==y3)),
                               nll=float(-np.log(p[np.arange(len(y3)), y3]).mean())))
    best = min(trials, key=lambda t: (-t['accuracy'], t['nll']))
    f.update(mix=np.array(best['mix']), temperature=np.array(best['temperature']))
    return dict(selected=best, trials=trials)


def predict(feats, f):
    lr, rbf = logits(feats, f)
    return softmax(((1-f['mix'])*lr+f['mix']*10*rbf)/f['temperature'], axis=1)
