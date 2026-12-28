"""R2-P2. CPU only. Confirmation requires an explicit CLI mode and a sealed dev fit."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import sys
import wave
from collections import Counter

import numpy as np
from scipy import signal
from scipy.fft import dct
from scipy.optimize import minimize_scalar, linear_sum_assignment
from scipy.special import softmax, log_softmax
from sklearn.metrics.pairwise import rbf_kernel

ROOT = Path(__file__).resolve().parent
DATA = Path("$SEMCOM_CACHE_DIR/external_datasets/fsdd")
WAV = DATA / "free-spoken-digit-dataset-master/recordings"
DEV = ("george", "jackson", "lucas", "nicolas")
HOLD = ("theo", "yweweler")
SEED = 271828
DIGITS = np.arange(10)
MASKS = np.array(list(itertools.product(range(2), repeat=3)), bool)
REGIMES = ("I", "II", "iid")
WEIGHTS = np.array([[0, 1/6, 1/6, 0], [.25, 0, .25, 0], [.125]*4])[:, MASKS.sum(1)]
ALPHAS = (0.05, 0.10)
SNR = 10

def sha(data):
    return hashlib.sha256(data).hexdigest()

def save_json(path, obj):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    path.write_text(json.dumps(obj, default=convert, indent=2, allow_nan=False) + "\n")

def toy_witness():
    # Three perfect matchings of K4, each uniformly split between its two edges.
    books = MASKS[np.array(list(itertools.product(range(8), repeat=4)))]
    assert books.shape == (4096, 4, 3)
    risk = np.zeros((4096, 3))
    for diff, mass in enumerate((.16, .18, .66), 1):
        same = books == books[:, np.arange(4) ^ diff]
        risk += mass * ((same[:, :, None] | ~MASKS).all(3).mean(1) @ WEIGHTS.T)
    a = np.arange(4) // 2
    b = np.arange(4) % 2
    cases = {"AAA": (a,a,a), "ABC": (a,b,a^b), "AAB": (a,a,b)}
    got = {name: risk[np.all(books == np.stack(cols, 1), axis=(1,2))][0]
           for name, cols in cases.items()}
    got["optimum"] = risk.min(0)
    err = np.abs(np.array(list(got.values()))[:, :2] -
                 [[.16,.37], [1/6,.25], [.11,.29], [.11,.25]]).max()
    assert err < 1e-9
    return dict(enumerated=len(books), regimes=REGIMES, risks=got, max_error=err, passed=True)

def features(x):
    x = x / np.sqrt(np.mean(x*x) + 1e-12)
    x = signal.lfilter([1, -.96], [1], x)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 100), 200)[::80]
    spectrum = abs(np.fft.rfft(frames*np.hanning(200), n=256))**2
    f = np.fft.rfftfreq(256, 1/8000)
    nodes = 700*np.expm1(np.linspace(0, np.log1p(4000/700), 30))
    ramps = (f[:,None] - nodes[:-1])/np.diff(nodes)
    mel = np.log(spectrum @ np.maximum(0, np.minimum(ramps[:,:-1], 1-ramps[:,1:])) + 1e-5)
    mfcc = dct(mel, type=2, norm="ortho")[:,:14]
    z = np.column_stack((mel, mfcc))
    bins = np.array([part.mean(0) for part in np.array_split(z, 5)])
    return np.concatenate((z.mean(0), z.std(0), bins.ravel(), np.diff(bins, axis=0).ravel(),
                           np.diff(z, axis=0).std(0)))

def degrade(x, filename):
    rng = np.random.default_rng(int(sha(f"{SEED}/{filename}".encode())[:16],16))
    z = signal.sosfilt(signal.butter(6, 1450, fs=8000, output="sos"), x)
    z[:160] *= .12
    z[-160:] *= .12
    noise = signal.lfilter([1], [1, -.88], rng.standard_normal(len(z)))
    return z + noise * np.linalg.norm(z)/np.linalg.norm(noise)*10**(-SNR/20)

def load_data(confirm=False):
    speakers = HOLD if confirm else DEV
    manifest = DATA / ("fsdd_holdout_2spk_manifest.json" if confirm else "fsdd_dev_4spk_manifest.json")
    allowed = {manifest}
    opened = Counter()
    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str,bytes)):
            return
        name = os.fsdecode(args[0])
        if str(DATA) not in name and not name.lower().endswith(".wav") and "fsdd_" not in name:
            return
        path = Path(name).absolute()
        if path not in allowed or path.resolve() != path:
            raise PermissionError(name)
        opened[path] += 1
    sys.addaudithook(audit)
    raw = manifest.read_bytes()
    rows = json.loads(raw)
    expected = {f"{y}_{s}_{i}.wav" for s in speakers for y in range(10) for i in range(50)}
    assert len(rows) == len(expected) and {r["file"] for r in rows} == expected
    allowed.update(WAV / name for name in expected)
    x, z = [], []
    for r in rows:
        name = r["file"]
        assert name == f"{r['digit']}_{r['speaker']}_{r['idx']}.wav"
        data = (WAV/name).read_bytes()
        assert sha(data) == r["sha256"]
        with wave.open(io.BytesIO(data)) as w:
            assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (8000,1,2)
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float)
        x.append(features(samples))
        z.append(features(degrade(samples, name)))
    assert opened == Counter(list(allowed))
    counts = {s: sum(n for p,n in opened.items() if f"_{s}_" in p.name) for s in DEV+HOLD}
    audit_info = dict(manifest=manifest.name, manifest_sha256=sha(raw), opens_by_speaker=counts,
                      holdout_wavs=sum(counts[s] for s in HOLD),
                      holdout_manifest_opens=sum(n for p,n in opened.items() if "holdout" in p.name),
                      all_wav_hashes_verified=True, unexpected_opens=0)
    if not confirm:
        assert audit_info["holdout_wavs"] == audit_info["holdout_manifest_opens"] == 0
    return (np.array([r["file"] for r in rows]), np.array([r["speaker"] for r in rows]),
            np.array([r["digit"] for r in rows]), np.array(x), np.array(z), audit_info)

def split(sp, y, train_speakers):
    parts = [[], [], []]
    for s in train_speakers:
        for digit in DIGITS:
            idx = np.flatnonzero((sp==s)&(y==digit))
            rng = np.random.default_rng(SEED+DEV.index(s)*100+digit)
            for out, group in zip(parts, np.split(rng.permutation(idx), [30,40])):
                out.extend(group)
    return [np.array(p) for p in parts]

def fit_kernel(x, y):
    mean, std = x.mean(0), x.std(0).clip(1e-6)
    base = (x-mean)/std
    kernel = rbf_kernel(base)
    coef = np.linalg.solve(kernel + .085*np.eye(len(x)), np.eye(10)[y])
    return dict(mean=mean, std=std, base=base, coef=coef)

def logits(model, x):
    return rbf_kernel((x-model["mean"])/model["std"], model["base"]) @ model["coef"]

def fit_view(x, y, sp):
    oof = np.empty((len(y),10))
    for s in np.unique(sp):
        test = sp==s
        oof[test] = logits(fit_kernel(x[~test],y[~test]), x[test])
    def loss(scale):
        return -log_softmax(scale*oof,1)[np.arange(len(y)), y].mean()
    scale = minimize_scalar(loss, bounds=(.01,100), method="bounded").x
    return dict(**fit_kernel(x,y), scale=scale)

def predict(model,x):
    return softmax(logits(model,x)*model["scale"],1)

WORDS = np.array(list(itertools.product(range(4), repeat=3)))
MDS = np.array([(a,b,a^b) for a,b in itertools.product(range(4),repeat=2)])
PARTS = np.array(list(itertools.product(range(4), repeat=9)), dtype=np.int8)
PARTS = np.column_stack((np.zeros(len(PARTS),np.int8),PARTS))
# Canonical partition labels in order of first occurrence (includes <4 blocks).
PARTS = PARTS[(PARTS[:,1:] <= np.maximum.accumulate(PARTS,axis=1)[:,:-1]+1).all(1)]
U,V = np.triu_indices(10,1)
COLLIDE = (PARTS[:,U] == PARTS[:,V]).astype(float)
DUP = "SemCode-Dupl"
SEM = "SemCode-Unrestricted-I"
SEM2 = "SemCode-Unrestricted-II"
OPT = "MDS-Opt"
CONTROL = "GeomPerm-Control"
METHODS = ("MDS-Rand", OPT, "UEP-Opt", "UEP-Marg", "Repetition", DUP, SEM, SEM2, CONTROL)

def geometry(p, y):
    order = np.argsort(-p, axis=1, kind="stable")
    hit = (order[:,:2]==y[:,None]).any(1)
    edges = np.zeros((10,10), int)
    np.add.at(edges, (order[hit,0],order[hit,1]), 1)
    return edges+edges.T

def exact_mds(edges):
    """Branch and bound. Relax residual interactions, enforcing distinct words by assignment."""
    order = np.argsort(-edges.sum(1), kind="stable")
    e = edges[order][:,order]
    same = (MDS[:,None] == MDS).any(2).astype(int)
    best, solution, nodes = np.inf, None, 0
    def search(prefix, available, cost, extra):
        nonlocal best, solution, nodes
        nodes += 1
        k = len(prefix)
        if k==10:
            if cost < best:
                best, solution = cost, prefix
            return
        pending = extra[k:,available]
        if cost + pending[linear_sum_assignment(pending)].sum() >= best:
            return
        # Translation fixes first to 000. Coordinate permutations and invertible
        # binary-linear symbol maps give two orbits for the second word.
        choices = [0] if k==0 else [1,6] if k==1 else available[np.argsort(pending[0])]
        for j in choices:
            new = cost + extra[k,j]
            if new < best:
                search(prefix+[j], available[available!=j], new, extra+e[:,k,None]*same[j])
    search([], np.arange(16), 0, np.zeros((10,16),int))
    return MDS[solution][np.argsort(order)], int(best), nodes

def duplicate(edges):
    weights = edges[U,V]
    a = np.argmin(COLLIDE @ weights)
    # With A fixed, I counts 3*A + B + 2*A*B per pair (in sixths).
    b = np.argmin(COLLIDE @ (weights*(1+2*COLLIDE[a])))
    return np.stack([PARTS[a],PARTS[a],PARTS[b]],1)

def uep(priority):
    # Maximize balanced partition entropy, then minimize weighted number
    # of competitors in A. Give the second symbol utility within each A.
    order = np.argsort(-priority, kind="stable")
    a = np.array([0,1,0,1,2,3,2,3,2,3])
    b = np.array([0,1,2,3,0,1,1,0,2,3])
    return np.stack([a,a,b],1)[np.argsort(order)]

def anneal(edges, regime, seed):
    """48 independent random starts, full alphabet updates and row swaps."""
    rng = np.random.default_rng(seed)
    matches = (WORDS[:,None] == WORDS).sum(2)
    cost = (matches*(matches-1)//2 + (matches if regime=="I" else 0))
    n = 48
    rows = np.arange(n)
    codes = rng.integers(64, size=(n,10))
    def risk(c):
        return cost[c[:,U],c[:,V]] @ edges[U,V]
    scores = risk(codes)
    best = codes.copy()
    low = scores.copy()
    for step, temp in enumerate(np.geomspace(max(1,edges.sum()/40), .07, 1400)):
        i,j = rng.choice(10,2,replace=False)
        trial = codes.copy()
        if step%3 == 0:
            trial[:,[i,j]] = codes[:,[j,i]]
        else:
            trial[:,i] = rng.integers(64,size=n)
        val = risk(trial)
        accept = val-scores < -temp*np.log(rng.random(n))
        codes[accept], scores[accept] = trial[accept], val[accept]
        better = scores < low
        best[better], low[better] = codes[better], scores[better]
    codes = best
    sweeps = 0
    while True:
        sweeps += 1
        previous = risk(codes)
        for i in rng.permutation(10):
            vals = (cost[np.arange(64)[None,:,None], codes[:,None,:]] @ edges[i])
            improve = vals.min(1) < vals[rows,codes[:,i]]
            codes[improve,i] = vals.argmin(1)[improve]
        for i,j in zip(U,V):
            trial = codes.copy()
            trial[:,[i,j]] = codes[:,[j,i]]
            take = risk(trial) < risk(codes)
            codes[take] = trial[take]
        if np.array_equal(previous, risk(codes)):
            break
    final = risk(codes)
    return WORDS[codes[final.argmin()]], dict(sweeps=sweeps, costs=final)

def structure(book, edges):
    equal = book[U] == book[V]
    count = equal.sum(1)
    w = edges[U,V]
    pairs = count*(count-1)//2
    return dict(words=["".join(map(str,r)) for r in book], distinct=len(np.unique(book,axis=0)),
                duplicate_partitions=sum(np.array_equal(equal[:,i],equal[:,j])
                                         for i,j in itertools.combinations(range(3),2)),
                pairs_sharing_two_or_more=int((count>=2).sum()),
                sharing_histogram=np.bincount(count,minlength=4),
                train_I=float(w@(count+pairs)/(6*w.sum())),
                train_II=float(.25+.25*(w@pairs)/w.sum()))

def fit_books(p,y,seed):
    edges = geometry(p,y)
    rng = np.random.default_rng(seed)
    mds, loss, nodes = exact_mds(edges)
    sem, log1 = anneal(edges, "I", seed+1)
    sem2, log2 = anneal(edges, "II", seed+2)
    # Always include the best MDS and duplication as feasible I solutions.
    dupl = duplicate(edges)
    winner = min([sem,mds,dupl], key=lambda b: structure(b,edges)["train_I"])
    winner2 = min([sem2,mds], key=lambda b: structure(b,edges)["train_II"])
    err = np.bincount(y[p.argmax(1)!=y],minlength=10)/np.bincount(y)
    baseline = uep(np.bincount(y))
    books = dict(zip(METHODS[:-1], [MDS[rng.choice(16,10,replace=False)],mds,baseline,uep(err),
                                    baseline[:,[0,0,0]],dupl,winner,winner2]))
    books = {k: v[None] for k,v in books.items()}
    # Relabel the entire optimizer (including its random starts) for a paired
    # control. This is exactly equivariant and preserves the winning structure.
    perms = np.array([rng.permutation(10) for _ in range(10)])
    books[CONTROL] = winner[perms]
    for perm,book in zip(perms, books[CONTROL]):
        shuffled = edges[perm][:,perm]
        assert structure(book,shuffled)["train_I"] == structure(winner,edges)["train_I"]
    audit = {k:[structure(b,edges) for b in pack] for k,pack in books.items()}
    assert all(b.shape == (10,3) and b.min()>=0 and b.max()<=3
               for pack in books.values() for b in pack)
    for k in ("MDS-Rand",OPT):
        assert audit[k][0]["pairs_sharing_two_or_more"] == 0
    assert np.isclose(audit[OPT][0]["train_I"], loss/(6*edges[U,V].sum()))
    return books, dict(edges=edges, marginal_error=err, mds_nodes=nodes, mds_cost=loss,
                       anneal_I=log1, anneal_II=log2, raw_I=structure(sem,edges),
                       raw_II=structure(sem2,edges), permutations=perms, books=audit)

def fit(names, sp, y, x, z, speakers, seed):
    t,g,c = split(sp,y,speakers)
    assert len(np.unique(np.r_[t,g,c])) == len(speakers)*500
    assert set(sp[np.r_[t,g,c]]) == set(speakers)
    tx = fit_view(x[t],y[t],sp[t])
    rx = fit_view(z[t],y[t],sp[t])
    pg = predict(rx,z[g])
    tg = predict(tx,x[g]).argmax(1)
    counts = np.full((10,10), .5)
    np.add.at(counts,(y[g],tg),1)
    likelihood = counts/counts.sum(1,keepdims=True)
    books, info = fit_books(pg,y[g],seed)
    info.update(training_speakers=speakers, split_sizes=[len(t),len(g),len(c)],
                split_sha256=[sha("\n".join(names[ix]).encode()) for ix in (t,g,c)],
                tx_likelihood=likelihood, scales=[tx["scale"],rx["scale"]])
    bundle = dict(likelihood=likelihood, cal_y=y[c], cal_p=predict(rx,z[c]),
                  cal_tx=predict(tx,x[c]).argmax(1), **books)
    for key,model in (("tx",tx),("rx",rx)):
        bundle.update({key+"_"+k:v for k,v in model.items()})
    return bundle, info

def candidates(p):
    order = np.argsort(-p, axis=1, kind="stable")
    prev = np.cumsum(np.take_along_axis(p,order,1),axis=1)
    ranks = np.argsort(order,axis=1)
    return {"top2":ranks<2, "top3":ranks<3, "mass90":ranks<=(prev<.9).sum(1)[:,None]}

def collisions(book):
    # mask x observed label x possible transmitted label
    return ((book[:,None] == book)[None] | ~MASKS[:,None,None,:]).all(3)

def fuse(p, sent, eq, channel):
    # Compute likelihood of the observed packet projection, marginalizing TX errors.
    likelihood = eq @ channel.T
    post = p[None] * likelihood[:,sent,:]
    return post/post.sum(2,keepdims=True)

def calibrate(post,y,alpha):
    # A separate finite-sample threshold per exact mask. Larger scores are better.
    k = math.ceil((len(y)+1)*(1-alpha))
    scores = post[:,np.arange(len(y)),y]
    return np.sort(scores,axis=1)[:,-k] if k<=len(y) else np.zeros(len(post))

def score_book(book, p, y, tx, bundle, halves, sender):
    eq = collisions(book)
    genie = sender=="genie"
    sent = y if genie else tx
    channel = np.eye(10) if genie else bundle["likelihood"]
    post = fuse(p,sent,eq,channel)
    cal = fuse(bundle["cal_p"], bundle["cal_y"] if genie else bundle["cal_tx"],eq,channel)
    metrics = {}
    def add(name, a):
        metrics[name] = WEIGHTS @ a
    add("top1_error", post.argmax(2)!=y)
    match = eq[:,sent,:]
    incompatible = ~match[:,np.arange(len(y)),y]
    add("truth_incompatible",incompatible)
    for name, group in candidates(p).items():
        hit = group[np.arange(len(y)),y]
        group[np.arange(len(y)),y] = False
        amb = (match & group[None]).any(2)
        for key, event in (("amb_",amb), ("failure_",amb|incompatible)):
            add(key+name, event)
            metrics[key+name][:,~hit] = np.nan
    cuts = {}
    for alpha in ALPHAS:
        for protocol in (["cross","target"] if halves is not None else ["cross"]):
            key = f"{protocol}_{int(100*alpha):02d}"
            if protocol=="cross":
                q = calibrate(cal,bundle["cal_y"],alpha)
                pred = post >= q[:,None,None]
                cuts[key] = q
            else:
                pred = np.zeros_like(post,bool)
                cuts[key] = []
                for side in (0,1):
                    idx = halves==side
                    q = calibrate(post[:,~idx],y[~idx],alpha)
                    pred[:,idx] = post[:,idx] >= q[:,None,None]
                    cuts[key].append(q)
            size = pred.sum(2)
            covered = pred[:,np.arange(len(y)),y]
            add(key+"_size",size)
            add(key+"_coverage",covered)
            add(key+"_singleton",size==1)
            add(key+"_singleton_correct",(size==1)&covered)
    return metrics, cuts

def evaluate(bundle, names, sp, y, x, z, s, confirm):
    ix = sp==s
    def infer(prefix, view):
        model = {k.split("_",1)[1]:v for k,v in bundle.items() if k.startswith(prefix+"_")}
        return predict(model,view[ix])
    tx, p = infer("tx",x).argmax(1), infer("rx",z)
    y = y[ix]
    half = None if confirm else np.random.default_rng(SEED+DEV.index(s)).permutation(len(y))%2
    hit = {k:v[np.arange(len(y)),y] for k,v in candidates(p).items()}
    details = dict(rx_accuracy=(p.argmax(1)==y).mean(), tx_accuracy=(tx==y).mean(),
                   candidate_counts={k:v.sum() for k,v in hit.items()},
                   test_edges=geometry(p,y), thresholds={})
    records = {}
    for method in METHODS:
        for sender in ("genie","imperfect"):
            results = [score_book(b,p,y,tx,bundle,half,sender) for b in bundle[method]]
            details["thresholds"][method+"/"+sender] = [r[1] for r in results]
            for i, regime in enumerate(REGIMES):
                records[regime,method,sender] = {
                    k:np.mean([m[k][i] for m,_ in results],axis=0) for k in results[0][0]}
    base = dict(utterance=names[ix], speaker=sp[ix], digit=y, rx_top1=p.argmax(1), tx_top1=tx,
                target_eval_half=half if half is not None else np.full(len(y),-1), **hit)
    return records, base, details

def output_rows(path, folds):
    keys = list(folds[0][0])
    base = {k:np.concatenate([f[1][k] for f in folds]) for k in folds[0][1]}
    rows = {key:{k:np.concatenate([f[0][key][k] for f in folds]) for k in folds[0][0][key]}
            for key in keys}
    def display(v):
        if isinstance(v,float):
            return "" if np.isnan(v) else format(v,".15g")
        return v
    with path.open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow([*base,"regime","method","sender_mode",*rows[keys[0]]])
        units = list(zip(*base.values()))
        for key,metrics in rows.items():
            writer.writerows((*unit,*key,*map(display,values))
                             for unit,values in zip(units,zip(*metrics.values())))
    return rows, base

def interval(samples):
    return np.quantile(samples,[.025,.975]).tolist()

def analyze(rows, base, speakers):
    # One resampling matrix shared by all methods, metrics and contrasts.
    n = len(base["digit"])
    rng = np.random.default_rng(SEED+555)
    boot = rng.multinomial(n, np.full(n,1/n), size=2000).astype(float)
    by = np.array([base["speaker"]==s for s in speakers],float)
    cluster = np.array(list(itertools.product(range(len(speakers)),repeat=len(speakers))))
    out, reps = {}, {}
    for key,values in rows.items():
        names = list(values)
        v = np.stack(list(values.values()),axis=1)
        den = np.isfinite(v).astype(float)
        v = np.nan_to_num(v)
        for k in list(names):
            if k.endswith("_singleton_correct"):
                prefix = k[:-len("correct")]
                names.append(prefix+"accuracy")
                v = np.column_stack([v, values[k]])
                den = np.column_stack([den, values[prefix.rstrip("_")]])
        num = np.vstack([v.sum(0), by@v, boot@v])
        total = np.vstack([den.sum(0), by@den, boot@den])
        means = np.divide(num,total,out=np.full_like(num,np.nan),where=total>0)
        group = out["/".join(key)] = {}
        for j,k in enumerate(names):
            arr = means[:,j]
            point, speaker, samples = arr[0], arr[1:1+len(speakers)], arr[1+len(speakers):]
            reps[key+(k,)] = (point, speaker, samples)
            ok = np.isfinite(samples)
            group[k] = dict(mean=point if np.isfinite(point) else None,
                            denominator=total[0,j], ci95=interval(samples[ok]) if ok.any() else None,
                            valid_replicates=ok.sum(),
                            speakers={s:x if np.isfinite(x) else None for s,x in zip(speakers,speaker)})
            if np.isfinite(speaker).all():
                group[k].update(speaker_macro=speaker.mean(),
                                cluster95=interval(speaker[cluster].mean(1)))
    contrasts = {}
    for regime in REGIMES:
        for sender in ("genie","imperfect"):
            for other in (OPT,"UEP-Opt","UEP-Marg",CONTROL,DUP,SEM2):
                name = "/".join((regime,sender,other))
                contrasts[name] = {}
                for metric in rows[regime,SEM,sender]:
                    if metric.endswith(("_singleton","_singleton_correct")):
                        continue
                    left, right = (SEM,other) if regime=="II" else (other,SEM)
                    delta, sp, samples = [a-b for a,b in zip(reps[regime,left,sender,metric],
                                                            reps[regime,right,sender,metric])]
                    contrasts[name][metric] = dict(delta=delta,ci95=interval(samples),
                        speakers=dict(zip(speakers,sp)),speaker_macro=sp.mean(),
                        cluster95=interval(sp[cluster].mean(1)))
    return out, contrasts

def assess(agg, comparisons, speakers, toy, confirm):
    def gap(regime, method=OPT, sender="genie", metric="amb_top2"):
        return comparisons[f"{regime}/{sender}/{method}"][metric]
    def average(regime,method,sender,metric):
        return agg[f"{regime}/{method}/{sender}"][metric]["mean"]
    g = gap("I")["delta"]
    r = gap("II")["delta"]
    perm = gap("I",CONTROL)["delta"]
    removed = perm/g if g>0 else None
    speaker_ok = {s:bool(gap("I")["speakers"][s]>0 and gap("II")["speakers"][s]>0)
                  for s in speakers}
    imperfect = [gap(reg,sender="imperfect")["delta"] for reg in ("I","II")]
    sizes = {}
    coverage = {}
    protocols = ("cross",) if confirm else ("cross","target")
    for protocol in protocols:
        for alpha in ALPHAS:
            key = f"{protocol}_{int(alpha*100):02d}"
            coverage[key] = {}
            for name,stats in agg.items():
                entry = stats[key+"_coverage"]
                coverage[key][name] = dict(realized=entry["mean"],target=1-alpha,
                    met=entry["mean"]+1e-12>=1-alpha,
                    speaker_met={s:a+1e-12>=1-alpha for s,a in entry["speakers"].items()})
            for sender in ("genie","imperfect"):
                met = all(coverage[key][f"{reg}/{m}/{sender}"]["met"]
                          for m in (SEM,OPT) for reg in ("I","II"))
                ds = [gap(reg,OPT,sender,key+"_size")["delta"] for reg in ("I","II")]
                sizes[key+"/"+sender] = dict(size_deltas=ds, both_meet_coverage=met,
                                             reversed=bool(min(ds)>0 and met))
    gates = dict(G1=toy["passed"],
                 G2=g>=.03 and min(gap("I",m)["delta"] for m in ("UEP-Opt","UEP-Marg"))>=.02,
                 G3=r>=.015, G4=removed is not None and removed>=.70,
                 G5=sum(speaker_ok.values())>=math.ceil(.75*len(speakers)) and min(imperfect)>0
                    and all(item["reversed"] for item in sizes.values()))
    evidence = dict(I_vs_MDS=g, II_vs_MDS=r, I_vs_UEP_Opt=gap("I","UEP-Opt")["delta"],
                    I_vs_UEP_Marg=gap("I","UEP-Marg")["delta"], I_control_minus_sem=perm,
                    fraction_removed=removed, speaker_reversal=speaker_ok,
                    imperfect_deltas=imperfect, conformal=sizes)
    return gates, evidence, coverage

LOCK = ROOT/"dev_locked.npz"
SEAL = ROOT/"dev_lock.json"
SOURCE = ROOT/"run_experiment.py"

def seal_dev(bundle, info, audit):
    np.savez_compressed(LOCK, **bundle)
    save_json(SEAL,dict(artifact=LOCK.name,sha256=sha(LOCK.read_bytes()),
                        script_sha256=sha(SOURCE.read_bytes()),dev_access=audit,fit=info))

def load_locked():
    seal = json.loads(SEAL.read_text())
    raw = LOCK.read_bytes()
    if (seal["sha256"] != sha(raw) or seal["script_sha256"] != sha(SOURCE.read_bytes())
            or seal["fit"]["training_speakers"] != list(DEV)
            or seal["dev_access"]["holdout_wavs"] or seal["dev_access"]["holdout_manifest_opens"]):
        raise RuntimeError("Dev fit or script does not match its seal")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k:z[k] for k in z.files},seal["fit"]

def run(mode):
    confirm = mode=="confirm"
    if mode not in ("dev","confirm"):
        raise ValueError(mode)
    toy = toy_witness()
    assert np.allclose(WEIGHTS.sum(1),1) and np.allclose(WEIGHTS @ MASKS,.5)
    speakers = HOLD if confirm else DEV
    dest = ROOT
    if confirm:
        fixed, fit_info = load_locked()
        dest = ROOT/"confirmation"
        dest.mkdir(exist_ok=False)  # exclusive single-shot reservation before data access
        (dest/"started").write_text(sha(SEAL.read_bytes()))
    elif (ROOT/"confirmation").exists():
        raise RuntimeError("Preserve locked artifacts after confirmation")
    names, sp, y, x, z, audit = load_data(confirm)
    print("Data verified",audit,flush=True)
    folds, info = [], {}
    for i,s in enumerate(speakers):
        if confirm:
            bundle = fixed
        else:
            bundle, fit_info = fit(names,sp,y,x,z,[j for j in DEV if j!=s],SEED+1000*i)
        records, base, details = evaluate(bundle,names,sp,y,x,z,s,confirm)
        folds.append((records,base))
        info[s] = dict(fit=fit_info,evaluation=details)
        print(s,details["rx_accuracy"],details["tx_accuracy"],flush=True)
    if not confirm:
        fixed, metadata = fit(names,sp,y,x,z,DEV,SEED+9000)
        seal_dev(fixed,metadata,audit)
        load_locked()
    rows, base = output_rows(dest/"per_unit_results.csv", folds)
    agg, comparisons = analyze(rows,base,speakers)
    gates, evidence, coverage = assess(agg,comparisons,speakers,toy,confirm)
    sanity = dict(mode=mode,toy=toy,data_access=audit,cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                  budget=dict(packets=3,bits_per_packet=2,forward_bits=6,feedback_bits=0,
                              alphabet=[0,1,2,3],books_checked_per_fold=18,
                              all_shapes_and_symbols_valid=True,mds_all_pairs_decode=True,
                              masks=MASKS.astype(int),weights=WEIGHTS,arrival=WEIGHTS@MASKS),
                  conformal_coverage=coverage,
                  all_pooled_targets_met=all(v["met"] for d in coverage.values() for v in d.values()),
                  rows=len(rows)*len(names),lock_sha256=sha(SEAL.read_bytes()))
    summary = dict(mode=mode, seed=SEED, speakers=speakers, receiver_accuracy=(base["rx_top1"]==base["digit"]).mean(),
                   sender_accuracy=(base["tx_top1"]==base["digit"]).mean(), toy=toy,
                   primary="genie conditional top2, SemCode-Unrestricted-I fixed for reversal",
                   bootstrap=dict(paired_utterances=2000,seed=SEED+555,cluster_draws=len(speakers)**len(speakers)),
                   gates=gates,passed=all(gates.values()), verdict="PASS" if all(gates.values()) else "KILL",
                   evidence=evidence,aggregates=agg,folds=info,
                   contrast_direction="other minus SemCode-Unrestricted-I in I and iid, reversed in II",
                   contrasts=comparisons)
    save_json(dest/"sanity_check.json",sanity)
    save_json(dest/"summary.json",summary)
    print(gates,evidence,flush=True)
    report(dest,summary,sanity)

def report(dest, summary, sanity):
    a, c, e = summary["aggregates"], summary["contrasts"], summary["evidence"]
    info, speakers = summary["folds"], summary["speakers"]
    dev = summary["mode"]=="dev"
    lines = []
    def line(s=""):
        lines.append(s)
    def table(header, rows):
        line()
        line("| " + " | ".join(header) + " |")
        line("|" + "---|"*len(header))
        for r in rows:
            line("| " + " | ".join(map(str,r)) + " |")
        line()
    def pct(x):
        return "undefined" if x is None else f"{100*x:.4f}%"
    def pp(x):
        return f"{100*x:+.4f}"
    def ci(v):
        return f"[{pp(v[0])}, {pp(v[1])}]"
    def get(reg,method,sender,metric):
        return a[f"{reg}/{method}/{sender}"][metric]["mean"]
    def gap(reg,sender="genie",metric="amb_top2",other=OPT):
        return c[f"{reg}/{sender}/{other}"][metric]
    nsp = sum(e["speaker_reversal"].values())
    line(f"# R2-P2 · FSDD {summary['mode']} · {summary['verdict']}")
    line()
    if dev:
        line(f"Across 2,000 recordings, the estimated Regime I advantage over optimized MDS was "
             f"**{pp(e['I_vs_MDS'])} pp** (paired 95% CI {ci(gap('I')['ci95'])}). "
             f"The opposite advantage in II was **{pp(e['II_vs_MDS'])} pp** "
             f"({ci(gap('II')['ci95'])}). Only {nsp}/4 speakers had both signs. "
             "Neither effect reached its registered magnitude. With a fallible sender, "
             "the Regime I advantage changed sign. Confirmation was not run.")
    else:
        line("Single-shot locked evaluation. The original four-speaker gates are development criteria. "
             "Here the speaker fraction is applied descriptively to two speakers and only cross calibration is used.")
    line()
    line("## Decision")
    line()
    line("The primary comparison uses the genie sender, conditional top-2 ambiguity, and the unrestricted "
         "Regime I code frozen across channels. Positive gaps favor this code in I and favor MDS in II. "
         "The explicitly duplicated code and the II-adapted code are separate comparisons.")
    evidence = [
        ("Toy error < 1e−9", f"{sanity['toy']['max_error']:.4g}"),
        ("I gains ≥3 pp over MDS and ≥2 pp over each UEP",
         f"{pp(e['I_vs_MDS'])}, {pp(e['I_vs_UEP_Opt'])}, {pp(e['I_vs_UEP_Marg'])} pp"),
        ("II MDS gain ≥1.5 pp", pp(e["II_vs_MDS"])+" pp"),
        ("Permutation removes ≥70% of positive I gain",pct(e["fraction_removed"])),
        ("Both signs on ≥75% of speakers, conformal reversal and imperfect sender",
         f"{nsp}/{len(speakers)} speakers, {sum(x['reversed'] for x in e['conformal'].values())}/"
         f"{len(e['conformal'])} conformal comparisons, imperfect gaps "
         f"{pp(e['imperfect_deltas'][0])} and {pp(e['imperfect_deltas'][1])} pp")]
    table(["Gate","Criterion","Observed","Verdict"],
          [(k,*v,"PASS" if ok else "KILL") for (k,ok),v in zip(summary["gates"].items(),evidence)])
    line(f"The control increased I ambiguity by {pp(e['I_control_minus_sem'])} pp relative to SemCode. "
         "Removal divides this increase by the observed MDS gain, without clipping. "
         "A value over 100% means the control performed worse than MDS. "
         "A small denominator with an interval spanning zero makes that ratio unstable.")
    line()
    line("## Exact binary witness")
    line()
    line("Each XOR difference 1, 2 or 3 defines a matching of four classes, with mass 0.16, 0.18 or 0.66. "
         "A, B and C are high bit, low bit and parity. All 4,096 mappings were scored. "
         "The ABC reference in I uses the exact fraction 1/6.")
    table(["Book","I","II","iid"],[(k,*map(pct,v)) for k,v in sanity["toy"]["risks"].items()])
    line("## Speech and split checks")
    line()
    line(f"Pooled top-1 accuracy was {pct(summary['receiver_accuracy'])} for degraded RX and "
         f"{pct(summary['sender_accuracy'])} for clean TX. All ten digits are included. "
         "The top pairs below count unordered first and second choices when one is true.")
    fold_rows, pair_rows = [], []
    for s in speakers:
        v = info[s]["evaluation"]
        counts = v["candidate_counts"]
        fold_rows.append([s,pct(v["rx_accuracy"]),pct(v["tx_accuracy"]),counts["top2"],counts["top3"],
                          counts["mass90"],pp(gap("I")["speakers"][s]),pp(gap("II")["speakers"][s])])
        edges = np.asarray(v["test_edges"])
        top = sorted(zip(edges[U,V],U,V),reverse=True)[:5]
        pair_rows.append([s,*[f"{i}/{j} ({n})" for n,i,j in top]])
    table(["Speaker","RX","TX","Top-2 n","Top-3 n","90% mass n","I gap pp","II gap pp"],fold_rows)
    table(["Speaker","1st pair","2nd","3rd","4th","5th"],pair_rows)
    line("## All channels and senders")
    line()
    line("All rates are mask averages. Ambiguity is conditional on truth in the candidate set. "
         "The 90% set is the shortest sorted prefix with at least that posterior mass and can be a singleton. "
         "For imperfect TX a false candidate can match the sent label even if truth was excluded. "
         "Failure counts either a collision or an incompatible true label within the same top-2 subset. "
         "Top-1 error uses the fused posterior on all utterances.")
    for sender in ("genie","imperfect"):
        line()
        line("### "+sender.capitalize()+" sender")
        table(["Method","Channel","Top-2","Top-3","90% mass","Failure (2)","Top-1 error"],
              [[m,reg,*[pct(get(reg,m,sender,k)) for k in
                         ("amb_top2","amb_top3","amb_mass90","failure_top2","top1_error")]]
               for m in METHODS for reg in REGIMES])
    line("### Paired uncertainty")
    line()
    line("Gaps are comparator minus unrestricted I in I and iid, with signs reversed in II. "
         "The paired bootstrap uses the same 2,000 resamples of whole utterances for every method, "
         "recomputing conditional denominators. Speaker intervals enumerate ordered resamples of speakers "
         "and use equal speaker weights. These intervals condition on fitted models and thresholds. "
         "The speaker count is too small for reliable inference about new speakers.")
    tab = []
    for sender in ("genie","imperfect"):
        for reg in REGIMES:
            for other in ((OPT,"UEP-Opt","UEP-Marg",CONTROL,DUP) if reg=="I" else (OPT,)):
                g = gap(reg,sender,other=other)
                tab.append([sender,reg,other,pp(g["delta"]),ci(g["ci95"]),pp(g["speaker_macro"]),ci(g["cluster95"])])
    table(["Sender","Channel","Comparator","Top-2 pp","Utterance 95%","Macro pp","Cluster 95%"],tab)
    line("## Conformal calibration")
    line()
    line("For each code and mask we multiply RX probabilities by the sum of P(TX digit | true digit) "
         "over digits consistent with the received symbols, then normalize. Genie uses identity. "
         "Imperfect TX uses empirical clean predictions on the geometry split with 0.5 added per cell. "
         "This approximation ignores residual dependence of the two views given the label. "
         "For each mask the cutoff on 1 − fused probability is order statistic ceil((n+1)(1−α)) "
         "of true-label scores. Ties are included. A singleton accuracy is correct singleton mass "
         "divided by all singleton mass. Sets may be empty.")
    line()
    line("Coverage checks use realized pooled coverage at each nominal target. Comparisons require both "
         "methods in both regimes to meet the target and both size gaps to be strictly positive. "
         "Discrete scores, especially perfect two-packet decoding, can produce conservative coverage. "
         "Equal nominal targets need not give identical realized coverage. No test labels were used to "
         "readjust thresholds after evaluation.")
    cov = sanity["conformal_coverage"]
    table(["Calibration and α (%)","Pooled cells meeting target","Minimum","Maximum"],
          [[k,f"{sum(item['met'] for item in d.values())}/{len(d)}",
            pct(min(item["realized"] for item in d.values())),pct(max(item["realized"] for item in d.values()))]
           for k,d in cov.items()])
    if dev:
        line("Cross calibration uses unseen utterances from the classifier's training speakers. "
             "It undercovers on new voices. Target calibration swaps two random halves of 250 "
             "so each test score uses the other half for calibration only. This requires labeled "
             "target examples and provides no evidence of zero-shot transfer.")
    tab = []
    for k,v in e["conformal"].items():
        tag,sender = k.split("/")
        for i,reg in enumerate(("I","II")):
            row = [tag,sender,reg]
            for m in (OPT,SEM):
                size,cover,acc = [get(reg,m,sender,tag+"_"+field)
                                  for field in ("size","coverage","singleton_accuracy")]
                row.extend([f"{size:.6f}",pct(cover),pct(acc)])
            row.append(f"{v['size_deltas'][i]:+.6f}")
            tab.append(row)
    table(["Split and α (%)","TX","Regime","MDS size","Cover","Singleton acc.",
           "Sem I size","Cover","Singleton acc.","Size gap"],tab)
    line("## What the search learned")
    line()
    line("Words are in digit order 0 through 9. Duplicate columns count identical partitions up to relabeling. "
         "Unsafe pairs share at least two symbols. Zero unsafe pairs means every pair of packets decodes. "
         "All methods always send three two-bit symbols with zero feedback.")
    tab = []
    for s in speakers:
        for m in (OPT,DUP,SEM,SEM2):
            b = info[s]["fit"]["books"][m][0]
            tab.append([s,m," ".join(b["words"]),b["distinct"],b["duplicate_partitions"],
                        b["pairs_sharing_two_or_more"],pct(b["train_I"]),pct(b["train_II"])])
    table(["Speaker","Method","Words","Distinct","Duplicate columns","Unsafe pairs","Fit I","Fit II"],tab)
    if dev:
        line("No unrestricted I solution duplicated a whole partition. Three folds reused at least one "
             "complete word. Only Jackson's II solution separated every digit pair on every two-packet mask. "
             "All II fits attained the 25% training floor because unobserved confusion edges carry no weight. "
             "The II objective therefore permits solutions that fail to decode unseen pairs. "
             "On Nicolas, the I code gives 0 and 5 the same word and also merges 4 and 9. "
             "The held-out I advantage there was "+pp(gap("I")["speakers"]["nicolas"])+" pp.")
        line()
        line(f"The explicit duplicate family achieved {pct(get('I',DUP,'genie','amb_top2'))} "
             f"top-2 ambiguity in I and {pct(get('II',DUP,'genie','amb_top2'))} in II. "
             "It did better on I test top-2 than the unrestricted fit despite higher training loss. "
             "The unrestricted result also loses to MDS for the 90% mass set in I. "
             "Choosing a different winner from these test comparisons would change the experiment.")
    line()
    line("## Reproduction and audit")
    line()
    line("Each training speaker supplies 30, 10 and 10 examples per digit to classifier fitting, "
         "geometry and sender confusion, and cross calibration respectively. The first split fits "
         "standardized RBF kernel ridge classifiers. Temperature scaling uses inner speaker-held-out "
         "predictions there. Geometry uses predictions from classifiers that never fit those examples. "
         "The held-out speaker never contributes to model or codebook selection.")
    line()
    line("Features use 25 ms windows at 10 ms hops, 28 log-mel bands and 14 MFCCs, "
         "means, dispersions, five segment means and temporal differences. RX receives a sixth-order "
         "1,450 Hz low-pass view with 20 ms edge attenuation and 10 dB AR(1) noise (coefficient 0.88). "
         "The seed is derived from the filename. Packet masks are uniform within each size. "
         "I mixes sizes 1 and 2 equally, II mixes 0 and 2 with weights 1/4 and 3/4, "
         "and iid gives each mask 1/8. Each packet arrives with probability 1/2.")
    line()
    line("A training edge counts a covered top-2 pair. With k shared coordinates, its costs are "
         "(k + choose(k,2))/6 in I and (1 + choose(k,2))/4 in II. MDS uses (a,b,a XOR b). "
         "Branch and bound optimizes assignment exactly using an injective assignment lower bound. "
         "UEP-Opt balances both partitions by prior with a digit-order tie break and identifies every "
         "digit jointly. UEP-Marg gives the highest marginal-error digits the smaller coarse groups, "
         "then separates group members. Repetition sends the prior-balanced coarse partition three times. "
         "Dupl enumerates partitions for the best single A, then minimizes I loss for B given A. "
         "Unrestricted search uses 48 random starts, 1,400 annealing proposals per start, full-word "
         "coordinate descent and pair swaps. It includes feasible baseline candidates and carries no "
         "global optimality claim. Raw fits are recorded. The control jointly permutes the geometry "
         "and optimizer labels ten times per fold, preserving the solution under relabeling. "
         "Only the code is relabeled at evaluation. The test distribution stays fixed.")
    line()
    line("The CSV has one row per utterance, regime, method and sender. Blank conditional rates "
         "mean the candidate set missed truth. Control rows average ten codes. The summary contains "
         "all method and speaker estimates, paired differences, intervals, cutoffs, codebooks and fold audits. "
         "The sanity file records every pooled and speaker coverage check and dataset access counts.")
    line()
    line("Executed in this directory with the frozen Python interpreter.")
    line()
    line("```bash")
    line(f'CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 {sys.executable} run_experiment.py --mode {summary["mode"]}')
    line("```")
    if dev:
        line()
        line("The separate dev-only deployment fit uses all four speakers with the same three disjoint "
             "splits. Its compressed artifact and script hashes are in dev_lock.json. Explicit confirm "
             "mode verifies the seal before reserving the single-shot confirmation directory. It uses "
             "locked cross calibration only. No holdout manifest or holdout audio was opened in dev.")
    (dest/"REPORT.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--mode",choices=("dev","confirm"),required=True)
    run(parser.parse_args().mode)
