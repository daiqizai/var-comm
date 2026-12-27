"""CPU-only dev screen. Run with the manifest and the private output directory."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import json
import time
from pathlib import Path
import numpy as np
from records import datasets, truth, prior
from screen import census
from wire import actions, name, payloads, frame, decode, SHORT, EVIDENCE

ROOT = Path(__file__).parent
GRID = [0., .2, .4, .6, .8, 1.]
SEED = 500408
SEM = "StateAware_SemanticExtraction"
TRAD = "StateAware_Traditional_2Desc_UEP"
CONTROL = "StateAware_ShuffledZ_Control"


def score(expected, ans, guess, flight):
    if flight:
        return [sum(w*(ans.get((i, j), guess[j]) == v) for j, (w, v) in
                    enumerate(zip((1, 1, 2), row))) / 4 for i, row in enumerate(expected)]
    items, linked = expected
    short = sum(ans.get((i, j), guess[0][j]) == v for i, row in enumerate(items)
                for j, v in enumerate(row))
    cross = sum(ans.get((-1, j), guess[1][j]) == v for j, v in enumerate(linked))
    return [(short / len(items) + cross) / 4]


def evaluate(book, docs, dest):
    modes = [(h, m) for h in (0, 2, 4) for m in actions(h)]
    n, k = len(docs), len(docs[0].chains) or 1
    packets = np.zeros((n, len(modes), 2, 64), dtype=np.uint8)
    lengths = np.zeros(packets.shape[:3], dtype=np.uint8)
    scores = np.empty((n, k, len(modes), 4))
    guess = prior(docs)
    for i, doc in enumerate(docs):
        jobs = [(h, m, tuple(frame(body, m, s, h) for s, body in enumerate(pair)))
                for h in (0, 2, 4) for m, pair in payloads(doc, book, 64-h)]
        assert [(h, m) for h, m, _ in jobs] == modes
        expected = truth(doc)
        for j, (h, m, pair) in enumerate(jobs):
            for s, p in enumerate(pair):
                lengths[i, j, s] = len(p)
                packets[i, j, s, :len(p)] = np.frombuffer(p, np.uint8)
            for mask in range(4):
                received = tuple(p if mask & (1 << s) else None for s, p in enumerate(pair))
                decoded = decode(received, book, h, None if h else m)
                scores[i, :, j, mask] = score(expected, decoded, guess, bool(book.airports))
    u = scores.mean(1)
    assert np.all(u[:, :, 0] == u[:, :1, 0])
    sign = np.random.default_rng(SEED).permutation(np.tile([1, -1], n)).reshape(n, 2)
    months = np.array([d.month for d in docs])
    tails = np.array([[r[1] for r in d.rows] if d.chains else [d.key] for d in docs])
    np.savez_compressed(dest, doc=[d.key for d in docs], cluster=months, tail=tails,
                        rotation=[d.chains for d in docs], modes=modes, lengths=lengths,
                        wire=packets, u=u, by_rotation=scores, shuffled_z=sign,
                        prior=json.dumps(guess), masks=["00","10","01","11"])
    return modes, scores, lengths, months, tails, sign


def cd(u):
    return u.mean(-1), (u[..., 0]+u[..., 3]-u[..., 1]-u[..., 2])/4


def choose(c, d, candidates, rho):
    return [max(candidates, key=lambda j: c[j]+z*rho*d[j]) for z in (1, -1)]


def value(c, d, picks, rho):
    p, m = picks
    return (c[..., p]+rho*d[..., p]+c[..., m]-rho*d[..., m])/2


def interval(point, draws):
    lo, lower, upper = np.quantile(draws, [.0125, .025, .975])
    return dict(point=float(point), ci95=[float(lower), float(upper)], lcb9875=float(lo))


def bootstrap(data, clusters, fixed, picks):
    # Frozen aware policies. Recompute the best fixed mean inside each paired draw.
    c, d = cd(data)
    sem, trad = picks
    matrix = np.column_stack((c[:, fixed], value(c,d,sem,.8), value(c,d,trad,.8),
                              d[:, sem], d[:, trad]))
    groups, idx = np.unique(clusters, return_inverse=True)
    ng = len(groups)
    counts = np.bincount(idx)
    totals = np.zeros((ng, matrix.shape[1]))
    np.add.at(totals, idx, matrix)
    # Many fixed splits coincide exactly. Collapse identical columns for the product.
    unique, restore = np.unique(totals, axis=1, return_inverse=True)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(20):
        weights = rng.multinomial(ng, np.full(ng, 1/ng), size=500)
        samples.append((weights @ unique)[:, restore] / (weights @ counts)[:, None])
    def metrics(x):
        best = x[..., :-6].max(-1)
        a, b = x[..., -6], x[..., -5]
        return np.stack([a-best, b-best, a-b, *[x[..., j] for j in range(-4, 0)]], axis=-1)
    points = metrics(matrix.mean(0))
    draws = metrics(np.vstack(samples))
    keys = ("G4", "traditional_minus_fixed", "semantic_minus_traditional",
            "semantic_d_plus", "semantic_d_minus", "traditional_d_plus", "traditional_d_minus")
    return dict(n_clusters=ng, **{key: interval(p, x) for key, p, x in zip(keys, points, draws.T)})


def analyze(modes, scores, lengths, months, tails, shuffle, flight):
    u = scores.mean(1)
    mean = u.mean(0)
    c, d = cd(mean)
    fixed = [i for i, (h, _) in enumerate(modes) if h == 0]
    best = max(fixed, key=c.__getitem__)
    best_uep = max(fixed[6:], key=c.__getitem__)
    out = {}
    for i in fixed[:6]+[best_uep, best]:
        key = name(modes[i][1])
        out[key] = dict(u=mean[i].tolist(), c=c[i], d=d[i], curve=[c[i]]*6)
    out["Best_Fixed_Envelope"] = dict(action=name(modes[best][1]), value=c[best])
    out["Fixed_Stratified_UEP_Envelope"] = dict(b1=modes[best_uep][1]-16, value=c[best_uep],
                                               all_c=c[fixed[6:]].tolist(), all_d=d[fixed[6:]].tolist())
    out["fixed_direct_ceiling"] = (3+mean[0, 0])/4
    out["wire"] = {}
    for h in (0, 2, 4):
        pool = [i for i, (hh, m) in enumerate(modes) if hh == h]
        l = lengths[:, pool]
        out["wire"][str(h)] = dict(n_pairs=int(l.size//2), max_bytes=int(l.max()),
                                    mean_bytes=float(l.mean()), min_bytes=int(l.min()),
                                    max_payload=int(l.max())-h, n_actions=len(pool))
        if h == 0:
            continue
        semantic = [i for i in pool if modes[i][1] in (SHORT, EVIDENCE)]
        curves = {key: [] for key in (SEM, TRAD, CONTROL)}
        cc, dd = cd(u)
        for rho in GRID:
            pair = []
            for key, lib in ((SEM, semantic), (TRAD, pool)):
                js = choose(c, d, lib, rho)
                pair.append(js)
                v = value(c, d, js, rho)
                curves[key].append(dict(value=v, gain=v-c[best], plus=name(modes[js[0]][1]),
                                        minus=name(modes[js[1]][1]), d=d[js].tolist()))
            shuffled = np.where(shuffle == 1, pair[0][0], pair[0][1])
            ids = np.arange(len(months))[:, None]
            v = (cc[ids, shuffled]+np.array([rho, -rho])*dd[ids, shuffled]).mean()
            curves[CONTROL].append(dict(value=v, gain=v-c[best]))
            if rho == .8:
                primary = bootstrap(u, months, fixed, pair)
                checks = {"month" if flight else "receipt": primary}
                if flight:
                    flat = scores.reshape(-1, len(modes), 4)
                    checks["tailnum"] = bootstrap(flat, tails.ravel(), fixed, pair)
                    checks["rotation"] = bootstrap(flat, np.arange(len(flat)), fixed, pair)
        checks["rho0_nonpositive"] = all(curves[x][0]["gain"] <= 1e-14 for x in curves)
        checks["d_sign_separation"] = bool(primary["semantic_d_plus"]["ci95"][0] > 0 and
                                           primary["semantic_d_minus"]["ci95"][1] < 0)
        checks["passes_3pp"] = primary["G4"]["lcb9875"] > .03
        out[f"header_{h}B"] = dict(curves=curves, primary_rho08=checks)
    return out


def main(path, raw):
    start = time.process_time()
    preflight = census(path)
    (raw/"census.json").write_text(json.dumps(preflight, indent=2))
    sets, _ = datasets(path)
    results = {}
    for label, (book, docs) in sets.items():
        args = evaluate(book, docs, raw/(label+".npz"))
        results[label] = analyze(*args, bool(book.airports))
        print(label, results[label]["header_2B"]["primary_rho08"], flush=True)
    report = dict(experiment="R005-EXP4", stage="dev_only", primary="BTS_day_K4",
                  primary_header_bytes=2, primary_rho=.8, bootstrap_reps=10000, seed=SEED,
                  mask_order=["00","10","01","11"], rhos=GRID, census=preflight, results=results,
                  unit="fraction", decision="STOP_DEV_FIXED_DIRECT_AT_CEILING",
                  limitations=["next scheduled observation only; no airport-contiguous pairs",
                               "six months; exploratory development estimates only",
                               "product pool entropy does not establish natural independence"])
    assert all(abs(x["fixed_direct_ceiling"]-x["Best_Fixed_Envelope"]["value"]) < 1e-12
               for x in results.values())
    summary = json.dumps(report, indent=2, allow_nan=False)+"\n"
    assert len(summary.encode()) < 600000
    (ROOT/"dev_summary.json").write_text(summary)
    print("CPU seconds", time.process_time()-start)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
