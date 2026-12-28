"""R23-EXP-P1-PILOT. Run once from this directory, without subprocesses."""
import time
wall0 = time.monotonic()
cpu0 = 0.
import os
from pathlib import Path
import csv
import hashlib
import itertools
import json
import resource
import signal
import sys
import traceback
import warnings

BASE = Path("$SEMCOM_DATA_ROOT")
PROJECT = BASE / "code/var-comm-semcom-lead-20261227"
ROOT = PROJECT / "experiments/R23-P1_weaker_expert_routing"
CACHE = BASE / "code/.semcom_lead_cache"
PROTOCOL = CACHE / "datasets_r23/pamap2/extracted/PAMAP2_Dataset/Protocol"
MANIFEST = PROJECT / "rounds/R23/manifests/pamap2_r23_protocol_manifest.json"
PYTHON = BASE / "var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
THREADS = ("OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS "
           "VECLIB_MAXIMUM_THREADS BLIS_NUM_THREADS").split()
ENV = dict(CUDA_VISIBLE_DEVICES="", **dict.fromkeys(THREADS, "1"),
           TMPDIR=str(CACHE / "tmp"), PYTHONDONTWRITEBYTECODE="1")
os.environ.update(ENV)
COMMAND = ("env CUDA_VISIBLE_DEVICES='' " + " ".join(f"{k}={v}" for k, v in ENV.items()
           if k != "CUDA_VISIBLE_DEVICES") + f" {PYTHON} -B run_r23_p1_pilot.py")
D = tuple(range(101, 105))
E = tuple(range(105, 110))
SITES = ("hand", "chest", "ankle")
MASKS = [format(i, "03b") for i in range(8)]
COLS = [j for i in (3, 20, 37) for j in range(i, i+13)]
SEED = 2304
PRIMARY = "universal_MLP"
SECONDARY = "independent_RF"
DIAG = "POST_KILL_DIAGNOSTIC_ONLY"
REG = ("X", "Y", "X+", "Y+")
Q = (-.15, .25, 0., .19)
WINDOWS = (64, 16, 128)
MLP_CONFIG = dict(hidden_layer_sizes=(64,), activation="relu", solver="adam",
                  learning_rate_init=.001, alpha=.001, batch_size=256, max_iter=40,
                  shuffle=True, early_stopping=False, tol=0., n_iter_no_change=41,
                  random_state=SEED)
RF_CONFIG = dict(n_estimators=48, min_samples_leaf=2, max_features="sqrt",
                 random_state=SEED, n_jobs=1)
FREEZE = dict(seed=SEED, discovery=D, dev_eval=E, sites=SITES, masks=MASKS,
              columns_zero_based=COLS, sample_hz=100, window=500, stride=500,
              alignment="row 0 per file, discard tail, constant nonzero label only",
              missing="drop joint window for any all-NaN channel, else within-window channel mean",
              features=["mean", "population std", "min", "max", "RMS", "median", "IQR",
                        "mean absolute successive difference"],
              site_dim=104, dtype="float32 packet, float64 feature calculation",
              normalization="fit StandardScaler on training windows before masking",
              inputs="3 standardized sites (absent=0) then three bits, all masks once/window",
              primary=MLP_CONFIG, diagnostic_only=RF_CONFIG, eligibility_min_activities=8,
              no_valid_order="diagnostic only, maximize same discovery margin unconstrained",
              tie_rule="lexicographic sensors, A->H on tied route scores",
              header="8 bytes !IBBBB: epoch, link, pair code, two symbol indices",
              deadline="one epoch, no cross-epoch delay", trace_windows=WINDOWS)
R = dict(pilot="R23-EXP-P1-PILOT", command=COMMAND, freeze=FREEZE, gpu_min=0.,
         locked_holdouts_opened=0, verdict="PENDING", stop_stage=None, stages={})
spent = 0.
stage = "startup"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def dump(name, obj):
    with open(name, "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False,
                  default=lambda x: x.tolist() if hasattr(x, "tolist") else x.item())
        f.write("\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def timeout(*_):
    raise TimeoutError("projected charge exceeds budget")


def charge(next_stage, projection=0., reserve=0.):
    global wall0, cpu0, spent, stage
    now, cpu = time.monotonic(), time.process_time()
    wall_s, cpu_s = now - wall0, cpu - cpu0
    wall0, cpu0 = now, cpu
    cost = max(cpu_s, wall_s)
    spent += cost + reserve
    row = dict(stage=stage, cpu_s=cpu_s, wall_s=wall_s, charged_s=cost,
               reserved_s=reserve, cumulative_s=spent, next_projection_s=projection)
    with open("cpu_charge.jsonl", "a") as f:
        print(json.dumps(row), file=f)
    print(stage, round(cost, 3), "cumulative", round(spent, 3), flush=True)
    stage = next_stage
    if next_stage not in ("reporting", "closed") and spent + projection > 885.:
        timeout()
    limit = 898. if next_stage in ("reporting", "closed") else 886.
    signal.setitimer(signal.ITIMER_REAL, max(.001, limit - spent))


def check_threads():
    pools = threadpool_info()
    require(pools and all(p["num_threads"] == 1 for p in pools), "thread pool violation")
    require(all(os.environ[k] == v for k, v in ENV.items()), "environment changed")
    return pools


def load_runtime():
    global np, threadpool_info, MLPClassifier, RandomForestClassifier, StandardScaler, ConvergenceWarning
    import numpy as np
    import scipy
    import sklearn
    from threadpoolctl import threadpool_info
    from sklearn.neural_network import MLPClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    R.update(python=sys.version, versions=dict(numpy=np.__version__, scipy=scipy.__version__,
             sklearn=sklearn.__version__), environment=ENV, threadpools=check_threads(),
             source_sha256=digest(Path(__file__).read_bytes()))
    np.random.seed(SEED)


def verify():
    raw = MANIFEST.read_bytes()
    m = json.loads(raw)
    require(m["dataset_id"] == "PAMAP2-R23-PROTOCOL9SUBJ" and
            m["locked_holdout_overlap"] == 0 and m["num_subjects"] == 9 and
            m["discovery_subjects"] == list(D) and m["dev_eval_subjects"] == list(E)
            and not set(D).intersection(E) and m["protocol_dir"] == str(PROTOCOL)
            and set(m["subjects"]) == set(map(str, D+E)), "manifest split/path mismatch")
    R.update(manifest=str(MANIFEST), manifest_sha256=digest(raw), subjects={})
    for s in D+E:
        rec = m["subjects"][str(s)]
        p = PROTOCOL / f"subject{s}.dat"
        require(rec["file"] == str(p) and p.resolve() == p and p.is_file()
                and rec["split"] == ("discovery" if s in D else "dev_eval")
                and rec["cols"] == 54 and p.stat().st_size == rec["bytes"], f"bad file {s}")
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        require(h.hexdigest() == rec["sha256"], f"bad SHA {s}")
        R["subjects"][s] = rec.copy()


def windows(s, audit):
    rec = R["subjects"][s]
    data = np.loadtxt(rec["file"], usecols=[1]+COLS)
    require(data.shape == (rec["rows"], 40), "data shape")
    n = len(data)//500
    z = data[:500*n].reshape(n, 500, 40)
    labels = z[:, :, 0]
    valid = (labels[:, 0] != 0) & (labels == labels[:, :1]).all(axis=1)
    x = z[valid, :, 1:]
    keep = ~np.isnan(x).all(axis=1).any(axis=1)
    y = labels[valid, 0][keep].astype(int)
    values, counts = np.unique(y, return_counts=True)
    stats = dict(full_windows=n, nonconstant_or_zero=int((~valid).sum()),
                 all_nan_drops=int((~keep).sum()), windows=len(y), activities=len(values),
                 counts=dict(zip(map(int, values), map(int, counts))))
    if audit:
        rec.update(stats)
        return
    require(all(rec[k] == v for k, v in stats.items()), "window audit mismatch")
    x = x[keep]
    x = np.where(np.isnan(x), np.nanmean(x, axis=1, keepdims=True), x)
    q1, med, q3 = np.percentile(x, [25, 50, 75], axis=1)
    v = np.stack([x.mean(1), x.std(1), x.min(1), x.max(1), np.sqrt((x*x).mean(1)),
                  med, q3-q1, np.abs(np.diff(x, axis=1)).mean(1)], axis=2)
    require(np.isfinite(v).all(), "invalid feature")
    return v.reshape(len(y), 312).astype(np.float32), y


def bits():
    return np.array([[int(b) for b in m] for m in MASKS], dtype=np.int16)


def masked(x, b):
    return np.column_stack([x*np.repeat(b, 104), np.broadcast_to(b, (len(x), 3))])


def fit(data, train, family):
    x, y = [np.concatenate([data[s][i] for s in train]) for i in (0, 1)]
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    if family == PRIMARY:
        model = MLPClassifier(**MLP_CONFIG)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning,
                                    message="Stochastic Optimizer: Maximum iterations.*")
            model.fit(np.vstack([masked(x, b) for b in bits()]), np.tile(y, 8))
        require(model.n_iter_ == 40 and np.isfinite(model.loss_), "MLP fit error")
        models = [model]*8
    else:
        models = [RandomForestClassifier(**RF_CONFIG).fit(masked(x, b), y) for b in bits()]
    check_threads()
    return scaler, models


def score(frozen, subject):
    scaler, models = frozen
    x, y = subject
    x = scaler.transform(x)
    groups = [y == c for c in np.unique(y)]
    result = []
    for b, model in zip(bits(), models):
        ok = model.predict(masked(x, b)) == y
        result.append(np.mean([ok[g].mean() for g in groups]))
    return np.array(result)


def margin(u, order):
    a, b, c = [4 >> SITES.index(k) for k in order]
    d0, d1 = u[a]-u[b], u[a+c]-u[b+c]
    deltas = [.1*d0-(d0-d1)*q for q in Q]
    return dict(A=order[0], B=order[1], C=order[2], d0=d0, d1=d1,
                ratio=None if d0 == 0 else d1/d0, boundary=.10*d0-.20*d1,
                **{"delta_"+r: v for r, v in zip(REG, deltas)},
                objective=min(deltas[2], -deltas[3]), ordered=bool(d0 > d1 > 0))


ORDERS = sorted(itertools.permutations(SITES))


def choose(u):
    valid = [o for o in ORDERS if margin(u, o)["ordered"]]
    return max(valid or ORDERS, key=lambda o: margin(u, o)["objective"]), bool(valid)


def stop(where, reasons):
    if R["verdict"] == "PENDING":
        R.update(verdict="KILL_STOP-SCIENTIFIC", stop_stage=where, reasons=reasons)
        dump("official_stop.json", {k: R[k] for k in ("verdict", "stop_stage", "reasons")})


def mode():
    return DIAG if R["stop_stage"] else "OFFICIAL"


def write_csv(name, rows):
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(data, eligible, family):
    tag = mode()
    us = {}
    for s in D:
        charge(f"S2 {tag} {family} LOSO {s}", 55)
        us[s] = score(fit(data, [i for i in D if i != s], family), data[s])
    disc = np.mean([us[s] for s in D], axis=0)
    order, valid = choose(disc)
    if family == PRIMARY:
        if not valid:
            stop("S2", ["No ordered discovery permutation"])
        dump("ordering_freeze.json", dict(order=order, discovery=disc, valid=valid, mode=mode(),
                                         margins=[margin(disc, o) for o in ORDERS]))
        charge("S2 ordering freeze", 120)
        if not valid and spent >= 600:
            return None
    charge(f"S2 {mode()} {family} final refit", 60)
    final = fit(data, D, family)
    if family == PRIMARY:
        h = hashlib.sha256()
        for a in [final[0].mean_, final[0].scale_, final[1][0].classes_,
                  *final[1][0].coefs_, *final[1][0].intercepts_]:
            h.update(a.tobytes())
        R["refit_sha256"] = h.hexdigest()
        dump("refit_freeze.json", dict(sha256=R["refit_sha256"], train=D, epochs=40, mode=mode()))
        charge("S2 development features", 100)
        data.update({s: windows(s, False) for s in E})
    charge(f"S2 {mode()} {family} evaluation", 20)
    eval_tag = mode()
    us.update({s: score(final, data[s]) for s in E})
    dev = np.mean([us[s] for s in eligible], axis=0)
    m = margin(dev, order)
    if family == PRIMARY and valid:
        reasons = []
        if not m["ordered"]:
            reasons.append("Frozen order fails d0 > d1 > 0 on development")
        if m["boundary"] < .005:
            reasons.append("Development reversal boundary below 0.005")
        if reasons:
            stop("S2", reasons)
    aggregate = {"discovery_LOSO": disc, "dev_eval": dev}
    R[family] = dict(mode=tag, evaluation_mode=eval_tag, valid_discovery_order=valid,
                     order=order, utilities=aggregate, discovery=margin(disc, order), development=m)
    for s, u in us.items():
        for i, val in enumerate(u):
            utility_rows.append(dict(family=family, mode=tag if s in D else eval_tag,
                                     subject=s, split="discovery_LOSO" if s in D else "dev_eval",
                                     included=s in D or s in eligible, mask_hand_chest_ankle=MASKS[i],
                                     macro_recall=val))
    for s, u in {**us, **aggregate}.items():
        for o in ORDERS:
            label = tag if s in D or s == "discovery_LOSO" else eval_tag
            if o != order and label != DIAG and s not in D and s != "discovery_LOSO":
                label = mode() if mode() == DIAG else "DESCRIPTIVE_ONLY"
            margin_rows.append(dict(family=family, mode=label, subject_or_mean=s,
                                    included=s not in E or s in eligible,
                                    discovery_choice=o == order, **margin(u, o)))
    write_csv("per_subject_mask_utilities.csv", utility_rows)
    write_csv("permutation_margins.csv", margin_rows)
    return order, us, disc, dev


def laws():
    return np.array([
        [.025, .025, .025, .225, .275, .075, .175, .175],
        [.025, .025, .225, .025, .075, .275, .175, .175],
        [.1450, .0050, .0525, .0975, .1525, .0975, .1500, .3000],
        [.1450, .0050, .1475, .0025, .0575, .1925, .1500, .3000]])


def assigned(order, u):
    return u[bits() @ np.array([4 >> SITES.index(k) for k in order])]


def reversal(order, us, disc, dev, eligible):
    p, b = laws(), bits()
    summary, errors = {}, []
    for r, row, q in zip(REG, p, Q):
        m = row @ b
        cov = b.T @ (row[:, None]*b) - np.outer(m, m)
        joint = np.bincount(b[:, 0]*2+b[:, 1], weights=row)
        hist = np.bincount(b.sum(1), weights=row)
        pairs = cov[np.triu_indices(3, 1)]
        summary[r] = dict(probabilities=row, total=row.sum(), marginals=m, HL=joint, count=hist,
                          received_bytes=row @ b.sum(1)*424, sent_bytes=1272,
                          covariance_HL_HC_LC=pairs, q=row[5]-row[3])
        errors.extend([abs(row.sum()-1), max(abs(m-[.7, .6, .5])), abs(row[5]-row[3]-q),
                       abs(summary[r]["received_bytes"]-763.2)])
    for r, t in (("X", "Y"), ("X+", "Y+")):
        for k in ("HL", "count"):
            errors.append(max(abs(summary[r][k]-summary[t][k])))
    reasons = []
    if (max(errors) > 1e-10 or p.min() < 0 or
            min(min(summary[r]["covariance_HL_HC_LC"]) for r in REG[2:]) <= 0):
        reasons.append("invariant check failed")
    breakdown = {}
    for s, u in {**us, "discovery":disc, "development":dev}.items():
        m = margin(u, order)
        analytical = [m["delta_"+r] for r in REG]
        strong = p @ assigned(order, u)
        weak = p @ assigned((order[1], order[0], order[2]), u)
        direct = strong-weak
        breakdown[s] = dict(strong=strong, weak=weak, direct=direct, analytical=analytical,
                            max_error=max(abs(direct-analytical)),
                            crossover=bool(direct[2] > 0 > direct[3]))
    max_error = max(v["max_error"] for v in breakdown.values())
    if max_error > 1e-10:
        reasons.append("enumeration mismatch")
    votes = sum(breakdown[s]["crossover"] for s in eligible)
    if votes*2 <= len(eligible):
        reasons.append("no strict subject majority")
    for r, v, sign in zip(REG, breakdown["development"]["direct"], (1,-1,1,-1)):
        if v*sign < .005:
            reasons.append(f"{r} signed margin below 0.005")
    R["S3"] = dict(mode=mode(), regimes=REG, laws=summary, invariant_max_error=max(errors),
                   enumeration_max_error=max_error, breakdown=breakdown, votes=votes,
                   eligible=len(eligible), failures=reasons)
    if reasons:
        stop("S3", reasons)


def controls():
    """Map received link masks to packet masks in ABC order, including duplicates."""
    pairs = ("AA", "AB", "AC", "BB", "BC", "CC")
    result = {}
    for coded, options in [(False, "ABC"), (True, pairs)]:
        for links in itertools.product(options, repeat=3):
            parts = links if coded else tuple(x+x for x in links)
            symbols = np.array([[link.count(x) for x in "ABC"] for link in parts])
            decoded = ((bits() @ symbols) >= 2) @ np.array([4, 2, 1])
            name = ("half/" if coded else "whole/") + "-".join(links)
            result[name] = dict(decode=decoded, pairs=parts,
                                c_fixed=parts[2] == "CC",
                                feasible=parts[2] == "CC" and "C" not in "".join(parts[:2]),
                                centralized_ingress_bytes=424*len(set("".join(parts))))
    require(len(result) == 243, "enumeration")
    return result


def groups(book):
    whole = [k for k in book if k.startswith("whole/")]
    half = [k for k in book if k.startswith("half/")]
    g = dict(AB=["whole/A-B-C", "whole/B-A-C"],
             duplication9=[k for k in whole if book[k]["c_fixed"]], whole27=whole,
             half9=[k for k in half if book[k]["feasible"]], half216=half)
    require(list(map(len, g.values())) == [2, 9, 27, 9, 216], "assignment counts")
    for k in whole:
        other = "half/"+"-".join(book[k]["pairs"])
        require(np.array_equal(book[k]["decode"], book[other]["decode"]), "half/whole mismatch")
    require(book["half/AB-AB-CC"]["decode"].tolist() == [0,1,0,1,0,1,6,7], "MDS check")
    return g


def outcomes(book, g, u):
    """Two rows per policy. Adaptive upper bounds see regime but never current outcome."""
    p = laws()[2:]
    table = {k: np.tile(u[v["decode"]], (2,1)) for k, v in book.items()}
    scores = {k: (p*v).sum(1) for k, v in table.items()}
    best = {}
    for name, keys in g.items():
        fixed = max(keys, key=lambda k: scores[k].mean())
        adaptive = [max(keys, key=lambda k: scores[k][i]) for i in range(2)]
        table[name+"/best_static"] = table[fixed]
        table[name+"/aware"] = np.array([table[k][i] for i, k in enumerate(adaptive)])
        best[name] = dict(fixed=fixed, aware=adaptive, count=len(keys))
    table["marginal"] = table[g["AB"][0]]
    table["weaker"] = table[g["AB"][1]]
    table["oracle"] = table["AB/aware"]
    return table, best


def traces():
    labels, events = [], []
    for seed in range(23000, 23100):
        rng = np.random.default_rng(seed)
        r = (rng.integers(2)+np.arange(4096)//512) % 2
        z = rng.random(4096)
        outcomes = np.where(r, np.searchsorted(laws()[3].cumsum(), z),
                            np.searchsorted(laws()[2].cumsum(), z))
        labels.append(r)
        events.append(outcomes)
    return np.stack(labels), np.stack(events)


def scheduler(events, w, d0, d1, start):
    # Sole observations are link outcomes, independent of payloads and chosen actions.
    freq = np.zeros((*events.shape, 8), dtype=np.int16)
    for i in range(8):
        freq[:, :, i] = np.cumsum(events == i, axis=1)
    past = freq[:, w-1:-1].copy()
    past[:, 1:] -= freq[:, :-w-1]
    require((past.sum(2) == w).all(), "past histogram length")
    difference = (past[:, :, 4]-past[:, :, 2])*d0 + (past[:, :, 5]-past[:, :, 3])*d1
    weak = np.full(events.shape, start, dtype=bool)
    weak[:, w:] = difference < 0
    return weak


def walk(a, p):
    """Distribution after one link observation. No wrapping across grid edges."""
    x = (p[0]+p[1]+p[6]+p[7])*a
    x[1:] += p[4]*a[:-1]
    x[:-1] += p[2]*a[1:]
    x[:, 1:] += p[5]*a[:, :-1]
    x[:, :-1] += p[3]*a[:, 1:]
    return x


def exact_actions(w, d0, d1, start):
    """P(weak | current regime) integrated over random initial regime and all epochs."""
    x, y = laws()[2:]
    i = np.arange(-w, w+1)
    indicator = (i[:, None]*d0 + i[None, :]*d1 < 0).astype(float)
    # Adjoint walk under Y+ yields E[indicator | starting difference counts].
    rev = y[[0,1,4,5,2,3,6,7]]
    backwards = [indicator]
    for _ in range(w):
        backwards.append(walk(backwards[-1], rev))
    fwd = np.zeros_like(indicator)
    fwd[w, w] = 1
    mixed = []
    for k in range(w+1):
        mixed.append((fwd*backwards[w-k]).sum())
        if k < w:
            fwd = walk(fwd, x)
    require(abs(fwd.sum()-1) <= 1e-10, "history probability mass")
    # k of W past samples from X+. Seven switches, one warm-up, eight interiors.
    v = np.array(mixed)
    return (w*start + 7*np.array([v[:-1].sum(), v[1:].sum()])
            + 8*(512-w)*v[[-1, 0]])/4096


def ci(samples):
    mean = samples.mean()
    radius = 1.9842169515086827*samples.std(ddof=1)/10
    return dict(mean=mean, ci95=[mean-radius, mean+radius])


def compare(exact, samples):
    base = "AB/best_static"
    feasible = max([base, "half9/best_static"], key=exact.get)
    oracle = exact["oracle"] - exact[base]
    causal = exact["causal"] - exact[base]
    gain = exact["causal"] - exact[feasible]
    return dict(fixed=exact[base], oracle_gain=oracle, causal_gain=causal,
                retention=causal/oracle if oracle > 0 else None,
                strongest_feasible=feasible, advantage=gain,
                paired_advantage=ci(samples["causal"]-samples[feasible]),
                vs_duplication9=gain+exact[feasible]-exact["duplication9/best_static"],
                vs_half9_regime_aware=exact["causal"]-exact["half9/aware"],
                paired_oracle_gain=ci(samples["oracle"]-samples[base]),
                paired_causal_gain=ci(samples["causal"]-samples[base]))


def score_policies(table, start, weak_prob, counts, acted):
    p = laws()[2:]
    table["discovery_static"] = table["weaker" if start else "marginal"]
    exact = {k: (p*v).sum()/2 for k, v in table.items()}
    samples = {k: counts @ v.ravel()/4096 for k, v in table.items()}
    x = table["marginal"]
    diff = table["weaker"] - x
    exact["causal"] = (p*(x+weak_prob[:, None]*diff)).sum()/2
    samples["causal"] = samples["marginal"] + acted @ diff.ravel()/4096
    return exact, samples


def history(result, eligible):
    order, us, disc, dev = result
    book = controls()
    g = groups(book)
    table, best = outcomes(book, g, assigned(order, dev))
    md = margin(disc, order)
    d0, d1 = md["d0"], md["d1"]
    start = bool(.005*d0+.095*d1 < 0)
    labels, events = traces()
    idx = labels*8 + events
    counts = np.array([np.bincount(row, minlength=16) for row in idx])
    require((counts.reshape(100, 2, 8).sum(2) == 2048).all(), "trace balance")
    R["S4"] = dict(mode=mode(), best=best, assignments=book, start_weak=start,
                   trace_sha256=digest(idx.astype("u1").tobytes()), starts_Y=int(labels[:,0].sum()),
                   bytes=dict(payload=416, symbol=208, header=8, sent=1272, expected_received=763.2,
                              centralized_all_three_with_ingress=2544), windows={})
    with open("causal_traces_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "W", "seed", "start", "controller", "utility", "exact",
                         "mean100", "ci95_low", "ci95_high", "paired_causal_minus_controller",
                         "sent_bytes_per_epoch", "causal_weak_epochs"])
        for w in WINDOWS:
            if R["stop_stage"] == "S4" or (mode() == DIAG and spent >= 600):
                break
            charge(f"{'S4' if w == 64 else 'S5'} {mode()} W={w}", 15)
            tag = mode()
            weak = scheduler(events, w, d0, d1, start)
            prob = exact_actions(w, d0, d1, start)
            acted = np.array([np.bincount(row[sel], minlength=16) for row, sel in zip(idx, weak)])
            exact, samples = score_policies(table, start, prob, counts, acted)
            metrics = compare(exact, samples)
            scores = {}
            nweak = weak.sum(1)
            for key, values in samples.items():
                summary = ci(values)
                paired = samples["causal"]-values
                scores[key] = dict(exact=exact[key], **summary, paired_causal_minus=ci(paired))
                for j, score_j in enumerate(values):
                    writer.writerow([tag, w, 23000+j, REG[2+labels[j,0]], key, score_j, exact[key],
                                     summary["mean"], *summary["ci95"], paired[j], 1272, nweak[j]])
            R["S4"]["windows"][w] = dict(mode=tag, weak_probability_XY=prob,
                                         scores=scores, comparison=metrics)
            if w == 64:
                primary = (prob, acted)
                failures = []
                if metrics["oracle_gain"] <= 0:
                    failures.append("nonpositive oracle gain")
                if metrics["retention"] is None or metrics["retention"] < .5:
                    failures.append("retention below 50% or undefined")
                if metrics["advantage"] <= 0:
                    failures.append("no advantage over feasible static/redundancy controls")
                R["S4"]["failures"] = failures
                if failures:
                    stop("S4", failures)
    if R["stop_stage"] == "S4" or len(R["S4"]["windows"]) < 3:
        return
    charge(f"S5 {mode()} LOESO", 10)
    loeso = {}
    for s in eligible:
        u = np.mean([us[j] for j in eligible if j != s], axis=0)
        tab, opt = outcomes(book, g, assigned(order, u))
        e, samp = score_policies(tab, start, primary[0], counts, primary[1])
        loeso[s] = dict(**compare(e, samp), best_half9=opt["half9"]["fixed"],
                        best_AB=opt["AB"]["fixed"])
    R["S5"] = dict(mode=mode(), loeso=loeso)
    if min(v["advantage"] for v in loeso.values()) <= 0:
        stop("S5", ["nonpositive primary LOESO advantage"])


def run():
    load_runtime()
    charge("S1 manifest and SHA256", 90)
    verify()
    dump("protocol_freeze.json", FREEZE)
    charge("S1 count audit", 140)
    for s in D+E:
        windows(s, True)
    eligible = [s for s in E if R["subjects"][s]["activities"] >= 8]
    R["eligible"] = eligible
    require(len(eligible) >= 3, "fewer than three eligible development subjects")
    R["stages"]["S1"] = "PASS"
    charge("S2 discovery features", 200)
    data = {s: windows(s, False) for s in D}
    result = evaluate(data, eligible, PRIMARY)
    charge("S2 gate", 15)
    if not result or (mode() == DIAG and spent >= 600):
        return
    charge(f"S3 {mode()} enumeration", 15)
    reversal(*result, eligible)
    charge("S3 gate", 15)
    if mode() == DIAG and spent < 600:
        evaluate(data, eligible, SECONDARY)
        charge("diagnostic classifier reporting", 10)
    if mode() != DIAG or spent < 600:
        charge(f"S4 {mode()} traces and controls", 60)
        history(result, eligible)
    if R["verdict"] == "PENDING":
        require("S5" in R, "missing robustness checks")
        R["verdict"] = "PASS_STAGE1"


def fmt(v):
    return "undefined" if v is None else f"{v:.8f}"


def report():
    lines = ["# R23-EXP-P1-PILOT · Blind-4", "",
             "**"+R["verdict"]+(" at "+R["stop_stage"] if R["stop_stage"] else "")+"**", "",
             *R.get("reasons", []), R.get("error", ""), "",
             "~~~sh", COMMAND, "~~~", "",
             f"CPU only. Total charge including reserves is {spent:.4f} s. "
             "The last cumulative entry in cpu_charge.jsonl includes serialization and reserves. "
             "Thread pool details are in pilot_summary.json. Zero confirmation holdouts opened.",
             "", "## S1 · Cohort", "",
             "The audit uses 500-row windows aligned to file start, discards the tail and keeps constant nonzero labels. "
             "One fully missing channel excludes the window at all sites. Other NaNs use the channel mean within the window. "
             "Each site supplies 13 channels × 8 statistics.", "",
             "|Subject|Windows|Activities|Role|", "|---|---:|---:|---|"]
    for s, rec in R.get("subjects", {}).items():
        if "windows" in rec:
            role = "LOSO" if s in D else ("eligible" if s in R.get("eligible", []) else "excluded")
            lines.append(f"|{s}|{rec['windows']}|{rec['activities']}|{role}|")
    if PRIMARY in R:
        lines.extend(["", "## S2 · Sensor ordering", "",
                      "The 64-unit ReLU MLP trained for 40 Adam epochs with seed 2304. "
                      "Each training window appeared once under each mask. Standardization used training windows only. "
                      "Utilities average recall over each subject’s represented activities and then weight subjects equally. "
                      "The ordering maximizes the smaller signed positive-correlation margin among ordered discovery triples. "
                      "If none qualifies, only the diagnostic analysis uses the unconstrained maximizer.",
                      "", "All values are fractions. permutation_margins.csv contains every order and subject. "
                      "per_subject_mask_utilities.csv lists masks in hand, chest, ankle order."])
    for key in (PRIMARY, SECONDARY):
        if key not in R:
            continue
        a = R[key]
        lines.extend(["", f"### {key} · {a['mode']}", "",
                      f"A, B, C = {', '.join(a['order'])}. Eligible discovery order exists = "
                      f"{a['valid_discovery_order']}. Development scoring = {a['evaluation_mode']}.", "",
                      "|Split|d0|d1|d1/d0|Boundary|ΔX|ΔY|ΔX+|ΔY+|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for part in ("discovery", "development"):
            m = a[part]
            lines.append("|"+part+"|"+"|".join(fmt(m[k]) for k in
                         ("d0", "d1", "ratio", "boundary", *["delta_"+r for r in REG]))+"|")
        if key == SECONDARY:
            m = next(row for row in margin_rows if row["family"] == SECONDARY
                     and row["subject_or_mean"] == "dev_eval"
                     and tuple(row[k] for k in "ABC") == R[PRIMARY]["order"])
            lines.extend(["", "One independent 48-tree forest per mask provides a diagnostic comparison. "
                          f"At the primary frozen order on development, forest d0 = {fmt(m['d0'])}, "
                          f"d1 = {fmt(m['d1'])}, boundary = {fmt(m['boundary'])}. "
                          "Two model families cannot establish an intrinsic sensor limit."])
    if "S3" in R:
        r = R["S3"]
        lines.extend(["", f"## S3 · {r['mode']}", "",
                      f"Maximum invariant error {r['invariant_max_error']:.3g}. "
                      f"Maximum analytical versus enumerated error {r['enumeration_max_error']:.3g}. "
                      f"Predicted direction on {r['votes']}/{r['eligible']} eligible subjects. "
                      "Count histograms and H,L joints are compared within each matched pair.",
                      "Failed checks include " + ", ".join(r["failures"])+"." if r["failures"] else "All checks passed.",
                      "", "|Subject|ΔX|ΔY|ΔX+|ΔY+|Crossover|", "|---|---:|---:|---:|---:|---|"])
        for s in E:
            row = r["breakdown"][s]
            lines.append(f"|{s}|"+"|".join(map(fmt, row["direct"]))+f"|{row['crossover']}|")
    if "S4" in R:
        r = R["S4"]
        lines.extend(["", f"## S4 · {r['mode']}", "",
                      "The controller sees only the last W completed H,L,C reception masks. "
                      "It compares discovery utilities and uses the discovery mixture optimum during warm-up. "
                      "The exact expectation uses a two-dimensional random walk over counts of 100 minus 010 and "
                      "101 minus 011. An adjoint walk integrates mixed histories at all seven switches. "
                      "It averages both initial regimes and includes the first W static epochs. "
                      "All policies use the same 100 independent traces, seeds 23000–23099, eight alternating "
                      "512-epoch blocks per trace. Intervals use the Student t quantile with 99 degrees of freedom. "
                      "Paired differences use the same trace seeds. These intervals quantify channel variability only.",
                      "", "Static upper bounds optimize exact development utility over the equal mixture. "
                      "Aware bounds optimize separately per regime with privileged regime knowledge. "
                      "The feasible static comparison includes both A/B routes and all nine CC-fixed A/B half codes, "
                      "including whole A/B repetition. Sending C on H or L requires additional sharing. "
                      "The nine whole assignments with C fixed and unrestricted 27 and 216 sets are also reported. "
                      "Regime-aware redundancy is an oracle bound. It includes the A/B oracle.",
                      "", "Assignments list H, L, C in order. A whole packet is two same-source halves. "
                      "Each coded symbol represents a distinct evaluation of a degree-one polynomial over GF(256) "
                      "for each byte pair. Any two recover that source. AB-AB-CC recovers A and B together "
                      "only when both H and L arrive.", "",
                      "### Deadline and bytes", "",
                      "Assume the current epoch is the deadline. Link losses erase the whole frame. "
                      "Permuting symbols inside a frame cannot change recovery, and mixing across epochs misses "
                      "the deadline. The enumeration covers all within-epoch allocations in the specified code family. "
                      "Each frame has 104 float32 values or two 208-byte symbols and an assumed 8-byte header "
                      "(4-byte epoch, 1-byte link, 1-byte pair code, two 1-byte symbol IDs). "
                      "Three frames cost 1,272 bytes sent and 763.2 bytes received in expectation per epoch. "
                      "A separate central encoder collecting one framed packet per distinct source adds 424 bytes "
                      "per source, hence 2,544 total for three sources, before extra delay. "
                      "These are modeled costs. The designated half-code subset assumes A and B can each "
                      "put a symbol on H and L.", "",
                      "|W|Policy|Exact|Trace mean|95% CI|Paired causal advantage [95% CI]|",
                      "|---:|---|---:|---:|---:|---|"])
        for w, v in r["windows"].items():
            for k, row in v["scores"].items():
                if k.startswith(("half/", "whole/")):
                    continue
                pair = row["paired_causal_minus"]
                lines.append(f"|{w}|{k}|{fmt(row['exact'])}|{fmt(row['mean'])}|"
                             f"{', '.join(map(fmt,row['ci95']))}|{fmt(pair['mean'])} "
                             f"[{', '.join(map(fmt,pair['ci95']))}]|")
        for name, policy in r["best"].items():
            lines.extend(["", f"**{name}** has static optimum {policy['fixed']} and regime optima "
                          f"{policy['aware'][0]} and {policy['aware'][1]}."])
        for w, v in r["windows"].items():
            m = v["comparison"]
            lines.extend(["", f"W={w} ({v['mode']}) gives exact oracle gain {fmt(m['oracle_gain'])}, "
                          f"causal gain {fmt(m['causal_gain'])}, retention {fmt(m['retention'])} "
                          f"and feasible advantage {fmt(m['advantage'])}."])
        lines.extend(["", "All individual controller scores, including assignment-level intervals and paired "
                      "differences, are in pilot_summary.json and causal_traces_summary.csv."])
    if "S5" in R:
        lines.extend(["", f"## S5 · {R['S5']['mode']}", "",
                      "W=64 remains primary. Each omission reoptimizes the feasible static comparator "
                      "while holding the discovery policy fixed.", "",
                      "|Omitted|Exact advantage|Paired mean|95% CI|", "|---|---:|---:|---|"])
        for s, v in R["S5"]["loeso"].items():
            a = v["paired_advantage"]
            lines.append(f"|{s}|{fmt(v['advantage'])}|{fmt(a['mean'])}|{', '.join(map(fmt,a['ci95']))}|")
    Path("PILOT_REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    require(Path.cwd() == ROOT and Path(sys.executable) == PYTHON, "wrong path/runtime")
    require(not Path("cpu_charge.jsonl").exists(), "existing charge ledger, no repeat runs")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 890.)
    resource.setrlimit(resource.RLIMIT_CPU, (890, 891))
    try:
        charge("runtime verification", 40, reserve=2.)
        run()
        R["final_threadpools"] = check_threads()
    except Exception as exc:
        if not R["stop_stage"]:
            R.update(verdict="KILL_STOP-IMPLEMENTATION", stop_stage=stage)
        R["error"] = str(exc)
        traceback.print_exc()
    charge("reporting", 0)
    for s in ("S2", "S3", "S4", "S5"):
        R["stages"][s] = ("STOP" if s == R["stop_stage"] else
                          R.get(s, {}).get("mode", "NOT_RUN") if R["stop_stage"] and
                          s > R["stop_stage"] else "PASS" if "error" not in R else "NOT_RUN")
    R["accounting"] = dict(ledger="cpu_charge.jsonl", cap=900., preflight_reserve=2.,
                           close_and_audit_reserve=5., through_main_stages_s=spent)
    report()
    dump("pilot_summary.json", R)
    charge("closed", reserve=5.)
    R["accounting"]["total_including_reserves_s"] = spent
    report()
    dump("pilot_summary.json", R)
    print(R["verdict"], R["stop_stage"], flush=True)


if __name__ == "__main__":
    utility_rows, margin_rows = [], []
    main()

