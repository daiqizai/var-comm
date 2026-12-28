import sys

DENIED = []
READS = []
FROZEN = False
BASE = "$SEMCOM_CACHE_DIR/external_datasets/clinc150/"
POOL = BASE + "clinc150_train_clean_v2.json"
DEV = BASE + "clinc150_dev_val_clean.json"


def firewall(event, args):
    if event != "open":
        return
    path = str(args[0])
    lower = path.lower()
    if (any(s in lower for s in ("confirm", "locked", "data_full"))
            or ("external_datasets" in lower and path not in (POOL, DEV))
            or (path == DEV and (not FROZEN or DEV in READS))):
        DENIED.append(path)
        raise PermissionError(path)
    if path in (POOL, DEV):
        READS.append(path)


sys.addaudithook(firewall)

import time
START, WALL = time.process_time(), time.monotonic()
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, xlogy
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as fn

SEED = 14003
VIEWS = ("2w", "4w", "full")
COSTS = (0.08, 0.10, 0.12)
PRIMARY = 0.10
DRAWS = 10000
LEDGER = []
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(SEED)
np.random.seed(SEED)


def mark(stage):
    cpu, wall = time.process_time()-START, time.monotonic()-WALL
    LEDGER.append(dict(stage=stage, cpu_s=cpu, wall_s=wall))
    print(stage, f"{cpu:.2f} CPU s, {wall:.2f} wall s", flush=True)


def save(path, obj, mode="w"):
    with open(path, mode) as stream:
        json.dump(obj, stream, indent=2, allow_nan=False, sort_keys=True,
                  default=lambda x: x.tolist())
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_rows(path, rows):
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def norm(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def read_data(path):
    with open(path, "rb") as stream:
        raw = stream.read()
    data = json.loads(raw)
    rows = [r for r in data if r["intent"] != "oos"]
    assert len(set(r["intent"] for r in rows)) == 150
    assert len(set(r["id"] for r in rows)) == len(rows)
    return rows, dict(sha256=digest(raw), excluded_oos=len(data)-len(rows))


def split(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["intent"]].append((digest(norm(row["text"]).encode()), i, row))
    train, cal = [], []
    for label in sorted(groups):
        group = [r for _, _, r in sorted(groups[label])]
        n = 4*len(group)//5
        train.extend(group[:n])
        cal.extend(group[n:])
    return train, cal, sorted(groups)


def views(rows):
    texts = [norm(r["text"]) for r in rows]
    return [[" ".join(x.split()[:k]) for x in texts] for k in (2, 4)] + [texts]


def describe(rows):
    sizes = np.array([len(r["text"].encode()) for r in rows])
    assert sizes.max() <= 160
    info = dict(n=len(rows), raw_max_bytes=sizes.max(), raw_mean_bytes=sizes.mean(),
                counts=dict(Counter(r["intent"] for r in rows)),
                ordered_id_sha256=digest(json.dumps([r["id"] for r in rows]).encode()))
    for v, texts in zip(VIEWS, views(rows)):
        bits = np.array([8*len(x.encode()) for x in texts])
        info[v] = dict(mean_bits=bits.mean(), max_bits=bits.max(), min_bits=bits.min())
    info["expected_local_bits_per_episode"] = 2*info["2w"]["mean_bits"]+info["4w"]["mean_bits"]
    return info


def channel():
    result = {}
    for law, parity in (("+", 1), ("-", 0)):
        states = [(h, u, u ^ h ^ parity) for h in range(2) for u in range(2)]
        assert all(h ^ b ^ c == parity for h, b, c in states)
        pairs, marg, cond = {}, {}, {}
        names = "HBC"
        for i, name in enumerate(names):
            marg[name] = sum(s[i] for s in states)/4
            assert marg[name] == .5
            if i:
                cond[name] = [sum(s[i] for s in states if s[0] == h)/2 for h in range(2)]
                assert cond[name] == [.5, .5]
            for j in range(i+1, 3):
                joint = [sum((s[i], s[j]) == (a, b) for s in states)/4
                         for a in range(2) for b in range(2)]
                corr = (joint[3]-0.25)/0.25
                assert joint == [.25]*4 and corr == 0.
                pairs[name+names[j]] = dict(joint=joint, correlation=corr)
        result[law] = dict(states=states, marginal=marg, conditional_on_H=cond, pairs=pairs)
    return result


def features(text, fitted=None):
    if fitted is None:
        fitted = [TfidfVectorizer(analyzer=an, ngram_range=ng, min_df=df,
                                 token_pattern=(r"(?u)\b\w+\b" if an == "word" else None), sublinear_tf=True,
                                 max_features=cap, dtype=np.float32, lowercase=False).fit(text[2])
                  for an, ng, df, cap in (("word", (1, 2), 2, 16000),
                                          ("char_wb", (3, 5), 3, 24000))]
    matrices = []
    aux = []
    for i, strings in enumerate(text):
        matrix = sp.hstack([v.transform(strings) for v in fitted], format="csr")
        matrix.sort_indices()
        matrices.append(matrix)
        aux.append(np.array([[i == j for j in range(3)] +
                             [len(s.split())/10, len(s)/50] for s in strings], np.float32))
    return (matrices, np.vstack(aux)), fitted


def teachers(train, labels):
    models, logits = [], []
    for view, x in zip(VIEWS, train[0]):
        model = LinearSVC(C=3., dual=True, tol=.001, intercept_scaling=.25,
                          max_iter=2000, random_state=SEED).fit(x, labels)
        models.append(model)
        logits.append(model.decision_function(x))
        mark("linear teacher "+view)
    return models, torch.tensor(np.vstack(logits)*6., dtype=torch.float32)


class Universal(nn.Module):
    def __init__(self, vocab, width=256):
        super().__init__()
        self.bag = nn.EmbeddingBag(vocab, width, mode="sum", include_last_offset=True)
        nn.init.normal_(self.bag.weight, std=.025)
        self.meta = nn.Linear(5, width, bias=False)
        nn.init.normal_(self.meta.weight, std=.004)
        self.norm = nn.LayerNorm(width)
        self.residual = nn.Sequential(nn.Linear(width, 384), nn.GELU(), nn.Dropout(.18),
                                      nn.Linear(384, width), nn.Dropout(.12))
        self.head = nn.Linear(width, 150)

    def forward(self, matrix, aux):
        values = fn.dropout(torch.from_numpy(matrix.data), .10, self.training)
        code = self.bag(torch.from_numpy(matrix.indices), torch.from_numpy(matrix.indptr),
                        per_sample_weights=values)
        hidden = self.norm(code + self.meta(torch.from_numpy(aux)))
        return self.head(fn.dropout(hidden + self.residual(hidden), .18, self.training))


def fit_nn(train, y, teacher_logits):
    x, aux = sp.vstack(train[0], format="csr"), train[1]
    model = Universal(x.shape[1])
    batch, epochs, temp = 768, 18, 2.
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.03)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=.003, epochs=epochs, steps_per_epoch=(x.shape[0]+batch-1)//batch,
        pct_start=.12, cycle_momentum=False)
    target = torch.from_numpy(np.tile(y, 3))
    soft = fn.softmax(teacher_logits/temp, dim=1)
    rng = np.random.default_rng(SEED)
    # Stratified modality dropout: each example appears once per availability
    # state per epoch. Prefix inputs contain no tokens from the dropped suffix.
    for epoch in range(epochs):
        order = rng.permutation(x.shape[0])
        for start in range(0, len(order), batch):
            idx = order[start:start+batch]
            opt.zero_grad(set_to_none=True)
            logits = model(x[idx], aux[idx])
            loss = (.70*fn.cross_entropy(logits, target[idx])
                    + .30*temp**2*fn.kl_div(fn.log_softmax(logits/temp, dim=1),
                                             soft[idx], reduction="batchmean"))
            loss.backward()
            opt.step()
            schedule.step()
        if epoch in (0, 2, 5, 8, 11, 14, 17):
            mark(f"neural epoch {epoch+1}")
    return model.eval()


@torch.no_grad()
def predict(models, dataset):
    neural, linear = models
    matrices, aux = dataset
    n = matrices[0].shape[0]
    nn_logits = []
    for j, x in enumerate(matrices):
        nn_logits.append(torch.cat([neural(x[k:k+768], aux[j*n+k:j*n+min(k+768,n)])
                                    for k in range(0, n, 768)]).numpy().astype(float))
    return dict(neural=nn_logits, linear=[m.decision_function(x) for m, x in zip(linear, matrices)])


def temperature(logits, y):
    def objective(t):
        return -log_softmax(logits/np.exp(t), axis=1)[np.arange(len(y)), y].mean()
    return np.exp(minimize_scalar(objective, bounds=(-6, 5), method="bounded").x)


def confidence(logits, t, aux):
    p = np.exp(log_softmax(logits/t, axis=1))
    second, top = np.partition(p, -2, axis=1)[:, -2:].T
    entropy = -xlogy(p, p).sum(1)
    return np.column_stack([top, top-second, entropy, aux[:, 3:]])


def risks(logits, y, aux, fit=None):
    errors = np.array([l.argmax(1) != y for l in logits], dtype=float)
    val = {"temperature": [], "vector": []}
    params = []
    for j, l in enumerate(logits):
        if fit is None:
            t = temperature(l, y)
        else:
            t, scaler, reg = fit[j]
        conf = confidence(l, t, aux[j*len(y):(j+1)*len(y)])
        if fit is None:
            scaler = StandardScaler().fit(conf)
            reg = LogisticRegression(C=1., max_iter=1000).fit(scaler.transform(conf), errors[j])
        val["temperature"].append(1-conf[:, 0])
        val["vector"].append(reg.predict_proba(scaler.transform(conf))[:, 1])
        params.append((t, scaler, reg))
    return {k: np.array(v) for k, v in val.items()}, errors, params


def reliability(rows, split_name, model, estimates, errors):
    result = {}
    for kind, pred in estimates.items():
        result[kind] = dict(pooled_brier=np.mean((pred-errors)**2))
        for v, risk, err in zip(VIEWS, pred, errors):
            bins = np.minimum((risk*10).astype(int), 9)
            ece = 0.
            for b in range(10):
                mask = bins == b
                ece += abs((risk[mask]-err[mask]).sum())/len(err)
                rows.append(dict(split=split_name, model=model, calibrator=kind, view=v,
                                 bin_lower=b/10, bin_upper=(b+1)/10, n=mask.sum(),
                                 mean_risk=risk[mask].mean() if mask.any() else "",
                                 error_rate=err[mask].mean() if mask.any() else ""))
            result[kind][v] = dict(ece=ece, brier=np.mean((risk-err)**2),
                                   mean_risk=risk.mean(), error=err.mean())
    return result


def bellman(risk, c):
    d0, da, d1 = risk-c
    m0, m1 = [np.maximum(d, 0.).mean() for d in (d0, d1)]
    bar = (m0+m1)/2
    def value(a, b):
        return (np.maximum(d0, a).mean()+np.maximum(d1, b).mean())/2
    same, opp = value(m0, m1), value(m1, m0)
    # Integral of empirical CDF up to t is the mean positive part of t-D.
    def primitive(t):
        return np.maximum(t-d1, 0).mean()-np.maximum(t-d0, 0).mean()
    integral = (primitive(m0)-primitive(m1))/2
    assert abs(opp-same-integral) < 1e-12
    return dict(m0=m0, m1=m1, mbar=bar, same=same, opp=opp, integral=integral,
                sign=int(np.sign(integral)), blind_A=(same+opp)/2, blind=value(bar, bar),
                reversal=np.mean((da > same) != (da > opp)))


def selective(risk, errors, c):
    # Strict risk > t. Evaluate every distinct action vector, including all/none.
    levels = np.unique(np.r_[-1., risk.ravel()])
    prop, gain = [], []
    for scores, err in zip(risk, errors):
        order = scores.argsort(kind="stable")
        k = np.searchsorted(scores[order], levels, side="right")
        prop.append(1-k/len(order))
        gain.append(np.r_[np.cumsum((err[order]-c)[::-1])[::-1], 0.][k]/len(order))
    pb = (prop[0]+prop[2])/2
    gb = (gain[0]+gain[2])/2
    total = gain[1]+(1-prop[1])*(gb+(1-pb)*gb)
    return float(levels[np.argmax(total)])


def rules(risk, vector, errors):
    out = {}
    for c in COSTS:
        row = bellman(risk, c)
        row.update(selective=selective(risk, errors, c),
                   vector_selective=selective(vector, errors, c))
        out[str(c)] = row
    return out


def actions(risk, vector, c, r):
    d0, da, d1 = risk-c
    db = [d0, d1]
    result = {}
    for policy in ("aware", "blind_A", "blind", "greedy", "selective", "vector_selective", "null"):
        states = []
        for relation in ("same", "opp"):
            for b in (0, 1):
                s = b if relation == "same" else 1-b
                if policy in ("selective", "vector_selective"):
                    scores = risk if policy == "selective" else vector
                    a, u, v = (scores[i] > r[policy] for i in (1, 2*b, 2*s))
                else:
                    ta = (r[relation] if policy == "aware" else
                          r[policy] if policy in ("blind_A", "blind") else 0.)
                    tb = (r[f"m{s}"] if policy in ("aware", "blind_A") else
                          r["mbar"] if policy == "blind" else 0.)
                    a, u, v = da > ta, db[b] > tb, db[s] > 0.
                states.append((a, u, v, b, s))
        result[policy] = states
    return result


class Product:
    """Compile per-item moments once. Apply products only AFTER reweighting."""
    def __init__(self, estimates, vector, errors, frozen):
        self.columns = []
        index = {}
        def moment(x):
            key = x.tobytes()
            if key not in index:
                index[key] = len(self.columns)
                self.columns.append(x)
            return index[key]
        self.base = moment(errors.sum(0))
        self.plans = {}
        self.masks = {}
        for c in COSTS:
            plan = actions(estimates, vector, c, frozen[str(c)])
            self.masks[c] = plan
            for policy, states in plan.items():
                terms = []
                for a, b, z, sb, sc in states:
                    terms.append((moment(a), moment(a*(errors[1]-c)),
                                  moment(b), moment(b*(errors[2*sb]-c)),
                                  moment(z*(errors[2*sc]-c))))
                self.plans[c, policy] = terms
        self.matrix = np.column_stack(self.columns).astype(float)

    def evaluate(self, means):
        out = {}
        for (c, policy), terms in self.plans.items():
            gain = 0.
            for ia, ga, ib, gb, gc in terms:
                if policy == "null":
                    gain += means[..., ga]+means[..., gb]+means[..., gc]
                else:
                    gain += means[..., ga]+(1-means[..., ia])*(
                        means[..., gb]+(1-means[..., ib])*means[..., gc])
            out.setdefault(c, {"automatic": means[..., self.base]})[policy] = means[..., self.base]-gain/4
        for c, vals in out.items():
            for name in ("blind_A", "blind", "greedy", "selective", "vector_selective"):
                vals["saving_vs_"+name] = vals[name]-vals["aware"]
            vals["saving_vs_best_other"] = np.minimum.reduce(
                [vals["saving_vs_"+k] for k in ("blind", "greedy", "selective", "vector_selective")])
        return out


def check_product():
    # Exhaustive tiny example, including ties. Verify both XOR permutations.
    risk = np.array([[.9, .1, .31], [.4, .1, .84], [.2, .1, .5]])
    err = (risk > .35).astype(float)
    frozen = rules(risk, risk, err)
    obj = Product(risk, risk, err, frozen)
    point = obj.evaluate(obj.matrix.mean(0))
    for c, plans in obj.masks.items():
        for policy, states in plans.items():
            for law in channel().values():
                costs = []
                for h, sb, sc in law["states"]:
                    a, b, z, _, _ = states[2*int(sb != sc)+sb]
                    for i in range(3):
                        for j in range(3):
                            for k in range(3):
                                free = True
                                total = 0.
                                for take, loss in ((a[i], err[1, i]), (b[j], err[2*sb, j]),
                                                   (z[k], err[2*sc, k])):
                                    if take and free:
                                        total += c
                                        free = policy == "null"
                                    else:
                                        total += loss
                                costs.append(total)
                assert abs(np.mean(costs)-point[c][policy]) < 1e-12
    perfect = Product(risk, risk, risk, frozen)
    for c, row in perfect.evaluate(perfect.matrix.mean(0)).items():
        assert row["saving_vs_blind_A"] >= -1e-12


def bootstrap(obj, labels):
    groups = np.array([np.flatnonzero(labels == i) for i in range(150)])
    assert groups.shape == (150, 20)
    grouped = obj.matrix[groups].mean(1)
    output = {}
    with open("bootstrap_results.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        for mode in ("intent", "stratified"):
            rng = np.random.default_rng(SEED)
            blocks = []
            for start in range(0, DRAWS, 250):
                if mode == "intent":
                    w = rng.multinomial(150, [1/150]*150, size=250)
                    means = (w/150) @ grouped
                else:
                    w = rng.multinomial(20, [.05]*20, size=(250, 150))
                    means = (w.reshape(250, -1)/3000) @ obj.matrix[groups.ravel()]
                values = obj.evaluate(means)
                series = {f"{k}_{c:.2f}": arr for c, row in values.items()
                          for k, arr in row.items() if k.startswith("saving_vs_") or
                          k in ("aware", "blind_A")}
                blocks.append(np.column_stack(list(series.values())))
            mat = np.vstack(blocks)
            if mode == "intent":
                writer.writerow(["resampling", "draw", *series])
            writer.writerows([mode, i+1, *row] for i, row in enumerate(mat))
            output[mode] = {k: dict(mean=x.mean(), sd=x.std(ddof=1),
                                    ci95=np.quantile(x, [.025, .975])) for k, x in zip(series, mat.T)}
            mark("bootstrap "+mode)
    return output


def write_dev(rows, risk, errors, vector, obj, logits, names):
    plans = obj.masks[PRIMARY]
    same, opp = plans["aware"][0][0], plans["aware"][2][0]
    blind = plans["blind_A"][0][0]
    records = []
    for i, r in enumerate(rows):
        item = dict(utterance_id=r["id"], intent=r["intent"])
        for j, name in enumerate(VIEWS):
            item["pred_err_"+name] = risk[j, i]
            item["true_err_"+name] = int(errors[j, i])
            item["vector_err_"+name] = vector[j, i]
            item["pred_label_"+name] = names[logits[j][i].argmax()]
        for tag, mask in zip(("law_plus_H0", "law_plus_H1", "law_minus_H0", "law_minus_H1",
                              "blind", "fully_blind", "null_plus_H0", "null_plus_H1"),
                             (opp, same, same, opp, blind, plans["blind"][0][0],
                              plans["null"][2][0], plans["null"][0][0])):
            item["action_A_"+tag] = int(mask[i])
        records.append(item)
    write_rows("per_utterance_dev.csv", records)


def encode_fit(params):
    return {view: dict(temperature=t, center=s.mean_, scale=s.scale_,
                       coefficients=reg.coef_[0], intercept=reg.intercept_[0])
            for view, (t, s, reg) in zip(VIEWS, params)}


def model_hash(models, fitted):
    h = hashlib.sha256()
    for v in fitted:
        h.update(json.dumps(v.vocabulary_, sort_keys=True, default=int).encode())
        h.update(v.idf_.tobytes())
    for w in models[0].state_dict().values():
        h.update(w.numpy().tobytes())
    for m in models[1]:
        h.update(m.coef_.tobytes())
        h.update(m.intercept_.tobytes())
    return h.hexdigest()


def run():
    global FROZEN
    if Path("calibration_freeze.json").exists():
        raise RuntimeError("Existing freeze. Refusing to overwrite or reopen DEV.")
    check_product()
    result = dict(channel=channel(), seed=SEED, draws=DRAWS, versions=dict(
        python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
        sklearn=sklearn.__version__, torch=torch.__version__))
    pool, result["pool"] = read_data(POOL)
    train, cal, names = split(pool)
    result["TRAIN"], result["CAL"] = describe(train), describe(cal)
    def labels(rows):
        return np.array([names.index(r["intent"]) for r in rows])
    training, fitted = features(views(train))
    result["vocab"] = [len(v.vocabulary_) for v in fitted]
    mark("split, checks, features")
    linear, targets = teachers(training, labels(train))
    models = fit_nn(training, labels(train), targets), linear
    result["model_sha256"] = model_hash(models, fitted)
    data, _ = features(views(cal), fitted)
    curves, fits, result["models"] = [], {}, {}
    for key, logits in predict(models, data).items():
        vals, errors, fits[key] = risks(logits, labels(cal), data[1])
        reliability_cal = reliability(curves, "CAL", key, vals, errors)
        best = min(vals, key=lambda k: reliability_cal[k]["pooled_brier"])
        frozen = rules(vals[best], vals["vector"], errors)
        result["models"][key] = dict(selected=best, CAL=reliability_cal, rules=frozen,
                                     fit=encode_fit(fits[key]))
    result["decision"] = dict(review="D > threshold, tie automatic",
        plus_H0="opp", plus_H1="same", minus_H0="same", minus_H1="opp",
        B="m of implied C state when history visible, mbar if blind", C="D > 0",
        primary=.10, G2="DEV plug-in risks, signed by CAL", G3="frozen CAL thresholds",
        G4="intent paired percentile 2.5%,97.5%", G5="min over other blind comparators",
        cutoffs=[.03, .10, .005], service_seconds=[4., .5], interval_seconds=1.)
    mark("CAL complete")
    save("calibration_freeze.json", result, "x")
    FROZEN = True
    mark("freeze persisted before DEV")
    dev, result["dev_file"] = read_data(DEV)
    result["DEV"] = describe(dev)
    assert len(dev) == 3000 and set(result["DEV"]["counts"].values()) == {20}
    data, _ = features(views(dev), fitted)
    truth = labels(dev)
    for key, logits in predict(models, data).items():
        entry = result["models"][key]
        vals, errors, _ = risks(logits, truth, data[1], fits[key])
        entry["DEV"] = reliability(curves, "DEV", key, vals, errors)
        selected = vals[entry["selected"]]
        obj = Product(selected, vals["vector"], errors, entry["rules"])
        entry["cost"] = {str(c): row for c, row in obj.evaluate(obj.matrix.mean(0)).items()}
        entry["checks"] = {}
        for c, plan in obj.masks.items():
            r = entry["rules"][str(c)]
            same, opp = plan["aware"][0][0], plan["aware"][2][0]
            flip = same != opp
            blind = plan["blind_A"][0][0]
            null_flip = plan["null"][0][0] != plan["null"][2][0]
            assert all(np.array_equal(a[0], plan["null"][0][0]) for a in plan["null"])
            entry["checks"][str(c)] = dict(
                dev_plugin=bellman(selected, c), reversals=flip.sum(), fraction=flip.mean(),
                null_reversals=null_flip.sum(), same_reviews=same.sum(), opp_reviews=opp.sum(),
                blind_reviews=blind.sum(), switched_error=errors[1, flip].mean() if flip.any() else None,
                switched_risk=selected[1, flip].mean() if flip.any() else None,
                realized_BC_gain={})
            for i, rel in enumerate(("same", "opp")):
                gain = 0.
                for a, b, z, sb, sc in plan["aware"][2*i:2*i+2]:
                    gain += ((b*(errors[2*sb]-c)).mean()+(1-b.mean())*(z*(errors[2*sc]-c)).mean())/2
                entry["checks"][str(c)]["realized_BC_gain"][rel] = gain
        if key == "neural":
            write_dev(dev, selected, errors, vals["vector"], obj, logits, names)
            primary_obj = obj
    write_rows("calibration_reliability.csv", curves)
    mark("single DEV inference and exact costs")
    result["bootstrap"] = bootstrap(primary_obj, truth)
    assert READS == [POOL, DEV]
    result["audit"] = dict(reads=READS, denied=len(DENIED))
    mark("analysis complete")
    finish(result)


def finish(result):
    model = result["models"]["neural"]
    key = str(PRIMARY)
    cal, test = model["rules"][key], model["checks"][key]
    point = model["cost"][key]
    ci = result["bootstrap"]["intent"]["saving_vs_blind_A_0.10"]["ci95"]
    dev = test["dev_plugin"]
    result["gates"] = dict(
        G1=all(p["joint"] == [.25]*4 for law in result["channel"].values()
               for p in law["pairs"].values()),
        G2=abs(dev["integral"]) >= .03 and dev["sign"] == cal["sign"],
        G3=test["fraction"] >= .10,
        G4=point["saving_vs_blind_A"] >= .005 and ci[0] > 0,
        G5=point["saving_vs_best_other"] > 0,
        G6=test["null_reversals"] == 0,
        G7=all(row["saving_vs_blind_A"] >= 0 for row in model["cost"].values()),
        G8=not DENIED and time.process_time()-START <= 1500)
    result["verdict"] = "PASS" if all(result["gates"].values()) else "KILL"
    result["ledger"] = LEDGER
    save("summary_metrics.json", result)
    mark("metrics written")
    result["gates"]["G8"] = not DENIED and LEDGER[-1]["cpu_s"] <= 1500
    result["verdict"] = "PASS" if all(result["gates"].values()) else "KILL"
    save("summary_metrics.json", result)
    print(result["verdict"], result["gates"])


if __name__ == "__main__":
    run()
