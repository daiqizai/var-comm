"""R1-P1. Run with the frozen Python. Only explicit --confirm switches evaluation inputs."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Fixed data location even if the script is copied.
CACHE = Path("$SEMCOM_CACHE_DIR")
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.update(TMPDIR=str(CACHE / "tmp"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import re
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

DATA = CACHE / "external_datasets"
ATTR = ["sub.discount_price", "sub.service_price", "tot.creditcardprice",
        "tot.menuqty_cnt", "has_high_header_count"]
KEYS = ["sub_total.discount_price", "sub_total.service_price",
        "total.creditcardprice", "total.menuqty_cnt"]
POL = ["Posterior-Sampling", "Global-Marginal-OT", "Coarse-Context-Quota",
       "Fine-Context-Quota", "Joint-Attr-Context-Quota", "Bayes-MAP"]
RATES = [2, 4, 8, 16]
SEED = 47291
B = 2000
METRICS = ["fpr", "fnr", "insertion_mass", "deletion_mass", "error", "f1",
           "true_prevalence", "pred_prevalence", "global_abs", "tv_coarse",
           "tv_fine", "tv_joint", "reduction_pct", "delta_tv_fine", "delta_error", "tv_fold_fine", "delta_tv_fold_fine",
           "delta_error_vs_coarse", "delta_tv_fine_vs_coarse"]
ACCESSED = []
BLOCKED = []


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs(confirm):
    files = [DATA / "cord_v2" / "validation_structured.json", DATA / "funsd" / "train.parquet"]
    extra = DATA / "cord_v2" / "train200_structured.json"
    if extra.is_file():
        files.append(extra)
    if confirm:
        files.extend([DATA / "cord_v2" / "test_structured.json", DATA / "funsd" / "test.parquet"])

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = os.fsdecode(args[0])
            if "external_datasets" in name:
                path = Path(name).resolve()
                if path not in files or (args[1] and args[1] != "r"):
                    BLOCKED.append(name)
                    raise PermissionError(name)
                ACCESSED.append(str(path.relative_to(DATA)))
    sys.addaudithook(guard)
    sets, hashes = {}, {}
    for path in files:
        raw = path.read_bytes()
        hashes[str(path.relative_to(DATA))] = digest(raw)
        if path.suffix == ".json":
            sets[path.name] = [cord(x) for x in json.loads(raw)]
        else:
            # Native parquet reader receives only an in-memory buffer.
            import io
            table = pq.ParquetFile(io.BytesIO(raw))
            names = json.loads(table.schema_arrow.metadata[b"huggingface"])["info"]["features"]["ner_tags"]["feature"]["names"]
            assert names[1] == "B-HEADER"
            sets[path.name] = [form(x) for x in table.read(
                columns=["id", "words", "bboxes", "ner_tags"], use_threads=False).to_pylist()]
    return sets, hashes


def features(words, boxes):
    x, y, r, b = np.array(boxes, float).T
    s = "".join(words)
    return [np.log1p(len(words)), np.log1p(len(s)), np.mean([len(t) for t in words]),
            sum(t.isdigit() for t in s)/max(1, len(s)), sum(t.isupper() for t in s)/max(1, len(s)),
            np.mean([":" in t for t in words]), np.mean(["." in t for t in words]),
            np.mean(["," in t for t in words])] + [
                fn(v) for v in (x, y, r-x, b-y) for fn in (np.mean, np.std, np.min, np.max)]


def cord(row):
    g = row["ground_truth"]
    parsed = g["gt_parse"]
    labels, words, boxes = [], [], []
    lines = g["valid_line"]
    for key in KEYS:
        a, b = key.split(".")
        present = b in parsed.get(a, {})
        assert present == any(l["category"] == key for l in lines)
        labels.append(int(present))
    size = g["meta"]["image_size"]
    counts = Counter()
    for line in lines:
        cat = line["category"]
        if cat in KEYS:
            continue
        counts[cat] += 1
        for w in line["words"]:
            quad = w["quad"]
            boxes.append([quad["x1"]/size["width"], quad["y1"]/size["height"],
                          quad["x3"]/size["width"], quad["y3"]/size["height"]])
            words.append(w["text"])
    price = parsed["total"].get("total_price", "")
    digits = re.sub(r"\D", "", re.sub(r"[.,]\d{2}$", "", price))
    amount = int(digits or 0)
    c = [int(counts["menu.nm"] > 1), int(amount >= 50000), int(counts["sub_total.tax_price"] > 0)]
    x = features(words, boxes) + [np.log1p(amount)] + [
        counts[k] for k in ("menu.nm", "menu.cnt", "menu.sub.nm", "menu.unitprice",
                            "menu.discountprice", "sub_total.subtotal_price", "total.cashprice",
                            "total.changeprice", "total.emoneyprice")]
    return str(row["row_idx"]), labels, x, c, digest(json.dumps(parsed, sort_keys=True).encode())


def form(row):
    words, tags = row["words"], row["ner_tags"]
    boxes = np.asarray(row["bboxes"], float)/1000
    assert len(words) == len(boxes) == len(tags) and all(t in range(7) for t in tags)
    c = [int(len(words) >= 200), int(np.mean(boxes[:, 3]-boxes[:, 1]) >= .015),
         int(sum(":" in w for w in words) >= 10), int(tags.count(3) >= 30),
         int(tags.count(5) >= 30), int(tags.count(0) >= 20)]
    return (str(row["id"]), [int(tags.count(1) >= 6)], features(words, boxes),
            c, digest(json.dumps([words, row["bboxes"]]).encode()))


def folds(groups, k, seed):
    unique = sorted(set(groups))
    rng = np.random.default_rng(seed)
    lookup = {g: i % k for i, g in enumerate(rng.permutation(unique))}
    return np.array([lookup[g] for g in groups])


def logistic(x, f, test, penalty):
    """Regularized logistic score with an unpenalized intercept (Newton with line search)."""
    mean = x.mean(0)
    scale = np.maximum(x.std(0), 1e-6)
    def design(a):
        return np.column_stack((np.ones(len(a)), np.clip((a-mean)/scale, -5, 5)))
    a = design(x)
    w = np.zeros(a.shape[1])
    reg = np.full(len(w), float(penalty))
    reg[0] = 0.
    assert 0 < f.sum() < len(f)
    def loss(v):
        z = a @ v
        return np.logaddexp(0, z).sum() - f @ z + (reg*v) @ v/2
    for _ in range(50):
        prob = 1/(1+np.exp(-a @ w))
        step = np.linalg.solve((a.T*(prob*(1-prob))) @ a + np.diag(reg),
                               a.T @ (prob-f) + reg*w)
        if np.max(np.abs(step)) < 1e-9:
            break
        while loss(w-step) > loss(w)+1e-12:
            step *= .5
        w -= step
    return design(test) @ w


def encode(x, f, groups, train, test):
    """Cross-fit training scores for the receiver. The evaluation encoder uses all fit rows."""
    prior = lambda v: np.log(v.mean()/(1-v.mean()))
    parts = folds(groups[train], 4, SEED+1)
    z = np.zeros(len(train))
    for j in range(4):
        fit, val = train[parts != j], train[parts == j]
        z[parts == j] = logistic(x[fit], f[fit], x[val], 12) - prior(f[fit])
    return z, logistic(x[train], f[train], x[test], 12) - prior(f[train])


def receiver(rate, scores, cfit, ffit, ceval):
    width = {2: 1, 4: 3, 8: 6, 16: 6}[rate]
    n = 2**(rate-width)
    def pack(z, c):
        context = c[:, :width] @ (2**np.arange(width-1, -1, -1))
        return context*n + np.clip(np.floor((z+4)*n/8), 0, n-1).astype(int)
    def decode(y):
        return np.column_stack([y % n] + [(y//n >> j) & 1 for j in range(width)])
    train = pack(scores[0], cfit)
    msg = pack(scores[1], ceval)
    assert min(msg) >= 0 and max(msg) < 2**rate
    eta = 1/(1+np.exp(-logistic(decode(train), ffit, decode(msg), 4)))
    return msg, eta, width


def rank_allocate(score, mass, quota):
    """A common randomization probability on the boundary atom, including all tied rows."""
    q = np.zeros(len(score))
    left = quota
    for value in np.unique(score)[::-1]:
        mask = score == value
        size = mass[mask].sum()
        q[mask] = np.clip(left/size, 0., 1.)
        left -= size
        if left <= 0:
            break
    return q


def allocate(index, width, eta, fit_c, f, c):
    if index in (0, 5):
        q = eta if index == 0 else (eta > .5).astype(float)
        return POL[index], q, np.full(len(c), np.nan), np.full(len(c), -1)
    q, target, used = np.zeros(len(c)), np.zeros(len(c)), np.zeros(len(c), int)
    for group in np.unique(c >> (6-width)):
        ix = c >> (6-width) == group
        for w in [6, 3, 1, 0]:
            if w <= width:
                match = (fit_c >> (6-w)) == (int(group) >> (width-w))
                if match.any():
                    break
        used[ix] = w
        target[ix] = p = f[match].mean()
        q[ix] = rank_allocate(eta[ix], np.ones(ix.sum()), ix.sum()*p)
    return POL[index], q, target, used


def real(sets, confirm):
    rows, checks = [], {}
    for ds, attrs, dev, extra, future in [
        ("CORD", ATTR[:4], "validation_structured.json", "train200_structured.json", "test_structured.json"),
        ("FUNSD", ATTR[4:], "train.parquet", "", "test.parquet")]:
        fit = sets.get(extra, []) + (sets[dev] if confirm else [])
        evaluation = sets[future if confirm else dev]
        data = fit + evaluation
        ids, labels, x, contexts, groups = map(np.array, zip(*data))
        assert len(set(ids[len(fit):])) == len(evaluation)
        fold = np.r_[np.full(len(fit), -1), np.zeros(len(evaluation), int)] if fit else folds(groups, 5, SEED)
        checks[ds] = []
        for j in sorted(set(fold)-{-1}):
            te = np.flatnonzero(fold == j)
            tr = np.flatnonzero((fold != j) & ~np.isin(groups, groups[te]))
            assert not set(groups[te]) & set(groups[tr])
            checks[ds].append(dict(fold=int(j), fit=len(tr), evaluation=len(te),
                                   fit_positives=labels[tr].sum(0).tolist(), overlap=0))
            for col, attr in enumerate(attrs):
                c = np.column_stack([contexts, np.delete(labels, col, axis=1)])
                full = c @ (2**np.arange(5, -1, -1))
                f = labels[:, col]
                scores = encode(x, f, groups, tr, te)
                for rate in RATES:
                    msg, eta, width = receiver(rate, scores, c[tr], f[tr], c[te])
                    # A common extended packet permits all rungs to be compared with
                    # exactly the same input. Track the minimum prefix each actually reads.
                    extra = 6-width
                    packet = (msg << extra) + full[te] % (1 << extra)
                    for index, need in enumerate([0, 0, 1, 3, 6, 0]):
                        suffix_width = max(0, need-width)
                        suffix = (packet >> (extra-suffix_width)) % (2**suffix_width)
                        prefix = (msg >> (rate-width)) * (2**suffix_width) + suffix
                        decoded = prefix << (6-max(width, need))
                        policy, q, quota, used = allocate(index, need, eta, full[tr], f[tr], decoded)
                        for i, doc in enumerate(te):
                            ins, dele = (1-f[doc])*q[i], f[doc]*(1-q[i])
                            rows.append(dict(dataset=ds, doc=ids[doc], fold=j, attribute=attr, rate=rate,
                                policy=policy, y=msg[i], context_bits=width, suffix=suffix[i], total_bits=rate+suffix_width,
                                common_packet=packet[i], common_bits=rate+extra,
                                coarse=full[doc]>>5, fine=full[doc]>>3, joint=full[doc],
                                truth=f[doc], eta=eta[i], q=q[i], quota=quota[i], fit_context_bits=used[i],
                                insertion=ins, deletion=dele, error=ins+dele))
    return rows, checks

def divide(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y != 0)


def all_metrics(weights, f, q, groups, ps, fold, coarse):
    """Rows of weights are paired document bootstrap frequencies."""
    prevalence = weights @ f
    pred = weights @ q
    tp = weights @ (f*q)
    ins, dele = pred-tp, prevalence-tp
    err = ins+dele
    def tv(scores, g):
        membership = g[:, None] == np.unique(g)
        return np.abs(weights @ (membership*(scores-f)[:, None])).sum(1)
    def error(scores):
        return (weights @ scores - weights @ (scores*f)) + (prevalence - weights @ (scores*f))
    base = error(ps)
    batch = fold*8+groups[1]
    batch_tv = tv(q, batch)
    ts = [tv(q, g) for g in groups]
    return np.column_stack([divide(ins, 1-prevalence), divide(dele, prevalence), ins, dele,
        err, divide(2*tp, pred+prevalence), prevalence, pred, abs(pred-prevalence), *ts,
        100*divide(base-err, base), ts[1]-tv(ps, groups[1]), err-base, batch_tv, batch_tv-tv(ps, batch),
        err-error(coarse), ts[1]-tv(coarse, groups[1])])


def intervals(v):
    out = {}
    for k, a in zip(METRICS, v.T):
        valid = a[np.isfinite(a)]
        out[k] = np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else [None, None]
    return out


def summarize(rows):
    rng = np.random.default_rng(SEED+2)
    by_key = {}
    for row in rows:
        by_key.setdefault((row["attribute"], int(row["rate"]), row["policy"]), []).append(row)
    weights, tables, stats, boot, checks = {}, [], {}, {}, []
    for attr in ATTR:
        for rate in RATES:
            base = by_key[attr, rate, POL[0]]
            n, ds = len(base), base[0]["dataset"]
            if ds not in weights:
                draws = rng.multinomial(n, np.full(n, 1/n), size=B)
                weights[ds] = np.vstack([np.ones(n), draws])/n
            def vec(data, key, dtype=float):
                return np.array([r[key] for r in data], dtype=dtype)
            f, eta = vec(base, "truth"), vec(base, "eta")
            groups = [vec(base, k, int) for k in ("coarse", "fine", "joint")]
            folds_ = vec(base, "fold", int)
            assert len(set(vec(base, "doc", str))) == n
            for i, policy in enumerate(POL):
                data = by_key[attr, rate, policy]
                for key in ("doc", "fold", "y", "common_packet", "common_bits", "truth", "eta",
                            "coarse", "fine", "joint"):
                    assert np.array_equal(vec(data, key, str), vec(base, key, str))
                q = vec(data, "q")
                assert np.all((q >= 0) & (q <= 1))
                packets = vec(data, "common_packet", int)
                bits = int(data[0]["common_bits"])
                width = int(data[0]["context_bits"])
                assert np.all(packets < (1 << bits))
                assert np.array_equal(packets >> (bits-rate), vec(data, "y", int))
                assert np.array_equal((packets >> (bits-rate)) >> (rate-width),
                                      groups[2] >> (6-width))
                assert np.array_equal(packets % (1 << (6-width)), groups[2] % (1 << (6-width)))
                if i in (0,5):
                    assert np.array_equal(q, eta if i == 0 else (eta > .5).astype(float))
                coarse = vec(by_key[attr, rate, POL[2]], "q")
                values = all_metrics(weights[ds], f, q, groups, eta, folds_, coarse)
                boot[attr, rate, policy] = values
                total = int(data[0]["total_bits"])
                item = dict(attribute=attr, rate=rate, policy=policy, n=n, positives=int(sum(f)),
                            total_bits=total, within_rate=total == rate, common_bits=int(data[0]["common_bits"]),
                            point=dict(zip(METRICS, values[0])), ci95=intervals(values[1:]),
                            undefined_resamples=dict(zip(METRICS, (~np.isfinite(values[1:])).sum(0).tolist())))
                if i == 0:
                    stats[attr, rate] = dict(brier=float(np.mean((eta-f)**2)),
                        logloss=float(-np.mean(f*np.log(eta)+(1-f)*np.log1p(-eta))),
                        score_levels=int(len(np.unique(eta))), binned_calibration=[
                            dict(n=int(m.sum()), predicted=float(eta[m].mean()), observed=float(f[m].mean()))
                            for m in [np.digitize(eta, [.05,.1,.2,.4,.6]) == b for b in range(6)] if m.any()])
                if 1 <= i <= 4:
                    grp = [np.zeros(n), *groups][i-1]
                    masks = [folds_*64+grp == v for v in np.unique(folds_*64+grp)]
                    targets = vec(data, "quota")
                    gaps = []
                    for m in masks:
                        assert np.ptp(targets[m]) == 0
                        gaps.append(abs(q[m].mean()-targets[m][0]))
                        if np.any(q[m] > 0) and np.any(q[m] < 1):
                            assert eta[m][q[m] > 0].min() >= eta[m][q[m] < 1].max()
                        for v in np.unique(eta[m]):
                            assert np.ptp(q[m & (eta == v)]) == 0
                    checks.extend(gaps)
                    pooled = [grp == v for v in np.unique(grp)]
                    # Isolate the contribution from ranking at fixed fit quotas.
                    unranked = np.abs(f-targets)
                    ranking = weights[ds] @ (unranked-np.abs(f-q))
                    quota_shift = weights[ds] @ (np.abs(f-eta)-unranked)
                    assert np.max(abs(ranking+quota_shift+values[:, METRICS.index("delta_error")])) < 1e-12
                    item["pooled_subgroups"] = [
                        dict(group=int(grp[m][0]), documents=int(m.sum()), observed=f[m].mean(),
                             predicted=q[m].mean(), posterior=eta[m].mean(),
                             abs_gap_change=abs((q-f)[m].mean())-abs((eta-f)[m].mean()))
                        for m in pooled]
                    item.update(ranking_error_saved=ranking[0],
                        ranking_error_saved_ci95=np.percentile(ranking[1:],[2.5,97.5]).tolist(),
                        uniform_vs_ps_error_saved=quota_shift[0],
                        uniform_vs_ps_error_saved_ci95=np.percentile(quota_shift[1:],[2.5,97.5]).tolist(),
                        fit_quota_max_gap=max(gaps), num_groups=len(masks),
                        fallback_docs=int(sum(vec(data, "fit_context_bits") < [0,1,3,6][i-1])),
                        singleton_docs=sum(int(m.sum() == 1) for m in masks),
                        max_subgroup_abs_gap_change=max(
                            abs((q-f)[m].mean())-abs((eta-f)[m].mean()) for m in pooled))
                tables.append(item)
    gates, macro_tables = [], []
    for rate in RATES:
        for policy in POL:
            v = np.mean([boot[attr,rate,policy] for attr in ATTR], axis=0)
            cost = next(r["total_bits"] for r in tables if r["rate"] == rate and r["policy"] == policy)
            macro_tables.append(dict(rate=rate, policy=policy, total_bits=cost, within_rate=cost == rate,
                                     point=dict(zip(METRICS, v[0])), ci95=intervals(v[1:]),
                                     below_5=bool(v[0, METRICS.index("reduction_pct")] < 5)))
        parts = [r for r in tables if r["rate"] == rate and r["policy"] == POL[3]]
        winners = [r["attribute"] for r in parts if r["point"]["reduction_pct"] >= 20
                   and r["point"]["delta_tv_fine"] <= 1e-12]
        strict = [r["attribute"] for r in parts if r["attribute"] in winners
                  and r["max_subgroup_abs_gap_change"] <= 1e-12]
        killed = [r["attribute"] for r in parts if r["point"]["reduction_pct"] < 5]
        macro = np.mean([boot[a, rate, POL[3]][:, METRICS.index("reduction_pct")] for a in ATTR], 0)
        gates.append(dict(rate=rate, total_bits=parts[0]["total_bits"], within_rate=parts[0]["within_rate"],
            survival_attributes=winners, survival_pass=len(winners) >= 3,
            every_subgroup_pass=len(strict) >= 3, every_subgroup_attributes=strict,
            below_5_attributes=killed, at_least_three_below_5=len(killed) >= 3,
            all_below_5=len(killed) == len(ATTR), macro_reduction_pct=macro[0],
            macro_ci95=np.percentile(macro[1:], [2.5,97.5]).tolist(), macro_below_5=bool(macro[0] < 5)))
    return tables, gates, [{"attribute": a, "rate": r, **v} for (a,r),v in stats.items()], max(checks), macro_tables


def feasibility(rows):
    """Can a receiver using only the original Y reproduce the required cell means?
    Inconsistency after relaxing even the box constraint certifies impossibility.
    This is an offline audit. No estimated solution is used for prediction.
    """
    batches = {}
    for r in rows:
        if r["total_bits"] > r["rate"]:
            key = r["rate"], r["policy"], r["attribute"], r["fold"]
            batches.setdefault(key, []).append(r)
    audit = []
    for (rate, policy, attr, fold), batch in batches.items():
        key = "fine" if policy == POL[3] else "joint"
        c = np.array([r[key] for r in batch])
        y = np.array([r["y"] for r in batch])
        quota = np.array([r["quota"] for r in batch])
        indicator = np.unique(c)[:, None] == c
        conditional = indicator / indicator.sum(1, keepdims=True)
        matrix = conditional @ (y[:, None] == np.unique(y))
        target = conditional @ quota
        solution = np.linalg.lstsq(matrix, target, rcond=None)[0]
        gap = float(np.linalg.norm(matrix @ solution-target))
        audit.append(dict(rate=rate, policy=policy, attribute=attr, fold=int(fold),
                          unconstrained_min_l2_gap=gap, inconsistent=gap > 1e-9))
    return audit


def audit_csv(path, tables):
    """Independent scalar recomputation, using only CSV rows and comparing to memory."""
    import math
    indexed = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            indexed.setdefault((row["attribute"], int(row["rate"]), row["policy"]), []).append(row)
    differences = []
    base = {}
    for item in tables:
        key = item["attribute"], item["rate"]
        data = indexed[key+(item["policy"],)]
        n = len(data)
        pos = sum(int(r["truth"]) for r in data)
        ins, dele = [math.fsum(float(r[k]) for r in data)/n for k in ("insertion", "deletion")]
        err = math.fsum(float(r["error"]) for r in data)/n
        for r in data:
            f, q = int(r["truth"]), float(r["q"])
            differences.extend([float(r["insertion"])-(1-f)*q, float(r["deletion"])-f*(1-q),
                                float(r["error"])-abs(f-q)])
        pred = math.fsum(float(r["q"]) for r in data)/n
        for r in data:
            r["batch"] = (r["fold"], r["fine"])
        def tv(k):
            return sum(abs(math.fsum(float(r["q"])-int(r["truth"]) for r in data if r[k] == t))
                       for t in set(r[k] for r in data))/n
        if item["policy"] == POL[0]:
            base[key] = err, tv("fine"), tv("batch")
        b, bt, bbatch = base[key]
        coarse_rows = indexed[key+(POL[2],)]
        cerr = math.fsum(float(r["error"]) for r in coarse_rows)/n
        ctv = sum(abs(math.fsum(float(r["q"])-int(r["truth"]) for r in coarse_rows
                               if r["fine"] == t)) for t in set(r["fine"] for r in coarse_rows))/n
        values = [ins*n/(n-pos), dele*n/pos, ins, dele, err, 2*(pos/n-dele)/(pred+pos/n),
                  pos/n, pred, abs(pred-pos/n), tv("coarse"), tv("fine"), tv("joint"),
                  100*(1-err/b), tv("fine")-bt, err-b, tv("batch"), tv("batch")-bbatch,
                  err-cerr, tv("fine")-ctv]
        differences.extend(item["point"][m]-v for m,v in zip(METRICS, values))
        if "ranking_error_saved" in item:
            uniform = math.fsum(abs(float(r["quota"])-int(r["truth"])) for r in data)/n
            differences.extend([item["ranking_error_saved"]-(uniform-err),
                                item["uniform_vs_ps_error_saved"]-(b-uniform)])
    return max(map(abs, differences))


def entropy(p):
    p = np.clip(p, 1e-16, 1-1e-16)
    return -p*np.log2(p)-(1-p)*np.log2(1-p)


def controlled():
    """Enumerate all 64 x 2 x 2 microstate, refinement and truth atoms."""
    rng = np.random.default_rng(SEED+3)
    cells, residuals, mc = [], [], []
    pi = 10/64
    u = np.arange(64)
    for s in (0., .5, .95):
        raw = pi + s*((u < 10).astype(float)-pi)
        for d in (.01, .30, .90):
            for k in (1,2,4,8,16,32,64):
                for family in ("nested", "binary"):
                    p = raw if family == "nested" else np.repeat(raw.reshape(k,-1).mean(1), 64//k)
                    mass = np.column_stack([1-p, p]).ravel()/64
                    eta = (1-d)*np.repeat(p, 2)+d*np.tile([0.,1.], 64)
                    joint = np.column_stack([mass*(1-eta), mass*eta])
                    draws = rng.multinomial(1_000_000, joint.ravel()).reshape(-1, 2)/1_000_000
                    c = np.repeat(u*k//64, 2)
                    prior = np.bincount(c, weights=joint[:,1])*k
                    q = np.zeros_like(eta)
                    top = 0.
                    for i, pc in enumerate(prior):
                        m = c == i
                        # Dual minimum over observed thresholds. Primal solved separately.
                        t = np.unique(eta[m])
                        dual = pc*t + k*(np.maximum(eta[m,None]-t, 0)*mass[m,None]).sum(0)
                        top += dual.min()/k
                        q[m] = rank_allocate(eta[m], mass[m], pc/k)
                        residuals.append(abs(k*mass[m] @ q[m]-pc))
                    within = mass @ (eta-prior[c])**2
                    total = mass @ (eta-pi)**2
                    between = np.var(prior)
                    h = np.mean(prior*(1-prior))
                    a = top - np.mean(prior**2)
                    ps, ot = 2*(h-within), 2*(h-a)
                    gain = (a-within)/(h-within)
                    def score(freq, probs):
                        return freq[:,0] @ probs + freq[:,1] @ (1-probs)
                    eps, eot = score(joint, eta), score(joint, q)
                    mps, mot = score(draws, eta), score(draws, q)
                    residuals.extend([abs(ps-eps), abs(ot-eot), abs(total-between-within),
                                      abs(gain-(1-eot/eps))])
                    mc.extend([abs(mps-ps), abs(mot-ot)])
                    ratio = np.sqrt(within/h)
                    bound = ratio/(1+ratio)
                    assert -1e-12 <= gain <= bound+1e-12
                    if family == "binary":
                        residuals.append(abs(gain-d/(1+d)))
                    cells.append(dict(family=family, K=k, contrast=s, refinement=d, i_fc_bits=max(0., entropy(pi)-entropy(prior).mean()),
                        i_fy_given_c_bits=max(0., entropy(prior).mean()-mass @ entropy(eta)),
                        total_var=total, between_var=between, within_var=within, H=h, A=a, gain_upper_bound_pct=100*bound,
                        ps_error=ps, ot_error=ot, enumerated_ps=eps, enumerated_ot=eot,
                        mc_ps=mps, mc_ot=mot, gain_pct=100*gain,
                        verdict="survive" if gain >= .20 else "collapse" if gain < .05 else "intermediate"))
    # At equal variance, an erasure channel has no gain: all nontrivial scores tie at pi.
    d = .9
    m = np.array([d*d*(1-pi), 1-d*d, d*d*pi])
    z = np.array([0., pi, 1.])
    q = rank_allocate(z, m, pi)
    reference = next(r for r in cells if r["family"] == "binary" and r["K"] == 1
                     and r["contrast"] == 0 and r["refinement"] == d)
    comparison = dict(erasure_within_var=m @ (z-pi)**2, erasure_gain_pct=100*(z @ (m*(q-z)))/(m @ (z*(1-z))),
                      binary_within_var=reference["within_var"], binary_gain_pct=reference["gain_pct"])
    residuals.extend([abs(comparison["erasure_within_var"]-comparison["binary_within_var"]), max(abs(q-z))])
    return cells, comparison, max(residuals), max(mc)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run(confirm):
    out = ROOT / ("confirmation" if confirm else ".")
    out.mkdir(exist_ok=True)
    sets, hashes = load_inputs(confirm)
    rows, splits = real(sets, confirm)
    path = out / "per_doc_results.csv"
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tables, gates, calibration, gap, macro_tables = summarize(rows)
    diff = audit_csv(path, tables)
    with path.open() as file:
        reread = list(csv.DictReader(file))
    replay = summarize(reread)
    assert replay == (tables, gates, calibration, gap, macro_tables)
    cells, comparison, residual, mc = controlled()
    locked = [s for s in ACCESSED if Path(s).name.startswith("test")]
    assert confirm or not locked
    assert len(rows) == sum(t["n"] for t in tables)
    assert len(cells) == 126
    assert not BLOCKED and gap < 1e-12 and diff < 1e-12 and residual < 1e-12 and mc < .003
    checks = dict(phase="confirmation" if confirm else "development",
        inputs_sha256=hashes, opened_datasets=ACCESSED, blocked_attempts=BLOCKED,
        zero_test_split_access=not locked, source_sha256=digest(Path(__file__).read_bytes()),
        rows=len(rows), csv_sha256=digest(path.read_bytes()), folds=splits,
        checks_passed=True, identical_message_and_scores_across_policies=True,
        max_abs_diff=diff, csv_point_metrics_per_row_errors_verified=True,
        csv_summary_including_bootstrap_exact_replay=True,
        matching_reference="fit prevalence per evaluation batch and policy stratum, not evaluation truth",
        max_abs_fit_quota_gap=gap, boundary_ties_equal=True,
        arm2_cells=len(cells), arm2_max_abs_analytic_enumeration_and_identity_gap=residual,
        arm2_mc_max_abs_error_gap=mc, arm2_mc_tolerance=.003, tolerance=1e-12,
        over_budget_cells=[dict(rate=r["rate"], policy=r["policy"], total_bits=r["total_bits"])
                           for r in tables if not r["within_rate"] and r["attribute"] == ATTR[0]],
        base_packet_feasibility=feasibility(rows), gpu_minutes=0)
    summary = dict(phase=checks["phase"], seed=SEED, bootstrap_replicates=B,
        bootstrap="Paired percentile 95% fixed out-of-fold predictions. Shared document weights within corpus. Undefined ratios omitted.",
        rates=RATES, policies=POL, attributes=ATTR, metrics_fraction_except_reduction_pct=METRICS,
        gate_definition="At each rate, count >=20% fine reductions with pooled fine TV no higher than PS. Also check each stratum separately. Collapse assessed per attribute. Macro and count indicators are descriptive.",
        survival_any_in_budget=any(g["within_rate"] and g["survival_pass"] for g in gates),
        gates=gates, real=tables, macro=macro_tables, calibration=calibration, controlled=cells,
        equal_variance_counterexample=comparison, mc_draws_per_cell=1000000)
    write_json(out/"summary.json", summary)
    write_json(out/"sanity_check.json", checks)
    (out/"REPORT.md").write_text(report(summary, checks))
    print(json.dumps(checks, indent=2))


def report(summary, checks):
    tables = summary["real"]
    get = {(t["attribute"], t["rate"], t["policy"]): t for t in tables}
    names = ["Discount", "Service", "Card", "Quantity", "Headers"]
    labels = ["PS", "Global", "Coarse", "Fine", "Joint", "MAP"]
    def pct(x):
        return f"{100*x:.2f}"
    def ci(x):
        return f"[{x[0]:.1f}, {x[1]:.1f}]"
    def macro(r, p, k):
        return np.mean([get[a,r,p]["point"][k] for a in ATTR])
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    gates = summary["gates"]
    decision = "PASS" if summary["survival_any_in_budget"] else "FAIL"
    lines = [f"# R1-P1 · Factual allocation under contextual realism · {summary['phase']}", "",
        f"**Survival gate {decision}.** A pass requires at least three attributes at the same rate with ≥20% "
        "less error than posterior sampling (PS) and no increase in weighted fine-context TV. "
        "The table counts <5% separately, including negative gains. The protocol specifies no cross-attribute "
        "collapse rule. Macro values give each attribute equal weight.", "",
        "| Base bits | Fine bits | Pass count | Below 5% | Mean gain % [paired 95% CI] |",
        "|---:|---:|---:|---:|---:|"]
    for g in gates:
        lines.append(line([g["rate"], str(g["total_bits"])+("" if g["within_rate"] else "*"),
                     len(g["survival_attributes"]), len(g["below_5_attributes"]),
                     f"{g['macro_reduction_pct']:.2f} {ci(g['macro_ci95'])}"]))
    if summary["phase"] == "development" and len(checks["folds"]["CORD"]) == 5:
        lines.extend(["", "**Mixed result.** No in-budget rate clears the survival gate or has mean gain "
            "below 5%. Service clears 20% at 4, 8 and 16 bits. Card clears it only at 4 in budget. "
            "Discount gets worse at every rate. Requiring every fine stratum to avoid degradation also fails. "
            "These are development point decisions. The intervals allow substantial sampling uncertainty."])
    joint = [r for r in summary["macro"] if r["policy"] == POL[4] and r["within_rate"]]
    lines += ["", "With **joint quotas**, the mean reductions are " +
              " and ".join(f"{r['point']['reduction_pct']:.2f}% {ci(r['ci95']['reduction_pct'])} at {r['rate']} bits"
                           for r in joint) + " (paired 95% intervals)."]
    if all(r["below_5"] and r["ci95"]["reduction_pct"][1] >= 5 for r in joint):
        lines.append("Both point estimates trigger the descriptive <5% check. Both intervals extend above 5%.")
    lines += ["", "## Fine-context gains by target", "",
        "Cells show percent reduction [paired 95% CI]. Counts are annotated positives / negatives. "
        "Asterisks mark extra context bits. The 2-bit fine column is diagnostic only.", "",
        "| Target | + / − | 2* | 4 | 8 | 16 |", "|---|---:|---:|---:|---:|---:|"]
    for attr, name in zip(ATTR, names):
        values = [get[attr, r, POL[3]] for r in RATES]
        pos = values[0]["positives"]
        lines.append(line([name, f"{pos} / {values[0]['n']-pos}"] +
            [f"{v['point']['reduction_pct']:.1f} {ci(v['ci95']['reduction_pct'])}" for v in values]))
    lines += ["", "## Full ladder", "",
        "Macro averages in percent. Gain averages the five relative reductions. TV always uses the same "
        "coarse, fine and joint partitions for every policy. Global gap averages absolute prevalence errors. "
        "FPR and FNR divide by negatives and positives respectively. FP and FN are insertion and deletion "
        "masses per document. Their difference equals predicted minus actual prevalence. Matching actual "
        "prevalence equalizes these masses, with generally unequal FPR and FNR. F1 uses expected counts.", "",
        "| R | Paid | Policy | FPR | FNR | FP | FN | Error | F1 | Pred + | Gap | TV coarse | TV fine | TV joint | Gain |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in RATES:
        for p, label in zip(POL, labels):
            bits = get[ATTR[0],r,p]["total_bits"]
            lines.append(line([r, str(bits)+("*" if bits > r else ""), label]+
                [pct(macro(r,p,key)) for key in METRICS[:6]+METRICS[7:12]]+
                [f"{macro(r,p,'reduction_pct'):.2f}" if label != "PS" else "0.00"]))
    lines += ["", "### What changes relative to coarse quotas?", "",
        "At 16 bits, positive error differences favor coarse quotas. All entries are percentage points "
        "except the last column, which counts documents whose joint cell is absent in training.", "",
        "| Target | Fine − coarse error [95% CI] | Fine − coarse TV fine | Fine TV pooled | Fine TV by fold | MAP pred + | Joint fallback |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for attr, name in zip(ATTR, names):
        fine = get[attr,16,POL[3]]
        v = fine["point"]
        lines.append(line([name, pct(v["delta_error_vs_coarse"])+" "+ci(np.array(fine["ci95"]["delta_error_vs_coarse"])*100),
            pct(v["delta_tv_fine_vs_coarse"]), pct(v["tv_fine"]), pct(v["tv_fold_fine"]),
            pct(get[attr,16,POL[5]]["point"]["pred_prevalence"]), get[attr,16,POL[4]]["fallback_docs"]]))
    if summary["phase"] == "development" and len(checks["folds"]["CORD"]) == 5:
        lines += ["", "Fine quotas improve pooled TV for all five relative to coarse at 16 bits, "
            "but raise error for discount, card and headers. MAP entirely deletes discount. The joint "
            "service gain drops to −3.1% at 16 bits. Small batches give little room to rank. "
            "Twelve receipts occupy singleton fine cells and joint cells often require fallback. "
            "Pooled TV can look very small because signed fold errors cancel. Fold-specific TV exposes that effect."]
    lines += ["", "### Does ranking help at the same quota?", "",
        "At 16 bits, first replace PS with a constant probability equal to each fine cell’s fit quota. "
        "Then rank within the cell. The two columns add to the error saved over PS, in percentage points. "
        "Positive values favor the change. This diagnostic separates ranking from the effect of using the group frequency.", "",
        "| Target | PS to constant | Constant to ranked [95% CI] |",
        "|---|---:|---:|"]
    for attr, name in zip(ATTR, names):
        t = get[attr,16,POL[3]]
        lines.append(line([name, pct(t["uniform_vs_ps_error_saved"]),
            pct(t["ranking_error_saved"])+" "+ci(np.array(t["ranking_error_saved_ci95"])*100)]))
    audit = checks["base_packet_feasibility"]
    evidence = []
    for rate, policy in [(2, POL[3]), (2, POL[4]), (4, POL[4])]:
        selected = [r for r in audit if r["rate"] == rate and r["policy"] == policy]
        evidence.append(f"{sum(r['inconsistent'] for r in selected)}/{len(selected)} "
                        f"({rate}-bit {policy.split('-')[0].lower()})")
    lines += ["", "## Design and limitations", "",
        "- CORD targets in order are sub.discount_price, sub.service_price, tot.creditcardprice and "
        "tot.menuqty_cnt. Field presence agrees with annotated line presence for both outcomes. "
        "Absence concerns the annotation only. FUNSD high header count means ≥6 B-HEADER spans, chosen "
        "from development counts to approximate the requested rarity.",
        "- CORD coarse means more than one menu name. Fine adds total ≥50,000 (missing goes low) and tax presence. "
        "Joint adds the three other fields. FUNSD uses ≥200 words, then mean box height ≥15/1000 and ≥10 "
        "colon-bearing words, then ≥30 question starts, ≥30 answer starts and ≥20 outside tokens. "
        "This assumes access to structured annotations at the sender.",
        "- " + ("Five grouped folds per corpus because CORD train200 was absent. Duplicate parsed receipts stay together."
                if len(checks["folds"]["CORD"]) == 5 else "Separate CORD fit and evaluation documents. See the split audit.") +
        " Each target has a separate packet. A ridge logistic encoder uses text statistics, boxes and non-target "
        "receipt features, excluding all four target lines and all FUNSD tags from its score. "
        "Prior-centered logits are uniformly quantized over [−4,4] with saturation. A regularized logistic "
        "receiver calibrates the decoded bin and context on four inner out-of-fold score sets. "
        "See summary.json for Brier scores and reliability bins. Calibration is estimated.",
        "- The base packet carries 1, 3, 6, 6 context bits respectively and 1, 1, 2, 10 score bits. "
        "The same Y and posterior serve all policies within a rate. An unavailable context suffix is explicitly "
        "charged to the affected diagnostic. Fine at R=2 costs 4 bits and joint at R=2 or 4 costs 7. "
        "Only R=8 and 16 support the entire ladder within this encoding. No comparison across rates isolates rate alone.",
        "- For a fixed full-ladder comparison, common_packet stores the same extended message across all six "
        "policies at 7, 7, 8 or 16 bits. Paid counts the prefix actually read. To check whether the suffix "
        "can be removed, solve Mq=p with M the observed conditional frequencies of base codes per cell and p "
        "the fit quotas. Even allowing arbitrary real q, the system is inconsistent in these target-fold batches "
        + ", ".join(evidence) + ". This test applies only to the chosen encoder.",
        "- Each quota ranks a held-out batch within the specified cell, using fit-only empirical prevalence "
        "and equal randomization across threshold ties. Empty fit cells back off to the nearest populated parent. "
        "Policy errors integrate over randomization. Exact quota matching applies to fit targets. "
        "Validation prevalence may differ. Learned PS need not satisfy these targets, so estimation and "
        "quota error can produce negative gains. Plug-in MAP is a model-based diagnostic.",
        "- The 2,000 paired bootstrap samples resample documents within corpus, sharing weights over attributes, "
        "rates and policies. Predictions and batch allocations stay fixed. Intervals exclude refitting uncertainty "
        "and omit undefined ratios. All per-target metrics and intervals are in summary.json.", "",
        "## Exact collapse boundary", "",
        "Let η=P(F=1|Y,C), p=E[η|C], H=E[p(1−p)] and V=E[Var(η|C)]. "
        "Write T for the mean integrated upper p-tail of η within each context, counting fractional ties. "
        "Equivalently T=E[minₜ {pt + E[(η−t)₊|C]}], with t chosen separately per context. "
        "Define A=T−E[p²].", "",
        "For feasible q the error is 2(E[p]−E[ηq]). Moving output mass from a lower to a higher score "
        "improves the objective until the upper tail is filled. Thus PS error is 2(H−V), optimal error "
        "is 2(H−A), and **relative gain G=(A−V)/(H−V)** when PS error is positive. "
        "The exact survival condition is A ≥ 0.2H + 0.8V. Collapse requires A < 0.05H + 0.95V. "
        "When H=V both errors vanish and relative gain is undefined. Zero absolute gain occurs exactly "
        "when PS itself is a threshold optimizer, meaning at most one interior posterior value per context "
        "almost surely. Two distinct interior levels permit a strictly improving transfer.", "",
        "A sharp variance bound follows from Cauchy–Schwarz. Since E[Var(q|C)] ≤ H, A ≤ √(VH). "
        "For r=√(V/H), G ≤ r/(1+r). Thus V/H ≥ 1/16 is necessary for survival and V/H < 1/361 "
        "guarantees collapse. The binary family below attains the bound. Variance alone gives no positive "
        "lower bound, as shown by erasure.", "",
        "The nested model takes U uniform on 0…63, C=⌊KU/64⌋, π=10/64, "
        "pᵤ=π+s(1[U<10]−π), Z|U ∼ Bernoulli(pᵤ), Y=(U,Z), and F|Y ∼ Bernoulli((1−d)pᵤ+dZ). "
        "Only C changes down a column. Information is in bits, from differences of binary entropies. "
        "The table fixes s=0.95. The weak column includes exact errors and conditional information.", "",
        "| K | I(F;C) | I(F;Y given C), weak | V, weak | PS % | OT % | Gain % d=.01 | d=.30 | d=.90 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in (1,2,4,8,16,32,64):
        group = [t for t in summary["controlled"] if t["family"] == "nested" and t["contrast"] == .95 and t["K"] == k]
        t = group[0]
        lines.append(line([k, f"{t['i_fc_bits']:.4f}", f"{t['i_fy_given_c_bits']:.6f}",
                           f"{t['within_var']:.6f}", pct(t["ps_error"]), pct(t["ot_error"])] +
                          [f"{v['gain_pct']:.2f}" for v in group]))
    lines += ["", "At K=1 the context is constant, so I(F;C)=0 at every contrast. The rare high-probability "
        "block aligns with cell boundaries by K=32. Further splitting then adds no context information.", "",
        "The weak gain falls from 48.71% to 0.99% at constant total variance. Strong refinement "
        "keeps 47.37% despite declining within-context variance. A second binary family replaces pᵤ with "
        "its cell mean before drawing Z and F. Here V=d²H and A=dH, giving G=d/(1+d). "
        "Survival starts at d=1/4 and collapse holds for d<1/19. "
        "With s=0 and d=0.9, revealing F with probability 0.81 and otherwise erasing it gives exactly "
        "the same V=0.106787109375 as the binary model but zero gain versus 47.37%. "
        "The upper tail matters even after conditioning.", "",
        "## Verification", "",
        f"Across {checks['arm2_cells']} cells (two families, three contrasts 0/0.5/0.95, three refinements, seven K), "
        f"dual formulas and finite joint enumeration agree within {checks['arm2_max_abs_analytic_enumeration_and_identity_gap']:.2g}. "
        f"One million simulated draws per cell give maximum absolute error deviation {checks['arm2_mc_max_abs_error_gap']:.3g}. "
        f"Maximum fit quota gap is {checks['max_abs_fit_quota_gap']:.2g}. "
        f"Independent recomputation of {checks['rows']:,} CSV rows gives maximum discrepancy {checks['max_abs_diff']:.2g}. "
        "The complete paired bootstrap replays exactly. See sanity_check.json for hashes and accessed inputs.", "",
        "Run run_experiment.py with the frozen CPU Python for development. The --confirm flag is reserved "
        "for authorized Phase 5 and writes separate confirmation outputs.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true",
                        help="Phase 5 only. Fit on development data and evaluate locked confirmation data.")
    run(parser.parse_args().confirm)
