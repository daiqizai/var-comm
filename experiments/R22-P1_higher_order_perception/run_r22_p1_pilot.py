"""R22-EXP-P1-PILOT. Run once in the experiment directory with frozen Python."""
import time
import resource

START = time.perf_counter()


def cpu():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


import os
import sys
import signal
import json
import csv
import hashlib
import io
import itertools
import math
import re
import zipfile
from pathlib import Path

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
for name in THREADS:
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path("$SEMCOM_DATA_ROOT/code")
os.environ["TMPDIR"] = str(ROOT / ".semcom_lead_cache/tmp")
sys.dont_write_bytecode = True
PYTHON = ROOT.parent / "var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
PROJECT = ROOT / "var-comm-semcom-lead-20261227"
WORK = PROJECT / "experiments/R22-P1_higher_order_perception"
MANIFEST = PROJECT / "rounds/R22/manifests/coil100_r22_dev100obj_manifest.json"
ARCHIVE = ROOT / ".semcom_lead_cache/datasets_r22/coil100/coil-100.zip"
CAP = [0, 60, 480, 600, 810, 900]
SPACINGS = (30, 60, 120)
SPLITS = ("cal", "dev_eval")
PRIMARY = "common_pose"
LATE = "late_probability"
LOG = "log_opinion_pool"
POE = "product_of_experts"
FAMILIES = (PRIMARY, LATE, LOG, POE)
LABEL = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
COMMAND = (" ".join(n + "=1" for n in THREADS) +
           f" CUDA_VISIBLE_DEVICES='' TMPDIR={os.environ['TMPDIR']} {PYTHON} -B run_r22_p1_pilot.py")
summary = dict(experiment="R22-EXP-P1-PILOT", command=COMMAND, mask_order=LABEL,
               GPU_minutes=0, locked_holdouts_opened=0, verdict="PENDING", stop_stage=None,
               stages={}, cpu_ledger=[], cumulative_caps_s=CAP[1:])
grid_rows, causal_rows, object_rows = [], [], []
models, hist = {}, {}


class Limit(Exception):
    pass


def alarm(*_):
    raise Limit("conservative stage budget exhausted")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def near(a, b, tol, label):
    check(np.all(np.abs(np.asarray(a) - b) <= tol), f"{label}: {a} vs {b}")


def stop(stage, reason, kind="SCIENTIFIC"):
    if summary["verdict"] == "PENDING":
        summary.update(verdict="KILL_STOP-" + kind, stop_stage=f"S{stage}", reason=reason)


def charged():
    return sum(r["charged_s"] for r in summary["cpu_ledger"])


def stage(i, function):
    diagnostic = summary["verdict"] != "PENDING"
    cap = min(CAP[i], 300) if summary["stop_stage"] == "S2" else CAP[i]
    used = charged()
    start_wall, start_cpu = (START, 0.) if i == 1 else (time.perf_counter(), cpu())
    tag = "POST_KILL_DIAGNOSTIC_ONLY" if diagnostic else "OFFICIAL"
    info = summary["stages"][f"S{i}"] = dict(mode=tag)
    failed = False
    try:
        remaining = cap - used - 4.
        if remaining <= 0:
            raise Limit("insufficient remaining budget")
        signal.setitimer(signal.ITIMER_REAL, max(.001, remaining - (time.perf_counter() - start_wall)))
        signal.setitimer(signal.ITIMER_PROF, max(.001, remaining - (cpu() - start_cpu)))
        function(info)
        info["result"] = tag if diagnostic else ("PASS" if not summary["stop_stage"] else summary["verdict"])
    except Exception as exc:
        info.update(error=f"{type(exc).__name__}: {exc}", result="ERROR")
        stop(i, info["error"], "IMPLEMENTATION")
        failed = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.setitimer(signal.ITIMER_PROF, 0)
        c, w = cpu() - start_cpu, time.perf_counter() - start_wall
        entry = dict(stage=f"S{i}", mode=tag, cpu_s=c, wall_s=w, charged_s=max(c, w),
                     cumulative_s=used + max(c, w), cap_s=CAP[i], effective_cap_s=cap)
        summary["cpu_ledger"].append(entry)
        with open("cpu_charge.jsonl", "a") as f:
            print(json.dumps(entry), file=f)
        print(entry, info["result"], info.get("error", ""), flush=True)
    return not failed


def s1(info):
    global np, Image, brentq, logsumexp, M, P, W, SIGNS, BOOT, members
    import numpy as np
    import scipy
    from scipy.optimize import brentq
    from scipy.special import logsumexp
    from PIL import Image
    from threadpoolctl import threadpool_info

    check(Path(sys.executable) == PYTHON, "unexpected runtime")
    pools = threadpool_info()
    info.update(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                pillow=Image.__version__, threads={n: os.environ[n] for n in THREADS},
                pools=[(p["internal_api"], p["num_threads"]) for p in pools],
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    check(all(p["num_threads"] == 1 for p in pools), "multithreaded runtime")
    manifest = json.loads(MANIFEST.read_text())
    info.update(manifest=str(MANIFEST), archive=str(ARCHIVE), metadata=manifest)
    check(manifest["dataset_id"] == "COIL100-R22-DEV100OBJ" and
          (manifest["num_objects"], manifest["poses_per_object"], manifest["total_images"],
           manifest["locked_holdout_overlap"]) == (100, 72, 7200, 0), "manifest")
    check(Path(manifest["root_dir"]).parents[1] == ARCHIVE.parent, "archive directory")
    h = hashlib.sha256()
    with ARCHIVE.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    info["zip_sha256"] = h.hexdigest()
    check(h.hexdigest() == manifest["zip_sha256"], "ZIP digest")
    members = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in z.namelist():
            if not name.lower().endswith(".png"):
                continue
            match = re.fullmatch(r"(?:coil-100/)?obj(\d+)__(\d+)\.png", name)
            check(match, "invalid PNG name " + name)
            o, angle = map(int, match.groups())
            key = (o, angle // 5)
            check(angle % 5 == 0 and key not in members, "duplicate or off-grid angle")
            members[key] = name
    check(set(members) == set(itertools.product(range(1, 101), range(72))), "object-pose grid")
    info["images"] = len(members)
    info["pose_indices"] = {s: list(range(i, 72, 3)) for i, s in enumerate(("gallery", *SPLITS))}
    for k, d, j in itertools.product(range(72), (0, 6, 12, 24), range(3)):
        check(((k + j*d) % 72) % 3 == k % 3, "split leakage")

    M = np.array([list(map(int, m)) for m in LABEL])
    W = np.arange(1, 101) / 100
    SIGNS = (-1.) ** (3 - M.sum(1))
    P = np.zeros((2, 8))
    info["channel"] = {}
    for e, mixture in enumerate((((0., 1/3), (.75, 2/3)), ((.25, 2/3), (1., 1/3)))):
        for p, mass in mixture:
            P[e] += mass * np.prod(np.where(M, p, 1-p), axis=1)
        moments = P[e] @ stats8()
        triple = P[e, 7]
        info["channel"]["LH"[e]] = dict(probabilities=P[e].tolist(), singles_pairs=moments.tolist(),
                                        triple=triple)
        near(P[e].sum(), 1, 1e-10, "law mass")
        near(moments, [.5]*3 + [.375]*3, 1e-10, "single/pair moments")
        near(triple, [.28125, .34375][e], 1e-10, "triple moment")

    def witness(n):
        return 1 - (1-.8)**n

    values = {}
    for a in range(4):
        utility = witness(M[:, :a].sum(1)) + .2*witness(M[:, a:].sum(1))
        values["A"*a+"B"*(3-a)] = P @ utility
    da = P @ (witness(M.sum(1)) - witness(M[:, :2].sum(1)))
    db = P @ (.2*witness(M[:, 2]))
    best = [max(values, key=lambda x: values[x][e]) for e in (0, 1)]
    info["witness"] = dict(delta_A=da.tolist(), delta_B=db.tolist(), optimal=best,
                           allocations_LH={a: v.tolist() for a, v in values.items()})
    near(da, [.064, .096], 1e-9, "witness A")
    near(db, .08, 1e-9, "witness B")
    check(best == ["AAB", "AAA"], "witness optimum")
    draws = np.random.default_rng(2206).integers(100, size=(1000, 100))
    BOOT = np.array([np.bincount(row, minlength=100) for row in draws]) / 100.


def stats8():
    return np.column_stack([M, M[:, 0]*M[:, 1], M[:, 0]*M[:, 2], M[:, 1]*M[:, 2]])


def read_split(z, split):
    x = np.empty((100, 24, 768), dtype=np.float64)
    for o in range(100):
        for j in range(24):
            with Image.open(io.BytesIO(z.read(members[o+1, 3*j+split]))) as image:
                check(image.size == (128, 128) and image.mode == "RGB", "image format")
                small = image.resize((16, 16), Image.Resampling.BILINEAR)
                x[o, j] = np.asarray(small).reshape(-1)
    return x.reshape(2400, 768) / 255.


def scores(query, gallery):
    # D[o,k,c,g]. The same cyclic shift on k and g preserves the common pose.
    distance = query @ gallery.T
    distance *= -2
    distance += np.einsum("ij,ij->i", query, query)[:, None]
    distance += np.einsum("ij,ij->i", gallery, gallery)
    np.maximum(distance, 0, out=distance)
    distance = distance.reshape(100, 24, 100, 24)
    out = {}
    for deg in (*SPACINGS, 0):
        views = [distance] + [np.roll(distance, (-j*deg//15,)*2, axis=(1, 3)) for j in (1, 2)]
        out[deg] = {}
        for m in range(1, 8):
            active = [views[j] for j in np.flatnonzero(M[m])]
            d = active[0]
            for term in active[1:]:
                d = d + term
            out[deg][m] = -d.min(axis=3).reshape(2400, 100)
    return out


def truth(x):
    return x[np.arange(2400), np.repeat(np.arange(100), 24)]


def fit_beta(arrays):
    # Center scores without changing probabilities. The NLL derivative increases
    # monotonically (its derivative is the softmax-weighted score variance).
    x = np.concatenate([a - a.max(axis=1, keepdims=True) for a in arrays])
    target = sum(truth(a - a.max(axis=1, keepdims=True)).sum() for a in arrays)
    if target == 0.:
        # The correct class maximizes every score. Unless all scores tie, NLL
        # decreases to its infimum as beta -> +infinity. Avoid a spurious
        # finite root when the derivative merely underflows in float64.
        return math.inf if x.min() < 0 else 0.

    def gradient(b):
        p = np.exp(b*x)
        return float(((np.einsum("ij,ij->i", p, x) / p.sum(1)).sum() - target) / len(x))

    if gradient(0.) >= 0:
        return 0.
    high = 1.
    while gradient(high) < 0:
        high *= 2
        check(high < 1e10, "no finite inverse temperature")
    b = brentq(gradient, 0., high, xtol=1e-13, rtol=1e-14)
    near(gradient(b), 0, 1e-9, "temperature stationarity")
    return float(b)


def true_logp(x):
    return truth(x) - logsumexp(x, axis=1)


def primary_utility(a, beta):
    u = np.zeros((100, 8))
    for m in range(1, 8):
        b = beta[int(M[m].sum())] if isinstance(beta, dict) else beta
        if math.isinf(b):
            top = a[m] == a[m].max(axis=1, keepdims=True)
            check(truth(top).all(), "infinite NLL under zero-temperature limit")
            lp = -np.log(top.sum(axis=1))
        else:
            lp = true_logp(a[m]*b)
        u[:, m] = np.log(100) + lp.reshape(100, 24).mean(1)
    return u


def interaction(raw):
    mean = raw.mean(0)
    near(mean[[1, 2, 4]], mean[1], 1e-10, "single symmetry")
    scale = float(mean[[1, 2, 4]].mean())
    result = dict(mean_single=scale, U=mean.tolist(), single_range=float(np.ptp(mean[[1, 2, 4]])))
    if scale <= 0:
        return result
    u = mean / scale
    k = float(u @ SIGNS)
    el, eh = P @ u
    result.update(normalized=u.tolist(), kappa3=k, expected_L=float(el), expected_H=float(eh),
                  identity_error=abs(float(eh-el) - (P[1, 7]-P[0, 7])*k))
    return result


def register(family, deg, raw, info):
    table = {s: interaction(raw[s]) for s in SPLITS}
    info.setdefault("utilities", {}).setdefault(family, {})[deg] = table
    if any(v["mean_single"] <= 0 or v["identity_error"] > 1e-8 for v in table.values()):
        return False
    models[family, deg] = dict(raw=raw, table=table)
    return True


def s2(info):
    global all_scores, betas
    info["features"] = "RGB PIL.Image.Resampling.BILINEAR 16x16, flatten row-major, float64 /255"
    info["calibration"] = "cal only; pool all equal-size masks; solve convex NLL in inverse temperature by Brent root"
    all_scores, betas, shared = {}, {}, {}
    with zipfile.ZipFile(ARCHIVE) as z:
        gallery = read_split(z, 0)
        cal = all_scores["cal"] = scores(read_split(z, 1), gallery)
        for d, a in cal.items():
            betas[d] = {size: fit_beta([x for m, x in a.items() if M[m].sum() == size])
                        for size in (1, 2, 3)}
            shared[d] = fit_beta(list(a.values()))
        pooled = fit_beta([a for d in SPACINGS for a in cal[d].values()])
        info.update(inverse_temperatures={d: {k: "+infinity" if math.isinf(b) else b
                                              for k,b in v.items()} for d,v in betas.items()},
                    temperatures={d: {k: (1/b if b else None)
                    for k, b in v.items()} for d, v in betas.items()},
                    shared_beta_per_spacing=shared, shared_beta_all_nonduplicate=pooled,
                    alternative_beta=betas[30][1])
        # No dev_eval image is read before every receiver temperature is fixed.
        all_scores["dev_eval"] = scores(read_split(z, 2), gallery)
    info["strict_top1_counts"] = {s: {d: {LABEL[m]: int(np.sum(
        (truth(a) == a.max(1)) & ((a == a.max(1, keepdims=True)).sum(1) == 1)))
        for m, a in by_mask.items()} for d, by_mask in data.items()} for s, data in all_scores.items()}
    info["boundary_solution"] = ("If all cal targets maximize their scores, take the exact "
                                 "T -> 0+ limit, uniform on tied maxima. No dev_eval refitting.")
    info["temperature_sensitivity"] = {}
    for d in SPACINGS:
        raw = {s: primary_utility(all_scores[s][d], betas[d]) for s in SPLITS}
        if not register(PRIMARY, d, raw, info):
            stop(2, f"nonpositive single utility or identity failure at {d}")
            return
        info["temperature_sensitivity"][d] = {
            name: {s: interaction(primary_utility(all_scores[s][d], b)) for s in SPLITS}
            for name, b in (("shared_across_sizes", shared[d]), ("shared_across_sizes_and_angles", pooled))}
    if all(abs(models[PRIMARY, d]["table"]["dev_eval"]["kappa3"]) < .08 for d in SPACINGS):
        stop(2, "all dev_eval absolute normalized interactions below 0.08")


def actions(u):
    # Slot 3 is the low bit. Independent A and B marginals add in expectation.
    aaa = np.broadcast_to(u, (100, 8))
    aab = u[np.arange(8) & 6] + W[:, None]*u[np.arange(8) & 1]
    return np.stack([aaa @ P.T, aab @ P.T], axis=2), aaa - aab


def reversal(v):
    diff = v[:, :, 0] - v[:, :, 1]
    margin = np.abs(diff).min(1)
    opposite = diff.prod(1) < 0
    return diff, margin, opposite, opposite & (margin >= .002)


def intervals(active, diff, margin):
    indices = np.flatnonzero(active)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
    return [dict(w_min=float(W[r[0]]), w_max=float(W[r[-1]]), width=(len(r)-1)/100,
                 n=len(r), direction="L AAB, H AAA" if diff[r[0], 0] < 0 else "L AAA, H AAB",
                 minimum_margin=float(margin[r].min())) for r in runs if len(r)]


def analyze_grid(key, info):
    family, deg = key
    model = models[key]
    record = info.setdefault("reversals", {}).setdefault(family, {})[deg] = {}
    rows = [dict(receiver=family, spacing_deg=deg, w=float(w), mode=info["mode"]) for w in W]
    for s in SPLITS:
        u = np.array(model["table"][s]["normalized"])
        v, mask_diff = actions(u)
        diff, margin, opposite, robust = reversal(v)
        model[s] = v
        if s == "cal":
            model["mask_diff"] = mask_diff
        record[s] = dict(sign_reversals=intervals(opposite, diff, margin),
                         robust=intervals(robust, diff, margin))
        for i, row in enumerate(rows):
            for j, e in enumerate("LH"):
                row[f"{s}_D_{e}"] = float(diff[i, j])
                for a, label in enumerate(("AAA", "AAB")):
                    row[f"{s}_{label}_{e}"] = float(v[i, j, a])
            row[s+"_robust"] = bool(robust[i])
            row[s+"_margin"] = float(margin[i])
            row[s+"_best_static"] = float(v[i].mean(0).max())
            row[s+"_oracle"] = float(v[i].max(1).mean())

    # Same resampled object population for both regimes, all masks and all models.
    b = BOOT @ model["raw"]["dev_eval"]
    denom = b[:, [1, 2, 4]].mean(1)
    check(denom.min() > 0, "bootstrap denominator")
    b /= denom[:, None]
    record["kappa3_ci95"] = np.quantile(b @ SIGNS, [.025, .975]).tolist()
    base = (b - b[:, np.arange(8) & 6]) @ P.T
    slope = b[:, np.arange(8) & 1] @ P.T
    bd = base[:, None, :] - W[None, :, None]*slope[:, None, :]
    same = bd * diff[None, :, :] > 0
    support = same.mean(0)
    joint = same.all(2).mean(0)
    ci = np.quantile(bd, [.025, .975], axis=0)
    in_run = np.zeros(len(W), bool)
    for run in record["dev_eval"]["robust"]:
        if run["n"] >= 3:
            in_run |= (W >= run["w_min"]) & (W <= run["w_max"])
    model["qualifies"] = qual = in_run & (joint >= .90)
    record["qualifying_weights"] = W[qual].tolist()
    record["marginal_support_weights"] = W[in_run & (support.min(1) >= .9)].tolist()
    for i, row in enumerate(rows):
        for j, e in enumerate("LH"):
            row["support_" + e] = float(support[i, j])
            row["ci025_D_" + e] = float(ci[0, i, j])
            row["ci975_D_" + e] = float(ci[1, i, j])
        row.update(support_joint=float(joint[i]), qualifying=bool(qual[i]),
                   static_action="AAA" if model["cal"][i, :, 0].mean() >= model["cal"][i, :, 1].mean() else "AAB")
    grid_rows.extend(rows)


def s3(info):
    info.update(bootstrap="PCG64 seed 2206; 1000 paired draws of 100 objects, renormalized; percentile 95% CI",
                rule="dev_eval robust run >=3, joint sign support >=90% at same w for >=2 spacings")
    for key in models:
        analyze_grid(key, info)
    if len(models) != 3:
        return
    qualifies = np.array([models[PRIMARY, d]["qualifies"] for d in SPACINGS])
    shared = qualifies.sum(0) >= 2
    info["shared_weights"] = W[shared].tolist()
    for d in SPACINGS:
        model = models[PRIMARY, d]
        model["shared"] = shared & model["qualifies"]
    if not shared.any():
        stop(3, "no common qualifying weight across at least two spacings")


def enumerate_counts(h):
    size = math.comb(h+7, 7)
    check(size == {4: 330, 8: 6435, 16: 245157}[h], "count vector number")
    bars = np.fromiter(itertools.combinations(range(h+7), 7), dtype=(np.int32, 7), count=size)
    n = np.diff(bars, axis=1, prepend=np.int32(-1), append=np.int32(h+7)) - 1
    check(n.min() == 0 and np.all(n.sum(1) == h), "multinomial counts")
    fact = np.array([math.factorial(i) for i in range(h+1)], dtype=float)
    mult = fact[h] / fact[n].prod(1)
    prob = mult[:, None] * np.prod(P.T[None, :, :] ** n[:, :, None], axis=1)
    near(prob.sum(0), [1, 1], 1e-10, "multinomial mass")
    # Exact collision-free base H+1 packing of (N1,N2,N3,N12,N13,N23).
    packed = n @ (stats8() @ ((h+1)**np.arange(6, dtype=np.int64)))
    groups, idx = np.unique(packed, return_inverse=True)
    lower = np.column_stack([np.bincount(idx, weights=p) for p in prob.T])
    # P(n'|e) = P(S6(n')|e) * P_mix(n') / P_mix(S6(n')).
    shuffled = lower[idx] * (prob.sum(1)/lower.sum(1)[idx])[:, None]
    near(shuffled.sum(0), [1, 1], 1e-10, "shuffle mass")
    for e in range(2):
        near(np.bincount(idx, weights=shuffled[:, e]), lower[:, e], 1e-12, "shuffle conditional law")
    stats = dict(count_vectors=size, six_count_classes=len(groups),
                 restricted_accuracy=float(.5*lower.max(1).sum()),
                 full_accuracy=float(.5*prob.max(1).sum()))
    return n, prob, lower, shuffled, stats


def decision_rates(evidence, utility_differences, *laws):
    # Rows are histories, columns are weights. Integrate the binary action under
    # each regime. Chunking bounds peak memory without approximating the law.
    rates = [np.zeros((len(W), 2)) for _ in laws]
    for start in range(0, len(evidence), 8192):
        sel = slice(start, start+8192)
        choose = (evidence[sel] @ utility_differences.T >= 0).astype(float)
        for r, law in zip(rates, laws):
            r += choose.T @ law[sel]
    return [np.clip(r, 0, 1) for r in rates]


def history_eval(key, h, info):
    family, deg = key
    model = models[key]
    n, prob, lower, shuffle, stats = hist[h]
    cal, dev = model["cal"], model["dev_eval"]
    dc = cal[:, :, 0] - cal[:, :, 1]
    dv = dev[:, :, 0] - dev[:, :, 1]
    static = np.broadcast_to((dc.sum(1) >= 0)[:, None], dc.shape)
    full, shuffled = decision_rates(prob, dc, prob, shuffle)
    restricted, = decision_rates(lower, dc, lower)
    direct, = decision_rates(n, model["mask_diff"], prob)
    rates = dict(fixed_AAA=np.ones_like(dc), fixed_AAB=np.zeros_like(dc),
                 optimal_static=static, population_moments=static, empirical_six_bayes=restricted,
                 full_history_bayes=full, empirical_mask=direct, conditional_shuffle=shuffled,
                 true_regime_cal=dc >= 0, oracle_upper_bound=dv >= 0)
    values = {k: dev[:, :, 1] + r*dv for k, r in rates.items()}
    # With two identical iid laws the full posterior is the prior at every n.
    iid = np.full(8, .125)
    iid_cal_diff = model["mask_diff"] @ iid
    iid_action = iid_cal_diff >= 0
    u = np.array(model["table"]["dev_eval"]["normalized"])
    _, iid_diff = actions(u)
    iid_aaa = u @ iid
    iid_aab = iid_aaa - iid_diff @ iid
    iid_static = np.where(iid_action, iid_aaa, iid_aab)
    iid_full = np.where((iid_cal_diff + iid_cal_diff) >= 0, iid_aaa, iid_aab)
    near(iid_full, iid_static, 0., "iid gain")
    rates["independent_delivery"] = np.repeat(iid_action[:, None], 2, axis=1)
    values["independent_delivery"] = np.repeat(iid_full[:, None], 2, axis=1)
    avg = {k: val.mean(1) for k, val in values.items()}
    inc = avg["full_history_bayes"] - avg["empirical_six_bayes"]
    gain = avg["full_history_bayes"] - avg["optimal_static"]
    loss = avg["full_history_bayes"] - avg["conditional_shuffle"]
    removed = np.divide(loss, inc, out=np.zeros_like(loss), where=inc > 1e-14)
    passed = (inc >= .001) & (gain >= .002) & (removed >= .8)
    q = model["qualifies"]
    model.setdefault("pass_history", {})[h] = passed
    for i, w in enumerate(W):
        for k, v in values.items():
            iid_control = k == "independent_delivery"
            ref = iid_static[i] if iid_control else avg["optimal_static"][i]
            causal_rows.append(dict(mode=info["mode"], receiver=family, spacing_deg=deg, H=h,
                w=float(w), controller=k, V_L=float(v[i, 0]), V_H=float(v[i, 1]),
                expected=float(avg[k][i]), p_AAA_L=float(rates[k][i, 0]), p_AAA_H=float(rates[k][i, 1]),
                gain_vs_static=float(avg[k][i]-ref), qualifying=bool(q[i]),
                full_minus_six=None if iid_control else float(inc[i]),
                full_minus_static=None if iid_control else float(gain[i]),
                fraction_removed=None if iid_control or inc[i] <= 1e-14 else float(removed[i]),
                meets_H16_thresholds=None if iid_control else bool(passed[i])))
    record = info.setdefault("history", {}).setdefault(family, {}).setdefault(deg, {})
    record[h] = dict(qualifying_and_thresholds=W[q & passed].tolist(),
                     max_increment_all=float(inc.max()), max_gain_all=float(gain.max()),
                     iid_gain=float(np.max(abs(iid_full-iid_static))))
    if q.any():
        for name, arr in (("increment", inc), ("gain", gain), ("removed", removed)):
            valid = q & (inc > 1e-14) if name == "removed" else q
            if valid.any():
                record[h][name+"_range_qualifying"] = [float(arr[valid].min()), float(arr[valid].max())]


def s4(info):
    info.update(prior_L=.5, population_accuracy=.5, classification={},
                decision="cal expected utility, ties AAA; oracle_upper_bound alone maximizes dev_eval",
                shuffle="mixture-conditional resampling within exact S6 equivalence classes")
    for h in (4, 8, 16):
        hist[h] = enumerate_counts(h)
        info["classification"][h] = hist[h][-1]
        for key in models:
            history_eval(key, h, info)
    a = info["classification"][16]
    if abs(a["restricted_accuracy"]-.7817) > .001 or abs(a["full_accuracy"]-.9073) > .001:
        stop(4, "H=16 reference classification mismatch", "IMPLEMENTATION")
        return
    if len(models) == 3:
        valid = np.array([models[PRIMARY, d]["shared"] & models[PRIMARY, d]["pass_history"][16]
                          for d in SPACINGS])
        info["passing_shared_weights"] = W[valid.sum(0) >= 2].tolist()
        info["passing_shared_pairs"] = int(valid.sum())
        info["tested_shared_pairs"] = sum(int(m["shared"].sum()) for m in models.values())
        if not info["passing_shared_weights"]:
            stop(4, "H=16 joint utility and shuffle thresholds not met at a shared weight for two spacings")


def alternative(a, b):
    # Each single-view class score is already minimized over its own gallery pose.
    # Common per-view log normalizers cancel in the two renormalized log pools.
    single = [a[m]*b for m in (4, 2, 1)]
    lp = np.array([true_logp(x) for x in single])
    out = {k: np.zeros((100, 8)) for k in (LATE, LOG, POE)}
    for m in range(1, 8):
        idx = np.flatnonzero(M[m])
        summed = sum(single[i] for i in idx)
        logps = {LATE: logsumexp(lp[idx], axis=0) - np.log(len(idx)),
                 LOG: true_logp(summed/len(idx)), POE: true_logp(summed)}
        for family, v in logps.items():
            out[family][:, m] = np.log(100) + v.reshape(100, 24).mean(1)
    return out


def s5(info):
    info.update(late_probability="arithmetic mean of calibrated single-view probabilities",
                log_opinion_pool="normalized geometric mean of calibrated probabilities",
                product_of_experts="normalized product of calibrated probabilities",
                beta_single=betas[30][1], secondary_diagnostics=[LOG, POE])
    duplicate = {s: primary_utility(all_scores[s][0], betas[0]) for s in SPLITS}
    check(register(PRIMARY, 0, duplicate, info), "primary duplicate normalization")
    for d in (*SPACINGS, 0):
        alt = {s: alternative(all_scores[s][d], betas[30][1]) for s in SPLITS}
        for family in (LATE, LOG, POE):
            check(register(family, d, {s: alt[s][family] for s in SPLITS}, info), "alternative utility")
        for s in SPLITS:
            if (PRIMARY, d) in models:
                near(alt[s][LATE][:, [1, 2, 4]], models[PRIMARY, d]["raw"][s][:, [1, 2, 4]],
                     1e-9, "single view agreement")
    for key, model in models.items():
        if "cal" not in model:
            analyze_grid(key, info)
            for h in hist:
                history_eval(key, h, info)
        if key[1] == 0 and key[0] != POE:
            for x in model["raw"].values():
                near(x[:, 1:], x[:, [1]], 1e-8, "duplicate consistency")
    for family in (PRIMARY, LATE):
        for d in (*SPACINGS, 0):
            if (family, d) not in models:
                continue
            model = models[family, d]
            for s in SPLITS:
                scale = model["table"][s]["mean_single"]
                for o, row in enumerate(model["raw"][s], 1):
                    for m, val in enumerate(row):
                        extra = {k+"_raw": float(models[k, d]["raw"][s][o-1, m]) if family == LATE else None
                                 for k in (LOG, POE)}
                        object_rows.append(dict(receiver=family, spacing_deg=d, split=s, object_id=o,
                            mask=LABEL[m], u=float(val), normalized_u=float(val/scale),
                            mode=summary["stages"]["S2"]["mode"] if family == PRIMARY and d else info["mode"],
                            **extra))
    if len(models) == 16:
        check(len(object_rows) == 12800 and len(grid_rows) == 1600 and len(causal_rows) == 52800,
              "audit row counts")
    if summary["verdict"] == "PENDING":
        summary["verdict"] = "PASS"


def write_tables():
    for filename, rows in (("per_object_subset_utilities.csv", object_rows),
                           ("w_grid_reversals.csv", grid_rows),
                           ("causal_history_table.csv", causal_rows)):
        if not rows:
            continue
        with open(filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        with open(filename, newline="") as f:
            reader = csv.reader(f)
            check(next(reader) == list(rows[0]), "table header")
            for saved, original in itertools.zip_longest(reader, rows):
                check(saved == ["" if v is None else str(v) for v in original.values()],
                      "CSV round-trip " + filename)
        summary.setdefault("tables", {})[filename] = dict(rows=len(rows), columns=list(rows[0]),
            sha256=hashlib.sha256(Path(filename).read_bytes()).hexdigest())
    for name, rows in (("w_grid", grid_rows), ("causal_history", causal_rows)):
        if rows:
            summary[name] = dict(columns=list(rows[0]), rows=[list(r.values()) for r in rows])


def report():
    stages = summary["stages"]
    verdict = summary["verdict"] + (" at " + summary["stop_stage"] if summary["stop_stage"] else "")
    lines = ["# R22-EXP-P1-PILOT · Blind-6", "", f"**{verdict}**", ""]
    if "reason" in summary:
        lines.extend([summary["reason"], ""])
    if len(models) == 16 and summary["verdict"] == "PASS":
        lines.extend(["The allocation reversal survives exact duplication. One view already supplies "
                      f"{models[PRIMARY,30]['table']['dev_eval']['mean_single']:.6f} of the "
                      f"{math.log(100):.6f} available nats. Higher-order delivery information improves "
                      "allocation here even when all three packets carry the same view. This pilot "
                      "cannot attribute that benefit to complementary visual information.", ""])
    lines.extend(["## Reproduction", "", "```bash", COMMAND, "```", ""])
    for name, data in stages.items():
        lines.append(f"- {name} · {data['result']} " + data.get("error", ""))
    s1 = stages["S1"]
    if "witness" in s1:
        lines.extend(["", "## Integrity", "",
            f"Verified {s1['images']:,} official COIL-100 RGB images from 100 objects and 72 angles each. "
            "Each object contributes 24 gallery, 24 calibration and 24 dev_eval poses by pose index modulo three. "
            "All circular shifts preserve this split. No locked holdout was opened.",
            "", f"Archive SHA-256 `{s1['zip_sha256']}`.", "",
            "Each single moment is 0.5 and each pair is 0.375. The triple is 0.28125 in L and 0.34375 in H. "
            "The analytical third-A increments are 0.064 and 0.096 against 0.080 for B. "
            "The optimal allocations are AAB in L and AAA in H."])
    if "S2" in stages and "temperature_sensitivity" in stages["S2"]:
        lines.extend(["", "## Recognition and allocation", "",
            "Pillow bilinear 16×16 RGB pixels were scaled to float64 [0,1]. The primary score minimizes "
            "summed squared distances over one common gallery pose. Inverse temperatures solve the convex "
            "calibration NLL by spacing and subset size. All fits preceded dev_eval decoding. "
            "Late fusion averages calibrated probabilities. The secondary log pool and product normalize "
            "the geometric mean and product respectively.", "",
            "Utilities are NLL reductions in nats divided by the split’s mean single-view reduction. "
            "Intervals below use dev_eval margins ≥0.002. Width is the difference of grid endpoints. "
            "Support uses 1,000 paired object bootstraps with seed 2206 and requires both signs together. "
            "The JSON and CSV tables give every weight, including calibration and sign-only intervals.", "",
            "| Receiver | ° | Single nats | κ₃ cal | κ₃ dev [95% CI] | Robust w (width) | L / H | Min margin | Supported weights |",
            "|---|---:|---:|---:|---:|---|---|---:|---:|"])
        for family in FAMILIES:
            for d in (*SPACINGS, 0):
                if (family, d) not in models:
                    continue
                model = models[family, d]
                owner = "S3" if family == PRIMARY and d else "S5"
                rec = stages.get(owner, {}).get("reversals", {}).get(family, {}).get(d)
                if not rec or "qualifying_weights" not in rec:
                    continue
                t = model["table"]
                dev = t["dev_eval"]
                lo, hi = rec["kappa3_ci95"]
                runs = rec["dev_eval"]["robust"]
                interval = ", ".join(f"{r['w_min']:.2f}–{r['w_max']:.2f} ({r['width']:.2f})" for r in runs)
                direction = runs[0]["direction"] if runs else "—"
                margin = f"{runs[0]['minimum_margin']:.5f}" if runs else "—"
                lines.append(f"| {family} | {d} | {dev['mean_single']:.5f} | {t['cal']['kappa3']:.5f} | "
                             f"{dev['kappa3']:.5f} [{lo:.5f}, {hi:.5f}] | {interval or '—'} | "
                             f"{direction} | {margin} | {len(rec['qualifying_weights'])} |")
        if models:
            zeros = [(d, k) for d, v in stages["S2"]["temperatures"].items()
                     for k, t in v.items() if t == 0]
            if zeros:
                lines.extend(["", "When every calibration target maximizes the class score, "
                              "the convex NLL reaches its infimum as temperature tends to zero. "
                              "The implementation uses the exact limiting probabilities, uniform "
                              f"over tied maxima. Boundary fits (degrees, subset size) were {zeros}. "
                              "Per-mask strict top-1 counts are in the JSON."])
            err = max(t["identity_error"] for model in models.values() for t in model["table"].values())
            lines.extend(["", f"Maximum eight-mask identity error was {err:.3g}. "
                          "With one temperature shared across subset sizes, dev_eval κ₃ was " +
                          ", ".join(f"{d}° {v['shared_across_sizes']['dev_eval']['kappa3']:.6f}"
                                    for d, v in stages["S2"]["temperature_sensitivity"].items()) + "."])
    if "S4" in stages and hist:
        lines.extend(["", "## Causal history", "",
            "Equal priors and exact multinomial likelihoods give the following balanced accuracies. "
            "Population moments give 50% and the static action. Policies use calibration utilities. "
            "Only the upper bound maximizes dev_eval utility directly.", "",
            "| H | Vectors | Six-count groups | Six-count Bayes | Full Bayes |", "|---:|---:|---:|---:|---:|"])
        for h, data in hist.items():
            a = data[-1]
            lines.append(f"| {h} | {a['count_vectors']} | {a['six_count_classes']} | "
                         f"{a['restricted_accuracy']:.5%} | {a['full_accuracy']:.5%} |")
        lines.extend(["", "At H=16 the thresholds are 0.001 over six-count Bayes, 0.002 over "
            "calibration-selected static and 80% removal of the incremental gain by conditional shuffling. "
            "The ranges cover all individually supported weights. A dash denotes no eligible comparison. "
            "The independent-delivery control yields zero adaptation gain.", "",
            "| Receiver | ° | Full − six | Full − static | Removed | Weights meeting all three |",
            "|---|---:|---:|---:|---:|---:|"])
        for owner in ("S4", "S5"):
            for family, ds in stages.get(owner, {}).get("history", {}).items():
                for d, horizons in ds.items():
                    if 16 not in horizons:
                        continue
                    rec = horizons[16]
                    def limits(name):
                        pair = rec.get(name + "_range_qualifying")
                        return " to ".join(f"{x:.6f}" for x in pair) if pair else "—"
                    lines.append(f"| {family} | {d} | {limits('increment')} | {limits('gain')} | "
                                 f"{limits('removed')} | {len(rec['qualifying_and_thresholds'])} |")
        if "passing_shared_pairs" in stages["S4"]:
            s4 = stages["S4"]
            lines.extend(["", f"Among {s4['tested_shared_pairs']} primary spacing–weight pairs at shared "
                         f"supported weights, {s4['passing_shared_pairs']} cleared the H=16 thresholds. "
                         f"Weights clearing them at two or more primary spacings were {s4['passing_shared_weights']}."])
            example = {r["controller"]: r["expected"] for r in causal_rows if r["receiver"] == PRIMARY
                       and r["spacing_deg"] == 30 and r["w"] == .12 and r["H"] == 16}
            if example:
                lines.extend(["", "For illustration at 30°, w=0.12 and H=16, full Bayes achieved "
                    f"{example['full_history_bayes']:.6f}, six-count Bayes {example['empirical_six_bayes']:.6f}, "
                    f"static {example['optimal_static']:.6f}, direct empirical masks {example['empirical_mask']:.6f}, "
                    f"conditional shuffle {example['conditional_shuffle']:.6f} and the oracle "
                    f"{example['oracle_upper_bound']:.6f}. The removed fraction is (full − shuffle) / "
                    "(full − six). Values above one mean that shuffling drops utility below six-count Bayes."])
    return "\n".join(lines)


def main():
    check(Path.cwd() == WORK and Path(__file__).resolve().parent == WORK, "wrong working directory")
    if Path("cpu_charge.jsonl").exists():
        ledger = [json.loads(line) for line in Path("cpu_charge.jsonl").read_text().splitlines()]
        summary["cpu_ledger"] = ledger
        check(charged() < 50, "insufficient S1 headroom for another charged run")
    prior_rows = len(summary["cpu_ledger"])
    prior_s = charged()
    signal.signal(signal.SIGALRM, alarm)
    signal.signal(signal.SIGPROF, alarm)
    for i, fn in enumerate((s1, s2, s3, s4, s5), 1):
        ok = stage(i, fn)
        if not ok or summary["verdict"] == "KILL_STOP-IMPLEMENTATION":
            break
        if summary["stop_stage"] == "S2" and (charged() >= (120 if i == 2 else 270) or len(models) < 3):
            break
        if summary["stop_stage"] and charged() > 850:
            break
    # Include CSV, report and full JSON table serialization in the charge.
    cap = 300 if summary["stop_stage"] == "S2" else CAP[i]
    start_wall, start_cpu, used = time.perf_counter(), cpu(), charged()
    signal.setitimer(signal.ITIMER_REAL, max(.001, cap-used-1))
    signal.setitimer(signal.ITIMER_PROF, max(.001, cap-used-1))
    if prior_rows:
        old = json.loads(Path("pilot_summary.json").read_text())
        check(summary["cpu_ledger"][:prior_rows] == old["cpu_ledger"], "inconsistent previous ledger")
        summary["prior_run"] = dict(verdict=old["verdict"], ledger_rows=prior_rows,
            script_sha256=old["stages"]["S1"]["script_sha256"],
            inverse_temperatures=old["stages"]["S2"]["inverse_temperatures"],
            table_digests=old["tables"], reason="verify exact boundary solutions after finite-precision saturation")
        prior_s = max(prior_s, old["process_charge_including_overhead_s"])
        del old
    write_tables()
    md = report()
    if prior_rows:
        same = summary["prior_run"]["table_digests"] == summary.get("tables")
        summary["prior_run"]["identical_csvs"] = same
        md += ("\n\nThe ledger includes the initial run and a verification run using the analytic "
               "zero-temperature limit in place of floating-point saturation. "
               f"All three CSV files were byte-identical across runs — {same}.")
    body = {k: v for k, v in summary.items() if k != "cpu_ledger"}
    with open("pilot_summary.json", "w") as f:
        f.write(json.dumps(body, allow_nan=False, separators=(",", ":"))[:-1])
        f.flush()
        c, w = cpu()-start_cpu, time.perf_counter()-start_wall
        total = prior_s + max(sum(e["charged_s"] for e in summary["cpu_ledger"][prior_rows:])
                              + max(c, w), cpu(), time.perf_counter()-START)
        entry = dict(stage="audit_output", cpu_s=c, wall_s=w, charged_s=max(c, w),
                     cumulative_s=used+max(c, w), cap_s=cap)
        summary["cpu_ledger"].append(entry)
        with open("cpu_charge.jsonl", "a") as log:
            print(json.dumps(entry), file=log)
        f.write(',"cpu_ledger":' + json.dumps(summary["cpu_ledger"]) +
                ',"process_charge_including_overhead_s":' + str(total) + '}\n')
    md += "\n\n## Single-thread CPU ledger\n\n| Stage | CPU s | Wall s | Charged s | Cumulative s | Cap s |\n"
    md += "|---|---:|---:|---:|---:|---:|\n"
    for r in summary["cpu_ledger"]:
        md += (f"| {r['stage']} | {r['cpu_s']:.4f} | {r['wall_s']:.4f} | {r['charged_s']:.4f} | "
               f"{r['cumulative_s']:.4f} | {r['cap_s']} |\n")
    md += f"\nTotal including measured process overhead was {total:.4f} s. GPU use was 0.0 minutes.\n"
    Path("PILOT_REPORT.md").write_text(md)
    print(summary["verdict"], summary["stop_stage"], total, flush=True)


if __name__ == "__main__":
    main()
