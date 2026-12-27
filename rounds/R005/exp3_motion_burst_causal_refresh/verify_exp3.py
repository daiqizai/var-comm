"""Independent raw-log reduction and protocol replay. No dataset access."""
import argparse
import json
from pathlib import Path
from protocol import D, DIGEST, HERE, FMT, FILTERS, H, P, LS, np, decode, encode, parse_request
from experiment import simulate, strata
from calibration import CAL, METHODS, T, K

E_MAX = 0.
CHECKED = 0


def check(a, b, key):
    global E_MAX, CHECKED
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise AssertionError((key, a.shape, b.shape))
    if a.dtype.kind in "USb" or b.dtype.kind in "USb":
        assert np.array_equal(a, b), key
        return
    e = float(np.max(np.abs(a.astype(float)-b.astype(float))))
    CHECKED += a.size
    E_MAX = max(e, E_MAX)
    if not e < 1e-12:
        raise AssertionError((key, e))


def full_law():
    # Direct joint probabilities for all 4096 paths. 1=good.
    bits = ((np.arange(2**H)[:, None] >> np.arange(H)) & 1).astype(bool)
    prob = np.where(bits[:, 0], .8, .2)[None, :]*np.ones((len(LS), 1))
    for j in range(1, H):
        pg = np.where(bits[:, j-1], 1-.25/LS[:, None], 1/LS[:, None])
        prob *= np.where(bits[:, j], pg, 1-pg)
    check(prob.sum(1), np.ones(len(LS)), "path mass")
    check(prob @ (~bits).astype(float), np.full((len(LS), H), .2), "marginals")
    paths, survival = [], np.zeros((len(LS), H))
    for phase in (1, 2):
        use = np.arange(phase, H, 2)
        index = bits[:, use] @ (2**np.arange(5, 5-len(use), -1))
        w = np.zeros((2, len(LS), 64))
        for i in range(len(LS)):
            for g in (0, 1):
                w[g, i] = np.bincount(index, prob[i]*(bits[:, 0] == g), minlength=64)/2
        if len(use) == 5:
            w[..., 1::2] = 0.
        paths.append(w)
        for h in range(H):
            mask = bits[:, 0] & ~bits[:, use[use <= h]].any(1)
            survival[:, h] += (prob @ mask.astype(float))/2
    return paths, survival


def reduce_primary(d, paths, survival):
    n = len(d["A"])
    costs = np.zeros((2, 5, 3, 4, n))
    kf_gain = np.zeros((2, 5, 3))
    for i in (0, 1):
        for phase, w in enumerate(paths):
            x = d["loss"][:, :, i, phase]
            for choice in (0, 1):
                costs[choice] += np.einsum("lb,mrnb->lmrn", w[0], x[..., 0, :])
                costs[choice] += np.einsum("lb,mrnb->lmrn", w[1], x[..., int(i == choice), :])
            q = d["ca_trace"][:, i, phase]
            kf_gain[i] += w[1] @ (q[:, 0]-q[:, 1]).T
    learn = np.einsum("lt,mrnit->ilmrn", survival, d["growth"])
    decision = learn[1] > learn[0]
    shuffled = np.empty_like(decision)
    for j, shift in enumerate(d["shift"]):
        assert 1 <= shift <= 4
        shuffled[..., j] = np.roll(decision[..., j], -shift, axis=0)
    e = (d["err"][:, :, 0]-d["err"][:, :, 1]).T
    a = d["acc"][:, 0]-d["acc"][:, 1]
    picks = [d["A"], 1-d["A"], e < 0, np.zeros(n),
             *[e+w*a < 0 for w in D["fixed_acceleration_weights"]],
             (kf_gain[1] > kf_gain[0])[:, :, None, None], shuffled, decision]
    risks, rates = [], []
    for pick in picks:
        choice = np.broadcast_to(pick, costs.shape[1:])
        risks.append(np.where(choice, costs[1], costs[0]).mean(-1))
        rates.append((choice == d["A"]).mean(-1))
    return np.stack(risks), np.stack(rates)


def rerun(y, mask, c, ca=True):
    """Direct chronological refiltering, optionally with one past observation restored."""
    scale = c["scale"]
    f = np.array([[1, 1, .5*ca], [0, 1, ca], [0, 0, ca]], float)
    g = np.array([1/6, .5, 1]) if ca else np.array([.5, 1, 0])
    q = np.outer(g, g)*(c["ca_sd" if ca else "cv_sd"]/scale)**2
    p0 = np.diag(np.array([c["sigma"], c["speed_sd"], c["cv_sd"]])**2)/scale**2
    r = p0[0, 0]+np.mean([(4/(2**b-1))**2/12 for b in
                          ([32, 32] if y.shape[-1] == 2 else [21, 21, 22])])
    n = len(mask)
    p = np.tile(p0.astype(np.longdouble), (n, 1, 1))
    x = np.zeros((n, 3, y.shape[-1]), dtype=np.longdouble)
    first = mask.argmax(1)
    for t in range(T+1):
        x = f @ x
        p = f @ p @ f.T+q
        sel = mask[:, t] & (t > first)
        gain = p[sel, :, 0]/(p[sel, :1, 0]+r)
        x[sel] += gain[..., None]*(y[sel, t]-x[sel, 0])[:, None]
        p[sel] -= gain[..., None]*p[sel, :1]
        init = first == t
        p[init] = p0
        x[init, 0] = y[init, t]
    return x, p


def verify_cal(d, c):
    good = d["cal_mask"]
    n = len(good)
    rows = np.arange(n)
    B = T-1-np.max(np.where(good[:, :T], np.arange(T), -1), 1)
    assert good[:, T].all() and (B >= 6).all() and (B < T).all()
    check(B, d["cal_B"], "burst")
    h = np.arange(1., K+1)
    f = np.column_stack([np.ones(K), h, h*h/2])
    errors, lag = [], []
    for i, mult in enumerate(CAL["sigma_multipliers"]):
        cfg = dict(c, sigma=c["sigma"]*mult)
        y = d["cal_truth"][:, :T+1]+d["cal_e"]*(cfg["sigma"]/c["scale"])
        wire = d["cal_frames"][i]
        check(wire, encode(y, None, 0, np.arange(T+1), 0, cfg), "recovery wire")
        p = decode(wire, cfg)[3]
        state, cov = rerun(p, good, cfg)
        check(state, d["cal_ca"][i], "CA")
        s = np.arange(1, T)
        q = h[None]/s[:, None]
        var = (cfg["sigma"]/c["scale"])**2+np.mean([(4/(2**b-1))**2/12 for b in
                        ([32, 32] if y.shape[-1] == 2 else [21, 21, 22])])
        risk = (var*(1+2*q+2*q*q)).sum(1)+np.mean(d["cal_ca"][i, :, 2]**2, 1)[:, None]*(
                ((s[:, None]+h)**2*h**2/4).sum(1))
        check(risk, d["cal_risk"][i], "two point")
        # A separate chronological KF for every feasible lag, without RTS recursions.
        allowed = s <= B[:, None]
        row, j = np.where(allowed)
        mask = good[row].copy()
        mask[np.arange(len(row)), T-s[j]] = True
        xx, pp = rerun(p[row], mask, cfg)
        drop = np.full(allowed.shape, -np.inf)
        drop[row, j] = np.einsum("nii->n", f @ (cov[row]-pp) @ f.T)
        check(drop[allowed], d["cal_drop"][i][allowed], "RTS trace")
        expected = np.stack([np.ones(n, int), np.where(allowed, risk, np.inf).argmin(1)+1,
                             drop.argmax(1)+1])
        seq, back = parse_request(d["cal_req"][i])
        check(seq, np.full((3, n), T), "request time")
        check(back, expected, "requested lag")
        check(back, d["cal_lag"][i], "logged lag")
        lag.append(back.mean(1))
        reply = d["cal_reply"][i]
        check(reply[:3], wire[rows, T-back], "reply")
        sender, _ = rerun(y, np.ones_like(good), cfg, False)
        check(sender, d["cal_sender"][i], "reset state")
        check(encode(sender[:, 0], sender[:, 1], 2, T, 0, cfg), reply[3], "reset bytes")
        *_, pos, vel = decode(reply[3], cfg)
        now = p[:, -1:]
        forecasts = [now+h[:, None]*(now-p[rows, T-b][:, None])/b[:, None, None]
                     for b in back[:2]]
        forecasts.extend([f @ xx[s[j] == back[2, row]], pos[:, None]+h[:, None]*vel[:, None]])
        pred = np.stack(forecasts)
        check(pred, d["cal_pred"][i], "forecast")
        errors.append(np.mean((pred-d["cal_truth"][:, T+1:])**2, axis=(1, 2, 3))*K)
    return np.stack(errors), np.stack(lag), B.mean()


def compare_stats(summary, name, r, rates, calibration):
    mean = r.mean(0)
    p = rates.mean(0)
    check(mean, summary["grid_R"], "all R")
    check(p, summary["grid_p_A"], "all pA")
    def winner(indices):
        return min(((i, m, k) for i in indices for m in range(3) for k in range(4)),
                   key=lambda z: mean[z[0], -1, z[1], z[2]])
    def config(obj, index):
        i, m, k = index
        assert (obj["policy"], obj["format"], obj["receiver"]) == (labels[i], FMT[m], FILTERS[k])
        check(obj["R"], mean[i, :, m, k], "configuration")
        check(obj["p_A"], p[i, :, m, k], "preference")
        return r[:, i, :, m, k]
    labels = ["Force_A", "Force_B", "Fixed_MaxCurrentError", "Fixed_MaxAoI",
              *["w="+str(x) for x in D["fixed_acceleration_weights"]],
              "Adaptive_KnownGE_KalmanScheduler", "Adaptive_ShuffledL_Control",
              "Adaptive_LearnedHorizon_Scheduler"]
    first = len(labels)-3
    fixed = winner(range(2, first))
    af = winner([first+2])
    f = config(summary["best_fixed"], fixed)
    sched = summary["schedulers"]
    config(sched[labels[2]], winner([2]))
    config(sched[labels[3]], winner([3]))
    config(sched["Fixed_VelocityWeighted_Tuned"], winner(range(4, first)))
    classic = config(sched[labels[-3]], winner([first]))
    config(sched[labels[-2]], (first+1, *af[1:]))
    a = config(sched[labels[-1]], af)
    delta = r[:, 0, :, fixed[1], fixed[2]]-r[:, 1, :, fixed[1], fixed[2]]
    n = len(r)
    draws = np.random.default_rng(D["seed"]+n).integers(n, size=(10000, n))
    weight = np.vstack([np.ones(n), np.array([np.bincount(x, minlength=n) for x in draws])])/n
    values = {"delta": weight @ delta, "G3": 1-(weight @ a)/(weight @ f),
              "residual_vs_known": 1-(weight @ a)/(weight @ classic),
              "R_known_minus_learned": weight @ (classic-a)}
    for label, z in values.items():
        for j, L in enumerate(D["L"]):
            item = summary["stats"][str(L)][label]
            ci = np.percentile(z[1:, j], [2.5, 97.5, 1.25])
            check([item["point"], *item["ci95"], item["lcb9875"]], [z[0, j], *ci], label)
    rev = bool(values["delta"][0, 0] < 0 < values["delta"][0, -1])
    assert summary["reversal"] == rev
    assert summary["passes_gate"] == (rev and np.percentile(values["G3"][1:, -1], 1.25) > .05)
    assert summary["residual_at_least_2pct"] == (values["residual_vs_known"][0, -1] >= .02)
    loss, lags, B = [np.mean(x, 0) for x in zip(*calibration)]
    check(B, summary["mean_B"], "B")
    for j, item in enumerate(summary["calibration"]):
        check(item["sigma"], CAL["sigma_multipliers"][j]*D[name]["sigma"], "sigma")
        check([item["R"][k] for k in METHODS], loss[j], "calibration loss")
        check([item["mean_s"][k] for k in METHODS[:3]], lags[j], "lag")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    root = parser.parse_args().raw
    summary = json.loads((HERE/"dev_summary.json").read_text())
    assert summary["design"] == D and summary["screen"] == json.loads((root/"screen.json").read_text())
    assert summary["screen"]["manifest_sha256"] == DIGEST
    assert summary["ledger"] == dict(forward_frame_B=12, control_B=4, payload_B=8, prefix_B=144,
                                      intervention_B=144, primary_feedback_B=0,
                                      calibration_base_B=288, request_B=4, reply_B=12, reset_B=12)
    index = json.loads((root/"index.json").read_text())
    assert [len(set(index[k])) for k in ["UJI", "CULM"]] == [30, 6]
    paths, survival = full_law()
    for name, ids in index.items():
        c = D[name]
        primary, cal = [], []
        pairs = eligible = 0
        for uid in ids:
            assert uid.isalnum()
            with np.load(root/(uid+".npz"), allow_pickle=False) as f:
                d = dict(f)
            pairs += len(d["A"])
            eligible += int(d["eligible"])
            assert np.all(d["ids"][:, 0] != d["ids"][:, 1])
            keep, *items = strata(d["noisy"][:, :, :P+1], c, d["ar"])
            assert keep.all()
            for k, item in zip(["A", "err", "acc", "pilot"], items):
                check(d[k], item, k)
            replay = {k: d[k] for k in ("truth", "noisy", "pilot")}
            simulate(replay, c, d["nl"], d["ar"])
            for k in ("wire", "loss", "ca_trace", "growth"):
                check(d[k], replay[k], k)
            primary.append(reduce_primary(d, paths, survival))
            cal.append(verify_cal(d, c))
        item = summary[name]
        assert (len(ids), pairs, eligible) == (item["units"], item["pairs"], item["eligible"])
        compare_stats(item, name, *map(np.stack, zip(*primary)), cal)
        print(name, len(ids), pairs, flush=True)
    assert summary["decision"] == ("dev_pass" if summary["UJI"]["passes_gate"] else "stop_dev")
    print(f"E_max={E_MAX:.16g} checked={CHECKED} PASS")


if __name__ == "__main__":
    main()
