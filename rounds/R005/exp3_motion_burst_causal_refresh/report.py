"""Per-unit reductions, frozen dev envelope and paired bootstrap."""
import json
from protocol import D, HERE, LS, FMT, FILTERS, np
from calibration import METHODS, CAL, T
from experiment import integrate

W = D["fixed_acceleration_weights"]
FIX = ["Fixed_MaxCurrentError", "Fixed_MaxAoI", "Fixed_VelocityWeighted_Tuned"]
ADAPT = ["Adaptive_KnownGE_KalmanScheduler", "Adaptive_ShuffledL_Control",
         "Adaptive_LearnedHorizon_Scheduler"]
LABELS = ["Force_A", "Force_B", *FIX[:2], *[f"w={w}" for w in W], *ADAPT]
FIRST_ADAPT = 4+len(W)


def unit(raw):
    base, saving, classic, learned = integrate(raw)
    n = len(raw["A"])
    err = raw["err"].transpose(1, 0, 2)
    shuffle = (np.arange(len(LS))[:, None]+raw["shift"]) % len(LS)
    shifted = learned.transpose(0, 3, 1, 2, 4)[shuffle, np.arange(n)].transpose(0, 2, 3, 1, 4)
    actions = [raw["A"], 1-raw["A"], err.argmax(-1), np.zeros(n, int),
               *[(err+w*raw["acc"]).argmax(-1) for w in W],
               classic.argmax(-1)[:, :, None, None], shifted.argmax(-1), learned.argmax(-1)]
    choices = np.stack([np.broadcast_to(a, base.shape) for a in actions])
    risk = base-np.where(choices == 0, saving[..., 0], saving[..., 1])
    pred = raw["cal_pred"]
    loss = ((pred-raw["cal_truth"][:, T+1:])**2).mean(-1).sum(-1)
    return dict(R=risk.mean(-1), choose_A=(choices == raw["A"]).mean(-1),
                cal_R=loss.mean(-1), lag=raw["cal_lag"].mean(-1),
                count=n, eligible=int(raw["eligible"]), B=raw["cal_B"].mean())


def ci(point, dist):
    low, high, bound = np.quantile(dist, [.025, .975, .0125])
    return dict(point=float(point), ci95=[float(low), float(high)], lcb9875=float(bound))


def analyze(units, name):
    r = np.stack([u["R"] for u in units])
    prob = np.mean([u["choose_A"] for u in units], 0)
    mean = r.mean(0)
    def best(lo, hi):
        z = mean[lo:hi, -1]
        i, m, k = np.unravel_index(z.argmin(), z.shape)
        return int(i+lo), int(m), int(k)
    def info(idx):
        i, m, k = idx
        return dict(policy=LABELS[i], format=FMT[m], receiver=FILTERS[k],
                    R=mean[i, :, m, k].tolist(), p_A=prob[i, :, m, k].tolist())
    f = best(2, FIRST_ADAPT)
    a = best(-1+len(LABELS), len(LABELS))
    classic = best(FIRST_ADAPT, FIRST_ADAPT+1)
    chosen = [best(2, 3), best(3, 4), best(4, FIRST_ADAPT), classic,
              (FIRST_ADAPT+1, *a[1:]), a]
    configs = dict(zip(FIX+ADAPT, map(info, chosen)))
    def series(idx):
        i, m, k = idx
        return r[:, i, :, m, k]
    fixed, adaptive, known = map(series, (f, a, classic))
    delta = series((0, *f[1:]))-series((1, *f[1:]))
    size = len(units)
    b = np.random.default_rng(D["seed"]+size).integers(size, size=(D["bootstrap"], size))
    def paired(x, denominator=None):
        if denominator is None:
            return ci(x.mean(), x[b].mean(1))
        return ci(1-x.mean()/denominator.mean(), 1-x[b].mean(1)/denominator[b].mean(1))
    stats = {}
    for i, L in enumerate(D["L"]):
        stats[str(L)] = dict(delta=paired(delta[:, i]), G3=paired(adaptive[:, i], fixed[:, i]),
                             residual_vs_known=paired(adaptive[:, i], known[:, i]),
                             R_known_minus_learned=paired(known[:, i]-adaptive[:, i]))
    reversal = bool(delta[:, 0].mean() < 0 < delta[:, -1].mean())
    target = stats["16"]
    gate = reversal and target["G3"]["lcb9875"] > .05
    residual = target["residual_vs_known"]["point"] >= .02
    cal = np.mean([u["cal_R"] for u in units], 0)
    lag = np.mean([u["lag"] for u in units], 0)
    calibration = []
    for i, mult in enumerate(CAL["sigma_multipliers"]):
        calibration.append(dict(sigma=mult*D[name]["sigma"], R=dict(zip(METHODS, cal[i].tolist())),
                                mean_s=dict(zip(METHODS[:3], lag[i].tolist()))))
    return dict(units=size, pairs=sum(u["count"] for u in units),
                eligible=sum(u["eligible"] for u in units),
                best_fixed=info(f), schedulers=configs, stats=stats,
                reversal=reversal, passes_gate=gate, residual_at_least_2pct=residual,
                calibration=calibration, mean_B=float(np.mean([u["B"] for u in units])),
                grid_R=mean.tolist(), grid_p_A=prob.tolist())


def summarize(root):
    index = json.loads((root/"index.json").read_text())
    result = dict(experiment="R005-EXP3", design=D, screen=json.loads((root/"screen.json").read_text()),
                  axes=dict(grid=["policy", "L", "format", "receiver"], policy=LABELS,
                            format=FMT, receiver=FILTERS),
                  ledger=dict(forward_frame_B=12, control_B=4, payload_B=8, prefix_B=12*D["prefix_frames"],
                              intervention_B=12*D["H"], primary_feedback_B=0,
                              calibration_base_B=(T+1)*12, request_B=4, reply_B=12, reset_B=12))
    for name, ids in index.items():
        units = []
        for uid in ids:
            with np.load(root/(uid+".npz")) as data:
                u = unit(dict(data))
                units.append(u)
        result[name] = analyze(units, name)
    main = result["UJI"]
    result["decision"] = "dev_pass" if main["passes_gate"] else "stop_dev"
    result["attribution"] = ("residual_threshold_met" if main["residual_at_least_2pct"] else
                             "no_exclusive_prior_claim_classical_scheduling_sufficient")
    out = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert len(out.encode()) < 600000
    (HERE/"dev_summary.json").write_text(out+"\n")
