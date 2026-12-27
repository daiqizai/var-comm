"""Paired event estimators. A draw replicates all events of each sampled speaker."""
import numpy as np

SEED = 20260201
REPS = 2000
ARMS = ("Zero-Fill-KeepAll", "Prefix-Truncate", "Interp-KeepAll", "Interp-DropFine",
        "Killer-Binned-Wiener", "Adaptive-Directional-Gate", "Shuffled-Direction-InBin",
        "Oracle-Waveform-Alpha", "Calibrated-Directional-Gate")


def estimates(d, si, h):
    n = len(d)
    k = (n + 19) // 20
    tail = np.partition(d, n - k, axis=0)[-k:].mean(0, dtype=np.longdouble)
    mean = d.mean(0, dtype=np.longdouble)
    sdr = si.mean(0, dtype=np.longdouble)
    delta = d[:, 3] - d[:, 2]
    result = {arm: {"D_main": m, "worst5": t, "SI_SDR_dB": s}
              for arm, m, t, s in zip(ARMS, mean, tail, sdr)}
    result["diagnostics"] = {
        "H_fraction": h.mean(), "harmful_fraction": (delta < 0).mean(),
        "delta_wave": delta.mean(),
        "delta_wave_H": delta[h].mean() if h.any() else np.nan,
        "harmful_fraction_H": (delta[h] < 0).mean() if h.any() else np.nan,
    }
    for idx in (4, 6):
        result["vs_" + ARMS[idx]] = {
            "mean_reduction_pct": 100 * (mean[idx] - mean[5]) / mean[idx],
            "tail_reduction_pct": 100 * (tail[idx] - tail[5]) / tail[idx],
        }
    gain = mean[4] - mean[5]
    result["diagnostics"]["shuffle_gain_loss_pct"] = (
        100 * (mean[6] - mean[5]) / gain if gain > 0 else np.nan)
    return result


def aggregate(rows, ref, reps=REPS):
    ids = np.array([r["speaker_id"] for r in rows])
    groups = [np.flatnonzero(ids == s) for s in np.unique(ids)]
    data = np.asarray([[r[ref]["arms"][a] for a in ARMS] for r in rows])
    h = np.asarray([r["alpha_dir"] < .5 for r in rows])
    point = estimates(data[:, :, 0], data[:, :, 1], h)
    draws = np.random.default_rng(SEED).integers(len(groups), size=(reps, len(groups)))
    boot = []
    for draw in draws:
        ix = np.concatenate([groups[i] for i in draw])
        boot.append(estimates(data[ix, :, 0], data[ix, :, 1], h[ix]))
    for group, values in point.items():
        for name, val in values.items():
            samples = np.array([b[group][name] for b in boot], dtype=float)
            # No conditional CI based on selecting only successful replicates.
            ci = np.quantile(samples, [.025, .975]).tolist() if np.isfinite(samples).all() else None
            values[name] = {"point": float(val) if np.isfinite(val) else None, "ci95": ci}
    return point


def decision(stats):
    d = stats["diagnostics"]
    h = d["delta_wave_H"]
    w = stats["vs_" + ARMS[4]]
    mean, tail = w["mean_reduction_pct"], w["tail_reduction_pct"]
    lost = d["shuffle_gain_loss_pct"]["point"]
    tests = {
        "harmful_H": h["ci95"] is not None and h["point"] < 0 and h["ci95"][1] < 0,
        "mean_3pct": mean["point"] >= 3 and mean["ci95"][0] > 0,
        "tail_5pct": tail["point"] >= 5 and tail["ci95"][0] > 0,
        "shuffle_loss_gt25pct": lost is not None and lost > 25,
    }
    return {"reference": "full", "tests": tests, "verdict": "PASS" if all(tests.values()) else "REJECT"}
