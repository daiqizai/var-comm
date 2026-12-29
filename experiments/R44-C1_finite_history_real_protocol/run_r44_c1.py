#!/usr/bin/env python3
"""
R44-C1: Instance C New Mission Round 2 (Section 3.4) — Finite-History (H=16) Real Protocol,
1D Higher-Order Statistic D = N_1 - N_2, 1-Bit Action Feedback, Non-Stationary Markov
Environment Switching, Feedback Bit Errors & Staleness, Equal-Latency 3-Block Interleaving,
Same-Budget Cooperative Coding (RS(3,1), RS(3,2)), and Complete Explicit Cost Ledger.

Strictly CPU-only, single-threaded, 0.0 GPU-min, 0/18 historical holdouts opened,
ALOI-CONFIRM 100% sealed. Reads ONLY unlocked COIL-100 development outputs from R26-C1.
"""

import os
import sys
import csv
import gzip
import json
import math
import time
import hashlib
import resource
import itertools
from pathlib import Path

START_WALL = time.perf_counter()

THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)
for _t in THREADS:
    os.environ[_t] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np

WT = Path(__file__).resolve().parents[2]
R26_DIR = WT / "experiments/R26-C1_dinov2_s3a_p1fix"
OUT_DIR = WT / "experiments/R44-C1_finite_history_real_protocol"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LEVELS = ("L1", "L2", "L3", "M1")
SEEDS = (2401, 2402, 2403, 2404, 2405)
CAL_MODES = ("fixed_beta1", "subset_beta")
MASK_LABELS = ["".join(map(str, m)) for m in itertools.product((0, 1), repeat=3)]
M = np.array([list(map(int, m)) for m in MASK_LABELS], dtype=np.int64)
WEIGHTS_MASK = M.sum(axis=1)  # 0..3
SIGNS = (-1.0) ** (3 - WEIGHTS_MASK)
STATS8 = np.column_stack([M, M[:, 0] * M[:, 1], M[:, 0] * M[:, 2], M[:, 1] * M[:, 2]])

# Exact Env L & Env H channel laws (32*P_L=(11,1,1,3,1,3,3,9), 32*P_H=(9,3,3,1,3,1,1,11))
P = np.zeros((2, 8), dtype=np.float64)
for _e, _mix in enumerate(
    (((0.0, 1.0 / 3.0), (0.75, 2.0 / 3.0)), ((0.25, 2.0 / 3.0), (1.0, 1.0 / 3.0)))
):
    for _pv, _mass in _mix:
        P[_e] += _mass * np.prod(np.where(M, _pv, 1.0 - _pv), axis=1)

# Weight distribution P_k(e, k) for k in {0, 1, 2, 3}:
# Env L: (11, 3, 9, 9)/32 | Env H: (9, 9, 3, 11)/32
PK = np.zeros((2, 4), dtype=np.float64)
for _e in (0, 1):
    for _k in range(4):
        PK[_e, _k] = P[_e, WEIGHTS_MASK == _k].sum()

PAIR_SPECS = {
    "110": (6, 1),
    "101": (5, 2),
    "011": (3, 4),
}

FROZEN_W_TIERED = {"L1": 0.16, "L2": 0.16, "L3": 0.23, "M1": 0.23}
FROZEN_W_GLOBAL = 0.23
TIE_TOL = 1e-12
BOOT_SEED = 2501
BOOT_DRAWS = 10000
EXPECTED_BOOT_SHA256 = "084076b498da5f28fcf5865559e88fc96cd9e09aaece11c54daefba98d95e87f"


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vmhwm_mib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def proc_cpu_s():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return float(u.ru_utime + u.ru_stime)


def build_bootstrap():
    draws = np.random.default_rng(BOOT_SEED).integers(
        100, size=(BOOT_DRAWS, 100), dtype=np.int32
    )
    digest = hashlib.sha256(draws.tobytes()).hexdigest()
    check(digest == EXPECTED_BOOT_SHA256, f"Bootstrap SHA mismatch: {digest}")
    boot = np.array(
        [np.bincount(row, minlength=100) for row in draws], dtype=np.float64
    ) / 100.0
    return boot, digest


def load_r26_codec_data():
    ledger = json.loads((R26_DIR / "sha256_ledger.json").read_text())
    fname = "codec_per_object_utilities.csv.gz"
    actual = sha256_file(R26_DIR / fname)
    check(actual == ledger["files"][fname]["sha256"], "codec CSV SHA mismatch")

    data = {}
    with gzip.open(R26_DIR / fname, "rt", newline="") as f:
        for row in csv.DictReader(f):
            if row["spacing"] != "60":
                continue
            key = (row["codec"], row["level"], int(row["seed"]), row["receiver"], row["cal_mode"])
            if key not in data:
                data[key] = (
                    np.zeros((100, 8), dtype=np.float64),
                    np.zeros((100, 8), dtype=np.float64),
                )
            oi = int(row["obj_id"]) - 1
            for m in range(1, 8):
                lbl = MASK_LABELS[m]
                vc = row[f"cal_{lbl}"]
                vd = row[f"dev_{lbl}"]
                if vc != "":
                    data[key][0][oi, m] = float(vc)
                if vd != "":
                    data[key][1][oi, m] = float(vd)
    return data, {fname: actual}


def build_strong_rx_and_pair(codec_data, codec, lvl, cm):
    """Strict cal-only per-subset selection over {feature_avg, common_pose} & cal-only pair selection."""
    agg = {}
    for rx in ("feature_avg", "common_pose"):
        cal_arr = np.mean([codec_data[(codec, lvl, s, rx, cm)][0] for s in SEEDS], axis=0)
        dev_arr = np.mean([codec_data[(codec, lvl, s, rx, cm)][1] for s in SEEDS], axis=0)
        agg[rx] = (cal_arr, dev_arr)

    cal_s = np.zeros((100, 8), dtype=np.float64)
    dev_s = np.zeros((100, 8), dtype=np.float64)
    picks = []
    for m in range(1, 8):
        m_fa = float(agg["feature_avg"][0][:, m].mean())
        m_cp = float(agg["common_pose"][0][:, m].mean())
        if m_cp >= m_fa:
            picks.append("C")
            cal_s[:, m] = agg["common_pose"][0][:, m]
            dev_s[:, m] = agg["common_pose"][1][:, m]
        else:
            picks.append("F")
            cal_s[:, m] = agg["feature_avg"][0][:, m]
            dev_s[:, m] = agg["feature_avg"][1][:, m]

    # Cal-only pair choice in {110, 101, 011}
    cal_m = cal_s.mean(axis=0)
    pair_scores = [
        (float((P @ cal_m[np.arange(8) & PAIR_SPECS[pl][0]])[0]), pl)
        for pl in ("110", "101", "011")
    ]
    pair_scores.sort(key=lambda x: (-x[0], x[1]))
    best_pair = pair_scores[0][1]
    return cal_s, dev_s, "".join(picks), best_pair, agg


def action_diffs(u_vec, w, pair_label):
    pm, am = PAIR_SPECS[pair_label]
    idx_p = np.arange(8) & pm
    idx_a = np.arange(8) & am
    aab = u_vec[..., idx_p] + w * u_vec[..., idx_a]
    return u_vec - aab, aab


def bayes_decision_rates(joint_prob, dc):
    """
    Given joint distribution joint_prob of shape (C, 2) where joint_prob[c, e] = P(class=c, Env=e)
    (summing to 0.5 per column under equal prior, or conditional P(class=c | Env=e) summing to 1 per column),
    compute scale-invariant AAA-on-tie Bayes decision rule and resulting P(choose AAA | Env=e).
    Input joint_prob is P(class=c | Env=e) with columns summing to 1.0 (equal prior 0.5/0.5).
    """
    dc = np.asarray(dc, dtype=np.float64)
    row_mass = joint_prob.sum(axis=1)
    mag = float(np.abs(dc).max())
    choose = (joint_prob @ dc >= -TIE_TOL * row_mass * mag).astype(np.float64)
    rates = np.clip(choose @ joint_prob, 0.0, 1.0)
    return rates, choose


def enumerate_stationary_policies(H, include_six=True):
    """
    Exact multinomial enumeration for stationary environment (p_sw=0, d=0).
    Returns conditional distributions P(class | Env=e) (columns sum to 1.0) for:
      - Full LLR: grouped by (N3-N0, N1-N2)
      - D = N1 - N2: 1D higher-order count difference (-H..+H)
      - E = N3 - N0: 1D all-or-none count difference (-H..+H)
      - Six: 6 low-order counts (3 singletons + 3 pairs), if include_six=True (H <= 16)
    """
    fact = np.array([math.factorial(i) for i in range(H + 1)], dtype=np.float64)

    # 4-weight exact enumeration (N0, N1, N2, N3) — only C(H+3, 3) vectors!
    sz4 = math.comb(H + 3, 3)
    bars4 = np.fromiter(itertools.combinations(range(H + 3), 3), dtype=(np.int32, 3), count=sz4)
    n4 = np.diff(bars4, axis=1, prepend=np.int32(-1), append=np.int32(H + 3)) - 1
    mult4 = fact[H] / fact[n4].prod(axis=1)
    prob4 = mult4[:, None] * np.prod(PK.T[None, :, :] ** n4[:, :, None], axis=1)
    check(np.all(np.abs(prob4.sum(axis=0) - 1.0) <= 1e-11), f"4-wt mass error H={H}")

    u_diff = n4[:, 3] - n4[:, 0]  # N3 - N0 in [-H, H]
    v_diff = n4[:, 1] - n4[:, 2]  # N1 - N2 in [-H, H]

    # Full LLR classes (u_diff, v_diff)
    key_full = (u_diff + H) * (2 * H + 1) + (v_diff + H)
    _, inv_f = np.unique(key_full, return_inverse=True)
    p_full = np.column_stack([np.bincount(inv_f, weights=prob4[:, e]) for e in (0, 1)])

    # D = N1 - N2 classes (exact 2H+1 bins, indexed 0..2H -> value d = idx - H)
    p_d = np.zeros((2 * H + 1, 2), dtype=np.float64)
    for e in (0, 1):
        np.add.at(p_d[:, e], v_diff + H, prob4[:, e])

    # E = N3 - N0 classes
    p_e = np.zeros((2 * H + 1, 2), dtype=np.float64)
    for e in (0, 1):
        np.add.at(p_e[:, e], u_diff + H, prob4[:, e])

    out = {
        "Full_LLR": p_full,
        "D_N1_minus_N2": p_d,
        "E_N3_minus_N0": p_e,
        "acc": {
            "Full_LLR": float(0.5 * p_full.max(axis=1).sum()),
            "D_N1_minus_N2": float(0.5 * p_d.max(axis=1).sum()),
            "E_N3_minus_N0": float(0.5 * p_e.max(axis=1).sum()),
        },
        "classes": {
            "Full_LLR": int(len(p_full)),
            "D_N1_minus_N2": int(2 * H + 1),
            "E_N3_minus_N0": int(2 * H + 1),
        },
    }

    if include_six:
        sz8 = math.comb(H + 7, 7)
        bars8 = np.fromiter(itertools.combinations(range(H + 7), 7), dtype=(np.int32, 7), count=sz8)
        n8 = np.diff(bars8, axis=1, prepend=np.int32(-1), append=np.int32(H + 7)) - 1
        mult8 = fact[H] / fact[n8].prod(axis=1)
        prob8 = mult8[:, None] * np.prod(P.T[None, :, :] ** n8[:, :, None], axis=1)
        check(np.all(np.abs(prob8.sum(axis=0) - 1.0) <= 1e-10), f"8-mask mass error H={H}")

        # Cross-verify 8-mask Full LLR matches 4-weight Full LLR identically
        n0 = n8[:, 0]
        n1 = n8[:, [1, 2, 4]].sum(axis=1)
        n2 = n8[:, [3, 5, 6]].sum(axis=1)
        n3 = n8[:, 7]
        kf8 = (n3 - n0 + H) * (2 * H + 1) + (n1 - n2 + H)
        _, inv8 = np.unique(kf8, return_inverse=True)
        pf8 = np.column_stack([np.bincount(inv8, weights=prob8[:, e]) for e in (0, 1)])
        check(float(np.max(np.abs(pf8 - p_full))) <= 1e-12, f"4-wt vs 8-mask Full mismatch H={H}")

        # 6 low-order sufficient statistics
        packed = n8 @ (STATS8 @ ((H + 1) ** np.arange(6, dtype=np.int64)))
        _, idx6 = np.unique(packed, return_inverse=True)
        p_six = np.column_stack([np.bincount(idx6, weights=prob8[:, e]) for e in (0, 1)])
        out["Six"] = p_six
        out["acc"]["Six"] = float(0.5 * p_six.max(axis=1).sum())
        out["classes"]["Six"] = int(len(p_six))

    return out


def markov_window_dp(H, p_sw, delay):
    """
    EXACT 2-state symmetric Markov DP for H-block window (u = N3-N0, v = N1-N2)
    followed by (delay + 1) transition steps to the target transmission block t.
    Zero Monte Carlo error!
    Returns P(u, v | e_target) of shape ((2H+1)*(2H+1), 2) (each column sums to 1.0)
    and marginal P(v | e_target) of shape (2H+1, 2) for D = N1 - N2.
    """
    S = 2 * H + 1
    # State tensor: Q[e_cur, u_idx, v_idx] = P(e_cur, u, v), sum over all entries = 1.0
    Q = np.zeros((2, S, S), dtype=np.float64)
    Q[0, H, H] = 0.5
    Q[1, H, H] = 0.5

    T = np.array([[1.0 - p_sw, p_sw], [p_sw, 1.0 - p_sw]], dtype=np.float64)

    for step in range(H):
        if step > 0:
            # Transition environment from step-1 to step
            Q = np.einsum("ij,jkl->ikl", T, Q)
        Q_next = np.zeros_like(Q)
        for e in (0, 1):
            # k=0: u -= 1
            Q_next[e, :-1, :] += PK[e, 0] * Q[e, 1:, :]
            # k=1: v += 1
            Q_next[e, :, 1:] += PK[e, 1] * Q[e, :, :-1]
            # k=2: v -= 1
            Q_next[e, :, :-1] += PK[e, 2] * Q[e, :, 1:]
            # k=3: u += 1
            Q_next[e, 1:, :] += PK[e, 3] * Q[e, :-1, :]
        Q = Q_next

    # Propagate environment forward by (delay + 1) blocks from last observed block t-delay-1 to target block t
    T_lag = np.linalg.matrix_power(T, delay + 1)
    Q_target = np.einsum("ij,jkl->ikl", T_lag, Q)  # P(e_target=i, u, v)
    check(abs(Q_target.sum() - 1.0) <= 1e-12, "Markov DP total mass error")
    check(abs(Q_target[0].sum() - 0.5) <= 1e-12 and abs(Q_target[1].sum() - 0.5) <= 1e-12, "Markov prior error")

    # Convert to conditional P(u, v | e_target) by multiplying by 2.0 (since P(e_target)=0.5)
    p_uv_cond = np.column_stack([
        (2.0 * Q_target[0]).reshape(-1),
        (2.0 * Q_target[1]).reshape(-1),
    ])
    # Drop zero-probability unreachable (u, v) pairs for speed while keeping full alignment with stationary grid
    p_d_cond = np.column_stack([
        2.0 * Q_target[0].sum(axis=0),
        2.0 * Q_target[1].sum(axis=0),
    ])
    return p_uv_cond, p_d_cond


def markov_hmm_mc(p_sw, delay, dc_list, n_steps=200000, burn=1000, seed=4401):
    """
    Causal optimal HMM forward filter & 1D EWMA-D tracker on 200,000 balanced 2-state Markov blocks
    (two twin chains of n_steps//2 starting at e0=0 and e0=1).
    At p_sw == 0.0 (stationary infinite-history limit), returns exact analytical limit (acc=1.0,
    cal-optimal environment-known action rates).
    """
    if p_sw == 0.0:
        hmm_rates = []
        for dc in dc_list:
            dl, dh = float(dc[0]), float(dc[1])
            tol = TIE_TOL * max(abs(dl), abs(dh))
            hmm_rates.append(
                np.array([1.0 if dl >= -tol else 0.0, 1.0 if dh >= -tol else 0.0], dtype=np.float64)
            )
        return 1.0, 1.0, hmm_rates

    rng = np.random.default_rng(seed)
    half = n_steps // 2
    e_eval_parts, post_h_parts, ewma_parts = [], [], []
    cdf0 = np.cumsum(PK[0])
    cdf1 = np.cumsum(PK[1])
    decay = (1.0 - 2.0 * p_sw) ** (delay + 1)
    gamma = float(np.clip(1.0 - 2.0 * p_sw, 0.50, 0.96))

    for e0 in (0, 1):
        total = half + burn + delay + 1
        switches = rng.random(total) < p_sw
        e = (e0 ^ np.cumsum(switches)) & 1

        u_rand = rng.random(total)
        k_obs = np.empty(total, dtype=np.int8)
        m0 = e == 0
        k_obs[m0] = np.searchsorted(cdf0, u_rand[m0], side="right")
        k_obs[~m0] = np.searchsorted(cdf1, u_rand[~m0], side="right")
        k_obs = np.clip(k_obs, 0, 3)

        pi_h = np.empty(total, dtype=np.float64)
        p_h = 0.5
        for t in range(total):
            pred_h = p_h * (1.0 - p_sw) + (1.0 - p_h) * p_sw
            kt = k_obs[t]
            num = pred_h * PK[1, kt]
            den = num + (1.0 - pred_h) * PK[0, kt]
            p_h = num / den
            pi_h[t] = p_h

        d_sig = (k_obs == 1).astype(np.float64) - (k_obs == 2).astype(np.float64)
        d_ewma = np.empty(total, dtype=np.float64)
        val = 0.0
        for t in range(total):
            val = gamma * val + d_sig[t]
            d_ewma[t] = val

        idx_t = np.arange(burn + delay + 1, total)
        e_eval_parts.append(e[idx_t])
        post_h_parts.append(0.5 + decay * (pi_h[idx_t - delay - 1] - 0.5))
        ewma_parts.append(d_ewma[idx_t - delay - 1])

    e_eval = np.concatenate(e_eval_parts)
    post_h = np.concatenate(post_h_parts)
    ewma_obs = np.concatenate(ewma_parts)

    hmm_state_acc = float(np.mean((post_h >= 0.5) == (e_eval == 1)))
    ewma_state_acc = float(np.mean((ewma_obs >= 0.0) == (e_eval == 1)))

    m_eval_0 = e_eval == 0
    m_eval_1 = e_eval == 1
    hmm_rates = []
    for dc in dc_list:
        dl, dh = float(dc[0]), float(dc[1])
        score = (1.0 - post_h) * dl + post_h * dh
        ch = (score >= -TIE_TOL * max(abs(dl), abs(dh))).astype(np.float64)
        hmm_rates.append(np.array([float(ch[m_eval_0].mean()), float(ch[m_eval_1].mean())]))
    return hmm_state_acc, ewma_state_acc, hmm_rates


from scipy import integrate as sp_integrate


def compute_six_clt_asymptotic(n_draws=500000, seed=4409):
    """Exact 6x6 covariance matrices Sigma_L, Sigma_H of STATS8, lattice basis check,
    deterministic Gil-Pelaez QDA Bayes accuracy, and MC cross-check."""
    X = STATS8.astype(np.float64)
    mu0 = P[0] @ X
    mu1 = P[1] @ X
    check(float(np.max(np.abs(mu0 - mu1))) <= 1e-15, "Six mean mismatch")
    sig0 = ((X - mu0).T * P[0]) @ (X - mu0)
    sig1 = ((X - mu1).T * P[1]) @ (X - mu1)
    max_cov_diff = float(np.max(np.abs(sig0 - sig1)))
    check(abs(max_cov_diff - 1.0 / 16.0) <= 1e-15, f"Expected max cov diff 1/16, got {max_cov_diff}")

    # Verify STATS8 generates the full Z^6 integer lattice (unit determinant basis among non-zero rows)
    # Rows 1,2,4,3,5,6 are (1,0,0,0,0,0),(0,1,0,0,0,0),(0,0,1,0,0,0),(0,1,1,0,0,1),(1,0,1,0,1,0),(1,1,0,1,0,0)
    basis = STATS8[[1, 2, 4, 3, 5, 6], :].astype(np.float64)
    lattice_det = abs(float(np.linalg.det(basis)))
    check(abs(lattice_det - 1.0) <= 1e-12, f"Expected unit-det Z^6 basis, got {lattice_det}")

    # Deterministic Gaussian QDA probability via Gil-Pelaez characteristic function inversion
    i0, ld0 = np.linalg.inv(sig0), float(np.linalg.slogdet(sig0)[1])
    i1, ld1 = np.linalg.inv(sig1), float(np.linalg.slogdet(sig1)[1])
    c_thresh = ld1 - ld0  # LLR >= 0 iff z^T (i0 - i1) z >= ld1 - ld0

    def quad_cdf(eigvals, thresh):
        # P(sum_k eigvals[k] * chi2_1 < thresh) via Gil-Pelaez inversion
        def integrand(t):
            if t == 0.0:
                return 0.0
            cf = np.prod((1.0 - 2.0j * t * eigvals) ** (-0.5))
            return float(np.imag(np.exp(-1.0j * t * thresh) * cf) / t)
        val, _ = sp_integrate.quad(integrand, 0.0, 200.0, limit=400, epsabs=1e-11, epsrel=1e-11)
        return 0.5 - val / math.pi

    w0, v0 = np.linalg.eigh(sig0)
    s0_half = (v0 * np.sqrt(w0)) @ v0.T
    eig_L = np.linalg.eigvalsh(np.eye(6) - s0_half @ i1 @ s0_half)
    p_corr_L = quad_cdf(eig_L, c_thresh)  # P(LLR < 0 | L)

    w1, v1 = np.linalg.eigh(sig1)
    s1_half = (v1 * np.sqrt(w1)) @ v1.T
    eig_H = np.linalg.eigvalsh(s1_half @ i0 @ s1_half - np.eye(6))
    p_corr_H = 1.0 - quad_cdf(eig_H, c_thresh)  # P(LLR >= 0 | H)
    acc_inf_exact = float(0.5 * (p_corr_L + p_corr_H))

    rng = np.random.default_rng(seed)
    z0 = rng.multivariate_normal(np.zeros(6), sig0, size=n_draws)
    z1 = rng.multivariate_normal(np.zeros(6), sig1, size=n_draws)

    def llr(z):
        q0 = np.einsum("ij,jk,ik->i", z, i0, z)
        q1 = np.einsum("ij,jk,ik->i", z, i1, z)
        return 0.5 * ((ld0 - ld1) + (q0 - q1))

    acc_inf_mc = float(0.5 * ((llr(z0) < 0.0).mean() + (llr(z1) >= 0.0).mean()))
    se_inf = float(0.5 / math.sqrt(2.0 * n_draws))
    return dict(
        max_mean_diff=float(np.max(np.abs(mu0 - mu1))),
        max_cov_diff=max_cov_diff,
        z6_lattice_basis_det=lattice_det,
        eigvals_Sigma_L=w0.tolist(),
        eigvals_Sigma_H=w1.tolist(),
        clt_bayes_acc_H_inf_exact=acc_inf_exact,
        clt_bayes_acc_H_inf_mc=acc_inf_mc,
        clt_bayes_acc_mc_se=se_inf,
        mc_draws_per_env=n_draws,
    )


def build_bsc_6bit_matrix(eps):
    """Exact 33 x 64 BSC transition matrix for offset-binary 6-bit encoding of D in [-16, +16] -> code c = D + 16 in [0, 32]."""
    codes_in = np.arange(33, dtype=np.int32)[:, None]    # (33, 1)
    codes_out = np.arange(64, dtype=np.int32)[None, :]   # (1, 64)
    xor = codes_in ^ codes_out
    ham = np.zeros_like(xor)
    for b in range(6):
        ham += (xor >> b) & 1
    if eps == 0.0:
        T = (ham == 0).astype(np.float64)
    else:
        T = (eps ** ham) * ((1.0 - eps) ** (6 - ham))
    check(np.all(np.abs(T.sum(axis=1) - 1.0) <= 1e-12), "6-bit BSC mass error")
    return T


def eval_noisy_feedback_exact(p_full, p_d, dc, dv, dev_base, boot, dev_u_obj, w_val, pair_label):
    """
    Exact analytical evaluation of noisy BSC(eps_fb) reverse feedback channels:
      1. Uncoded 1-bit Action Feedback (naive trust vs channel-aware Bayes fallback)
      2. Rep-3 (3 bits) and Rep-5 (5 bits) majority-voted Action Feedback
      3. Uncoded 6-bit offset-binary D = N1 - N2 (MAP-decoded Bayes optimal at transmitter)
    """
    # Clean 1-bit action rates from Full LLR and from D=N1-N2
    r_full, _ = bayes_decision_rates(p_full, dc)
    r_d_clean, _ = bayes_decision_rates(p_d, dc)
    # Clean static
    st_aaa = bool(dc.sum() >= -TIE_TOL * float(np.abs(dc).max()))
    r_static = np.full(2, 1.0 if st_aaa else 0.0)
    u_static = float((dev_base + r_static * dv).mean())

    rows = []
    for eps in (0.0, 0.01, 0.05, 0.10, 0.15, 0.20, 0.30):
        # Effective bit flip rates for 1-bit, Rep-3, Rep-5 (Full-derived and D-derived)
        p_rep3 = 3 * (eps ** 2) - 2 * (eps ** 3)
        p_rep5 = 10 * (eps ** 3) - 15 * (eps ** 4) + 6 * (eps ** 5)
        eps_map = {
            "1bit_uncoded_naive": (1, eps, False, r_full),
            "1bit_uncoded_aware": (1, eps, True, r_full),
            "1bit_rep3_aware": (3, p_rep3, True, r_full),
            "1bit_rep5_aware": (5, p_rep5, True, r_full),
            "D_1bit_rep5_aware": (5, p_rep5, True, r_d_clean),
        }
        for name, (fb_bits, p_err, aware, r_src) in eps_map.items():
            # Given received bit y in {0, 1}: P(y=1 | e) = (1-p_err)*r_src[e] + p_err*(1-r_src[e])
            py1 = (1.0 - p_err) * r_src + p_err * (1.0 - r_src)
            py0 = 1.0 - py1
            if not aware:
                r_eff = py1
            else:
                # Transmitter chooses optimal action for each received bit y in {0, 1} using cal dc!
                py_mat = np.vstack([py0, py1])  # (2, 2): row=y, col=e
                r_eff, _ = bayes_decision_rates(py_mat, dc)
            u_eff = float((dev_base + r_eff * dv).mean())
            gain = u_eff - u_static
            # Exact object-clustered 95% CI
            b_raw = boot @ dev_u_obj
            b_f, _ = action_diffs(b_raw, w_val, pair_label)
            b_dv = b_f @ P.T
            b_gain = ((r_eff - r_static)[None, :] * b_dv).mean(axis=1)
            ci_lo, ci_hi = np.quantile(b_gain, [0.025, 0.975])
            rows.append(
                dict(
                    scheme=name,
                    fb_bits=fb_bits,
                    eps_fb=eps,
                    eff_msg_err=p_err,
                    gain_over_static_nat=gain,
                    ci95_lo=float(ci_lo),
                    ci95_hi=float(ci_hi),
                )
            )

        # Uncoded 6-bit D = N1 - N2 over BSC(eps) with exact Bayes transmitter decision
        T6 = build_bsc_6bit_matrix(eps)  # (33, 64)
        p_y6 = T6.T @ p_d                # (64, 2): P(received 6-bit word y | Env e)
        r_d6, _ = bayes_decision_rates(p_y6, dc)
        u_d6 = float((dev_base + r_d6 * dv).mean())
        gain_d6 = u_d6 - u_static
        b_raw = boot @ dev_u_obj
        b_f, _ = action_diffs(b_raw, w_val, pair_label)
        b_dv = b_f @ P.T
        b_gain = ((r_d6 - r_static)[None, :] * b_dv).mean(axis=1)
        ci_lo, ci_hi = np.quantile(b_gain, [0.025, 0.975])
        rows.append(
            dict(
                scheme="D_6bit_uncoded_aware",
                fb_bits=6,
                eps_fb=eps,
                eff_msg_err=1.0 - (1.0 - eps) ** 6,
                gain_over_static_nat=gain_d6,
                ci95_lo=float(ci_lo),
                ci95_hi=float(ci_hi),
            )
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    boot, boot_sha = build_bootstrap()
    codec_data, input_shas = load_r26_codec_data()

    # 1. Exact stationary multinomial models for EVERY H in 1..16 (revealing true Six peak at H=9!) plus H=32
    stat_models = {H: enumerate_stationary_policies(H, include_six=True) for H in range(1, 17)}
    stat_models[32] = enumerate_stationary_policies(32, include_six=False)
    six_clt_info = compute_six_clt_asymptotic()

    # Verify exact analytical LLR log-ratio identity for D=N1-N2 vs E=N3-N0
    llr_ratio_D_over_E = math.log(3.0) / math.log(11.0 / 9.0)

    # -------------------------------------------------------------------------
    # PART A: Stationary H in {4, 8, 16, 32} comparison across L1..M1, FP32 & INT8
    # Focus on calibration-selected strong_rx_fa_cp with cal-optimal pair (101) AND adj (110)
    # -------------------------------------------------------------------------
    partA_rows = []
    state_id_rows = []
    for H in list(range(1, 17)) + [32]:
        m = stat_models[H]
        for pol in ("Six", "E_N3_minus_N0", "D_N1_minus_N2", "Full_LLR"):
            if pol not in m["acc"]:
                continue
            state_id_rows.append(
                dict(
                    H=H,
                    policy=pol,
                    classes=m["classes"][pol],
                    enum_bits=int(math.ceil(math.log2(max(1, m["classes"][pol])))),
                    state_id_acc=m["acc"][pol],
                    state_id_err=1.0 - m["acc"][pol],
                )
            )
    write_csv(OUT_DIR / "r44_state_id_scaling.csv", state_id_rows)

    # Primary operating set: subset_beta & fixed_beta1, FP32 & INT8, L1..M1, tiered w & global w=0.23
    primary_cells = {}
    for codec in ("uncoded_fp32", "uncoded_full768_int8"):
        for lvl in LEVELS:
            for cm in CAL_MODES:
                cal_s, dev_s, pick_mask, best_pair, raw_agg = build_strong_rx_and_pair(
                    codec_data, codec, lvl, cm
                )
                primary_cells[(codec, lvl, cm)] = (cal_s, dev_s, pick_mask, best_pair, raw_agg)
                cal_m = cal_s.mean(axis=0)
                dev_m = dev_s.mean(axis=0)
                u1_d = float(dev_m[[1, 2, 4]].mean())

                for pair_mode, plabel in (("opt_pair_cal", best_pair), ("adj_110", "110")):
                    for w_regime, w_val in (
                        ("tiered_w016_023", FROZEN_W_TIERED[lvl]),
                        ("global_w023", FROZEN_W_GLOBAL),
                    ):
                        fc, _ = action_diffs(cal_m, w_val, plabel)
                        fd, aab_d = action_diffs(dev_m, w_val, plabel)
                        dc = P @ fc
                        dv = P @ fd
                        dev_base = P @ aab_d

                        st_aaa = bool(dc.sum() >= -TIE_TOL * float(np.abs(dc).max()))
                        bf_aaa = bool(dv.sum() >= -TIE_TOL * float(np.abs(dv).max()))
                        r_static = np.full(2, 1.0 if st_aaa else 0.0)
                        r_bf = np.full(2, 1.0 if bf_aaa else 0.0)
                        r_oracle = (dv >= -TIE_TOL * float(np.abs(dv).max())).astype(np.float64)

                        u_static = float((dev_base + r_static * dv).mean())
                        u_bf = float((dev_base + r_bf * dv).mean())
                        u_oracle = float((dev_base + r_oracle * dv).mean())

                        # Precompute bootstrap dv array once per cell
                        b_raw = boot @ dev_s
                        b_f, _ = action_diffs(b_raw, w_val, plabel)
                        b_dv = b_f @ P.T

                        for H in (4, 8, 16, 32):
                            # Only sweep H=4,8,32 on FP32 subset_beta opt_pair tiered to keep CSV compact & clean; full grid for H=16
                            if H != 16 and not (
                                codec == "uncoded_fp32"
                                and cm == "subset_beta"
                                and pair_mode == "opt_pair_cal"
                                and w_regime == "tiered_w016_023"
                            ):
                                continue
                            m = stat_models[H]
                            pol_list = [
                                ("Best_Fixed", 0, None, 0.5),
                                ("Six", int(math.ceil(6 * math.log2(H + 1))), m.get("Six"), m["acc"].get("Six")),
                                ("E_N3_minus_N0", int(math.ceil(math.log2(2 * H + 1))), m["E_N3_minus_N0"], m["acc"]["E_N3_minus_N0"]),
                                ("D_N1_minus_N2", int(math.ceil(math.log2(2 * H + 1))), m["D_N1_minus_N2"], m["acc"]["D_N1_minus_N2"]),
                                ("Full_LLR_raw48b", 3 * H, m["Full_LLR"], m["acc"]["Full_LLR"]),
                                ("Full_LLR_suff9b", int(math.ceil(math.log2(m["classes"]["Full_LLR"]))), m["Full_LLR"], m["acc"]["Full_LLR"]),
                                ("Action_1bit_FB", 1, m["Full_LLR"], m["acc"]["Full_LLR"]),
                                ("Oracle_ceiling", None, "ORACLE", 1.0),
                            ]
                            for pol_name, fb_bits, p_mat, st_acc in pol_list:
                                if pol_name == "Six" and p_mat is None:
                                    continue
                                if pol_name == "Best_Fixed":
                                    r_pol = r_static
                                elif pol_name == "Oracle_ceiling":
                                    r_pol = r_oracle
                                else:
                                    r_pol, _ = bayes_decision_rates(p_mat, dc)
                                u_pol = float((dev_base + r_pol * dv).mean())
                                gain_nat = u_pol - u_static
                                gain_norm = gain_nat / u1_d
                                b_gain = ((r_pol - r_static)[None, :] * b_dv).mean(axis=1)
                                ci_lo, ci_hi = np.quantile(b_gain, [0.025, 0.975])

                                # Also paired diff vs Full_LLR and vs Six at H=16
                                r_full16, _ = bayes_decision_rates(m["Full_LLR"], dc)
                                u_full16 = float((dev_base + r_full16 * dv).mean())
                                frac_of_full = (gain_nat / (u_full16 - u_static)) if (u_full16 - u_static) > 1e-14 else None
                                frac_of_oracle = (gain_nat / (u_oracle - u_bf)) if (u_oracle - u_bf) > 1e-14 else None
                                breakeven_nat_per_bit = (
                                    (gain_nat / fb_bits) if (fb_bits is not None and fb_bits > 0 and gain_nat > 0.0) else None
                                )

                                # Compare D vs Full directly
                                b_diff_vs_full = ((r_pol - r_full16)[None, :] * b_dv).mean(axis=1)
                                d_full_lo, d_full_hi = np.quantile(b_diff_vs_full, [0.025, 0.975])

                                partA_rows.append(
                                    dict(
                                        codec=codec,
                                        level=lvl,
                                        cal_mode=cm,
                                        pick_mask=pick_mask,
                                        pair_mode=pair_mode,
                                        pair_chosen=plabel,
                                        w_regime=w_regime,
                                        w=w_val,
                                        H=H,
                                        policy=pol_name,
                                        fb_bits=fb_bits if fb_bits is not None else "",
                                        state_id_acc=st_acc,
                                        U_nat=u_pol,
                                        gain_over_static_nat=gain_nat,
                                        gain_ci95_lo_nat=float(ci_lo),
                                        gain_ci95_hi_nat=float(ci_hi),
                                        gain_over_static_norm=gain_norm,
                                        diff_vs_full_nat=u_pol - u_full16,
                                        diff_vs_full_ci95_lo=float(d_full_lo),
                                        diff_vs_full_ci95_hi=float(d_full_hi),
                                        frac_of_full=frac_of_full if frac_of_full is not None else "",
                                        frac_of_oracle=frac_of_oracle if frac_of_oracle is not None else "",
                                        breakeven_nat_per_fb_bit=breakeven_nat_per_bit if breakeven_nat_per_bit is not None else "",
                                    )
                                )

    write_csv(OUT_DIR / "r44_stationary_policies.csv", partA_rows)

    # -------------------------------------------------------------------------
    # PART B1: Exact 2-State Markov Environment Drift + Delay DP & Causal HMM Filter
    # Evaluated on FP32 subset_beta strong_rx opt_pair=101 across L1..M1 (tiered w)
    # -------------------------------------------------------------------------
    p_full_stat16 = stat_models[16]["Full_LLR"]
    p_d_stat16 = stat_models[16]["D_N1_minus_N2"]
    # Build full (33*33, 2) stationary grid aligned with markov_window_dp(16, 0, 0)
    p_uv_stat_fullgrid, p_d_stat_fullgrid = markov_window_dp(16, 0.0, 0)
    # Sanity cross-check: Markov DP at (p_sw=0, d=0) must match exact multinomial to 1e-13!
    dp0_acc_full = float(0.5 * p_uv_stat_fullgrid.max(axis=1).sum())
    dp0_acc_d = float(0.5 * p_d_stat_fullgrid.max(axis=1).sum())
    dp_mult_err_full = abs(dp0_acc_full - stat_models[16]["acc"]["Full_LLR"])
    dp_mult_err_d = abs(dp0_acc_d - stat_models[16]["acc"]["D_N1_minus_N2"])
    check(dp_mult_err_full <= 1e-12, f"Markov DP(0,0) Full mismatch: {dp_mult_err_full}")
    check(dp_mult_err_d <= 1e-12, f"Markov DP(0,0) D mismatch: {dp_mult_err_d}")

    # Collect target cells (FP32 subset_beta strong_rx opt_101 tiered w)
    target_meta = []
    for lvl in LEVELS:
        cal_s, dev_s, pk, bp, _ = primary_cells[("uncoded_fp32", lvl, "subset_beta")]
        w_val = FROZEN_W_TIERED[lvl]
        fc, _ = action_diffs(cal_s.mean(0), w_val, bp)
        fd, aab_d = action_diffs(dev_s.mean(0), w_val, bp)
        dc = P @ fc
        dv = P @ fd
        base_d = P @ aab_d
        st_aaa = bool(dc.sum() >= -TIE_TOL * float(np.abs(dc).max()))
        r_st = np.full(2, 1.0 if st_aaa else 0.0)
        u_st = float((base_d + r_st * dv).mean())
        # Stationary blind decision vectors on (33*33) and (33)
        _, ch_uv_blind = bayes_decision_rates(p_uv_stat_fullgrid, dc)
        _, ch_d_blind = bayes_decision_rates(p_d_stat_fullgrid, dc)
        target_meta.append(
            dict(
                level=lvl, w=w_val, pair=bp, pick_mask=pk,
                cal_s=cal_s, dev_s=dev_s, dc=dc, dv=dv, base_d=base_d,
                r_st=r_st, u_st=u_st, ch_uv_blind=ch_uv_blind, ch_d_blind=ch_d_blind,
            )
        )

    dc_list_target = [tm["dc"] for tm in target_meta]
    drift_rows = []
    drift_scenarios = [
        # (p_sw, delay)
        (0.00, 0),
        (0.01, 0), (0.02, 0), (0.05, 0), (0.10, 0), (0.20, 0),
        (0.02, 1), (0.02, 2), (0.02, 4), (0.02, 8),
        (0.05, 1), (0.05, 2), (0.05, 4), (0.05, 8),
        (0.10, 2), (0.10, 4),
    ]

    for p_sw, delay in drift_scenarios:
        p_uv_m, p_d_m = markov_window_dp(16, p_sw, delay)
        acc_uv_m = float(0.5 * p_uv_m.max(axis=1).sum())
        acc_d_m = float(0.5 * p_d_m.max(axis=1).sum())
        hmm_acc, ewma_acc, hmm_rates_list = markov_hmm_mc(p_sw, delay, dc_list_target, n_steps=200000)

        for ti, tm in enumerate(target_meta):
            dc, dv, base_d, u_st = tm["dc"], tm["dv"], tm["base_d"], tm["u_st"]
            # 1. Blind H=16 Full (rule trained at p_sw=0, d=0 applied to drifted channel)
            r_uv_blind = np.clip(tm["ch_uv_blind"] @ p_uv_m, 0.0, 1.0)
            # 2. Drift-aware H=16 Full (re-thresholded for (p_sw, d))
            r_uv_aware, _ = bayes_decision_rates(p_uv_m, dc)
            # 3. Blind H=16 D
            r_d_blind = np.clip(tm["ch_d_blind"] @ p_d_m, 0.0, 1.0)
            # 4. Drift-aware H=16 D
            r_d_aware, _ = bayes_decision_rates(p_d_m, dc)
            # 5. Optimal Causal HMM Filter (200k paired MC)
            r_hmm = hmm_rates_list[ti]

            for pol_label, r_pol, acc_pol in (
                ("Full_H16_blind", r_uv_blind, acc_uv_m),
                ("Full_H16_aware", r_uv_aware, acc_uv_m),
                ("D_H16_blind", r_d_blind, acc_d_m),
                ("D_H16_aware", r_d_aware, acc_d_m),
                ("Causal_HMM_opt", r_hmm, hmm_acc),
            ):
                u_pol = float((base_d + r_pol * dv).mean())
                drift_rows.append(
                    dict(
                        level=tm["level"],
                        w=tm["w"],
                        pair=tm["pair"],
                        p_sw=p_sw,
                        delay=delay,
                        coherence_blocks=(1.0 / p_sw) if p_sw > 0 else "inf",
                        policy=pol_label,
                        state_id_acc=acc_pol,
                        U_nat=u_pol,
                        gain_over_static_nat=u_pol - u_st,
                    )
                )

    write_csv(OUT_DIR / "r44_drift_staleness.csv", drift_rows)

    # -------------------------------------------------------------------------
    # PART B2: Exact Noisy Feedback BSC(eps_fb) Evaluation
    # -------------------------------------------------------------------------
    noisy_fb_rows = []
    for tm in target_meta:
        nf = eval_noisy_feedback_exact(
            p_full_stat16, p_d_stat16, tm["dc"], tm["dv"], tm["base_d"],
            boot, tm["dev_s"], tm["w"], tm["pair"],
        )
        for row in nf:
            row_full = dict(level=tm["level"], w=tm["w"], pair=tm["pair"])
            row_full.update(row)
            noisy_fb_rows.append(row_full)
    write_csv(OUT_DIR / "r44_noisy_feedback.csv", noisy_fb_rows)

    # -------------------------------------------------------------------------
    # PART B3: Joint Composition of Markov Drift x Delay x Noisy BSC Feedback
    # Directly tests non-separability of drift + staleness + reverse-channel noise!
    # -------------------------------------------------------------------------
    joint_rows = []
    for p_sw in (0.00, 0.02, 0.05, 0.10):
        for delay in (0, 2, 4):
            p_uv_m, p_d_m = markov_window_dp(16, p_sw, delay)
            for tm in target_meta:
                dc, dv, base_d, u_st = tm["dc"], tm["dv"], tm["base_d"], tm["u_st"]
                r_uv_aw, _ = bayes_decision_rates(p_uv_m, dc)
                r_d_aw, _ = bayes_decision_rates(p_d_m, dc)
                for stat_name, r_src in (("Full", r_uv_aw), ("D", r_d_aw)):
                    for eps in (0.00, 0.05, 0.10, 0.20):
                        p_rep3 = 3 * (eps ** 2) - 2 * (eps ** 3)
                        p_rep5 = 10 * (eps ** 3) - 15 * (eps ** 4) + 6 * (eps ** 5)
                        for fb_name, fb_bits, p_err in (
                            ("1bit_aware", 1, eps),
                            ("rep3_aware", 3, p_rep3),
                            ("rep5_aware", 5, p_rep5),
                        ):
                            py1 = (1.0 - p_err) * r_src + p_err * (1.0 - r_src)
                            py_mat = np.vstack([1.0 - py1, py1])
                            r_eff, _ = bayes_decision_rates(py_mat, dc)
                            u_eff = float((base_d + r_eff * dv).mean())
                            joint_rows.append(
                                dict(
                                    level=tm["level"],
                                    w=tm["w"],
                                    p_sw=p_sw,
                                    delay=delay,
                                    stat=stat_name,
                                    eps_fb=eps,
                                    fb_scheme=fb_name,
                                    fb_bits=fb_bits,
                                    gain_over_static_nat=u_eff - u_st,
                                )
                            )
    write_csv(OUT_DIR / "r44_joint_drift_bsc.csv", joint_rows)

    # -------------------------------------------------------------------------
    # PART C: Equal-Budget Protection (RS(3,1), RS(3,2)) & 3-Block Interleaving (rho)
    # -------------------------------------------------------------------------
    p_indep = np.full(8, 0.125, dtype=np.float64)
    interleave_rows = []
    codec_comp_rows = []
    interleave_breakeven_rho = {}

    for lvl in LEVELS:
        w_val = FROZEN_W_TIERED[lvl]
        # Uncoded FP32 & INT8 strong_rx (subset_beta, opt_101)
        cal_fp, dev_fp, pk_fp, bp_fp, agg_fp = primary_cells[("uncoded_fp32", lvl, "subset_beta")]
        cal_i8, dev_i8, pk_i8, bp_i8, agg_i8 = primary_cells[("uncoded_full768_int8", lvl, "subset_beta")]

        dev_m_fp = dev_fp.mean(axis=0)
        cal_m_fp = cal_fp.mean(axis=0)
        fc_fp, _ = action_diffs(cal_m_fp, w_val, bp_fp)
        fd_fp, aab_d_fp = action_diffs(dev_m_fp, w_val, bp_fp)
        dc_fp, dv_fp, base_fp = P @ fc_fp, P @ fd_fp, P @ aab_d_fp
        r_st_fp = np.full(2, 1.0 if dc_fp.sum() >= -TIE_TOL * float(np.abs(dc_fp).max()) else 0.0)
        r_fl_fp, _ = bayes_decision_rates(p_full_stat16, dc_fp)
        r_d_fp, _ = bayes_decision_rates(p_d_stat16, dc_fp)
        u_st_fp = float((base_fp + r_st_fp * dv_fp).mean())
        u_fl_fp = float((base_fp + r_fl_fp * dv_fp).mean())
        u_d_fp = float((base_fp + r_d_fp * dv_fp).mean())

        # INT8 uncoded
        dev_m_i8 = dev_i8.mean(axis=0)
        cal_m_i8 = cal_i8.mean(axis=0)
        fc_i8, _ = action_diffs(cal_m_i8, w_val, bp_i8)
        fd_i8, aab_d_i8 = action_diffs(dev_m_i8, w_val, bp_i8)
        dc_i8, dv_i8, base_i8 = P @ fc_i8, P @ fd_i8, P @ aab_d_i8
        r_st_i8 = np.full(2, 1.0 if dc_i8.sum() >= -TIE_TOL * float(np.abs(dc_i8).max()) else 0.0)
        r_fl_i8, _ = bayes_decision_rates(p_full_stat16, dc_i8)
        u_st_i8 = float((base_i8 + r_st_i8 * dv_i8).mean())
        u_fl_i8 = float((base_i8 + r_fl_i8 * dv_i8).mean())

        # 3-Block Interleaving (+2 blocks latency, 0 cooperation, 0 feedback):
        # Channel law at block temporal correlation rho in [0, 1]: P_rho(e) = (1 - rho)*Ber(0.5)^3 + rho*P(e)
        # Note: at rho=0, Ber(0.5)^3 has identical 1-pkt prob 0.5, P(000)=1/8 vs correlated 10/32!
        # Also evaluate best fixed interleaved action (cal-selected between AAA and AAB_101)!
        u_aaa_indep = float(dev_m_fp @ p_indep)
        u_aab_indep = float(aab_d_fp @ p_indep)
        cal_aaa_indep = float(cal_m_fp @ p_indep)
        _, aab_c_fp = action_diffs(cal_m_fp, w_val, bp_fp)
        cal_aab_indep = float(aab_c_fp @ p_indep)
        # Exact closed-form break-even rho* where cal-selected Interleaved fixed action equals 1-block Full LLR!
        p_avg_tmp = 0.5 * (P[0] + P[1])
        u_aaa_1 = float(dev_m_fp @ p_avg_tmp)
        u_aab_1 = float(aab_d_fp @ p_avg_tmp)
        cal_aaa_1 = float(cal_m_fp @ p_avg_tmp)
        cal_aab_1 = float(aab_c_fp @ p_avg_tmp)
        rho_candidates = []
        for is_aaa, u0, u1_c in ((True, u_aaa_indep, u_aaa_1), (False, u_aab_indep, u_aab_1)):
            if u0 > u_fl_fp > u1_c:
                rho_r = (u0 - u_fl_fp) / (u0 - u1_c)
                c_aaa_r = (1.0 - rho_r) * cal_aaa_indep + rho_r * cal_aaa_1
                c_aab_r = (1.0 - rho_r) * cal_aab_indep + rho_r * cal_aab_1
                cal_picks_aaa = c_aaa_r >= c_aab_r - TIE_TOL
                if cal_picks_aaa == is_aaa:
                    rho_candidates.append(rho_r)
        interleave_breakeven_rho[lvl] = max(rho_candidates) if rho_candidates else None
        for rho in (0.0, 0.25, 0.50, 0.75, 0.90, 0.95, 0.98, 0.99, 1.00):
            p_rho = (1.0 - rho) * p_indep[None, :] + rho * P
            # Cal-selected fixed action under interleaved channel P_rho
            cal_aaa_r = float((p_rho @ cal_m_fp).mean())
            cal_aab_r = float((p_rho @ aab_c_fp).mean())
            pick_aaa = cal_aaa_r >= cal_aab_r - TIE_TOL
            u_int_st = float((p_rho @ (dev_m_fp if pick_aaa else aab_d_fp)).mean())
            # Also evaluate theoretical oracle adaptive gain under P_rho (shrinks linearly as rho!)
            dv_r = p_rho @ fd_fp
            u_int_or = float(((p_rho @ aab_d_fp) + (dv_r >= 0.0) * dv_r).mean())
            u_int_bf = float(((p_rho @ aab_d_fp) + (dv_r.sum() >= 0.0) * dv_r).mean())
            interleave_rows.append(
                dict(
                    level=lvl,
                    w=w_val,
                    rho=rho,
                    P_all_outage=float(p_rho[:, 0].mean()),
                    interleaved_static_action="AAA" if pick_aaa else "AAB_101",
                    U_interleaved_static_nat=u_int_st,
                    U_1blk_Full_nat=u_fl_fp,
                    interleaved_minus_1blk_Full_nat=u_int_st - u_fl_fp,
                    interleaved_oracle_adapt_ceiling_nat=u_int_or - u_int_bf,
                )
            )

        # RS(3,2) systematic protecting wide pair 101 + parity (2-camera cooperation, 0 extra bits/pkt, 0 feedback):
        # Mask decoding: |S|>=2 -> recovers 101 (mask 5); |S|==1 and arrived in {100 (4), 001 (1)} -> recovers singleton; else 0.
        # Under equal prior P_avg = 0.5*(P_L + P_H): P_avg(|S|>=2) = 16/32 = 0.5, P_avg(100 or 001) = 4/32 = 0.125!
        p_avg = 0.5 * (P[0] + P[1])
        u_rs32_vec = np.zeros(8, dtype=np.float64)
        u_rs32_vec[1] = dev_m_fp[1]
        u_rs32_vec[4] = dev_m_fp[4]
        for m in (3, 5, 6, 7):
            u_rs32_vec[m] = dev_m_fp[5]  # wide pair 101 recovered
        u_rs32_aaa_nat = float(u_rs32_vec @ p_avg)
        # Object-level bootstrap vs uncoded 1-blk Full
        b_raw_fp = boot @ dev_fp
        b_u_fl_fp = ((action_diffs(b_raw_fp, w_val, bp_fp)[1] @ P.T) + r_fl_fp[None, :] * (action_diffs(b_raw_fp, w_val, bp_fp)[0] @ P.T)).mean(axis=1)
        b_u_rs32 = (p_avg[1] * b_raw_fp[:, 1] + p_avg[4] * b_raw_fp[:, 4] + p_avg[[3, 5, 6, 7]].sum() * b_raw_fp[:, 5])
        rs32_diff_ci = np.quantile(b_u_rs32 - b_u_fl_fp, [0.025, 0.975])

        # Also RS(3,1) codecs from R26 (3-camera cooperation, 0 feedback, 1-block latency, cal-selected {FA, CP} on 111!)
        rs31_specs = [
            ("rs31_pca256_fp32", "FP32_24576b", 24576, 789504, u_fl_fp, b_u_fl_fp),
            ("rs31_pca256_int8", "INT8_6144b", 6144, 791552, u_fl_i8, None),
            ("rs31_full768_2bit", "INT8_6144b", 6144, 6144, u_fl_i8, None),
        ]
        # Bootstrap for INT8 uncoded Full
        b_raw_i8 = boot @ dev_i8
        b_f_i8, b_aab_i8 = action_diffs(b_raw_i8, w_val, bp_i8)
        b_u_fl_i8 = ((b_aab_i8 @ P.T) + r_fl_i8[None, :] * (b_f_i8 @ P.T)).mean(axis=1)

        # Strictly cal-selected fixed action for rho=0 interleaving (eliminates latent dev-selection inconsistency)
        pick_i = cal_aaa_indep >= cal_aab_indep - TIE_TOL
        u_int_rho0_cal = u_aaa_indep if pick_i else u_aab_indep
        b_int_rho0 = (b_raw_fp if pick_i else action_diffs(b_raw_fp, w_val, bp_fp)[1]) @ p_indep
        ci_int_rho0 = tuple(float(x) for x in np.quantile(b_int_rho0 - b_u_fl_fp, [0.025, 0.975]))

        # Analytical counterfactual (R44-AUDIT stress test, NOT serialized end-to-end):
        # Within 24,576-bit FP32 packet budget, 3 INT8 views (18,432 bits) fit inside 1 packet so a
        # 3-camera cooperative transmitter can replicate compressed AAB (101 + w*010) on all 3 packets!
        u_rs31_i8_aab = float(0.6875 * (dev_m_i8[5] + w_val * dev_m_i8[2]))
        b_rs31_i8_aab = 0.6875 * (b_raw_i8[:, 5] + w_val * b_raw_i8[:, 2])
        ci_rs31_i8_aab = tuple(float(x) for x in np.quantile(b_rs31_i8_aab - b_u_fl_fp, [0.025, 0.975]))

        # Record uncoded schemes first
        for sch_name, budget_grp, pkt_b, meta_b, coop, lat_blk, fb_b, u_val, ref_u, ci_pair in (
            ("Uncoded_FP32_Static", "FP32_24576b", 24576, 0, "None", 1, 0, u_st_fp, u_fl_fp, None),
            ("Uncoded_FP32_D_6bit", "FP32_24576b", 24576, 0, "None", 1, 6, u_d_fp, u_fl_fp, None),
            ("Uncoded_FP32_Full_1bitFB", "FP32_24576b", 24576, 0, "None", 1, 1, u_fl_fp, u_fl_fp, (0.0, 0.0)),
            ("Uncoded_FP32_Interleave_rho0", "FP32_24576b", 24576, 0, "None", 3, 0, u_int_rho0_cal, u_fl_fp, ci_int_rho0),
            ("RS32_FP32_wide101", "FP32_24576b", 24576, 0, "2-cam", 1, 0, u_rs32_aaa_nat, u_fl_fp, (float(rs32_diff_ci[0]), float(rs32_diff_ci[1]))),
            ("RS31_INT8_AAB_counterfactual", "FP32_24576b", 18432, 6144, "3-cam", 1, 0, u_rs31_i8_aab, u_fl_fp, ci_rs31_i8_aab),
            ("Uncoded_INT8_Static", "INT8_6144b", 6144, 6144, "None", 1, 0, u_st_i8, u_fl_i8, None),
            ("Uncoded_INT8_Full_1bitFB", "INT8_6144b", 6144, 6144, "None", 1, 1, u_fl_i8, u_fl_i8, (0.0, 0.0)),
        ):
            codec_comp_rows.append(
                dict(
                    level=lvl,
                    w=w_val,
                    budget_group=budget_grp,
                    scheme=sch_name,
                    rx_chosen=pk_i8 if sch_name == "RS31_INT8_AAB_counterfactual" else (pk_fp if "FP32" in budget_grp else pk_i8),
                    payload_bits_per_pkt=pkt_b,
                    static_meta_bytes=meta_b,
                    cam_coop=coop,
                    latency_blocks=lat_blk,
                    fb_bits_per_window=fb_b,
                    U_nat=u_val,
                    diff_vs_uncoded_Full_nat=u_val - ref_u,
                    diff_ci95_lo=ci_pair[0] if ci_pair is not None else "",
                    diff_ci95_hi=ci_pair[1] if ci_pair is not None else "",
                )
            )

        for cname, bgrp, pkt_b, meta_b, ref_u, b_ref in rs31_specs:
            b_ref_use = b_u_fl_fp if b_ref is not None else b_u_fl_i8
            # Cal-only rx selection on mask 111
            cal_fa = np.mean([codec_data[(cname, lvl, s, "feature_avg", "rs31_3view")][0][:, 7] for s in SEEDS], axis=0)
            dev_fa = np.mean([codec_data[(cname, lvl, s, "feature_avg", "rs31_3view")][1][:, 7] for s in SEEDS], axis=0)
            cal_cp = np.mean([codec_data[(cname, lvl, s, "common_pose", "rs31_3view")][0][:, 7] for s in SEEDS], axis=0)
            dev_cp = np.mean([codec_data[(cname, lvl, s, "common_pose", "rs31_3view")][1][:, 7] for s in SEEDS], axis=0)
            if float(cal_cp.mean()) >= float(cal_fa.mean()):
                rx_c, dev_111 = "common_pose", dev_cp
            else:
                rx_c, dev_111 = "feature_avg", dev_fa
            u_rs31_nat = float(0.6875 * dev_111.mean())
            b_rs31 = 0.6875 * (boot @ dev_111)
            ci_lo, ci_hi = np.quantile(b_rs31 - b_ref_use, [0.025, 0.975])
            codec_comp_rows.append(
                dict(
                    level=lvl,
                    w=w_val,
                    budget_group=bgrp,
                    scheme=cname,
                    rx_chosen=rx_c,
                    payload_bits_per_pkt=pkt_b,
                    static_meta_bytes=meta_b,
                    cam_coop="3-cam",
                    latency_blocks=1,
                    fb_bits_per_window=0,
                    U_nat=u_rs31_nat,
                    diff_vs_uncoded_Full_nat=u_rs31_nat - ref_u,
                    diff_ci95_lo=float(ci_lo),
                    diff_ci95_hi=float(ci_hi),
                )
            )

    write_csv(OUT_DIR / "r44_interleaving_coherence.csv", interleave_rows)
    write_csv(OUT_DIR / "r44_equal_budget_protection.csv", codec_comp_rows)

    wall_s = time.perf_counter() - START_WALL
    cpu_s = proc_cpu_s()
    vmhwm = read_vmhwm_mib()

    summary = dict(
        experiment="R44-C1",
        title="Finite-History (H=16) Real Protocol, 1D Statistic D=N1-N2, 1-Bit Action Feedback, Markov Drift/Staleness/BSC, Equal-Latency Interleaving & Equal-Budget Protection",
        locked_holdouts_opened=0,
        aloi_confirm_sealed=True,
        input_sha256=input_shas,
        bootstrap_spec=dict(generator="PCG64", seed=BOOT_SEED, draws=BOOT_DRAWS, draws_sha256=boot_sha),
        exact_llr_weights=dict(
            w_D_N1_minus_N2=math.log(3.0),
            w_E_N3_minus_N0=math.log(11.0 / 9.0),
            ratio_D_over_E=llr_ratio_D_over_E,
        ),
        markov_dp_vs_multinomial_zero_drift_err=dict(
            full_acc_err=dp_mult_err_full,
            d_acc_err=dp_mult_err_d,
        ),
        h16_state_id_accuracy={
            pol: stat_models[16]["acc"][pol]
            for pol in ("Six", "E_N3_minus_N0", "D_N1_minus_N2", "Full_LLR")
        },
        six_clt_asymptotic=six_clt_info,
        interleave_breakeven_rho=interleave_breakeven_rho,
        compute=dict(
            gpu_minutes=0.0,
            wall_seconds=round(wall_s, 3),
            cpu_seconds=round(cpu_s, 3),
            vmhwm_mib=round(vmhwm, 2) if vmhwm is not None else None,
        ),
    )
    (OUT_DIR / "r44_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Write SHA-256 ledger for all generated code, data & report artifacts (preserving REPORT.md if present)
    out_ledger = {}
    ledger_files = [
        "run_r44_c1.py",
        "r44_state_id_scaling.csv",
        "r44_stationary_policies.csv",
        "r44_drift_staleness.csv",
        "r44_noisy_feedback.csv",
        "r44_joint_drift_bsc.csv",
        "r44_interleaving_coherence.csv",
        "r44_equal_budget_protection.csv",
        "r44_summary.json",
    ]
    if (OUT_DIR / "REPORT.md").exists():
        ledger_files.append("REPORT.md")
    for fn in ledger_files:
        p_f = OUT_DIR / fn
        out_ledger[fn] = dict(bytes=p_f.stat().st_size, sha256=sha256_file(p_f))
    (OUT_DIR / "sha256_ledger.json").write_text(json.dumps(out_ledger, indent=2) + "\n")

    print("\n--- SIX CLT ASYMPTOTIC & INTERLEAVING BREAK-EVEN RHO* ---")
    print(
        f"Six H->inf deterministic CLT Bayes acc = {six_clt_info['clt_bayes_acc_H_inf_exact']*100:.6f}% "
        f"(MC = {six_clt_info['clt_bayes_acc_H_inf_mc']*100:.4f}% +/- {six_clt_info['clt_bayes_acc_mc_se']*100:.4f}%, "
        f"max |Sigma_L-Sigma_H|={six_clt_info['max_cov_diff']}, Z^6 det={six_clt_info['z6_lattice_basis_det']:.1f})"
    )
    print("\n--- JOINT DRIFT x DELAY x BSC COUNTEREXAMPLE (L3 w=0.23, p_sw=0.05, eps=0.20) ---")
    for r in joint_rows:
        if r["level"] == "L3" and r["p_sw"] == 0.05 and r["eps_fb"] == 0.20:
            print(f"  d={r['delay']} | {r['stat']:4s} | {r['fb_scheme']:10s} ({r['fb_bits']}b) | gain={r['gain_over_static_nat']:+.6f} nat")
    for lvl_k, rho_s in interleave_breakeven_rho.items():
        print(f"  {lvl_k}: break-even persistence rho* = {rho_s:.5f} (interleaving wins for all rho < {rho_s:.4f})")

    # Print crisp console summary
    print("=== R44-C1 COMPLETED SUCCESSFULLY ===")
    print(f"Wall={wall_s:.2f}s | CPU={cpu_s:.2f}s | VmHWM={vmhwm:.1f} MiB | GPU=0.0 min")
    print(f"Exact LLR weight ratio ln(3)/ln(11/9) = {llr_ratio_D_over_E:.4f}x")
    print("\n--- 1. EXACT STATE IDENTIFICATION ACCURACY (H=4, 8, 16, 32) ---")
    for r in state_id_rows:
        print(f"  H={r['H']:2d} | {r['policy']:15s} | classes={r['classes']:6d} | acc={r['state_id_acc']*100:.3f}%")

    print("\n--- 2. H=16 STATIONARY POLICIES (FP32 subset_beta strong_rx opt_101 tiered w) ---")
    for r in partA_rows:
        if (
            r["codec"] == "uncoded_fp32"
            and r["cal_mode"] == "subset_beta"
            and r["pair_mode"] == "opt_pair_cal"
            and r["w_regime"] == "tiered_w016_023"
            and r["H"] == 16
        ):
            ff = f"{float(r['frac_of_full'])*100:5.1f}%" if r["frac_of_full"] != "" else "  N/A "
            be = f"{float(r['breakeven_nat_per_fb_bit'])*1000:6.2f}" if r["breakeven_nat_per_fb_bit"] != "" else "   N/A"
            print(
                f"  {r['level']} w={r['w']:.2f} | {r['policy']:17s} fb={str(r['fb_bits']):3s} | "
                f"acc={r['state_id_acc']*100:6.2f}% | gain={r['gain_over_static_nat']:+.5f} "
                f"[{r['gain_ci95_lo_nat']:+.5f},{r['gain_ci95_hi_nat']:+.5f}] | %Full={ff} | BE={be} mnat/b"
            )

    print("\n--- 3. MARKOV DRIFT & STALENESS (L3 w=0.23, FP32 subset_beta strong_rx opt_101) ---")
    for r in drift_rows:
        if r["level"] == "L3" and r["policy"] in ("Full_H16_blind", "Full_H16_aware", "D_H16_aware", "Causal_HMM_opt"):
            print(
                f"  p_sw={r['p_sw']:.2f} d={r['delay']} | {r['policy']:15s} | acc={r['state_id_acc']*100:6.2f}% | gain={r['gain_over_static_nat']:+.5f} nat"
            )

    print("\n--- 4. NOISY FEEDBACK BSC(eps_fb) (L3 w=0.23) ---")
    for r in noisy_fb_rows:
        if r["level"] == "L3" and r["eps_fb"] in (0.0, 0.05, 0.10, 0.20, 0.30):
            print(
                f"  eps={r['eps_fb']:.2f} | {r['scheme']:22s} ({r['fb_bits']}b) | gain={r['gain_over_static_nat']:+.5f} [{r['ci95_lo']:+.5f},{r['ci95_hi']:+.5f}]"
            )

    print("\n--- 5. EQUAL-BUDGET PROTECTION & INTERLEAVING (L1..M1 tiered w) ---")
    for r in codec_comp_rows:
        ci_s = f"[{r['diff_ci95_lo']:+.4f},{r['diff_ci95_hi']:+.4f}]" if r["diff_ci95_lo"] != "" else ""
        print(
            f"  {r['level']} {r['budget_group']:11s} | {r['scheme']:30s} coop={r['cam_coop']:5s} lat={r['latency_blocks']} fb={r['fb_bits_per_window']:2d} | "
            f"U={r['U_nat']:.5f} | vsFull={r['diff_vs_uncoded_Full_nat']:+.5f} {ci_s}"
        )


if __name__ == "__main__":
    main()
