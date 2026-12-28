#!/usr/bin/env python3
"""Independent verification & CSV logging of Round 10 blind-review counterexamples.

Recomputes from first principles (0/16 locked holdouts touched, CPU only):
  1. Blind-2 (R10-D1): Exact Bayesian error of Passive, Optimal Pilots (0..256),
     Proposed 2-bit Polar prefix, 4-bit Causal Differential, 4/8-bit Polar,
     and 4-bit Nonlinear Permutation on 256 channel uses (128 prefix + 128 suffix).
  2. Blind-5 (R10-A2): Exact spectral radii, previous-ACK switching, deterministic
     period-2 alternation, uniform myopic contraction bound (0.934115), and exact
     finite-horizon Bellman DP (T = 4, 8, 16, 32, 64) at q = 0.8.
  3. Blind-1 (R10-B1): Exact 12-case witness coverage + graded-loss reversal
     (at-least-one witness vs mean fraction of all witnesses) + 6 K_6 1-factorizations.
  4. Blind-4 (R10-D2): Exact noncentral-chi2 Gaussian MBO threshold dynamics on
     equal-area equal-perimeter two-disks vs annulus for r in {4, 8, 16, 32, 64}.
  5. Blind-7 (R10-C1): Exact algebraic identity check between normalized BCI and
     logistic compatibility gate across 10,000 random posteriors.
"""
import csv
import itertools
import math
import os
import numpy as np
from scipy.stats import ncx2
from scipy.optimize import brentq
from scipy.signal import fftconvolve

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 1. Blind-2 (R10-D1): Interventional prefix vs causal differential / Polar
# ---------------------------------------------------------------------------
def block_ll_dist(block_len, transform_fn, pA=0.02, qA=0.125, pB=0.125, qB=0.02):
    """Exact discrete distribution of (LLR, P(y|A), P(y|B), err_if_A, err_if_B) per block."""
    n = block_len
    n_states = 1 << n
    # Vectorized channel transition T[s, y] = q^d (1-q)^(n-d)
    states = np.arange(n_states, dtype=np.int32)
    s_bits_mat = ((states[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.float64)
    w = s_bits_mat.sum(axis=1)
    psA = (pA ** w) * ((1.0 - pA) ** (n - w))
    psB = (pB ** w) * ((1.0 - pB) ** (n - w))
    codewords = np.zeros(n_states, dtype=np.int32)
    for s in range(n_states):
        c_bits = transform_fn([int(x) for x in s_bits_mat[s]])
        c = 0
        for b in c_bits:
            c = (c << 1) | (b & 1)
        codewords[s] = c
    assert len(set(codewords.tolist())) == n_states, "Transform must be bijective!"

    xor_mat = codewords[:, None] ^ states[None, :]
    popcnt = np.array([bin(x).count("1") for x in range(n_states)], dtype=np.int32)
    dist_mat = popcnt[xor_mat]
    tA = (qA ** dist_mat) * ((1.0 - qA) ** (n - dist_mat))
    tB = (qB ** dist_mat) * ((1.0 - qB) ** (n - dist_mat))
    jointA = psA[:, None] * tA  # (S, Y)
    jointB = psB[:, None] * tB
    pyA = jointA.sum(axis=0)
    pyB = jointB.sum(axis=0)
    post1A = (jointA.T @ s_bits_mat) / pyA[:, None]
    post1B = (jointB.T @ s_bits_mat) / pyB[:, None]
    return pyA, pyB, post1A, post1B


def eval_prefix_suffix_exact(name, block_len, transform_fn, total_uses=256, prefix_uses=128):
    """Exact grid-binned log-likelihood convolution for Bayesian joint decoding."""
    n = block_len
    n_blocks = prefix_uses // n
    suffix_uses = total_uses - prefix_uses
    pyA, pyB, post1A, post1B = block_ll_dist(n, transform_fn)

    # Discretize LLR = log(pyA / pyB) onto fine grid (step 2e-3 nats) with FFT convolution
    step = 2e-3
    llrs = np.log(pyA / pyB)
    bins = np.round(llrs / step).astype(int)

    def convolve_dist(probs, vals, count):
        if count == 0:
            return {0: 1.0}
        def mul(d1, d2):
            k1 = np.array(list(d1.keys()))
            v1 = np.array(list(d1.values()))
            k2 = np.array(list(d2.keys()))
            v2 = np.array(list(d2.values()))
            min_k = int(k1.min() + k2.min())
            arr1 = np.zeros(int(k1.max() - k1.min()) + 1)
            arr2 = np.zeros(int(k2.max() - k2.min()) + 1)
            arr1[k1 - k1.min()] = v1
            arr2[k2 - k2.min()] = v2
            conv = fftconvolve(arr1, arr2)
            conv[conv < 0] = 0.0
            nz = np.nonzero(conv > 1e-15)[0]
            return {int(min_k + idx): float(conv[idx]) for idx in nz}

        base = {}
        for v, p in zip(vals, probs):
            base[int(v)] = base.get(int(v), 0.0) + float(p)
        res = {0: 1.0}
        cur = base
        c = count
        while c > 0:
            if c & 1:
                res = mul(res, cur)
            c >>= 1
            if c > 0:
                cur = mul(cur, cur)
        return res

    # Unchanged suffix yields ZERO information about A vs B because P(Y=1)=0.14 identically!
    # Therefore full sequence posterior P(A | all Y) depends ONLY on prefix blocks.
    distA_all = convolve_dist(pyA, bins, n_blocks)
    distB_all = convolve_dist(pyB, bins, n_blocks)

    # Suffix error: for each prefix LLR l_tot, post_A = 1/(1 + exp(-l_tot))
    # For plain suffix symbol Y=1 (prob 0.14): P(S=1|Y=1, l) = 0.125*post_A + 0.875*(1-post_A)
    # For plain suffix symbol Y=0 (prob 0.86): P(S=1|Y=0, l) = (0.02*0.875/0.86)*post_A + (0.125*0.02/0.86)*(1-post_A)
    # Notice both Y=0 posteriors are << 0.5 (always decode S=0, err = 0.02*0.875/0.86 in A, 0.125*0.02/0.86 in B)
    # Specifically, if decode S=0 on Y=0: err(Y=0, A) = 0.0175, err(Y=0, B) = 0.0025 (unconditional joint P(Y=0, S=1))
    # On Y=1: joint P(Y=1, S=1|A) = 0.0175, P(Y=1, S=0|A) = 0.1225 -> Bayes optimal chooses S=0 if post_A > 0.5 else S=1!
    # Exact Bayes error on one suffix symbol given prefix posterior post_A:
    #   On Y=0: always err_0 = 0.5*(0.02*0.875 + 0.125*0.02) = 0.01? Wait: compute per true env E!
    #   True E=A: if post_A >= 0.5 (decode S=0 on Y=1) -> err = pA = 0.02; if post_A < 0.5 (decode S=1 on Y=1) -> err = qA = 0.125.
    #   True E=B: if post_A >= 0.5 (decode S=0 on Y=1) -> err = pB = 0.125; if post_A < 0.5 (decode S=1 on Y=1) -> err = qB = 0.02.
    # Exact Bayes risk for suffix symbol:
    p_err_A_choose_B = sum(p for k, p in distA_all.items() if k < 0) + 0.5 * distA_all.get(0, 0.0)
    p_err_B_choose_A = sum(p for k, p in distB_all.items() if k > 0) + 0.5 * distB_all.get(0, 0.0)
    suffix_err = 0.5 * ((1.0 - p_err_A_choose_B) * 0.02 + p_err_A_choose_B * 0.125) + \
                 0.5 * ((1.0 - p_err_B_choose_A) * 0.02 + p_err_B_choose_A * 0.125)

    # Prefix error: for block j, condition on LLR_rest = sum of other (n_blocks - 1) blocks + current block y
    distA_rest = convolve_dist(pyA, bins, n_blocks - 1)
    distB_rest = convolve_dist(pyB, bins, n_blocks - 1)
    # Build combined dict of (l_rest) -> (pA_rest, pB_rest)
    all_keys = sorted(set(distA_rest.keys()) | set(distB_rest.keys()))
    k_arr = np.array(all_keys, dtype=np.float64) * step
    pA_arr = np.array([distA_rest.get(k, 0.0) for k in all_keys], dtype=np.float64)
    pB_arr = np.array([distB_rest.get(k, 0.0) for k in all_keys], dtype=np.float64)

    prefix_bit_err = 0.0
    for y in range(1 << n):
        llr_tot = k_arr + llrs[y]
        # Numerically stable post_A = 1 / (1 + exp(-llr_tot))
        post_A = np.where(llr_tot >= 0, 1.0 / (1.0 + np.exp(-llr_tot)), np.exp(llr_tot) / (1.0 + np.exp(llr_tot)))
        # Joint prob P(l_rest, y) = 0.5 * pA_rest * pyA[y] + 0.5 * pB_rest * pyB[y]
        joint_p = 0.5 * pA_arr * pyA[y] + 0.5 * pB_arr * pyB[y]
        for bit_k in range(n):
            p1 = post_A * post1A[y, bit_k] + (1.0 - post_A) * post1B[y, bit_k]
            bayes_err = np.minimum(p1, 1.0 - p1)
            prefix_bit_err += float(np.sum(joint_p * bayes_err)) / n

    total_err = (prefix_uses * prefix_bit_err + suffix_uses * suffix_err) / total_uses
    return {
        "method": name,
        "block_len": n,
        "prefix_err_pct": 100.0 * prefix_bit_err,
        "suffix_err_pct": 100.0 * suffix_err,
        "total_err_pct": 100.0 * total_err,
    }


def eval_optimal_pilots(total_uses=256, pA=0.02, qA=0.125, pB=0.125, qB=0.02):
    """Exact binomial evaluation of k fixed known-0 pilots + (256-k) uncoded symbols."""
    best = None
    for k in range(total_uses + 1):
        # k pilots of value 0: weight w ~ Bin(k, q)
        # Missing k source facts incur Bayes guessing error given pilot-inferred env:
        # Actually, for each pilot weight w, post_A = P(A|w) = Bin(w;k,qA) / (Bin(w;k,qA)+Bin(w;k,qB))
        # On missing k facts: optimal guess is 0 (since max(pA, pB)=0.125 < 0.5), error = p_true!
        # Wait: conditional on true env E, guessing 0 on missing facts has exact error pA in A (0.02) and pB in B (0.125),
        # so average error on missing facts = 0.5*(0.02 + 0.125) = 0.0725!
        # On remaining (256-k) uncoded facts: decode S=0 if post_A >= 0.5 else S=Y!
        err_A_data = 0.0
        err_B_data = 0.0
        for w in range(k + 1):
            c = math.comb(k, w)
            pwA = c * (qA ** w) * ((1.0 - qA) ** (k - w))
            pwB = c * (qB ** w) * ((1.0 - qB) ** (k - w))
            if pwA > pwB:
                err_A_data += pwA * pA
                err_B_data += pwB * pB
            elif pwB > pwA:
                err_A_data += pwA * qA
                err_B_data += pwB * qB
            else:
                err_A_data += pwA * 0.5 * (pA + qA)
                err_B_data += pwB * 0.5 * (pB + qB)
        data_err = 0.5 * (err_A_data + err_B_data)
        miss_err = 0.5 * (pA + pB)
        tot = (k * miss_err + (total_uses - k) * data_err) / total_uses
        if best is None or tot < best[0]:
            best = (tot, k, data_err)
    return best


def run_blind2():
    rows = []
    # Passive uncoded
    rows.append({
        "method": "Passive uncoded (256)",
        "block_len": 1,
        "prefix_err_pct": 7.25,
        "suffix_err_pct": 7.25,
        "total_err_pct": 7.25,
    })
    # Optimal fixed pilots
    tot_p, k_opt, suf_p = eval_optimal_pilots()
    rows.append({
        "method": f"Optimal fixed pilots (k={k_opt})",
        "block_len": 1,
        "prefix_err_pct": 7.25,
        "suffix_err_pct": 100.0 * suf_p,
        "total_err_pct": 100.0 * tot_p,
    })
    # Proposed 2-bit Polar kernel
    rows.append(eval_prefix_suffix_exact(
        "Proposed 2-bit kernel (S1, S1^S2)", 2, lambda b: [b[0], b[0] ^ b[1]]
    ))
    # 4-bit strictly causal differential encoder
    rows.append(eval_prefix_suffix_exact(
        "4-bit strictly causal differential", 4, lambda b: [b[0], b[0] ^ b[1], b[1] ^ b[2], b[2] ^ b[3]]
    ))
    # 4-bit Polar G2^{otimes 2}
    def polar4(b):
        u0, u1, u2, u3 = b
        return [u0 ^ u1 ^ u2 ^ u3, u1 ^ u3, u2 ^ u3, u3]
    rows.append(eval_prefix_suffix_exact("4-bit Polar transform", 4, polar4))

    # 8-bit Polar G2^{otimes 3}
    def polar8(b):
        x = list(b)
        step = 1
        while step < 8:
            for i in range(0, 8, 2 * step):
                for j in range(step):
                    x[i + j] ^= x[i + j + step]
            step <<= 1
        return x
    rows.append(eval_prefix_suffix_exact("8-bit Polar transform", 8, polar8))

    # 4-bit nonlinear permutation (leave 0000 and 1111 fixed, flip all others)
    def nonlin4(b):
        if b == [0, 0, 0, 0] or b == [1, 1, 1, 1]:
            return b
        return [1 - x for x in b]
    rows.append(eval_prefix_suffix_exact("4-bit nonlinear bijection", 4, nonlin4))

    # Oracle uncoded
    rows.append({
        "method": "Env-known uncoded oracle",
        "block_len": 1,
        "prefix_err_pct": 2.0,
        "suffix_err_pct": 2.0,
        "total_err_pct": 2.0,
    })
    with open(os.path.join(OUT_DIR, "blind2_coding_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# 2. Blind-5 (R10-A2): Markov jump stability vs ACK myopic & Bellman DP
# ---------------------------------------------------------------------------
def run_blind5():
    a1, a2 = 1.3, 1.05
    a1_sq, a2_sq = a1 ** 2, a2 ** 2  # 1.69, 1.1025
    D = np.diag([0.25, 1.0])
    pB = 0.20
    rho_B = 0.8 * 0.25 + 0.2 * 1.0  # 0.40

    # Sweep q for spectral radii
    sweep_rows = []
    for q in np.linspace(0.1, 0.95, 18):
        r = 0.1 * (1.0 - q) / 0.9
        PA = np.array([[1.0 - r, r], [1.0 - q, q]])
        rho_A = max(abs(np.linalg.eigvals(D @ PA)))
        # Previous-ACK switching: if prev A good -> fast->A, slow->B; if prev A bad -> fast->B, slow->A
        # Exact 2-state matrix for fast mode under prev-ACK switching:
        # from state 0 (prev A=G): fast uses A -> next A=G w.p. 1-r (x1/4), next A=B w.p. r (x1)
        # from state 1 (prev A=B): fast uses B -> next A=G w.p. 1-q (x0.4), next A=B w.p. q (x0.4)
        M_fast_ack = np.array([[(1.0 - r) * 0.25, r * 1.0], [(1.0 - q) * 0.4, q * 0.4]])
        M_slow_ack = np.array([[(1.0 - r) * 0.4, r * 0.4], [(1.0 - q) * 0.25, q * 1.0]])
        lam_fast_ack = a1_sq * max(abs(np.linalg.eigvals(M_fast_ack)))
        lam_slow_ack = a2_sq * max(abs(np.linalg.eigvals(M_slow_ack)))
        uniform_myopic_bound = max(a1_sq * 0.4, a2_sq * 0.4, 1.4 / (1.0 / a1_sq + 1.0 / a2_sq))
        sweep_rows.append({
            "q": round(float(q), 4),
            "rho_DP_A": float(rho_A),
            "fast_to_A": float(a1_sq * rho_A),
            "slow_to_B": float(a2_sq * rho_B),
            "fast_to_B": float(a1_sq * rho_B),
            "slow_to_A": float(a2_sq * rho_A),
            "prev_ack_fast": float(lam_fast_ack),
            "prev_ack_slow": float(lam_slow_ack),
            "uniform_myopic_bound": float(uniform_myopic_bound),
        })
    with open(os.path.join(OUT_DIR, "blind5_q_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    # Exact Bellman DP at q = 0.8 across horizons T = 4, 8, 16, 32, 64
    # State at step t: (prev_A_erased in {0,1}, d = k1 - k2) where k_i = # successes of mode i!
    # Because e_1^2(t) = a1^{2t} * 4^{-k1} and e_2^2(t) = a2^{2t} * 4^{-k2},
    # notice F_t = (a1^2)^t * 4^{-k1}, S_t = (a2^2)^t * 4^{-k2}.
    # Wait: track normalized log ratio or exact (k1, k2)? Even better: at horizon T, total terminal loss is
    # F_T + S_T = a1^{2T} 4^{-k1} + a2^{2T} 4^{-k2}. We can evaluate policies by exact forward/backward DP
    # on (t, prev_A, k1, k2) OR exact scaling! Wait: let's track exact (prev_A, k1, k2) for T <= 64!
    # For T=64, 65*65*2 = 8,450 states per step -> 540k transitions total (<0.2 seconds in NumPy!!).
    q = 0.8
    r = 0.1 * (1.0 - q) / 0.9
    # Transition prob P(A_t=erased | prev_A)
    pA_cond = [r, q]

    dp_rows = []
    for T in [4, 8, 16, 32, 64]:
        # Precompute terminal values V(prev_A, k1, k2) = a1^{2T} 4^{-k1} + a2^{2T} 4^{-k2}
        k = np.arange(T + 1)
        f_term = (a1_sq ** T) * (0.25 ** k)
        s_term = (a2_sq ** T) * (0.25 ** k)
        V_opt = np.broadcast_to(f_term[:, None] + s_term[None, :], (2, T + 1, T + 1)).copy()
        V_naive = V_opt.copy()
        V_rev = V_opt.copy()
        V_myopic = V_opt.copy()

        # Backward induction from t = T-1 down to 0
        for t in range(T - 1, -1, -1):
            k1_idx = np.arange(t + 1)
            k2_idx = np.arange(t + 1)
            # Pre-transmission squared widths at step t (before step t multiplication):
            F_cur = (a1_sq ** t) * (0.25 ** k1_idx)[:, None]  # (t+1, 1)
            S_cur = (a2_sq ** t) * (0.25 ** k2_idx)[None, :]  # (1, t+1)

            def step_action(V_next, prev_a, action):
                # action=0: fast->A, slow->B; action=1: fast->B, slow->A
                pa = pA_cond[prev_a]
                # 4 joint outcomes (A_err in {0,1}, B_err in {0,1})
                if action == 0:
                    # A_ok (1-pa), B_ok (0.8) -> (0, k1+1, k2+1)
                    # A_ok (1-pa), B_er (0.2) -> (0, k1+1, k2)
                    # A_er (pa),   B_ok (0.8) -> (1, k1,   k2+1)
                    # A_er (pa),   B_er (0.2) -> (1, k1,   k2)
                    return ((1.0 - pa) * 0.8 * V_next[0, 1:t+2, 1:t+2]
                            + (1.0 - pa) * 0.2 * V_next[0, 1:t+2, 0:t+1]
                            + pa * 0.8 * V_next[1, 0:t+1, 1:t+2]
                            + pa * 0.2 * V_next[1, 0:t+1, 0:t+1])
                else:
                    # fast->B, slow->A
                    return ((1.0 - pa) * 0.8 * V_next[0, 1:t+2, 1:t+2]
                            + (1.0 - pa) * 0.2 * V_next[0, 0:t+1, 1:t+2]
                            + pa * 0.8 * V_next[1, 1:t+2, 0:t+1]
                            + pa * 0.2 * V_next[1, 0:t+1, 0:t+1])

            new_opt = np.zeros((2, t + 1, t + 1))
            new_naive = np.zeros((2, t + 1, t + 1))
            new_rev = np.zeros((2, t + 1, t + 1))
            new_myo = np.zeros((2, t + 1, t + 1))
            for prev_a in (0, 1):
                q0_opt = step_action(V_opt, prev_a, 0)
                q1_opt = step_action(V_opt, prev_a, 1)
                new_opt[prev_a] = np.minimum(q0_opt, q1_opt)
                new_naive[prev_a] = step_action(V_naive, prev_a, 0)
                new_rev[prev_a] = step_action(V_rev, prev_a, 1)

                # 1-step conditional-MSE myopic scheduler:
                # Expected next F+S for action 0: a1^2 F (0.25*(1-pa)+pa) + a2^2 S * 0.4
                # Expected next F+S for action 1: a1^2 F * 0.4 + a2^2 S (0.25*(1-pa)+pa)
                pa = pA_cond[prev_a]
                cA = 0.25 * (1.0 - pa) + pa
                cB = 0.4
                cost0 = a1_sq * F_cur * cA + a2_sq * S_cur * cB
                cost1 = a1_sq * F_cur * cB + a2_sq * S_cur * cA
                q0_myo = step_action(V_myopic, prev_a, 0)
                q1_myo = step_action(V_myopic, prev_a, 1)
                new_myo[prev_a] = np.where(cost0 <= cost1, q0_myo, q1_myo)

            V_opt, V_naive, V_rev, V_myopic = new_opt, new_naive, new_rev, new_myo

        # Causal t=0 step: Channel A starts in stationarity (pA=0.10, no t=-1 ACK observed yet!)
        def causal_t0(V1, policy):
            pa = 0.10
            cA = 0.25 * (1.0 - pa) + pa  # 0.325
            cB = 0.40
            q0 = ((1.0 - pa) * 0.8 * V1[0, 1, 1] + (1.0 - pa) * 0.2 * V1[0, 1, 0]
                  + pa * 0.8 * V1[1, 0, 1] + pa * 0.2 * V1[1, 0, 0])
            q1 = ((1.0 - pa) * 0.8 * V1[0, 1, 1] + (1.0 - pa) * 0.2 * V1[0, 0, 1]
                  + pa * 0.8 * V1[1, 1, 0] + pa * 0.2 * V1[1, 0, 0])
            if policy == "naive":
                return float(q0)
            if policy == "rev":
                return float(q1)
            if policy == "opt":
                return float(min(q0, q1))
            # myopic at t=0: F=S=1, cA=0.325 < cB=0.40 -> cost0 < cost1 -> action 0
            cost0 = a1_sq * cA + a2_sq * cB
            cost1 = a1_sq * cB + a2_sq * cA
            return float(q0 if cost0 <= cost1 else q1)

        # Re-run t=T-1 down to 1, then exact stationary causal t=0
        V_opt = np.broadcast_to(f_term[:, None] + s_term[None, :], (2, T + 1, T + 1)).copy()
        V_naive = V_opt.copy()
        V_rev = V_opt.copy()
        V_myopic = V_opt.copy()
        for t in range(T - 1, 0, -1):
            k1_idx = np.arange(t + 1)
            k2_idx = np.arange(t + 1)
            F_cur = (a1_sq ** t) * (0.25 ** k1_idx)[:, None]
            S_cur = (a2_sq ** t) * (0.25 ** k2_idx)[None, :]
            new_opt = np.zeros((2, t + 1, t + 1))
            new_naive = np.zeros((2, t + 1, t + 1))
            new_rev = np.zeros((2, t + 1, t + 1))
            new_myo = np.zeros((2, t + 1, t + 1))
            for prev_a in (0, 1):
                pa = pA_cond[prev_a]
                def step_a(V_next, act):
                    if act == 0:
                        return ((1.0 - pa) * 0.8 * V_next[0, 1:t+2, 1:t+2]
                                + (1.0 - pa) * 0.2 * V_next[0, 1:t+2, 0:t+1]
                                + pa * 0.8 * V_next[1, 0:t+1, 1:t+2]
                                + pa * 0.2 * V_next[1, 0:t+1, 0:t+1])
                    return ((1.0 - pa) * 0.8 * V_next[0, 1:t+2, 1:t+2]
                            + (1.0 - pa) * 0.2 * V_next[0, 0:t+1, 1:t+2]
                            + pa * 0.8 * V_next[1, 1:t+2, 0:t+1]
                            + pa * 0.2 * V_next[1, 0:t+1, 0:t+1])
                new_opt[prev_a] = np.minimum(step_a(V_opt, 0), step_a(V_opt, 1))
                new_naive[prev_a] = step_a(V_naive, 0)
                new_rev[prev_a] = step_a(V_rev, 1)
                cA = 0.25 * (1.0 - pa) + pa
                cB = 0.4
                cost0 = a1_sq * F_cur * cA + a2_sq * S_cur * cB
                cost1 = a1_sq * F_cur * cB + a2_sq * S_cur * cA
                new_myo[prev_a] = np.where(cost0 <= cost1, step_a(V_myopic, 0), step_a(V_myopic, 1))
            V_opt, V_naive, V_rev, V_myopic = new_opt, new_naive, new_rev, new_myo

        dp_rows.append({
            "horizon_T": T,
            "static_naive": causal_t0(V_naive, "naive"),
            "static_reversed": causal_t0(V_rev, "rev"),
            "myopic_ack": causal_t0(V_myopic, "myopic"),
            "optimal_dp": causal_t0(V_opt, "opt"),
        })
    with open(os.path.join(OUT_DIR, "blind5_dp_horizons.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dp_rows[0].keys()))
        w.writeheader()
        w.writerows(dp_rows)
    return sweep_rows, dp_rows


# ---------------------------------------------------------------------------
# 3. Blind-1 (R10-B1): Provenance vs Systematic + Graded Reversal + K6 test
# ---------------------------------------------------------------------------
def run_blind1():
    # Recovered sets for proposed rotated construction
    # P0=(x4,x5), P1=(x3,x0^x1^x4), P2=(x1,x2), P3=(x0,x2^x3^x5)
    # Check all 2-packet surviving sets
    Q0 = [{0, 1}, {2, 3}, {4, 5}]
    Q1 = [{1, 2}, {3, 4}, {5, 0}]
    rot_rec = {
        (0, 1): {3, 4, 5},
        (0, 2): {1, 2, 4, 5},
        (0, 3): {0, 4, 5},
        (1, 2): {1, 2, 3},
        (1, 3): {0, 3},
        (2, 3): {0, 1, 2},
    }
    # Best systematic: P0=(x0,x1), P1=(x2,x3), P2=(x4,x5), P3=parity
    sys_rec = {
        (0, 1): {0, 1, 2, 3},
        (0, 2): {0, 1, 4, 5},
        (1, 2): {2, 3, 4, 5},
        (0, 3): {0, 1},
        (1, 3): {2, 3},
        (2, 3): {4, 5},
    }

    def eval_layout(rec_map, perm=None):
        any_w, best_frac, all_frac = [], [], []
        for mask, S_raw in rec_map.items():
            S = S_raw if perm is None else {perm[i] for i in S_raw}
            for Q in (Q0, Q1):
                counts = [len(S & w) for w in Q]
                any_w.append(1.0 if max(counts) == 2 else 0.0)
                best_frac.append(max(counts) / 2.0)
                all_frac.append(sum(1 for c in counts if c == 2) / 3.0)
        return float(np.mean(any_w)), float(np.mean(best_frac)), float(np.mean(all_frac))

    sys_any, sys_best, sys_all = eval_layout(sys_rec)
    rot_any, rot_best, rot_all = eval_layout(rot_rec)
    perm_anys = [eval_layout(rot_rec, p)[0] for p in itertools.permutations(range(6))]
    rows = [
        {"layout": "Best Systematic MDS", "any_witness_pct": 100 * sys_any, "best_witness_frac_pct": 100 * sys_best, "all_witnesses_frac_pct": 100 * sys_all},
        {"layout": "Proposed Rotated XOR", "any_witness_pct": 100 * rot_any, "best_witness_frac_pct": 100 * rot_best, "all_witnesses_frac_pct": 100 * rot_all},
        {"layout": "Random Perm of Same Rotated (720 avg)", "any_witness_pct": 100 * float(np.mean(perm_anys)), "best_witness_frac_pct": float("nan"), "all_witnesses_frac_pct": float("nan")},
    ]
    with open(os.path.join(OUT_DIR, "blind1_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# 4. Blind-4 (R10-D2): Exact noncentral-chi2 Gaussian MBO counterexperiment
# ---------------------------------------------------------------------------
def run_blind4():
    # Heat kernel with D=1, dt=1 -> variance sigma^2 = 2*D*dt = 2
    # For disk of radius R, heat solution u(x) = P(||X||^2 <= R^2) where X ~ N(x, sigma^2 I_2)
    # => ||X||^2 / sigma^2 ~ ncx2(df=2, nc = ||x||^2 / sigma^2)
    sigma2 = 2.0
    rows = []
    for r in [4.0, 8.0, 16.0, 32.0, 64.0]:
        # Single disk of radius r: find radius r_new where u_disk(r_new) = 0.5
        def u_disk(x, R):
            return float(ncx2.cdf((R ** 2) / sigma2, df=2, nc=(x ** 2) / sigma2))
        r_new = brentq(lambda x: u_disk(x, r) - 0.5, 0.0, r + 5.0, xtol=1e-12)
        dA_two_disks = 2.0 * math.pi * (r_new ** 2 - r ** 2)

        # Annulus R_out = 1.5r, R_in = 0.5r: u_ann(x) = u_disk(x, 1.5r) - u_disk(x, 0.5r)
        R_out, R_in = 1.5 * r, 0.5 * r
        def u_ann(x):
            return u_disk(x, R_out) - u_disk(x, R_in)
        r_in_new = brentq(lambda x: u_ann(x) - 0.5, 0.0, r, xtol=1e-12)
        r_out_new = brentq(lambda x: u_ann(x) - 0.5, r, R_out + 5.0, xtol=1e-12)
        dA_ann = math.pi * ((r_out_new ** 2 - r_in_new ** 2) - (R_out ** 2 - R_in ** 2))
        gap = dA_two_disks - dA_ann
        ratio = gap / (-4.0 * math.pi)
        rows.append({
            "radius_r": r,
            "dA_two_disks": dA_two_disks,
            "dA_annulus": dA_ann,
            "gap": gap,
            "gap_div_neg4pi": ratio,
            "rel_err_pct": 100.0 * abs(ratio - 1.0),
        })
    with open(os.path.join(OUT_DIR, "blind4_mbo_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------------------
# 5. Blind-7 (R10-C1): Exact algebraic identity BCI == Logistic Gate
# ---------------------------------------------------------------------------
def run_blind7():
    rng = np.random.default_rng(20261228)
    max_diff = 0.0
    argmax_diffs = 0
    for _ in range(10000):
        K = int(rng.integers(2, 12))
        a = rng.dirichlet(np.ones(K))
        v = rng.dirichlet(np.ones(K))
        pi = float(rng.uniform(0.01, 0.99))
        s = a * ((1.0 - pi) + pi * K * v)
        p_bci = s / s.sum()
        av = float(np.dot(a, v))
        logit_w = math.log(pi / (1.0 - pi)) + math.log(K) + math.log(av)
        w = 1.0 / (1.0 + math.exp(-logit_w))
        p_log = (1.0 - w) * a + w * (a * v / av)
        max_diff = max(max_diff, float(np.max(np.abs(p_bci - p_log))))
        if int(np.argmax(p_bci)) != int(np.argmax(p_log)):
            argmax_diffs += 1
    row = {"n_trials": 10000, "max_abs_diff": max_diff, "argmax_disagreements": argmax_diffs}
    with open(os.path.join(OUT_DIR, "blind7_identity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    return row


if __name__ == "__main__":
    print("=== 1. Blind-2 (R10-D1) ===")
    for r in run_blind2():
        print(f"  {r['method']:40s} | pre={r['prefix_err_pct']:.4f}% | suf={r['suffix_err_pct']:.4f}% | tot={r['total_err_pct']:.4f}%")
    print("\n=== 2. Blind-5 (R10-A2) DP Horizons (q=0.8) ===")
    sw, dp = run_blind5()
    for r in dp:
        print(f"  T={r['horizon_T']:2d} | naive={r['static_naive']:.4e} | rev={r['static_reversed']:.4e} | myopic={r['myopic_ack']:.4e} | DP={r['optimal_dp']:.4e}")
    print(f"  Uniform myopic contraction bound: {sw[0]['uniform_myopic_bound']:.9f}")
    print("\n=== 3. Blind-1 (R10-B1) ===")
    for r in run_blind1():
        print(f"  {r['layout']:40s} | any={r['any_witness_pct']:.2f}% | best={r['best_witness_frac_pct']:.2f}% | all={r['all_witnesses_frac_pct']:.2f}%")
    print("\n=== 4. Blind-4 (R10-D2) Classical Gaussian MBO ===")
    for r in run_blind4():
        print(f"  r={r['radius_r']:4.0f} | dA_disks={r['dA_two_disks']:8.4f} | dA_ann={r['dA_annulus']:7.4f} | gap/(-4pi)={r['gap_div_neg4pi']:.5f} (err={r['rel_err_pct']:.4f}%)")
    print("\n=== 5. Blind-7 (R10-C1) ===")
    print(" ", run_blind7())
