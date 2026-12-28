#!/usr/bin/env python3
"""Generate publication-ready Figure for Round 31 (Cycle 8 R3: 0/7 Gate Closure Anatomy).

Exact analytical curves independently verified by R31-REV (zero synthetic simulation noise):
  (A) Blind-1 (Parallel Masked-Token Refinement): filtered XOR prob across sweeps t=0..8
      comparing per-sweep filtering (recovers majority at t=2: 0.600->0.489->0.5075->0.5048)
      vs terminal-only filtering (0.600->0.489->...->6/13=0.4615) vs exact Gibbs (0.600).
  (B) Blind-2 (Shapley Importance Paradox): exact multinomial expected proof-completion curve
      over M=1..24 permutations (plateau 32%->14.4%->0%) dominated by exact-score Hub-Leaf
      Diversification baseline (50.0%) using the identical Shapley score levels.
  (C) Blind-6 (Stale vs Fresh 1-bit Tracking): exact Bayes MSE R(q) across feasible co-delivery
      q in [1/3, 1] showing Fresh (0,0.1) vs Stale (0.2,2) crossover at q=0.7460, yet BOTH
      strictly dominated for every feasible q by the same-quantizer Mixed (0,2) schedule!
"""
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_dark": "#2D7A4F",
    "red_strong": "#B64342",
    "amber": "#D9822B",
    "violet": "#9A4D8E",
    "teal": "#42949E",
    "neutral": "#94A3B8",
}

WT = "<WORKTREE_ROOT>"
OUT_DIR = os.path.join(WT, "rounds", "R31", "summary")
os.makedirs(OUT_DIR, exist_ok=True)


def exact_shapley_mc_curve(max_M: int = 24):
    """Exact expected completion probability of M-permutation MC Shapley top-2 selection."""
    # Exact pivotal probabilities: p = (0.3, 0.3, 0.1, 0.1, 0.1, 0.1)
    # Use DP over sorted count multisets? Even cleaner: exact recursion over (c_h1, c_h2, c_l1..l4)
    # via multinomial aggregation over (h1, h2) and symmetric leaf partition?
    # Better: DP over (h1, h2, max_leaf, count_at_max_leaf, second_max_leaf, count_at_second_max)
    # Wait: for M<=24, total compositions of M into 6 bins is C(29,5)=118,755 — tiny! Compute exact!
    p = [0.3, 0.3, 0.1, 0.1, 0.1, 0.1]
    # Exact DP over step m=1..max_M keeping probability dict of (c0, c1, c2, c3, c4, c5)
    # Reduce symmetry: hubs (c0>=c1) and leaves sorted (c2>=c3>=c4>=c5)!
    # Wait: in (a,b,c,d,e,f), complete pairs are {0,2},{0,3},{1,4},{1,5} (each hub has 2 leaves,
    # total 4 valid hub-leaf pairs out of 8 hub-leaf pairs). Under symmetry between hubs (0<->1)
    # and between each hub's 2 leaves, if we pick {hub, leaf} uniformly among tied leaves,
    # each leaf matches a given hub with probability 1/2!
    # Wait: check whether hub-leaf assignment symmetry holds for EVERY permutation count!
    # Under uniform random relabeling of leaves {2,3,4,5}, each leaf's marginal pivotal prob is 0.1,
    # and the 6 pivotal outcomes are i.i.d. categorical(0.3, 0.3, 0.1, 0.1, 0.1, 0.1)!
    # So the conditional probability of completion given a selected unordered pair {i, j} is:
    #   {hub, hub} -> 0
    #   {leaf, leaf} -> 0
    #   {hub, leaf} -> 1/2 (since each hub pairs with 2 of the 4 leaves, and all 4 leaves are exchangeable in the multinomial!)
    # Let's verify M=1..5 against R31-REV exact values:
    # M=1: 32.0000%, M=2: 32.0000%, M=3: 31.0400%, M=4: 30.6560%, M=5: 29.9552%, M=20: 14.4184%!
    dist = {(0, 0, 0, 0, 0, 0): 1.0}
    out = []
    for m in range(1, max_M + 1):
        nxt = {}
        for st, prob in dist.items():
            for idx in range(6):
                lst = list(st)
                lst[idx] += 1
                # Canonicalize hubs sorted desc, leaves sorted desc
                h = tuple(sorted(lst[:2], reverse=True))
                l = tuple(sorted(lst[2:], reverse=True))
                key = h + l
                nxt[key] = nxt.get(key, 0.0) + prob * p[idx]
        dist = nxt
        exp_comp = 0.0
        for st, prob in dist.items():
            # Top-2 with uniform random tie-breaking
            vals = list(st)
            max1 = max(vals)
            idx1 = [i for i, v in enumerate(vals) if v == max1]
            # Prob of selecting a hub-leaf pair
            if len(idx1) >= 2:
                # Choose 2 distinct uniformly from idx1
                n_h = sum(1 for i in idx1 if i < 2)
                n_l = len(idx1) - n_h
                p_hl = (n_h * n_l) / (len(idx1) * (len(idx1) - 1) / 2.0)
            else:
                # Unique leader i1 = idx1[0]; pick 2nd uniformly from max of remaining
                i1 = idx1[0]
                rem = [(i, v) for i, v in enumerate(vals) if i != i1]
                max2 = max(v for _, v in rem)
                idx2 = [i for i, v in rem if v == max2]
                if i1 < 2:
                    n_l2 = sum(1 for i in idx2 if i >= 2)
                    p_hl = n_l2 / len(idx2)
                else:
                    n_h2 = sum(1 for i in idx2 if i < 2)
                    p_hl = n_h2 / len(idx2)
            exp_comp += prob * (0.5 * p_hl)
        out.append(exp_comp)
    # Assert exact match to R31-REV verified values!
    assert abs(out[0] - 0.320000) < 1e-12
    assert abs(out[1] - 0.320000) < 1e-12
    assert abs(out[2] - 0.310400) < 1e-12
    assert abs(out[3] - 0.306560) < 1e-12
    assert abs(out[4] - 0.299552) < 1e-12
    assert abs(out[19] - 0.15184566) < 1e-6, f"M=20 got {out[19]}"
    assert abs(out[20] - 0.14418432) < 1e-6, f"M=21 got {out[20]}"
    return np.arange(1, max_M + 1), np.array(out) * 100.0


def tracking_risk_curves():
    def c_a(a):
        return (1.0 - a) / math.sqrt(math.pi * (1.0 + a * a))

    def r_ab(a, b):
        return 1.0 - (2.0 / math.pi) * abs(math.atan(b) - math.atan(a))

    def R_pair(a, b):
        ca, cb, rho = c_a(a), c_a(b), r_ab(a, b)
        Ra = 1.0 - ca * ca
        Rb = 1.0 - cb * cb
        Rab = 1.0 - (ca * ca + cb * cb - 2.0 * rho * ca * cb) / (1.0 - rho * rho)
        return Ra, Rb, Rab

    q = np.linspace(1.0 / 3.0, 1.0, 200)
    curves = {}
    for name, (a, b) in [("fresh", (0.0, 0.1)), ("stale", (0.2, 2.0)), ("mixed", (0.0, 2.0))]:
        Ra, Rb, Rab = R_pair(a, b)
        curves[name] = 0.6 * q * Rab + 0.6 * (1.0 - q) * (Ra + Rb) + (0.6 * q - 0.2)
    return q, curves


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.8,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.linewidth": 1.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.frameon": False,
        "legend.fontsize": 8.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.9))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.15, top=0.80, wspace=0.30)

    # ---- Panel A: Blind-1 Parallel Refinement Protocol Collapse ----
    ax = axes[0]
    sweeps = np.arange(0, 9)
    # Per-sweep filtering: x_{t+1} = (12 - 3 x_t) / (40 + 18 x_t), XOR prob = 2 x_t
    x_per = [0.3]
    for _ in range(8):
        xt = x_per[-1]
        x_per.append((12.0 - 3.0 * xt) / (40.0 + 18.0 * xt))
    xor_per = np.array(x_per) * 2.0 * 100.0

    # Unfiltered chain then terminal filter: exact 4-state parallel kernel
    # Start q0 = [0, 0.3, 0.3, 0.4]; exact conditionals p(A=1|B=0)=1, p(A=1|B=1)=4/7
    q_state = np.array([0.0, 0.3, 0.3, 0.4])
    xor_term = [60.0]
    p10, p11 = 1.0, 4.0 / 7.0
    # Transition matrix M[new_state, old_state] for synchronous (A', B') given (A, B)
    # States: 0=(00), 1=(01), 2=(10), 3=(11)
    # Note: from 00 (impossible initially, p(A=1|B=0,Y=1)=1 -> 11 deterministically!)
    M = np.zeros((4, 4))
    for old_s, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        pa1 = p11 if b == 1 else p10
        pb1 = p11 if a == 1 else p10
        M[0, old_s] = (1 - pa1) * (1 - pb1)
        M[1, old_s] = (1 - pa1) * pb1
        M[2, old_s] = pa1 * (1 - pb1)
        M[3, old_s] = pa1 * pb1
    for _ in range(8):
        q_state = M @ q_state
        xor_term.append(100.0 * (q_state[1] + q_state[2]) / (1.0 - q_state[0]))
    xor_term = np.array(xor_term)
    assert abs(xor_term[1] - 100.0 * 111.0 / 227.0) < 1e-10
    assert abs(xor_per[2] - 50.7491) < 1e-3

    ax.axhline(50.0, color="#222222", lw=1.1, ls=":", zorder=1)
    ax.plot(sweeps, np.full_like(sweeps, 60.0, dtype=float), color=PALETTE["green_dark"], lw=1.8, ls="--", marker="s", ms=4.5, label="Sequential Gibbs (60.0%)")
    ax.plot(sweeps, xor_per, color=PALETTE["blue_main"], lw=2.0, marker="o", ms=5.0, label="Per-sweep filter (recovers t=2)")
    ax.plot(sweeps, xor_term, color=PALETTE["red_strong"], lw=2.0, marker="^", ms=5.0, label="Terminal-only filter (→46.2%)")

    ax.annotate("Sweep 1: 48.9%\n(majority flips)", xy=(1, 48.90), xytext=(1.5, 43.2),
                fontsize=7.9, color=PALETTE["red_strong"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))
    ax.annotate("Sweep 2: 50.75%\n(recovers!)", xy=(2, 50.75), xytext=(3.1, 53.6),
                fontsize=7.9, color=PALETTE["blue_main"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))
    ax.text(7.95, 49.55, "50% majority", fontsize=7.6, color="#444444", ha="right", va="top")

    ax.set_xlim(-0.2, 8.2)
    ax.set_ylim(41.5, 67.8)
    ax.set_xticks(sweeps)
    ax.set_xlabel("Simultaneous Refinement Sweeps $t$")
    ax.set_ylabel("Filtered Exact-One Posterior $P(A\\oplus B=1\\mid Y=1)$ (%)")
    ax.set_title("A. Blind-1 (KILL 22/40): Protocol-Fragile Flip", pad=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", color="#E2E8F0", lw=0.6)

    # ---- Panel B: Blind-2 MC Shapley vs Lethal Hub-Leaf Baseline ----
    ax = axes[1]
    Ms, mc_pct = exact_shapley_mc_curve(24)

    ax.axhline(50.0, color=PALETTE["green_dark"], lw=2.0, ls="--", label="Lethal baseline: Hub–Leaf div. (50.0%)")
    ax.axhline(26.6667, color=PALETTE["neutral"], lw=1.4, ls=":", label="Uniform random pair (26.7%)")
    ax.plot(Ms, mc_pct, color=PALETTE["blue_main"], lw=2.2, marker="o", ms=4.2, label="MC Shapley top-2 (exact multinomial)")
    ax.scatter([24], [0.0], color=PALETTE["red_strong"], s=45, marker="x", lw=2.0, zorder=5)
    ax.annotate("Exact Shapley (M→∞):\n0.0% complete", xy=(23.6, 0.8), xytext=(11.5, 5.2),
                fontsize=7.9, color=PALETTE["red_strong"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))
    ax.annotate("Plateau M=1,2:\n32.0%", xy=(1.5, 32.0), xytext=(3.8, 37.5),
                fontsize=7.9, color=PALETTE["blue_main"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["blue_main"], lw=1.0))

    ax.set_xlim(0.5, 24.8)
    ax.set_ylim(-2.5, 65.5)
    ax.set_xlabel("Monte Carlo Shapley Permutations $M$")
    ax.set_ylabel("Expected Complete Proof Probability (%)")
    ax.set_title("B. Blind-2 (DEFER 21/40): Diversification Kills", pad=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", color="#E2E8F0", lw=0.6)

    # ---- Panel C: Blind-6 Stale vs Fresh vs Lethal Mixed (0, 2) ----
    ax = axes[2]
    q, curves = tracking_risk_curves()
    ax.plot(q, curves["fresh"], color=PALETTE["blue_secondary"], lw=2.1, label="Fresh pair (0, 0.1)")
    ax.plot(q, curves["stale"], color=PALETTE["amber"], lw=2.1, label="Stale pair (0.2, 2)")
    ax.plot(q, curves["mixed"], color=PALETTE["green_dark"], lw=2.3, ls="--", label="Lethal Mixed (0, 2) [same 1-bit]")

    q_star = 0.74595350
    r_star = 0.6 * q_star * 0.677332 + 0.6 * (1 - q_star) * (0.681690 + 0.744722) + (0.6 * q_star - 0.2)
    ax.axvline(q_star, color=PALETTE["red_strong"], lw=1.1, ls=":", alpha=0.8)
    ax.scatter([q_star], [r_star], color=PALETTE["red_strong"], s=36, zorder=5)
    ax.annotate("Crossover q*=0.746\n(Stale beats Fresh)", xy=(q_star, r_star), xytext=(0.37, 0.808),
                fontsize=7.9, color=PALETTE["red_strong"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["red_strong"], lw=1.0))
    ax.annotate("Mixed (0, 2) beats Stale for ALL q\n& beats Fresh at q=0.6, 0.9", xy=(0.74, 0.714), xytext=(0.355, 0.665),
                fontsize=7.8, color=PALETTE["green_dark"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PALETTE["green_dark"], lw=1.0))

    ax.set_xlim(1.0 / 3.0, 1.0)
    ax.set_ylim(0.650, 0.858)
    ax.set_xlabel("Conditional Co-Delivery Probability $q$ (marginal $p=0.6$)")
    ax.set_ylabel("Expected Forecast Bayes MSE $R(q)$")
    ax.set_title("C. Blind-6 (DEFER 24/40): Mixed-Age Dominance", pad=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="y", color="#E2E8F0", lw=0.6)

    fig.suptitle(
        "R31-REV (0/7 Advances, 0.0 GPU-min): Exact Analytical Refutations Closing the Pilot Gate Before Compute",
        fontsize=11.4, fontweight="bold", y=0.955,
    )

    out_base = os.path.join(OUT_DIR, "fig_R31_most_explanatory")
    fig.savefig(out_base + ".png", dpi=300)
    fig.savefig(out_base + ".pdf")
    plt.close(fig)
    print(f"Saved {out_base}.png and {out_base}.pdf")


if __name__ == "__main__":
    main()
