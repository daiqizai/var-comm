#!/usr/bin/env python3
"""No-Mercy Audit Probe 3: Real 1,024-Symbol LDPC+CRC+Arithmetic NeST Outage & Persistence Audit.

Uses the 100% REAL physical frame matrix (`100` sources x `4` SNRs [4,7,10,19 dB] x `300` (12 MCS x 25 cap) actions
= `120,000` real protected `NeST` physical packets) from `nestcom_unified_calibration_20261103_v1`, with the exact
deterministic 50-calibration / 50-evaluation split of Codex commit `582038a` (`digital-feedback-20261123|<source_id>`).

Feedback channel: 2 bits every 2 slots, delivered after 2 slots (report age alternates d in {2, 3}), ZERO extra bits!

Compares 7 rigorous policies at both 1% (`cap=0.01`) and 5% (`cap=0.05`) target outage caps:
  1. `static_safe_lp`             : 0-bit static randomized LP calibrated on train50 for `outage <= cap`.
  2. `unconstrained_2bit_slow`    : Codex `582038a` unconstrained `two_every_two` (`p_design=0.95`).
  3. `conventional_backoff_amc`   : Classical 1-state conservative SNR backoff AMC (`s_hat -> max(0, s_hat - 1)`).
  4. `throughput_stale_lp`        : Classical PHY rate-optimal stale-CSI LP (maximizes expected delivered bits/symbol
                                    `E[rate * 1_{ACCEPTED}]` under `outage <= cap`, blind to NeST token hierarchy!).
  5. `fixed_slow_lp`              : Codex `582038a` fixed `p_design=0.95` LP (`outage <= cap` at `p=0.95`, explodes at `0.60`).
  6. `fixed_minimax_robust_lp`    : Offline minimax robust LP enforcing `outage <= cap` SIMULTANEOUSLY at BOTH
                                    `p=0.95` AND `p=0.60` with a single non-adaptive table!
  7. `online_bocpd_persist_lp`    : Proposed Online Bayesian Changepoint / Persistence Filter (`0` extra feedback bits:
                                    causally tracks posterior `P(p_t = 0.95 | public 2-bit CQI history)` via exact 2-step
                                    Markov transition likelihood + hazard `h=0.04` and selects from pre-calibrated safe
                                    LP grid `p_grid in {0.60, 0.70, 0.80, 0.88, 0.95}` using conservative lower quantile!).

Evaluates across:
  - Stationary `p_actual = 0.95` (exact analytical expectation on held-out 50 sources)
  - Stationary `p_actual = 0.60` (exact analytical expectation + temporal CQI trajectories for online BOCPD)
  - Non-stationary Regime-Switching Markov Trajectories (`T = 160` slots switching `0.95 -> 0.60 -> 0.95 -> 0.60`
    every 40 slots, 400 paired trajectories on held-out 50 sources)!
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
import time
import numpy as np
from scipy.optimize import linprog

CAL_ROOT = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-tmp/liulu/liulu-var-comm/nestcom_unified_calibration_20261103_v1")
OUT_DIR = Path("/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/analysis/var_comm_nomercy_audit_20261201/nest_realframe")
STATES = [4, 7, 10, 19]


def parse_candidate_rate_bps(cid: str) -> float:
    """Parse physical spectral efficiency `q * (num / den)` bits/symbol from `NeST_q2_r1-2_m004_K000`."""
    m = re.match(r"^NeST_q(\d+)_r(\d+)-(\d+)_m(\d+)_K(\d+)$", cid)
    if not m:
        raise ValueError(f"Unrecognized candidate_id: {cid}")
    q = int(m.group(1))
    num = int(m.group(2))
    den = int(m.group(3))
    return float(q) * float(num) / float(den)


def load_real_nest_matrix() -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    sources = json.loads((CAL_ROOT / "cal_pilot_plan/sources.json").read_text())
    ids = [s["source_id"] for s in sources]
    logical = [r for r in json.loads((CAL_ROOT / "cal_pilot_plan/logical.json").read_text()) if r.get("method") == "NeST"]
    candidates = sorted(set(r["candidate_id"] for r in logical))
    assert len(ids) == 100 and len(candidates) == 300 and len(logical) == 120000

    phy = json.loads((CAL_ROOT / "cal_pilot_metric_plan/physical.json").read_text())
    scores = json.loads((CAL_ROOT / "cal_pilot_dino/scores.json").read_text())
    sid = {k: i for i, k in enumerate(ids)}
    cid = {k: i for i, k in enumerate(candidates)}

    # val[source, snr_state, action, metric]:
    #   metric 0: DINOv2 cosine (including fixed gray fallback when rejected/NULL, identical to Codex 582038a)
    #   metric 1: outage indicator (1.0 if status != ACCEPTED_SOURCE else 0.0)
    #   metric 2: delivered physical payload bits/symbol (rate_bps if ACCEPTED_SOURCE else 0.0)
    rates = np.array([parse_candidate_rate_bps(c) for c in candidates], dtype=np.float64)
    val = np.full((100, 4, 300, 3), np.nan, dtype=np.float64)
    for row in logical:
        s_i = sid[row["source_id"]]
        st_i = STATES.index(int(row["snr_db"]))
        a_i = cid[row["candidate_id"]]
        fr = phy[row["physical_key"]]
        rec = scores[fr["pair_key"]]
        rejected = float(fr["status"] != "ACCEPTED_SOURCE")
        val[s_i, st_i, a_i, 0] = float(rec["value"])
        val[s_i, st_i, a_i, 1] = rejected
        val[s_i, st_i, a_i, 2] = (1.0 - rejected) * rates[a_i]
    assert np.isfinite(val).all()
    return ids, candidates, val, rates


def joint_law(p: float) -> np.ndarray:
    """8 rows `(phase in {0,1} -> age in {2,3}) x (report in {0,1,2,3})`, 4 columns `true_state in {0..3}`."""
    rows = []
    for age in (2, 3):
        stay = p**age
        for s in range(4):
            law = np.full(4, (1.0 - stay) / 4.0, dtype=np.float64)
            law[s] += stay
            rows.append(law / 8.0)
    return np.stack(rows, axis=0)  # [8, 4], sums to 1.0


def solve_single_p_lp(cal_mean: np.ndarray, p_design: float, cap: float, objective_col: int = 0) -> np.ndarray:
    """Solve 8-row randomized action table maximizing `objective_col` (0=DINOv2, 2=Throughput) s.t. outage <= cap."""
    j = joint_law(p_design)  # [8, 4]
    util = j @ cal_mean[:, :, objective_col]  # [8, 300]
    loss = j @ cal_mean[:, :, 1]  # [8, 300]
    n = cal_mean.shape[1]
    fit = linprog(
        -util.ravel(),
        A_ub=loss.reshape(1, -1),
        b_ub=[cap],
        A_eq=np.kron(np.eye(8), np.ones(n)),
        b_eq=np.ones(8),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    mix = fit.x.reshape(8, n).clip(0.0, 1.0)
    mix /= mix.sum(axis=1, keepdims=True)
    return mix


def solve_static_lp(cal_mean: np.ndarray, cap: float) -> np.ndarray:
    """0-bit static LP mixture (all 8 rows identical) maximizing DINOv2 s.t. stationary uniform outage <= cap."""
    util_1d = cal_mean[:, :, 0].mean(axis=0)  # [300]
    loss_1d = cal_mean[:, :, 1].mean(axis=0)  # [300]
    n = cal_mean.shape[1]
    fit = linprog(
        -util_1d,
        A_ub=loss_1d.reshape(1, -1),
        b_ub=[cap],
        A_eq=np.ones((1, n)),
        b_eq=[1.0],
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    w = fit.x.clip(0.0, 1.0)
    w /= w.sum()
    return np.tile(w[None, :], (8, 1))


def solve_minimax_robust_lp(cal_mean: np.ndarray, p_list: list[float], cap: float) -> np.ndarray:
    """Offline Minimax-Robust LP: single non-adaptive 8x300 table maximizing balanced expected DINOv2 across `p_list`
    while enforcing `outage(p) <= cap` SIMULTANEOUSLY for EVERY `p` in `p_list`!
    """
    n = cal_mean.shape[1]
    utils = [joint_law(p) @ cal_mean[:, :, 0] for p in p_list]
    losses = [ (joint_law(p) @ cal_mean[:, :, 1]).reshape(1, -1) for p in p_list ]
    avg_util = np.mean(utils, axis=0)
    A_ub = np.vstack(losses)
    b_ub = np.full(len(p_list), cap, dtype=np.float64)
    fit = linprog(
        -avg_util.ravel(),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=np.kron(np.eye(8), np.ones(n)),
        b_eq=np.ones(8),
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    mix = fit.x.reshape(8, n).clip(0.0, 1.0)
    mix /= mix.sum(axis=1, keepdims=True)
    return mix


def build_conventional_backoff_amc(cal_mean: np.ndarray, cap: float, backoff_steps: int = 1) -> np.ndarray:
    """Classical Conservative Margin-AMC: given reported state `r in {0,1,2,3}`, backs off to `s_conserv = max(0, r - backoff)`
    and deterministically selects the candidate with highest calibration DINOv2 whose calibration BLER at `s_conserv` <= cap
    (or minimum BLER if none <= cap).
    """
    n = cal_mean.shape[1]
    mix = np.zeros((8, n), dtype=np.float64)
    for row_idx in range(8):
        r = row_idx % 4
        s_cons = max(0, r - backoff_steps)
        bler_s = cal_mean[s_cons, :, 1]
        dino_s = cal_mean[s_cons, :, 0]
        feasible = np.flatnonzero(bler_s <= cap + 1e-12)
        if len(feasible) > 0:
            best_a = int(feasible[np.argmax(dino_s[feasible])])
        else:
            best_a = int(np.argmin(bler_s))
        mix[row_idx, best_a] = 1.0
    return mix


def build_unconstrained_2bit(cal_mean: np.ndarray, p_design: float = 0.95) -> np.ndarray:
    j = joint_law(p_design)
    util = j @ cal_mean[:, :, 0]
    n = cal_mean.shape[1]
    mix = np.zeros((8, n), dtype=np.float64)
    for r in range(8):
        a = int(np.flatnonzero(util[r] >= util[r].max() - 1e-12)[0])
        mix[r, a] = 1.0
    return mix


def simulate_trajectories(
    val_test: np.ndarray,
    static_policies: dict[str, np.ndarray],
    bocpd_bank: dict[float, np.ndarray],
    p_grid: list[float],
    p_schedule: np.ndarray,
    n_episodes: int = 400,
    hazard: float = 0.04,
    conservative_quantile: float = 0.25,
    seed: int = 20261201,
) -> dict[str, dict[str, np.ndarray]]:
    """Simulate real causal 2-bit CQI trajectories `s_0, ..., s_{T-1}` where every 2 slots (`t = 0, 2, 4, ...`)
    receiver measures `s_t` and delivers it at `t + 2` (so at slot `t >= 2`, latest report was measured at
    `t_meas = t - 2` if `t` is even else `t - 3`, age `d = 2 + (t % 2)`!).
    Online BOCPD updates belief `b(p)` over `p_grid` whenever a new report arrives (`t = 2, 4, 6, ...` -> `t_meas = 0, 2, 4, ...`)
    using exact 2-step Markov transition likelihood `P(s_{t_meas} | s_{t_meas - 2}, p) = p^2 * 1_{same} + (1 - p^2)/4`!
    Zero extra feedback bits; synchronized at TX and RX!
    """
    rng = np.random.default_rng(seed)
    T = len(p_schedule)
    n_src = val_test.shape[0]
    K_g = len(p_grid)
    p_arr = np.array(p_grid, dtype=np.float64)
    stay2 = p_arr**2  # 2-slot retention probability!

    all_names = list(static_policies.keys()) + ["online_bocpd_persist_lp"]
    acc = {name: np.zeros((n_src, 3), dtype=np.float64) for name in all_names}
    eval_slots = T - 4  # evaluate after 4-slot initial pipeline fill (`t = 4 .. T-1`)

    for ep in range(n_episodes):
        # Sample Markov state trajectory s[0..T-1]
        s = np.zeros(T, dtype=np.int64)
        s[0] = int(rng.integers(0, 4))
        for t in range(1, T):
            p_t = float(p_schedule[t])
            if rng.random() < p_t:
                s[t] = s[t - 1]
            else:
                s[t] = int(rng.integers(0, 4))

        belief = np.full(K_g, 1.0 / K_g, dtype=np.float64)
        prev_report = None
        curr_report = s[0]  # delivered at t = 2

        for t in range(2, T):
            if t % 2 == 0:
                new_report = s[t - 2]
                if prev_report is not None:
                    # Hazard mixing (changepoint prior)
                    belief = (1.0 - hazard) * belief + hazard * (1.0 / K_g)
                    same = 1.0 if (new_report == prev_report) else 0.0
                    lik = stay2 * same + (1.0 - stay2) * 0.25
                    belief = belief * lik
                    belief /= belief.sum()
                prev_report = new_report
                curr_report = new_report

            if t < 4:
                continue
            phase = t % 2  # 0 -> age 2, 1 -> age 3
            row_idx = phase * 4 + int(curr_report)
            true_s = int(s[t])

            # Conservative lower-quantile persistence selection from belief over p_grid
            cdf = np.cumsum(belief)
            g_idx = int(np.searchsorted(cdf, conservative_quantile, side="left"))
            g_idx = max(0, min(K_g - 1, g_idx))
            p_sel = p_grid[g_idx]

            v_true = val_test[:, true_s, :, :]  # [n_src, 300, 3]
            for name, mat in static_policies.items():
                w_a = mat[row_idx]  # [300]
                acc[name] += np.einsum("iam,a->im", v_true, w_a)

            w_bocpd = bocpd_bank[p_sel][row_idx]
            acc["online_bocpd_persist_lp"] += np.einsum("iam,a->im", v_true, w_bocpd)

    denom = float(n_episodes * eval_slots)
    return {name: {"per_source": acc[name] / denom} for name in all_names}


def summarize_regime(res_dict: dict[str, dict[str, np.ndarray]], draws: np.ndarray, ref_name: str = "online_bocpd_persist_lp") -> dict:
    out = {"arms": {}, "paired_vs_bocpd": {}}
    ref = res_dict[ref_name]["per_source"]
    for name, d in res_dict.items():
        ps = d["per_source"]  # [50, 3]
        arm_d = {}
        for mi, mname in enumerate(("dino_cosine", "outage_frac", "throughput_bps")):
            v = ps[:, mi]
            lo, hi = np.quantile(v[draws].mean(axis=1), [0.025, 0.975])
            arm_d[mname] = {"mean": float(v.mean()), "ci95": [float(lo), float(hi)]}
        out["arms"][name] = arm_d
        if name != ref_name:
            p_d = {}
            for mi, mname in enumerate(("dino_cosine", "outage_frac", "throughput_bps")):
                diff = ref[:, mi] - ps[:, mi]
                lo, hi = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                p_d[mname] = {"delta_mean": float(diff.mean()), "ci95": [float(lo), float(hi)]}
            out["paired_vs_bocpd"][name] = p_d
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids, candidates, val, _ = load_real_nest_matrix()

    # Exact Codex `582038a` split (`digital-feedback-20261123|<source_id>`)
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(("digital-feedback-20261123|" + ids[i]).encode()).digest())
    train_idx, test_idx = order[:50], order[50:]
    cal_mean = val[train_idx].mean(axis=0)  # [4, 300, 3]
    val_test = val[test_idx]  # [50, 4, 300, 3]
    draws = np.random.default_rng(2026112381).integers(len(test_idx), size=(5000, len(test_idx)))

    p_grid = [0.60, 0.72, 0.82, 0.90, 0.95]
    summary = {
        "dataset": str(CAL_ROOT),
        "logical_frames": 120000,
        "calibration_sources": 50,
        "evaluation_sources": 50,
        "caps": {},
    }

    sched_slow = np.full(164, 0.95, dtype=np.float64)
    sched_fast = np.full(164, 0.60, dtype=np.float64)
    sched_switch = np.concatenate([
        np.full(44, 0.95),
        np.full(40, 0.60),
        np.full(40, 0.95),
        np.full(40, 0.60),
    ])

    for cap in (0.01, 0.05):
        backoff = 2 if cap <= 0.01 else 1
        static_pols = {
            "static_safe_lp": solve_static_lp(cal_mean, cap),
            "unconstrained_2bit_slow": build_unconstrained_2bit(cal_mean, 0.95),
            "conventional_backoff_amc": build_conventional_backoff_amc(cal_mean, cap, backoff_steps=backoff),
            "throughput_stale_lp_slow": solve_single_p_lp(cal_mean, 0.95, cap, objective_col=2),
            "throughput_minimax_lp": None,
            "fixed_slow_lp": solve_single_p_lp(cal_mean, 0.95, cap, objective_col=0),
            "fixed_fast_lp": solve_single_p_lp(cal_mean, 0.60, cap, objective_col=0),
            "fixed_minimax_robust_lp": solve_minimax_robust_lp(cal_mean, [0.60, 0.95], cap),
        }
        # Also add Throughput-Optimal Minimax Robust LP!
        n = cal_mean.shape[1]
        tp_utils = [joint_law(p) @ cal_mean[:, :, 2] for p in (0.60, 0.95)]
        tp_losses = [(joint_law(p) @ cal_mean[:, :, 1]).reshape(1, -1) for p in (0.60, 0.95)]
        fit_tp = linprog(
            -np.mean(tp_utils, axis=0).ravel(),
            A_ub=np.vstack(tp_losses),
            b_ub=np.full(2, cap),
            A_eq=np.kron(np.eye(8), np.ones(n)),
            b_eq=np.ones(8),
            bounds=(0.0, 1.0),
            method="highs",
        )
        tp_mm = fit_tp.x.reshape(8, n).clip(0.0, 1.0)
        tp_mm /= tp_mm.sum(axis=1, keepdims=True)
        static_pols["throughput_minimax_lp"] = tp_mm

        bocpd_bank = {pg: solve_single_p_lp(cal_mean, pg, cap, objective_col=0) for pg in p_grid}

        # Exact stationary check for fixed policies
        exact_stationary = {}
        for p_act in (0.95, 0.60):
            j_act = joint_law(p_act)
            exact_stationary[f"p_{p_act:.2f}"] = {}
            for name, mat in static_pols.items():
                ps = np.einsum("rs,ra,isam->im", j_act, mat, val_test, optimize=True)
                exact_stationary[f"p_{p_act:.2f}"][name] = {
                    "dino_cosine": float(ps[:, 0].mean()),
                    "outage_frac": float(ps[:, 1].mean()),
                    "throughput_bps": float(ps[:, 2].mean()),
                }

        res_slow = simulate_trajectories(val_test, static_pols, bocpd_bank, p_grid, sched_slow, n_episodes=500, seed=20261201)
        res_fast = simulate_trajectories(val_test, static_pols, bocpd_bank, p_grid, sched_fast, n_episodes=500, seed=20261202)
        res_sw = simulate_trajectories(val_test, static_pols, bocpd_bank, p_grid, sched_switch, n_episodes=500, seed=20261203)

        cap_key = f"cap_{int(round(cap * 100))}pct"
        summary["caps"][cap_key] = {
            "exact_stationary_fixed_tables": exact_stationary,
            "traj_stationary_p095": summarize_regime(res_slow, draws),
            "traj_stationary_p060": summarize_regime(res_fast, draws),
            "traj_switching_095_060": summarize_regime(res_sw, draws),
        }
        for rname, rsum in [
            ("p=0.95", summary["caps"][cap_key]["traj_stationary_p095"]),
            ("p=0.60", summary["caps"][cap_key]["traj_stationary_p060"]),
            ("switch", summary["caps"][cap_key]["traj_switching_095_060"]),
        ]:
            a = rsum["arms"]
            print(
                f"[{cap_key} {rname}] "
                f"BOCPD: DINO={a['online_bocpd_persist_lp']['dino_cosine']['mean']:.4f} (out={a['online_bocpd_persist_lp']['outage_frac']['mean']*100:.2f}%) | "
                f"MinimaxLP: DINO={a['fixed_minimax_robust_lp']['dino_cosine']['mean']:.4f} (out={a['fixed_minimax_robust_lp']['outage_frac']['mean']*100:.2f}%) | "
                f"SlowLP: DINO={a['fixed_slow_lp']['dino_cosine']['mean']:.4f} (out={a['fixed_slow_lp']['outage_frac']['mean']*100:.2f}%) | "
                f"TpMinimax: DINO={a['throughput_minimax_lp']['dino_cosine']['mean']:.4f} (out={a['throughput_minimax_lp']['outage_frac']['mean']*100:.2f}%) | "
                f"BackoffAMC: DINO={a['conventional_backoff_amc']['dino_cosine']['mean']:.4f} (out={a['conventional_backoff_amc']['outage_frac']['mean']*100:.2f}%) | "
                f"StaticLP: DINO={a['static_safe_lp']['dino_cosine']['mean']:.4f} (out={a['static_safe_lp']['outage_frac']['mean']*100:.2f}%)",
                flush=True,
            )

    summary["elapsed_sec"] = time.time() - t0
    out_path = OUT_DIR / "nest_realframe_nomercy_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved {out_path} in {summary['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
