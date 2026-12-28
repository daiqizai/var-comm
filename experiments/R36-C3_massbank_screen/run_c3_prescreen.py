#!/usr/bin/env python3
"""R36-C3 MassBank Europe 2026.03 Assignment-Market Upper-Bound Pre-Screen.

Implements BINDING C3.3–C3.9 from rounds/R36/reviews/R36_adversarial_review.md:
- Full-spectrum L2 normalization fixed before selection/masking (C3-05).
- Modified cosine compatibility (direct + precursor-shifted counted once, C3-06).
- Exact analytical relaxed-row optimizer T_0^(k) = TopK(E_Q[max_j m_j w_{ij}]) (C3-08).
- Exact connected-component bipartite matching via scipy.optimize.linear_sum_assignment (C3-07).
- Non-negativity verification U_Q(T) - F_Q(T) >= -1e-12 on every query (C3-09).
- Co-primary workloads Uniform (64 refs) & Retrieval (20 nearest precursor) + Window100Da sensitivity (C3-10).
- All 6 primary cells at eps=0.02 Da (plus eps=0.05 Da sensitivity), zero-match queries retained (C3-11).
- Diagnostic baselines: TOP_INTENSITY, T0_RELAXED, and GREEDY_EXACT on independent 50-source panel (C3.8).
- 10,000 paired DEV-group cluster-bootstrap replicates with 1-based 500th / 9500th quantiles (G04, G08).
"""
import argparse
import collections
import csv
import datetime
import hashlib
import json
import math
import os
import time
import numpy as np
from scipy.optimize import linear_sum_assignment


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def seed_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")


def build_compat_adj(src_mzs, src_ints, src_prec, ref_mzs, ref_ints, ref_prec, eps: float):
    """Return adjacency dict: src_idx -> list of (ref_idx, weight), counting direct+shifted once."""
    n_s = len(src_mzs)
    n_r = len(ref_mzs)
    delta_p = src_prec - ref_prec

    # Two-pointer sweeps on sorted mzs: direct (y_j near x_i) and shifted (y_j near x_i - delta_p)
    adj = {}
    j_lo_d = 0
    j_lo_s = 0
    for i in range(n_s):
        xi = src_mzs[i]
        ai = src_ints[i]
        # Direct
        while j_lo_d < n_r and ref_mzs[j_lo_d] < xi - eps:
            j_lo_d += 1
        hits = None
        j = j_lo_d
        while j < n_r and ref_mzs[j] <= xi + eps:
            if hits is None:
                hits = set()
            hits.add(j)
            j += 1
        # Shifted: |(x_i - p_x) - (y_j - p_y)| <= eps  <=>  |y_j - (x_i - delta_p)| <= eps
        target = xi - delta_p
        while j_lo_s < n_r and ref_mzs[j_lo_s] < target - eps:
            j_lo_s += 1
        j = j_lo_s
        while j < n_r and ref_mzs[j] <= target + eps:
            if hits is None:
                hits = set()
            hits.add(j)
            j += 1
        if hits:
            adj[i] = [(r_idx, ai * ref_ints[r_idx]) for r_idx in hits]
    return adj


def analytical_relaxed_row_exp(adj, n_src: int, p_avail: float):
    """Exact E[max_j m_j w_{ij}] = sum_{r>=1} p(1-p)^{r-1} w_{(r)} for each source peak i."""
    out = np.zeros(n_src, dtype=np.float64)
    q = 1.0 - p_avail
    for i, edges in adj.items():
        ws = sorted((w for _, w in edges), reverse=True)
        acc = 0.0
        coeff = p_avail
        for w in ws:
            acc += coeff * w
            coeff *= q
        out[i] = acc
    return out


def solve_masked_matching(selected_src_indices, adj, ref_mask):
    """Exact U_Q(T), F_Q(T), and connected-component score breakdown on masked bipartite graph."""
    # Filter edges to selected_src_indices & active ref peaks
    active_edges = {}
    rev_adj = collections.defaultdict(list)
    u_val = 0.0
    for i in selected_src_indices:
        edges = adj.get(i)
        if not edges:
            continue
        kept = [(j, w) for j, w in edges if ref_mask[j] and w > 0.0]
        if kept:
            active_edges[i] = kept
            u_val += max(w for _, w in kept)
            for j, _ in kept:
                rev_adj[j].append(i)

    if not active_edges:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0

    # Connected components on bipartite graph (source nodes in active_edges, ref nodes in rev_adj)
    visited_s = set()
    visited_r = set()
    f_total = 0.0
    mass_s1 = 0.0
    mass_s2 = 0.0
    mass_s3p = 0.0
    n_edges = sum(len(v) for v in active_edges.values())

    for s0 in active_edges:
        if s0 in visited_s:
            continue
        comp_s = []
        comp_r = []
        q = collections.deque([("s", s0)])
        visited_s.add(s0)
        while q:
            kind, node = q.popleft()
            if kind == "s":
                comp_s.append(node)
                for r_idx, _ in active_edges[node]:
                    if r_idx not in visited_r:
                        visited_r.add(r_idx)
                        q.append(("r", r_idx))
            else:
                comp_r.append(node)
                for s_idx in rev_adj[node]:
                    if s_idx not in visited_s:
                        visited_s.add(s_idx)
                        q.append(("s", s_idx))

        ns = len(comp_s)
        nr = len(comp_r)
        if ns == 1:
            fc = max(w for _, w in active_edges[comp_s[0]])
        elif nr == 1:
            r0 = comp_r[0]
            fc = max(w for s in comp_s for j, w in active_edges[s] if j == r0)
        else:
            r_map = {r: idx for idx, r in enumerate(comp_r)}
            # Pad with dummy unmatched columns (0 weight) so unmatched is always allowed
            cost = np.zeros((ns, nr + ns), dtype=np.float64)
            for si, s in enumerate(comp_s):
                for j, w in active_edges[s]:
                    cost[si, r_map[j]] = -w
            row_ind, col_ind = linear_sum_assignment(cost)
            fc = float(-cost[row_ind, col_ind].sum())

        f_total += fc
        if ns == 1:
            mass_s1 += fc
        elif ns == 2:
            mass_s2 += fc
        else:
            mass_s3p += fc

    return u_val, f_total, mass_s1, mass_s2, mass_s3p, n_edges


def cluster_bootstrap_stats(vals_gap, vals_m3_num, vals_m3_den, n_boot: int, salt: str, lcb_idx: int, ucb_idx: int):
    n = len(vals_gap)
    rng = np.random.default_rng(seed_u64(salt))
    idx = rng.integers(0, n, size=(n_boot, n))
    gap_boot = vals_gap[idx].mean(axis=1)
    gap_boot.sort()
    m3_num_boot = vals_m3_num[idx].sum(axis=1)
    m3_den_boot = vals_m3_den[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        m3_boot = np.where(m3_den_boot > 0.0, m3_num_boot / m3_den_boot, np.nan)
    valid_m3 = m3_boot[~np.isnan(m3_boot)]
    valid_m3.sort()
    if len(valid_m3) == n_boot:
        m3_lcb = float(valid_m3[lcb_idx - 1])
        m3_ucb = float(valid_m3[ucb_idx - 1])
    else:
        m3_lcb = None
        m3_ucb = None
    return {
        "gap_lcb_95": float(gap_boot[lcb_idx - 1]),
        "gap_ucb_95": float(gap_boot[ucb_idx - 1]),
        "m3_lcb_95": m3_lcb,
        "m3_ucb_95": m3_ucb,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--private-in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    with open(args.prereg, "r") as f:
        cfg = json.load(f)
    with open(os.path.join(args.private_in_dir, "lib_ref_spectra.json"), "r") as f:
        lib_refs = json.load(f)
    with open(os.path.join(args.private_in_dir, "dev_screen_spectra.json"), "r") as f:
        dev_srcs = json.load(f)

    n_lib = len(lib_refs)
    n_dev = len(dev_srcs)
    assert n_lib == int(cfg["split"]["lib_ref_count"])
    assert n_dev >= int(cfg["split"]["dev_screen_min"])

    p_avail = float(cfg["matching"]["availability_prob"])
    ks = [int(k) for k in cfg["matching"]["peak_counts_k"]]
    eps_list = [float(cfg["matching"]["primary_tolerance_da"]), float(cfg["matching"]["sensitivity_tolerance_da"])]
    unif_n = int(cfg["matching"]["workloads"]["Uniform"]["n_refs"])
    unif_salt = cfg["matching"]["workloads"]["Uniform"]["ref_seed_salt"]
    ret_n = int(cfg["matching"]["workloads"]["Retrieval"]["n_refs"])
    win100 = float(cfg["matching"]["workloads"]["Window100Da_sensitivity"]["max_abs_delta_precursor_da"])
    mask_salt = cfg["matching"]["eval_mask_salt"]
    tol_neg = float(cfg["decision_gates"]["nonnegativity_tol"])

    # Pre-register independent 50-source diagnostic greedy panel (C3.8)
    diag_salt = cfg["matching"]["diagnostic_panel_salt"]
    diag_n = int(cfg["matching"]["diagnostic_greedy_panel_size"])
    diag_gids = set(
        sorted((s["group_id"] for s in dev_srcs), key=lambda g: (sha256_hex(f"{diag_salt}|{g}"), g))[:diag_n]
    )

    # Precompute workload reference index lists per DEV source (identical across eps and k!)
    lib_precs = np.array([r["precursor_mz"] for r in lib_refs], dtype=np.float64)
    lib_accs = [r["accession"] for r in lib_refs]

    workloads_per_src = []
    for s in dev_srcs:
        gid = s["group_id"]
        # Uniform: 64 distinct refs sampled via deterministic hash order
        unif_order = sorted(range(n_lib), key=lambda j: (sha256_hex(f"{unif_salt}|{gid}|{lib_accs[j]}"), lib_accs[j]))
        unif_refs = unif_order[:unif_n]
        # Retrieval: 20 closest precursor_mz, tie-break by accession
        ret_order = sorted(range(n_lib), key=lambda j: (abs(s["precursor_mz"] - lib_precs[j]), lib_accs[j]))
        ret_refs = ret_order[:ret_n]
        # Window 100 Da sensitivity
        w100_refs = [j for j in range(n_lib) if abs(s["precursor_mz"] - lib_precs[j]) <= win100]
        workloads_per_src.append({
            "Uniform": unif_refs,
            "Retrieval": ret_refs,
            "Window100Da": w100_refs,
        })

    # Pre-generate deterministic evaluation masks for all referenced (src_idx, ref_idx) pairs
    mask_cache = {}
    def get_mask(gid: str, ref_idx: int):
        key = (gid, ref_idx)
        m = mask_cache.get(key)
        if m is None:
            rng = np.random.default_rng(seed_u64(f"{mask_salt}|{gid}|{lib_accs[ref_idx]}"))
            m = (rng.random(lib_refs[ref_idx]["n_peaks"]) < p_avail)
            mask_cache[key] = m
        return m

    os.makedirs(args.out_dir, exist_ok=True)
    per_source_rows = []
    diag_panel_rows = []
    summary_cells = {}
    min_uf_diff_seen = 0.0
    max_comp_reconstruct_err = 0.0

    for eps in eps_list:
        eps_key = f"{eps:.2f}Da"
        summary_cells[eps_key] = {}

        # Cache adjacency graphs per (src_idx, ref_idx) for this eps
        adj_cache = {}
        def get_adj(si: int, ri: int):
            key = (si, ri)
            a = adj_cache.get(key)
            if a is None:
                s = dev_srcs[si]
                r = lib_refs[ri]
                a = build_compat_adj(s["mzs"], s["norm_ints"], s["precursor_mz"],
                                     r["mzs"], r["norm_ints"], r["precursor_mz"], eps)
                adj_cache[key] = a
            return a

        for w_name in ["Uniform", "Retrieval", "Window100Da"]:
            summary_cells[eps_key][w_name] = {}

            # Storage per k across DEV sources
            per_k_stats = {
                k: {
                    "t0_u": np.zeros(n_dev),
                    "t0_f": np.zeros(n_dev),
                    "t0_gap": np.zeros(n_dev),
                    "t0_m1": np.zeros(n_dev),
                    "t0_m2": np.zeros(n_dev),
                    "t0_m3p": np.zeros(n_dev),
                    "tint_f": np.zeros(n_dev),
                    "tint_gap_vs_u0": np.zeros(n_dev),
                    "zero_edge_frac": np.zeros(n_dev),
                    "zero_score_frac": np.zeros(n_dev),
                    "nonzero_gap_sum": 0.0,
                    "nonzero_q_count": 0,
                    "total_q_count": 0,
                    "adduct_match_gap_sum": 0.0,
                    "adduct_match_q": 0,
                    "adduct_diff_gap_sum": 0.0,
                    "adduct_diff_q": 0,
                }
                for k in ks
            }
            full_m3p_num = np.zeros(n_dev)
            full_f_den = np.zeros(n_dev)
            empty_window_count = 0
            ref_counts = []
            prec_dists = []

            for si, s in enumerate(dev_srcs):
                gid = s["group_id"]
                refs = workloads_per_src[si][w_name]
                ref_counts.append(len(refs))
                if len(refs) == 0:
                    empty_window_count += 1
                    continue

                n_s = s["n_peaks"]
                assert n_s >= 38, f"DEV source {gid} has < 38 peaks!"

                # Compute exact analytical relaxed row expectations u_i over refs in this workload (C3.4)
                u_exp = np.zeros(n_s, dtype=np.float64)
                for ri in refs:
                    prec_dists.append(abs(s["precursor_mz"] - lib_refs[ri]["precursor_mz"]))
                    adj = get_adj(si, ri)
                    u_exp += analytical_relaxed_row_exp(adj, n_s, p_avail)
                u_exp /= len(refs)

                # Rank source peaks: T_0^(k) by (-u_i, i); T_INT^(k) by (-a_i, i)
                order_u = sorted(range(n_s), key=lambda i: (-u_exp[i], i))
                order_int = sorted(range(n_s), key=lambda i: (-s["norm_ints"][i], i))

                # Full uncompressed source spectrum component breakdown
                all_idx = list(range(n_s))
                f_full_sum = 0.0
                m3_full_sum = 0.0
                for ri in refs:
                    adj = get_adj(si, ri)
                    mask = get_mask(gid, ri)
                    _, ff, _, _, m3f, _ = solve_masked_matching(all_idx, adj, mask)
                    f_full_sum += ff
                    m3_full_sum += m3f
                full_f_den[si] = f_full_sum / len(refs)
                full_m3p_num[si] = m3_full_sum / len(refs)

                for k in ks:
                    t0_sel = order_u[:k]
                    tint_sel = order_int[:k]
                    assert len(set(t0_sel)) == k and len(set(tint_sel)) == k

                    u_sum = f_sum = m1_sum = m2_sum = m3_sum = 0.0
                    f_int_sum = 0.0
                    ze_cnt = zs_cnt = 0
                    st = per_k_stats[k]

                    for ri in refs:
                        adj = get_adj(si, ri)
                        mask = get_mask(gid, ri)
                        u_q, f_q, m1_q, m2_q, m3_q, n_e = solve_masked_matching(t0_sel, adj, mask)
                        diff_q = u_q - f_q
                        if diff_q < min_uf_diff_seen:
                            min_uf_diff_seen = diff_q
                        assert diff_q >= tol_neg, f"Negative U-F={diff_q} at {gid}, ref={ri}"
                        comp_err = abs(f_q - (m1_q + m2_q + m3_q))
                        if comp_err > max_comp_reconstruct_err:
                            max_comp_reconstruct_err = comp_err
                        assert comp_err <= 1e-11

                        u_sum += u_q
                        f_sum += f_q
                        m1_sum += m1_q
                        m2_sum += m2_q
                        m3_sum += m3_q
                        if n_e == 0:
                            ze_cnt += 1
                        if f_q <= 0.0:
                            zs_cnt += 1
                        else:
                            st["nonzero_gap_sum"] += diff_q
                            st["nonzero_q_count"] += 1
                        st["total_q_count"] += 1
                        if s["precursor_type"] == lib_refs[ri]["precursor_type"] and s["precursor_type"] != "UNKNOWN":
                            st["adduct_match_gap_sum"] += diff_q
                            st["adduct_match_q"] += 1
                        else:
                            st["adduct_diff_gap_sum"] += diff_q
                            st["adduct_diff_q"] += 1

                        _, f_int_q, _, _, _, _ = solve_masked_matching(tint_sel, adj, mask)
                        f_int_sum += f_int_q

                    nr = float(len(refs))
                    st["t0_u"][si] = u_sum / nr
                    st["t0_f"][si] = f_sum / nr
                    st["t0_gap"][si] = (u_sum - f_sum) / nr
                    st["t0_m1"][si] = m1_sum / nr
                    st["t0_m2"][si] = m2_sum / nr
                    st["t0_m3p"][si] = m3_sum / nr
                    st["tint_f"][si] = f_int_sum / nr
                    st["tint_gap_vs_u0"][si] = (u_sum - f_int_sum) / nr

                    st["zero_edge_frac"][si] = ze_cnt / nr
                    st["zero_score_frac"][si] = zs_cnt / nr

                    if eps == eps_list[0] and w_name in ("Uniform", "Retrieval"):
                        per_source_rows.append({
                            "eps_da": eps,
                            "workload": w_name,
                            "k": k,
                            "group_id": gid,
                            "accession": s["accession"],
                            "n_peaks": n_s,
                            "n_refs": len(refs),
                            "t0_U": round(st["t0_u"][si], 8),
                            "t0_F": round(st["t0_f"][si], 8),
                            "t0_gap": round(st["t0_gap"][si], 8),
                            "t0_m1": round(st["t0_m1"][si], 8),
                            "t0_m2": round(st["t0_m2"][si], 8),
                            "t0_m3p": round(st["t0_m3p"][si], 8),
                            "tint_F": round(st["tint_f"][si], 8),
                            "zero_edge_frac": round(st["zero_edge_frac"][si], 6),
                            "zero_score_frac": round(st["zero_score_frac"][si], 6),
                        })

                # Diagnostic greedy exact-assignment selector on 50-source panel at primary eps=0.02 Da (C3.8)
                if eps == eps_list[0] and w_name in ("Uniform", "Retrieval") and gid in diag_gids:
                    # Run incremental greedy on the same references with separate training masks (no leakage to eval masks!)
                    train_masks = {}
                    for ri in refs:
                        rng_tr = np.random.default_rng(seed_u64(f"R36-C3|diag_train_mask|v1|{gid}|{lib_accs[ri]}"))
                        train_masks[ri] = (rng_tr.random(lib_refs[ri]["n_peaks"]) < p_avail)
                    chosen = []
                    chosen_set = set()
                    cand_pool = order_u[: min(n_s, 64)]  # all peaks with nonzero u_exp or top 64
                    cand_pool = [i for i in cand_pool if u_exp[i] > 0.0]
                    if len(cand_pool) < max(ks):
                        for i in order_u:
                            if i not in cand_pool:
                                cand_pool.append(i)
                            if len(cand_pool) >= max(ks):
                                break
                    for step in range(max(ks)):
                        best_i = None
                        best_sc = -1.0
                        for ci in cand_pool:
                            if ci in chosen_set:
                                continue
                            trial = chosen + [ci]
                            sc = 0.0
                            for ri in refs:
                                _, fq, _, _, _, _ = solve_masked_matching(trial, get_adj(si, ri), train_masks[ri])
                                sc += fq
                            if sc > best_sc + 1e-15 or (abs(sc - best_sc) <= 1e-15 and (best_i is None or ci < best_i)):
                                best_sc = sc
                                best_i = ci
                        chosen.append(best_i)
                        chosen_set.add(best_i)
                        if (step + 1) in ks:
                            k_now = step + 1
                            f_eval_greedy = 0.0
                            for ri in refs:
                                _, fq, _, _, _, _ = solve_masked_matching(chosen, get_adj(si, ri), get_mask(gid, ri))
                                f_eval_greedy += fq
                            f_eval_greedy /= len(refs)
                            diag_panel_rows.append({
                                "workload": w_name,
                                "k": k_now,
                                "group_id": gid,
                                "t0_F": round(per_k_stats[k_now]["t0_f"][si], 8),
                                "tint_F": round(per_k_stats[k_now]["tint_f"][si], 8),
                                "greedy_F": round(f_eval_greedy, 8),
                                "greedy_minus_t0": round(f_eval_greedy - per_k_stats[k_now]["t0_f"][si], 8),
                            })

            # Aggregate across valid DEV sources (for Uniform & Retrieval all 600 are non-empty!)
            valid_mask = np.array([rc > 0 for rc in ref_counts], dtype=bool)
            n_valid = int(valid_mask.sum())
            full_f_sum_all = float(full_f_den[valid_mask].sum())
            full_m3p_share = float(full_m3p_num[valid_mask].sum() / full_f_sum_all) if full_f_sum_all > 0 else None

            for k in ks:
                st = per_k_stats[k]
                gap_arr = st["t0_gap"][valid_mask]
                f_arr = st["t0_f"][valid_mask]
                u_arr = st["t0_u"][valid_mask]
                m1_arr = st["t0_m1"][valid_mask]
                m2_arr = st["t0_m2"][valid_mask]
                m3_arr = st["t0_m3p"][valid_mask]
                tint_f_arr = st["tint_f"][valid_mask]

                mean_gap = float(gap_arr.mean()) if n_valid > 0 else 0.0
                mean_f = float(f_arr.mean()) if n_valid > 0 else 0.0
                mean_u = float(u_arr.mean()) if n_valid > 0 else 0.0
                mean_tint_f = float(tint_f_arr.mean()) if n_valid > 0 else 0.0
                f_tot = float(f_arr.sum())
                m1_share = float(m1_arr.sum() / f_tot) if f_tot > 0 else None
                m2_share = float(m2_arr.sum() / f_tot) if f_tot > 0 else None
                m3_share = float(m3_arr.sum() / f_tot) if f_tot > 0 else None

                boot = cluster_bootstrap_stats(
                    gap_arr, m3_arr, f_arr,
                    int(cfg["bootstrap"]["n_replicates"]),
                    f"{cfg['bootstrap']['seed_salt']}|{eps_key}|{w_name}|{k}",
                    int(cfg["bootstrap"]["lcb_one_based_index"]),
                    int(cfg["bootstrap"]["ucb_one_based_index"]),
                ) if n_valid > 0 else {}

                # Cell decision per BINDING C3.9
                if m3_share is None:
                    cell_verdict = "FAIL_ZERO_SCORE_SUPPORT"
                elif mean_gap < float(cfg["decision_gates"]["min_relaxed_gap_delta_max"]):
                    cell_verdict = "KILL_BY_RELAXED_BOUND"
                elif m3_share < float(cfg["decision_gates"]["min_three_source_component_mass"]):
                    cell_verdict = "KILL_BY_COMPONENT_STRUCTURE"
                else:
                    cell_verdict = "SCREEN_POSITIVE"

                summary_cells[eps_key][w_name][str(k)] = {
                    "n_valid_sources": n_valid,
                    "empty_window_sources": empty_window_count,
                    "mean_refs_per_source": float(np.mean(ref_counts)),
                    "mean_t0_U": mean_u,
                    "mean_t0_F": mean_f,
                    "mean_relaxed_gap_delta_max": mean_gap,
                    "gap_95_boot_ci": [boot.get("gap_lcb_95"), boot.get("gap_ucb_95")],
                    "mean_tint_F": mean_tint_f,
                    "mean_u0_minus_tint_F": float(st["tint_gap_vs_u0"][valid_mask].mean()) if n_valid > 0 else 0.0,
                    "m1_share": m1_share,
                    "m2_share": m2_share,
                    "m3_plus_share": m3_share,
                    "m3_plus_95_boot_ci": [boot.get("m3_lcb_95"), boot.get("m3_ucb_95")],
                    "full_spectrum_m3_plus_share": full_m3p_share,
                    "zero_edge_query_frac": float(st["zero_edge_frac"][valid_mask].mean()) if n_valid > 0 else 0.0,
                    "zero_score_query_frac": float(st["zero_score_frac"][valid_mask].mean()) if n_valid > 0 else 0.0,
                    "conditional_nonzero_gap": (
                        st["nonzero_gap_sum"] / st["nonzero_q_count"] if st["nonzero_q_count"] > 0 else 0.0
                    ),
                    "adduct_match_gap": (
                        st["adduct_match_gap_sum"] / st["adduct_match_q"] if st["adduct_match_q"] > 0 else None
                    ),
                    "adduct_diff_gap": (
                        st["adduct_diff_gap_sum"] / st["adduct_diff_q"] if st["adduct_diff_q"] > 0 else None
                    ),
                    "precursor_dist_quantiles_da": (
                        [float(np.quantile(prec_dists, q)) for q in (0.1, 0.5, 0.9)] if prec_dists else []
                    ),
                    "cell_verdict": cell_verdict,
                }

    # Summarize diagnostic 50-source greedy panel
    diag_summary = {}
    for w_name in ("Uniform", "Retrieval"):
        diag_summary[w_name] = {}
        for k in ks:
            sub = [r for r in diag_panel_rows if r["workload"] == w_name and r["k"] == k]
            if sub:
                diag_summary[w_name][str(k)] = {
                    "n_panel": len(sub),
                    "mean_t0_F": float(np.mean([r["t0_F"] for r in sub])),
                    "mean_tint_F": float(np.mean([r["tint_F"] for r in sub])),
                    "mean_greedy_F": float(np.mean([r["greedy_F"] for r in sub])),
                    "mean_greedy_minus_t0": float(np.mean([r["greedy_minus_t0"] for r in sub])),
                    "max_greedy_minus_t0": float(np.max([r["greedy_minus_t0"] for r in sub])),
                }

    # Global decision across the 6 primary cells at 0.02 Da
    primary_verdicts = {}
    for w_name in ("Uniform", "Retrieval"):
        for k in ks:
            primary_verdicts[f"0.02Da|{w_name}|k={k}"] = summary_cells["0.02Da"][w_name][str(k)]["cell_verdict"]

    n_pass = sum(1 for v in primary_verdicts.values() if v == "SCREEN_POSITIVE")
    overall_decision = "ADVANCE_TO_STAGE2_REVIEW" if n_pass == 6 else (
        "KILL_ALL_6_PRIMARY_CELLS" if n_pass == 0 else f"PARTIAL_PASS_{n_pass}_OF_6_NEEDS_NEW_PREREG"
    )

    # Save raw CSV logs + summary JSON
    csv_path = os.path.join(args.out_dir, "per_source_metrics.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_source_rows[0].keys()))
        w.writeheader()
        w.writerows(per_source_rows)

    diag_csv = os.path.join(args.out_dir, "diag_greedy_panel.csv")
    if diag_panel_rows:
        with open(diag_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(diag_panel_rows[0].keys()))
            w.writeheader()
            w.writerows(diag_panel_rows)

    results = {
        "experiment_id": "R36-C3",
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 2),
        "n_lib_ref": n_lib,
        "n_dev_screen": n_dev,
        "invariants": {
            "min_U_minus_F_seen": min_uf_diff_seen,
            "max_component_sum_error": max_comp_reconstruct_err,
            "all_nonnegative_within_tol": min_uf_diff_seen >= tol_neg,
        },
        "primary_6_cell_verdicts": primary_verdicts,
        "n_primary_cells_passed": n_pass,
        "overall_decision": overall_decision,
        "cells": summary_cells,
        "diagnostic_50_source_greedy_panel": diag_summary,
    }
    with open(os.path.join(args.out_dir, "results_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps({
        "overall_decision": overall_decision,
        "wall_seconds": results["wall_seconds"],
        "primary_6_cell_verdicts": primary_verdicts,
        "0.02Da_summary": {
            w: {
                str(k): {
                    "delta_max": round(summary_cells["0.02Da"][w][str(k)]["mean_relaxed_gap_delta_max"], 6),
                    "ci95": [round(x, 6) if x is not None else None for x in summary_cells["0.02Da"][w][str(k)]["gap_95_boot_ci"]],
                    "m3_share": round(summary_cells["0.02Da"][w][str(k)]["m3_plus_share"], 6) if summary_cells["0.02Da"][w][str(k)]["m3_plus_share"] is not None else None,
                    "t0_F": round(summary_cells["0.02Da"][w][str(k)]["mean_t0_F"], 6),
                    "tint_F": round(summary_cells["0.02Da"][w][str(k)]["mean_tint_F"], 6),
                }
                for k in ks
            }
            for w in ("Uniform", "Retrieval")
        },
        "diagnostic_greedy_panel": diag_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
