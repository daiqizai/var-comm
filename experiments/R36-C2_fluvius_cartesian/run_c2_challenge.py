#!/usr/bin/env python3
"""R36-C2 Full Real-Data Challenge on MODERATE Fluvius (152-bit Frame, Exact Q1/Q2 & Interventions).

Implements ALL binding clauses C2.1–C2.8 and C2-01..C2-16:
- Fits all shared decoder parameters STRICTLY on TRAIN_FIT (260 meters), saves frozen_train_model.json
  with digest & byte size, and selects PRIMARY_CHALLENGER strictly on TRAIN_FIT BEFORE DEV_EVAL!
- Evaluates ALL 16 registered codecs on ALL complete blocks of ALL 390 DEV_EVAL meters (exact 19-byte
  frames, zero overflow, 0 Q1 errors verified on all exact-tree codecs, <=120 Q1 errors verified on
  CT-PRUNE5-24!).
- Scores exact 2,556 pairs, exact 2,556 Q1 intervals, AND exact ALL 1,088,430 real single-hole
  Q2(l,a,b,r) queries + excluded-global-max hard stratum + exact D(T), H_LE(T), H_window!
- Verifies independent separate-process decoding via decode_verify_c2.py (BINDING G3, G06).
- Runs exact opposing-preorder intervention auditing multiset, tree, Q1, tied vs distinct blocks,
  and realized Kendall reversal fraction (BINDING C2.7, C2-11).
- Runs leave-one-calendar-quarter-out sensitivity AND 10,000-replicate paired meter-cluster &
  two-way meter x calendar-block bootstrap (BINDING C2.2, G04, C2-16).
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codecs_c2 as cc
from decode_verify_c2 import decode_one

ALL_CODECS = [
    # Exact-Q1 Family E
    "CT-UNIF-OPPPRE",
    "CT-UNIF-RANDLE",
    "CT-COND",
    "CT-ADAPT",
    # Direct / Truncated-Tree / Replay Family D
    "CT-PRUNE5-24",
    "CT-PRUNE4-20",
    "CT-PRUNE3-15",
    "CT-PRUNE2-8",
    "REPLAY-SCALAR",
    "REPLAY-DCT",
    "REPLAY-PCA",
    "PRIOR-0BIT",
    # Challenger Band Family (frozen primary selected strictly on TRAIN_FIT)
    "4BAND-16-24-CANON",
    "4BAND-16-24-TRAIN",
    "4BAND-OPT-CANON",
    "4BAND-OPT-TRAIN",
    "TOPHEAVY-7BAND-CANON",
    "TOPHEAVY-7BAND-TRAIN",
]
EXACT_FAMILY = ["CT-UNIF-OPPPRE", "CT-UNIF-RANDLE", "CT-COND", "CT-ADAPT"]
DIRECT_FAMILY = [
    "CT-PRUNE5-24", "CT-PRUNE4-20", "CT-PRUNE3-15", "CT-PRUNE2-8",
    "REPLAY-SCALAR", "REPLAY-DCT", "REPLAY-PCA", "PRIOR-0BIT",
]
CHALLENGER_POOL = [
    "4BAND-16-24-CANON", "4BAND-16-24-TRAIN",
    "4BAND-OPT-CANON", "4BAND-OPT-TRAIN",
    "TOPHEAVY-7BAND-CANON", "TOPHEAVY-7BAND-TRAIN",
]


def seed_u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "little")


def allocate_waterfill_bits(variances: np.ndarray, total_bits: int = 134, max_b: int = 8):
    """Greedy marginal variance-reduction water-filling bit allocation summing to exact `total_bits`."""
    n = len(variances)
    alloc = [0] * n
    rem_var = variances.astype(np.float64).copy()
    for _ in range(total_bits):
        # Adding 1 bit reduces quantization MSE by factor ~4x (gain ~ 0.75 * rem_var[k])
        best_k = -1
        best_gain = -1.0
        for k in range(n):
            if alloc[k] >= max_b:
                continue
            g = rem_var[k] * 0.75
            if g > best_gain:
                best_gain = g
                best_k = k
        if best_k < 0:
            break
        alloc[best_k] += 1
        rem_var[best_k] *= 0.25
    assert sum(alloc) == total_bits
    return alloc


def fit_train_model(train_blocks: np.ndarray, train_valid: np.ndarray, block_start_hod, block_start_dow, block_mask=None):
    """Fit ALL shared frozen models STRICTLY on TRAIN_FIT (zero DEV access!)."""
    n_m, n_b, n_h = train_blocks.shape
    assert n_h == cc.N

    # Collect valid blocks (optionally filtered by block_mask for leave-one-quarter-out)
    X_list = []
    F_cal_xtx = np.zeros((31, 31), dtype=np.float64)
    F_cal_xty = np.zeros(31, dtype=np.float64)
    F_ct_xtx = np.zeros((36, 36), dtype=np.float64)
    F_ct_xty = np.zeros(36, dtype=np.float64)
    split_counts = {sz: [0] * sz for sz in range(1, cc.N + 1)}

    for mi in range(n_m):
        for bi in range(n_b):
            if not train_valid[mi, bi]:
                continue
            if block_mask is not None and not block_mask[bi]:
                continue
            x = train_blocks[mi, bi]
            X_list.append(x)
            order = cc.total_order_desc(x)
            rank = cc.order_to_rank(order)
            # Normalized rank target in [0, 1] (1 = largest)
            y = (cc.N - 1.0 - rank) / (cc.N - 1.0)
            rt, lf, rg, pa, dp, ss, ls, rs = cc.build_cartesian_tree_from_rank(rank)
            # Accumulate split counts for CT-ADAPT
            for u in range(cc.N):
                sz = ss[u]
                l_sz = ss[lf[u]] if lf[u] != -1 else 0
                split_counts[sz][l_sz] += 1
            # Accumulate Ridge normal equations
            feats = cc.tree_features(cc.N, lf, rg, pa, dp, ss, int(block_start_hod[bi]), int(block_start_dow[bi]))
            f_cal = feats[:, :31]
            F_cal_xtx += f_cal.T @ f_cal
            F_cal_xty += f_cal.T @ y
            F_ct_xtx += feats.T @ feats
            F_ct_xty += feats.T @ y

    cal_weights = np.linalg.solve(F_cal_xtx + 10.0 * np.eye(31), F_cal_xty)
    ct_cond_weights = np.linalg.solve(F_ct_xtx + 10.0 * np.eye(36), F_ct_xty)
    cumw, scale = cc.build_split_cumw(split_counts, n=cc.N, scale=10000)

    X_mat = np.stack(X_list, axis=0)  # (N_blocks, 72)
    # 54 highest-variance hour positions for REPLAY-SCALAR
    hour_vars = np.var(X_mat, axis=0)
    top54_idx = np.argsort(-hour_vars)[:54]
    scalar_mask = np.zeros(cc.N, dtype=bool)
    scalar_mask[top54_idx] = True

    # REPLAY-DCT (mean + DCT coeffs + water-fill 134 bits + [0.5%, 99.5%] bounds)
    dct_mean = np.mean(X_mat, axis=0)
    dct_coeffs = (X_mat - dct_mean) @ cc.DCT72.T
    dct_vars = np.var(dct_coeffs, axis=0)
    dct_alloc = allocate_waterfill_bits(dct_vars, cc.PAYLOAD_BITS, max_b=8)
    dct_lo = np.quantile(dct_coeffs, 0.005, axis=0)
    dct_hi = np.quantile(dct_coeffs, 0.995, axis=0)

    # REPLAY-PCA (mean + eigenvectors + water-fill 134 bits + [0.5%, 99.5%] bounds)
    pca_mean = dct_mean.copy()
    Xc = X_mat - pca_mean
    cov = (Xc.T @ Xc) / len(X_mat)
    evals, evecs = np.linalg.eigh(cov)
    idx_desc = np.argsort(-evals)
    evals = np.maximum(evals[idx_desc], 0.0)
    pca_basis = evecs[:, idx_desc].T  # rows are principal directions (72, 72)
    pca_coeffs = Xc @ pca_basis.T
    pca_alloc = allocate_waterfill_bits(evals, cc.PAYLOAD_BITS, max_b=8)
    pca_lo = np.quantile(pca_coeffs, 0.005, axis=0)
    pca_hi = np.quantile(pca_coeffs, 0.995, axis=0)

    return {
        "n_train_blocks": len(X_list),
        "cal_weights": cal_weights.tolist(),
        "ct_cond_weights": ct_cond_weights.tolist(),
        "ct_adapt_cumw": cumw,
        "ct_adapt_scale": scale,
        "scalar_high_prec_mask": [bool(v) for v in scalar_mask],
        "dct_mean": dct_mean.tolist(),
        "dct_bit_alloc": dct_alloc,
        "dct_lo": dct_lo.tolist(),
        "dct_hi": dct_hi.tolist(),
        "pca_mean": pca_mean.tolist(),
        "pca_basis": pca_basis.tolist(),
        "pca_bit_alloc": pca_alloc,
        "pca_lo": pca_lo.tolist(),
        "pca_hi": pca_hi.tolist(),
    }


def encode_one(codec_name: str, x: np.ndarray, rank: np.ndarray, tree, block_idx: int,
               start_hod: int, start_dow: int, model: dict) -> bytes:
    """Encode block `x` into EXACT 19-byte (152-bit) serialized frame (0 bytes for PRIOR-0BIT)."""
    if codec_name == "PRIOR-0BIT":
        return b""

    rt, lf, rg, pa, dp, ss, ls, rs = tree
    cal_w = np.array(model["cal_weights"], dtype=np.float64)
    cal_scores = np.array(
        [cal_w[(start_hod + u) % 24] + cal_w[24 + (start_dow + (start_hod + u) // 24) % 7] for u in range(cc.N)],
        dtype=np.float64,
    )

    if codec_name in ("CT-UNIF-OPPPRE", "CT-UNIF-RANDLE", "CT-COND"):
        code = cc.encode_ct_exact(rt, lf, rg, ss)
        return cc.pack_frame(block_idx, code)

    if codec_name == "CT-ADAPT":
        cumw = model["ct_adapt_cumw"]
        scale = int(model["ct_adapt_scale"])
        lo, r_T = cc.ct_adapt_tree_interval(rt, lf, rg, ss, cumw, scale, cc.PAYLOAD_SPACE, cc.N)
        k_bits = int(r_T.bit_length() - 1)
        if k_bits > 0:
            feats = cc.tree_features(cc.N, lf, rg, pa, dp, ss, start_hod, start_dow)
            w = np.array(model["ct_cond_weights"], dtype=np.float64)
            scores = feats @ w
            base_adj = cc.ct_to_adj(rt, lf, rg, cc.N)
            ref_int, _ = cc.select_and_apply_refinements(cc.N, base_adj, scores, k_bits, true_rank=rank)
            assert 0 <= ref_int < r_T
            payload = lo + ref_int
        else:
            payload = lo
        return cc.pack_frame(block_idx, payload)

    if codec_name.startswith("CT-PRUNE"):
        stop_size = int(codec_name.split("-")[1].replace("PRUNE", ""))
        k_ref = cc.PRUNE_REFINE_BITS[stop_size]
        tree_code, adj_base = cc.encode_ct_pruned_tree(rank, stop_size)
        # Reconstruct node_depth/span identically to decoder so score ordering matches 100%!
        _, nd, ns, ik = cc.decode_ct_pruned_tree(tree_code, stop_size, cc.N)
        scores = cc.pruned_tree_scores(cc.N, nd, ns, ik, start_hod, start_dow, cal_w)
        ref_int, _ = cc.select_and_apply_refinements(cc.N, adj_base, scores, k_ref, true_rank=rank)
        payload = (tree_code << k_ref) | ref_int
        return cc.pack_frame(block_idx, payload)

    if codec_name == "4BAND-16-24-CANON":
        code = cc.encode_bands_enumerative(rank, (16, 16, 16, 24))
        lbls = cc.decode_bands_enumerative(code, (16, 16, 16, 24))
        r0 = cc.decode_bands_to_rank(lbls, scores=None, reverse_within=False)
        r1 = cc.decode_bands_to_rank(lbls, scores=None, reverse_within=True)
        e0, _ = cc.eval_pairs_and_q1(rank, r0)
        e1, _ = cc.eval_pairs_and_q1(rank, r1)
        orient = 0 if e0 <= e1 else 1
        return cc.pack_frame(block_idx, (code << 1) | orient)

    if codec_name == "4BAND-16-24-TRAIN":
        code = cc.encode_bands_enumerative(rank, (16, 16, 16, 24))
        lbls = cc.decode_bands_enumerative(code, (16, 16, 16, 24))
        r0 = cc.decode_bands_to_rank(lbls, scores=cal_scores)
        r1 = cc.decode_bands_to_rank(lbls, scores=-cal_scores)
        e0, _ = cc.eval_pairs_and_q1(rank, r0)
        e1, _ = cc.eval_pairs_and_q1(rank, r1)
        orient = 0 if e0 <= e1 else 1
        return cc.pack_frame(block_idx, (code << 1) | orient)

    if codec_name in ("4BAND-OPT-CANON", "4BAND-OPT-TRAIN"):
        code = cc.encode_bands_enumerative(rank, (15, 17, 19, 21))
        return cc.pack_frame(block_idx, code)

    if codec_name in ("TOPHEAVY-7BAND-CANON", "TOPHEAVY-7BAND-TRAIN"):
        code = cc.encode_bands_enumerative(rank, (1, 1, 2, 4, 12, 24, 28))
        return cc.pack_frame(block_idx, code)

    if codec_name == "REPLAY-SCALAR":
        mask = np.array(model["scalar_high_prec_mask"], dtype=bool)
        payload = cc.encode_replay_scalar(x, mask)
        return cc.pack_frame(block_idx, payload)

    if codec_name == "REPLAY-DCT":
        mean_v = np.array(model["dct_mean"], dtype=np.float64)
        payload = cc.encode_linear_basis(x, mean_v, cc.DCT72, model["dct_bit_alloc"], model["dct_lo"], model["dct_hi"])
        return cc.pack_frame(block_idx, payload)

    if codec_name == "REPLAY-PCA":
        mean_v = np.array(model["pca_mean"], dtype=np.float64)
        basis = np.array(model["pca_basis"], dtype=np.float64)
        payload = cc.encode_linear_basis(x, mean_v, basis, model["pca_bit_alloc"], model["pca_lo"], model["pca_hi"])
        return cc.pack_frame(block_idx, payload)

    raise ValueError(f"Unknown codec: {codec_name}")


def opposing_preorder_intervention(x: np.ndarray, rank: np.ndarray, tree):
    """Construct opposing-preorder value-multiset intervention & verify BINDING C2.7 invariants!"""
    rt, lf, rg, pa, dp, ss, ls, rs = tree
    # Left-first preorder (order0) vs Right-first preorder (order1)
    r_left = cc.decode_ct_opppre(rt, lf, rg, 0)
    r_right = cc.decode_ct_opppre(rt, lf, rg, 1)
    vals_desc = np.sort(x)[::-1]
    x_left = vals_desc[r_left]
    x_right = vals_desc[r_right]

    # Verify actual total orders under registered (x_i, -i) tie-breaking!
    rk_left = cc.order_to_rank(cc.total_order_desc(x_left))
    rk_right = cc.order_to_rank(cc.total_order_desc(x_right))
    t_left = cc.build_cartesian_tree_from_rank(rk_left)
    t_right = cc.build_cartesian_tree_from_rank(rk_right)

    multiset_ok = bool(np.array_equal(np.sort(x_left), np.sort(x)) and np.array_equal(np.sort(x_right), np.sort(x)))
    tree_eq = bool(
        (t_left[0] == rt and t_left[1] == lf and t_left[2] == rg)
        and (t_right[0] == rt and t_right[1] == lf and t_right[2] == rg)
    )
    _, q1_l = cc.eval_pairs_and_q1(rank, rk_left)
    _, q1_r = cc.eval_pairs_and_q1(rank, rk_right)
    q1_eq = (q1_l == 0 and q1_r == 0)
    rev_cnt, _ = cc.eval_pairs_and_q1(rk_left, rk_right)
    theo_incomp = sum((ss[lf[u]] if lf[u] != -1 else 0) * (ss[rg[u]] if rg[u] != -1 else 0) for u in range(cc.N))
    rev_frac = (rev_cnt / theo_incomp) if theo_incomp > 0 else 1.0
    is_distinct = (len(np.unique(x)) == cc.N)
    return {
        "x_left": x_left,
        "x_right": x_right,
        "rk_left": rk_left,
        "rk_right": rk_right,
        "is_distinct": is_distinct,
        "multiset_ok": multiset_ok,
        "tree_eq": tree_eq,
        "q1_eq": q1_eq,
        "rev_cnt": rev_cnt,
        "theo_incomp": theo_incomp,
        "rev_frac": rev_frac,
    }


# Worker globals for fast multiprocessing without repeated pickling
_G_MODEL = None
_G_HOD = None
_G_DOW = None
_G_CODECS = None
_G_DO_FULL_Q2 = True
_G_DO_INTERV = True


def _init_worker(model, hod, dow, codecs_list, do_full_q2, do_interv):
    global _G_MODEL, _G_HOD, _G_DOW, _G_CODECS, _G_DO_FULL_Q2, _G_DO_INTERV
    _G_MODEL = model
    _G_HOD = hod
    _G_DOW = dow
    _G_CODECS = codecs_list
    _G_DO_FULL_Q2 = do_full_q2
    _G_DO_INTERV = do_interv


def _eval_meter_worker(task):
    """Evaluate all valid blocks of ONE independent meter across all codecs."""
    mi, gid, blocks_m, valid_m, dump_block_indices = task
    n_b = blocks_m.shape[0]
    n_c = len(_G_CODECS)

    # Accumulators per codec over valid blocks of this meter (also store per-block e2/e1 for two-way bootstrap!)
    block_e2 = np.full((n_c, n_b), np.nan, dtype=np.float64)
    block_e1 = np.full((n_c, n_b), np.nan, dtype=np.float64)
    q2_real_err_sum = np.zeros(n_c, dtype=np.float64)
    q2_hard_err_sum = np.zeros(n_c, dtype=np.float64)
    q2_hard_valid_cnt = np.zeros(n_c, dtype=np.int64)
    q1_gt127_cnt = np.zeros(n_c, dtype=np.int64)
    max_q1_errs = np.zeros(n_c, dtype=np.int64)
    unequal_pair_err_sum = np.zeros(n_c, dtype=np.float64)
    unequal_pair_cnt_sum = 0

    n_valid = 0
    d_t_sum = 0.0
    h_le_sum = 0.0
    h_win_sum = 0.0
    ct_adapt_kbits_sum = 0.0
    eq_pair_frac_sum = 0.0
    const_block_cnt = 0
    zero_val_frac_sum = 0.0

    # Intervention stats (evaluated on every 10th valid block for speed while covering all seasons)
    interv_stats = {
        "distinct_n": 0, "tied_n": 0,
        "distinct_valid": 0, "tied_valid": 0,
        "distinct_rev_frac_sum": 0.0, "tied_rev_frac_sum": 0.0,
        "distinct_ct_cond_e2": 0.0, "distinct_4band_e2": 0.0, "distinct_prune5_e2": 0.0, "distinct_pca_e2": 0.0,
    }
    dumped_packets = []

    for bi in range(n_b):
        if not valid_m[bi]:
            continue
        x = blocks_m[bi]
        n_valid += 1
        start_hod = int(_G_HOD[bi])
        start_dow = int(_G_DOW[bi])
        bseed = seed_u64(f"R36-C2|block_rng|v1|{gid}|{bi}")

        order = cc.total_order_desc(x)
        rank = cc.order_to_rank(order)
        tree = cc.build_cartesian_tree_from_rank(rank)
        rt, lf, rg, pa, dp, ss, ls, rs = tree

        dt, hle = cc.tree_structural_stats(lf, rg, ss)
        d_t_sum += dt
        h_le_sum += hle
        if _G_DO_FULL_Q2:
            h_win_sum += cc.eval_exact_h_window(ls, rs)

        # Tie & zero diagnostics (C2.6)
        tri = np.triu_indices(cc.N, k=1)
        eq_mask = (x[tri[0]] == x[tri[1]])
        eq_cnt = int(eq_mask.sum())
        eq_pair_frac_sum += eq_cnt / 2556.0
        uneq_mask = ~eq_mask
        uneq_cnt = int(uneq_mask.sum())
        unequal_pair_cnt_sum += uneq_cnt
        if eq_cnt == 2556:
            const_block_cnt += 1
        zero_val_frac_sum += float(np.mean(x == 0.0))

        # CT-ADAPT actual k_bits diagnostic
        _, r_T = cc.ct_adapt_tree_interval(rt, lf, rg, ss, _G_MODEL["ct_adapt_cumw"], int(_G_MODEL["ct_adapt_scale"]), cc.PAYLOAD_SPACE, cc.N)
        ct_adapt_kbits_sum += (r_T.bit_length() - 1)

        # True pairwise matrix for unequal-pair check
        t_pair_vec = (rank[tri[0]] < rank[tri[1]])

        for ci, cname in enumerate(_G_CODECS):
            frame = encode_one(cname, x, rank, tree, bi, start_hod, start_dow, _G_MODEL)
            if cname != "PRIOR-0BIT":
                assert len(frame) == cc.TOTAL_BYTES
            pred_rank = decode_one(cname, frame, start_hod, start_dow, _G_MODEL, bseed)

            pe, qe = cc.eval_pairs_and_q1(rank, pred_rank)
            if cname in EXACT_FAMILY:
                assert qe == 0, f"Exact tree codec {cname} had {qe} Q1 errors!"
            if cname == "CT-PRUNE5-24":
                assert qe <= 120, f"CT-PRUNE5-24 had {qe} > 120 Q1 errors!"

            block_e2[ci, bi] = pe / 2556.0
            block_e1[ci, bi] = qe / 2556.0
            if qe > 127:
                q1_gt127_cnt[ci] += 1
            if qe > max_q1_errs[ci]:
                max_q1_errs[ci] = qe

            if uneq_cnt > 0:
                p_pair_vec = (pred_rank[tri[0]] < pred_rank[tri[1]])
                unequal_pair_err_sum[ci] += int(np.sum((t_pair_vec != p_pair_vec) & uneq_mask))

            if _G_DO_FULL_Q2:
                tc, tq, hc, hq = cc.eval_exact_real_q2(rank, pred_rank)
                q2_real_err_sum[ci] += 1.0 - (tc / tq)
                if hq > 0:
                    q2_hard_err_sum[ci] += 1.0 - (hc / hq)
                    q2_hard_valid_cnt[ci] += 1

            if bi in dump_block_indices:
                dumped_packets.append({
                    "meter_gid": gid,
                    "block_idx": bi,
                    "codec": cname,
                    "start_hod": start_hod,
                    "start_dow": start_dow,
                    "block_seed": bseed,
                    "frame_hex": frame.hex(),
                    "expected_rank": pred_rank.tolist(),
                })

        # Opposing-preorder intervention audit (every 6th block => ~20 blocks/meter => ~7,800 DEV blocks!)
        if _G_DO_INTERV and (bi % 6 == 0):
            iv = opposing_preorder_intervention(x, rank, tree)
            if iv["is_distinct"]:
                interv_stats["distinct_n"] += 1
                if iv["multiset_ok"] and iv["tree_eq"] and iv["q1_eq"]:
                    interv_stats["distinct_valid"] += 1
                interv_stats["distinct_rev_frac_sum"] += iv["rev_frac"]
                # Evaluate diametral pair mixture (avg of x_left and x_right) for 4 representative codecs!
                for x_adv, rk_adv in ((iv["x_left"], iv["rk_left"]), (iv["x_right"], iv["rk_right"])):
                    t_adv = cc.build_cartesian_tree_from_rank(rk_adv)
                    for key_i, cname_i in (
                        ("distinct_ct_cond_e2", "CT-COND"),
                        ("distinct_4band_e2", "4BAND-OPT-TRAIN"),
                        ("distinct_prune5_e2", "CT-PRUNE5-24"),
                        ("distinct_pca_e2", "REPLAY-PCA"),
                    ):
                        fr = encode_one(cname_i, x_adv, rk_adv, t_adv, bi, start_hod, start_dow, _G_MODEL)
                        pr = decode_one(cname_i, fr, start_hod, start_dow, _G_MODEL, bseed)
                        pe_a, _ = cc.eval_pairs_and_q1(rk_adv, pr)
                        interv_stats[key_i] += 0.5 * (pe_a / 2556.0)
            else:
                interv_stats["tied_n"] += 1
                if iv["multiset_ok"] and iv["tree_eq"] and iv["q1_eq"]:
                    interv_stats["tied_valid"] += 1
                interv_stats["tied_rev_frac_sum"] += iv["rev_frac"]

    return {
        "mi": mi,
        "gid": gid,
        "n_valid": n_valid,
        "block_e2": block_e2,
        "block_e1": block_e1,
        "q2_real_err_mean": q2_real_err_sum / max(n_valid, 1),
        "q2_hard_err_mean": np.where(q2_hard_valid_cnt > 0, q2_hard_err_sum / np.maximum(q2_hard_valid_cnt, 1), np.nan),
        "q1_gt127_frac": q1_gt127_cnt / max(n_valid, 1),
        "max_q1_errs": max_q1_errs,
        "unequal_pair_err_rate": unequal_pair_err_sum / max(unequal_pair_cnt_sum, 1),
        "d_t_mean": d_t_sum / max(n_valid, 1),
        "h_le_mean": h_le_sum / max(n_valid, 1),
        "h_win_mean": h_win_sum / max(n_valid, 1),
        "ct_adapt_kbits_mean": ct_adapt_kbits_sum / max(n_valid, 1),
        "eq_pair_frac": eq_pair_frac_sum / max(n_valid, 1),
        "const_block_frac": const_block_cnt / max(n_valid, 1),
        "zero_val_frac": zero_val_frac_sum / max(n_valid, 1),
        "interv_stats": interv_stats,
        "dumped_packets": dumped_packets,
    }


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prereg", required=True)
    ap.add_argument("--private-in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    with open(args.prereg, "r") as f:
        cfg = json.load(f)
    tr_npz = np.load(os.path.join(args.private_in_dir, "train_fit_blocks.npz"), allow_pickle=False)
    dv_npz = np.load(os.path.join(args.private_in_dir, "dev_eval_blocks.npz"), allow_pickle=False)

    train_blocks = tr_npz["blocks"]
    train_valid = tr_npz["valid"]
    train_gids = tr_npz["gids"].tolist()
    dev_blocks = dv_npz["blocks"]
    dev_valid = dv_npz["valid"]
    dev_gids = dv_npz["gids"].tolist()
    block_quarters = dv_npz["block_quarters"]
    block_hod = dv_npz["block_start_hod"]
    block_dow = dv_npz["block_start_dow"]

    n_dev = len(dev_gids)
    assert n_dev >= int(cfg["intake_and_split"]["dev_eval_min"])

    os.makedirs(args.out_dir, exist_ok=True)

    # Step 1: Fit frozen TRAIN_FIT model BEFORE touching DEV_EVAL (G05)
    print(f"[R36-C2] Fitting frozen TRAIN_FIT model on {len(train_gids)} meters...", flush=True)
    model = fit_train_model(train_blocks, train_valid, block_hod, block_dow)
    model_path = os.path.join(args.out_dir, "frozen_train_model.json")
    with open(model_path, "w") as f:
        json.dump(model, f)
    with open(model_path, "rb") as f:
        model_bytes = f.read()
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    model_size_bytes = len(model_bytes)

    # Step 1B: Freeze PRIMARY_CHALLENGER strictly on TRAIN_FIT (BINDING C2.8, C2-12)
    print("[R36-C2] Selecting PRIMARY_CHALLENGER strictly on TRAIN_FIT (zero DEV access)...", flush=True)
    tr_sel_tasks = [
        (mi, train_gids[mi], train_blocks[mi, ::10], train_valid[mi, ::10], set())
        for mi in range(len(train_gids))
    ]
    with mp.Pool(processes=min(args.workers, 16), initializer=_init_worker,
                 initargs=(model, block_hod[::10], block_dow[::10], CHALLENGER_POOL, False, False)) as pool:
        tr_res = pool.map(_eval_meter_worker, tr_sel_tasks)

    train_challenger_table = {}
    for ci, cname in enumerate(CHALLENGER_POOL):
        e2_m = np.nanmean([np.nanmean(r["block_e2"][ci]) for r in tr_res])
        e1_m = np.nanmean([np.nanmean(r["block_e1"][ci]) for r in tr_res])
        train_challenger_table[cname] = {"train_e2": float(e2_m), "train_e1": float(e1_m)}

    feasible_tr = [c for c in CHALLENGER_POOL if train_challenger_table[c]["train_e1"] <= 0.05]
    if feasible_tr:
        primary_challenger = min(feasible_tr, key=lambda c: (train_challenger_table[c]["train_e2"], c))
        selection_note = "lowest_TRAIN_FIT_e2_among_Q1_le_0.05"
    else:
        primary_challenger = min(CHALLENGER_POOL, key=lambda c: (train_challenger_table[c]["train_e1"], train_challenger_table[c]["train_e2"], c))
        selection_note = "no_band_challenger_cleared_Q1_le_0.05_on_TRAIN_FIT_selected_lowest_Q1_challenger"
    print(f"[R36-C2] Frozen PRIMARY_CHALLENGER = {primary_challenger} ({selection_note})", flush=True)

    # Step 2: Full DEV_EVAL across ALL 390 meters x 121 blocks x 18 codecs (with exact 1,088,430 real Q2!)
    print(f"[R36-C2] Evaluating ALL {n_dev} DEV meters x 121 blocks x {len(ALL_CODECS)} codecs ({args.workers} workers)...", flush=True)
    # Dump packets from 60 stratified (meter, block) pairs (~1,080 packets) for separate-process decoder verification
    dev_tasks = [
        (mi, dev_gids[mi], dev_blocks[mi], dev_valid[mi], {0, 60} if mi < 30 else set())
        for mi in range(n_dev)
    ]
    with mp.Pool(processes=min(args.workers, 16), initializer=_init_worker,
                 initargs=(model, block_hod, block_dow, ALL_CODECS, True, True)) as pool:
        dev_res = pool.map(_eval_meter_worker, dev_tasks)
    dev_res.sort(key=lambda r: r["mi"])

    # Step 2B: Independent separate-process decoder verification (BINDING G3, G06)
    all_dumped = []
    for r in dev_res:
        all_dumped.extend(r["dumped_packets"])
    tmp_pkt_path = os.path.join(args.private_in_dir, "c2_verify_packets.json")
    ver_out_path = os.path.join(args.out_dir, "independent_decoder_verify.json")
    with open(tmp_pkt_path, "w") as f:
        json.dump(all_dumped, f)
    dec_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decode_verify_c2.py")
    subprocess.run(
        [sys.executable, dec_script, "--packets-json", tmp_pkt_path, "--model-json", model_path, "--out-json", ver_out_path],
        check=True,
    )
    with open(ver_out_path, "r") as f:
        decoder_verify = json.load(f)
    assert decoder_verify["status"] == "PASS" and decoder_verify["mismatches"] == 0

    # Assemble per-meter arrays: (n_dev, n_codecs) and per-(meter, block) arrays for two-way bootstrap
    n_c = len(ALL_CODECS)
    n_b = dev_blocks.shape[1]
    e2_meter = np.zeros((n_dev, n_c), dtype=np.float64)
    e1_meter = np.zeros((n_dev, n_c), dtype=np.float64)
    q2_real_meter = np.zeros((n_dev, n_c), dtype=np.float64)
    q2_hard_meter = np.zeros((n_dev, n_c), dtype=np.float64)
    q1_gt127_meter = np.zeros((n_dev, n_c), dtype=np.float64)
    uneq_e2_meter = np.zeros((n_dev, n_c), dtype=np.float64)
    max_q1_global = np.zeros(n_c, dtype=np.int64)
    e2_full = np.empty((n_dev, n_c, n_b), dtype=np.float64)
    e1_full = np.empty((n_dev, n_c, n_b), dtype=np.float64)

    for mi, r in enumerate(dev_res):
        e2_full[mi] = r["block_e2"]
        e1_full[mi] = r["block_e1"]
        e2_meter[mi] = np.nanmean(r["block_e2"], axis=1)
        e1_meter[mi] = np.nanmean(r["block_e1"], axis=1)
        q2_real_meter[mi] = r["q2_real_err_mean"]
        q2_hard_meter[mi] = r["q2_hard_err_mean"]
        q1_gt127_meter[mi] = r["q1_gt127_frac"]
        uneq_e2_meter[mi] = r["unequal_pair_err_rate"]
        max_q1_global = np.maximum(max_q1_global, r["max_q1_errs"])

    # Aggregate intervention stats
    iv_agg = {
        k: sum(r["interv_stats"][k] for r in dev_res)
        for k in dev_res[0]["interv_stats"].keys()
    }
    dn = max(iv_agg["distinct_n"], 1)
    tn = max(iv_agg["tied_n"], 1)
    intervention_summary = {
        "distinct_blocks_tested": iv_agg["distinct_n"],
        "distinct_all_invariants_valid": iv_agg["distinct_valid"],
        "distinct_mean_reversal_frac": iv_agg["distinct_rev_frac_sum"] / dn,
        "tied_blocks_tested": iv_agg["tied_n"],
        "tied_all_invariants_valid": iv_agg["tied_valid"],
        "tied_mean_reversal_frac": iv_agg["tied_rev_frac_sum"] / tn,
        "distinct_diametral_e2": {
            "CT-COND": iv_agg["distinct_ct_cond_e2"] / dn,
            "4BAND-OPT-TRAIN": iv_agg["distinct_4band_e2"] / dn,
            "CT-PRUNE5-24": iv_agg["distinct_prune5_e2"] / dn,
            "REPLAY-PCA": iv_agg["distinct_pca_e2"] / dn,
        },
    }

    # Step 3: Paired 10,000-replicate meter-cluster bootstrap + two-way meter x 28-day block bootstrap (G04, C2.2)
    n_boot = int(cfg["bootstrap"]["n_replicates"])
    lcb_idx = int(cfg["bootstrap"]["lcb_one_based_index"])
    rng_b = np.random.default_rng(seed_u64(cfg["bootstrap"]["seed_salt"]))
    boot_m_idx = rng_b.integers(0, n_dev, size=(n_boot, n_dev))

    c_idx = {c: i for i, c in enumerate(ALL_CODECS)}
    exact_idxs = [c_idx[c] for c in EXACT_FAMILY]
    direct_idxs = [c_idx[c] for c in DIRECT_FAMILY]
    p_idx = c_idx[primary_challenger]

    # Point estimates
    mean_e2 = e2_meter.mean(axis=0)
    mean_e1 = e1_meter.mean(axis=0)
    mean_q2_real = q2_real_meter.mean(axis=0)
    mean_q2_hard = np.nanmean(q2_hard_meter, axis=0)
    mean_uneq_e2 = uneq_e2_meter.mean(axis=0)

    best_E_idx = min(exact_idxs, key=lambda i: mean_e2[i])
    feas_D_idxs = [i for i in direct_idxs if mean_e1[i] <= 0.05]
    best_D_idx = min(feas_D_idxs, key=lambda i: mean_e2[i])
    delta_E = float(mean_e2[best_E_idx] - mean_e2[p_idx])
    delta_D = float(mean_e2[best_D_idx] - mean_e2[p_idx])

    # Paired bootstrap recomputing competitive envelopes within each replicate!
    boot_e2_means = e2_meter[boot_m_idx].mean(axis=1)  # (n_boot, n_c)
    boot_e1_means = e1_meter[boot_m_idx].mean(axis=1)  # (n_boot, n_c)

    # Envelope E: min over exact_idxs in each replicate
    boot_min_E = boot_e2_means[:, exact_idxs].min(axis=1)
    boot_delta_E = np.sort(boot_min_E - boot_e2_means[:, p_idx])
    lcb_delta_E = float(boot_delta_E[lcb_idx - 1])

    # Envelope D: min over direct_idxs whose replicate e1 <= 0.05 (CT-PRUNE5-24 guarantees non-empty!)
    boot_D_e2 = boot_e2_means[:, direct_idxs]
    boot_D_e1 = boot_e1_means[:, direct_idxs]
    boot_D_masked = np.where(boot_D_e1 <= 0.05, boot_D_e2, np.inf)
    boot_min_D = boot_D_masked.min(axis=1)
    boot_delta_D = np.sort(boot_min_D - boot_e2_means[:, p_idx])
    lcb_delta_D = float(boot_delta_D[lcb_idx - 1])

    # Conservative sensitivity (C2.8): include direct competitors whose 95% LCB on Q1 <= 0.05
    e1_lcb = np.sort(boot_e1_means, axis=0)[lcb_idx - 1]
    cons_D_idxs = [i for i in direct_idxs if e1_lcb[i] <= 0.05]
    best_D_cons_idx = min(cons_D_idxs, key=lambda i: mean_e2[i])
    delta_D_cons = float(mean_e2[best_D_cons_idx] - mean_e2[p_idx])

    # Two-way bootstrap: resample meters AND contiguous 9-block (~27-day) calendar chunks!
    chunk_size = 9  # 9 * 3 days = 27 days (~28-day contiguous calendar block)
    chunks = [list(range(s, min(s + chunk_size, n_b))) for s in range(0, n_b, chunk_size)]
    n_ch = len(chunks)
    # Precompute meter x chunk mean e2 and e1: shape (n_dev, n_c, n_ch)
    e2_mc = np.stack([np.nanmean(e2_full[:, :, ch], axis=2) for ch in chunks], axis=2)
    e1_mc = np.stack([np.nanmean(e1_full[:, :, ch], axis=2) for ch in chunks], axis=2)
    rng_2w = np.random.default_rng(seed_u64(cfg["bootstrap"]["seed_salt"] + "|twoway"))
    tw_dE = np.empty(n_boot, dtype=np.float64)
    tw_dD = np.empty(n_boot, dtype=np.float64)
    for r_i in range(n_boot):
        mi_r = rng_2w.integers(0, n_dev, size=n_dev)
        ci_r = rng_2w.integers(0, n_ch, size=n_ch)
        sub_e2 = e2_mc[mi_r][:, :, ci_r].mean(axis=(0, 2))
        sub_e1 = e1_mc[mi_r][:, :, ci_r].mean(axis=(0, 2))
        tw_dE[r_i] = sub_e2[exact_idxs].min() - sub_e2[p_idx]
        d_ok = [i for i in direct_idxs if sub_e1[i] <= 0.05]
        tw_dD[r_i] = min(sub_e2[i] for i in d_ok) - sub_e2[p_idx]
    tw_dE.sort()
    tw_dD.sort()

    # Step 4: Leave-one-calendar-quarter-out sensitivity (BINDING C2.2, C2-16)
    print("[R36-C2] Running leave-one-calendar-quarter-out sensitivity...", flush=True)
    loqo_codecs = ["CT-COND", "CT-ADAPT", "CT-PRUNE5-24", "REPLAY-PCA", primary_challenger]
    loqo_results = {}
    for q in range(4):
        tr_mask = (block_quarters != q)
        dv_q_idx = np.where(block_quarters == q)[0]
        m_q = fit_train_model(train_blocks, train_valid, block_hod, block_dow, block_mask=tr_mask)
        q_tasks = [
            (mi, dev_gids[mi], dev_blocks[mi, dv_q_idx], dev_valid[mi, dv_q_idx], set())
            for mi in range(n_dev)
        ]
        with mp.Pool(processes=min(args.workers, 16), initializer=_init_worker,
                     initargs=(m_q, block_hod[dv_q_idx], block_dow[dv_q_idx], loqo_codecs, False, False)) as pool:
            q_res = pool.map(_eval_meter_worker, q_tasks)
        loqo_results[f"Q{q+1}"] = {
            cname: {
                "e2": float(np.mean([np.nanmean(r["block_e2"][ci]) for r in q_res])),
                "e1": float(np.mean([np.nanmean(r["block_e1"][ci]) for r in q_res])),
            }
            for ci, cname in enumerate(loqo_codecs)
        }

    # Gate evaluation per BINDING C2.8
    cand_q1 = float(mean_e1[p_idx])
    gate_q1 = cand_q1 <= 0.05
    gate_dE = delta_E >= 0.030 and lcb_delta_E > 0.0
    gate_dD = delta_D >= 0.010 and lcb_delta_D > 0.0
    overall_pass = gate_q1 and gate_dE and gate_dD
    if not gate_q1:
        verdict = "KILL_CHALLENGER_INFEASIBLE_Q1_EXCEEDS_5PCT"
    elif not gate_dE:
        verdict = "KILL_EXACT_Q1_ENVELOPE_UNBEATEN"
    elif not gate_dD:
        verdict = "KILL_DIRECT_CODEC_ENVELOPE_UNBEATEN"
    else:
        verdict = "PASS_ALL_R36_C2_GATES"

    # Save raw per-meter CSV for R36-AUDIT recomputation (G09)
    csv_path = os.path.join(args.out_dir, "per_meter_metrics.csv")
    fieldnames = ["meter_gid", "n_valid_blocks", "D_T", "H_LE", "H_window", "ct_adapt_kbits", "eq_pair_frac", "const_block_frac", "zero_val_frac"]
    for cname in ALL_CODECS:
        fieldnames.extend([f"{cname}__e2", f"{cname}__e1", f"{cname}__q2_real", f"{cname}__q2_hard"])
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for mi, r in enumerate(dev_res):
            row = {
                "meter_gid": r["gid"],
                "n_valid_blocks": r["n_valid"],
                "D_T": round(r["d_t_mean"], 8),
                "H_LE": round(r["h_le_mean"], 6),
                "H_window": round(r["h_win_mean"], 8),
                "ct_adapt_kbits": round(r["ct_adapt_kbits_mean"], 6),
                "eq_pair_frac": round(r["eq_pair_frac"], 8),
                "const_block_frac": round(r["const_block_frac"], 8),
                "zero_val_frac": round(r["zero_val_frac"], 8),
            }
            for ci, cname in enumerate(ALL_CODECS):
                row[f"{cname}__e2"] = round(float(e2_meter[mi, ci]), 8)
                row[f"{cname}__e1"] = round(float(e1_meter[mi, ci]), 8)
                row[f"{cname}__q2_real"] = round(float(q2_real_meter[mi, ci]), 8)
                row[f"{cname}__q2_hard"] = "" if math.isnan(float(q2_hard_meter[mi, ci])) else round(float(q2_hard_meter[mi, ci]), 8)
            w.writerow(row)

    # Codec summary table
    codec_table = {}
    for ci, cname in enumerate(ALL_CODECS):
        codec_table[cname] = {
            "family": "E_exact_Q1" if cname in EXACT_FAMILY else ("D_direct" if cname in DIRECT_FAMILY else "P_challenger_pool"),
            "serialized_bits": 0 if cname == "PRIOR-0BIT" else 152,
            "mean_e2_pair_err": float(mean_e2[ci]),
            "mean_e1_q1_err": float(mean_e1[ci]),
            "e1_95_lcb": float(e1_lcb[ci]),
            "max_block_q1_errs_of_2556": int(max_q1_global[ci]),
            "frac_blocks_q1_gt127": float(q1_gt127_meter[:, ci].mean()),
            "mean_real_q2_err": float(mean_q2_real[ci]),
            "mean_real_q2_hard_err": float(mean_q2_hard[ci]),
            "mean_unequal_pair_err": float(mean_uneq_e2[ci]),
        }

    results = {
        "experiment_id": "R36-C2",
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 2),
        "n_train_fit_meters": len(train_gids),
        "n_dev_eval_meters": n_dev,
        "total_dev_valid_blocks": int(sum(r["n_valid"] for r in dev_res)),
        "frozen_train_model": {
            "sha256": model_sha,
            "size_bytes": model_size_bytes,
            "amortized_bits_per_dev_block": round(8.0 * model_size_bytes / max(sum(r["n_valid"] for r in dev_res), 1), 4),
        },
        "independent_decoder_verify": decoder_verify,
        "structural_diagnostics_dev": {
            "mean_D_T": float(np.mean([r["d_t_mean"] for r in dev_res])),
            "catalan_uniform_D_T_ref": 0.6546123,
            "random_perm_D_T_ref": 0.8350241,
            "mean_H_LE_bits": float(np.mean([r["h_le_mean"] for r in dev_res])),
            "mean_H_window_exact": float(np.mean([r["h_win_mean"] for r in dev_res])),
            "mean_ct_adapt_refinement_bits": float(np.mean([r["ct_adapt_kbits_mean"] for r in dev_res])),
            "mean_equal_value_pair_frac": float(np.mean([r["eq_pair_frac"] for r in dev_res])),
            "mean_const_block_frac": float(np.mean([r["const_block_frac"] for r in dev_res])),
            "mean_zero_reading_frac": float(np.mean([r["zero_val_frac"] for r in dev_res])),
        },
        "train_fit_challenger_selection": {
            "primary_challenger_frozen": primary_challenger,
            "selection_note": selection_note,
            "train_fit_table": train_challenger_table,
        },
        "codec_table_dev": codec_table,
        "primary_gate_comparison": {
            "primary_challenger": primary_challenger,
            "challenger_e1": cand_q1,
            "challenger_e2": float(mean_e2[p_idx]),
            "best_exact_Q1_codec": ALL_CODECS[best_E_idx],
            "best_exact_Q1_e2": float(mean_e2[best_E_idx]),
            "delta_E_pp": round(100.0 * delta_E, 4),
            "delta_E_95_lcb_pp": round(100.0 * lcb_delta_E, 4),
            "delta_E_twoway_95_lcb_pp": round(100.0 * float(tw_dE[lcb_idx - 1]), 4),
            "best_feasible_direct_codec": ALL_CODECS[best_D_idx],
            "best_feasible_direct_e1": float(mean_e1[best_D_idx]),
            "best_feasible_direct_e2": float(mean_e2[best_D_idx]),
            "delta_D_pp": round(100.0 * delta_D, 4),
            "delta_D_95_lcb_pp": round(100.0 * lcb_delta_D, 4),
            "delta_D_twoway_95_lcb_pp": round(100.0 * float(tw_dD[lcb_idx - 1]), 4),
            "conservative_D_best_codec": ALL_CODECS[best_D_cons_idx],
            "delta_D_conservative_pp": round(100.0 * delta_D_cons, 4),
            "gates": {
                "challenger_q1_le_5pct": gate_q1,
                "delta_E_ge_3pp_and_lcb_pos": gate_dE,
                "delta_D_ge_1pp_and_lcb_pos": gate_dD,
                "overall_pass": overall_pass,
            },
            "verdict": verdict,
        },
        "opposing_preorder_intervention": intervention_summary,
        "leave_one_quarter_out_sensitivity": loqo_results,
    }

    with open(os.path.join(args.out_dir, "results_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(json.dumps({
        "verdict": verdict,
        "wall_seconds": results["wall_seconds"],
        "structural": results["structural_diagnostics_dev"],
        "gate_summary": results["primary_gate_comparison"],
        "top_codecs": {
            c: {
                "e2_pct": round(100.0 * codec_table[c]["mean_e2_pair_err"], 3),
                "e1_pct": round(100.0 * codec_table[c]["mean_e1_q1_err"], 3),
                "q2_real_pct": round(100.0 * codec_table[c]["mean_real_q2_err"], 3),
                "q2_hard_pct": round(100.0 * codec_table[c]["mean_real_q2_hard_err"], 3),
            }
            for c in ALL_CODECS
        },
    }, indent=2))


if __name__ == "__main__":
    main()
