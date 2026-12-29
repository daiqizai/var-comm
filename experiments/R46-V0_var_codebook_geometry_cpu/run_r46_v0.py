#!/usr/bin/env python3
"""
R46-V0 (Auxiliary ~20% VAR Track — 0.0 GPU Minutes, Pure CPU):
Direct Codebook Binary-Index Geometry, RSGP Index Reassignment, Per-Scale Token Entropy,
and Hard-vs-MMSE BPSK/AWGN Embedding Distortion on Frozen VAR-d16 (`vae_ch160v4096z32.pth`).

Directly addresses R45-AUDIT Sections 18.5 & 19:
  1. Measures the EXACT binary-index geometry of frozen VAR-d16's 4,096 x 32 VQ codebook
     (both native 0..4095 order and normalized unit-sphere embeddings) via exact Walsh-Hadamard
     transform (zero Monte Carlo error for uniform BSC(p) across all 16,777,216 token pairs!)
     plus exact empirical-prior weighting using `quantize.ema_vocab_hit_SV[5]` (scale 6).
  2. Compares zero-extra-bit binary index assignments:
       - Native (0..4095)
       - Exact analytical random assignment (+ 50-seed empirical check)
       - 12-level Recursive Balanced PCA Bisection
       - 12-level Recursive Spectral Graph Partitioning (RSGP, k=16 cosine k-NN Fiedler tree)
       - 2-opt Bit-Flip Local Swap Polish on top of PCA-tree & RSGP
  3. Measures exact Shannon entropy H_s (bits/token vs 12.0 fixed bits) across all 10 VAR scales
     from `quantize.ema_vocab_hit_SV` to quantify true lossless redundancy for rate-matched
     short-blocklength FEC within a 432-channel-use scale-6 budget.
  4. Evaluates matched-SNR BPSK/AWGN token-embedding MSE (Hard vs Exact Bayesian MMSE) for
     Native vs RSGP-polished assignments, decomposing soft-reception gain from index geometry.
"""
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
import torch

T0 = time.monotonic()
WT = Path("<WORKTREE>")
CACHE = Path("<LOCAL_CACHE>")
VAE_CKPT = CACHE / "models/var_d16/vae_ch160v4096z32.pth"
OUT_DIR = WT / "experiments/R46-V0_var_codebook_geometry_cpu"
OUT_DIR.mkdir(parents=True, exist_ok=True)

V = 4096
B = 12
BSC_P_LIST = (0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20)
SNR_DB_LIST = (-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fwht_rows(X):
    """Exact orthonormal Walsh-Hadamard transform along axis 0 (X shape: (2^B, d))."""
    Y = np.array(X, dtype=np.float64, copy=True)
    n = Y.shape[0]
    h = 1
    while h < n:
        Y_view = Y.reshape(n // (2 * h), 2, h, Y.shape[1])
        a = Y_view[:, 0, :, :].copy()
        b = Y_view[:, 1, :, :].copy()
        Y_view[:, 0, :, :] = a + b
        Y_view[:, 1, :, :] = a - b
        h *= 2
    return Y / math.sqrt(float(n))


def popcount_table(n):
    arr = np.arange(n, dtype=np.int64)
    pc = np.zeros(n, dtype=np.int64)
    for bit in range(B):
        pc += (arr >> bit) & 1
    return pc


POPCOUNT = popcount_table(V)
BITS_MAT = ((np.arange(V, dtype=np.int64)[:, None] >> np.arange(B, dtype=np.int64)[None, :]) & 1).astype(np.float64)
BPSK_MAT = 1.0 - 2.0 * BITS_MAT  # bit 0 -> +1.0, bit 1 -> -1.0


def exact_uniform_bsc_metrics(E_ordered):
    """
    Exact uniform-prior BSC(p) squared-L2 distortion & 1-bit Hamming neighbor distortion
    via orthonormal Walsh-Hadamard transform (zero Monte Carlo variance).
    """
    E = np.asarray(E_ordered, dtype=np.float64)
    E_hat = fwht_rows(E)
    spec_energy = np.sum(E_hat ** 2, axis=1)  # (V,)
    # Exact 1-bit flip squared-L2 (direct verification)
    d1_direct = 0.0
    cos1_direct = 0.0
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    idx = np.arange(V, dtype=np.int64)
    for bit in range(B):
        nbr = idx ^ (1 << bit)
        d1_direct += float(np.mean(np.sum((E - E[nbr]) ** 2, axis=1)))
        cos1_direct += float(np.mean(np.sum(En * En[nbr], axis=1)))
    d1_direct /= float(B)
    cos1_direct /= float(B)

    # Verify Walsh formula matches 1-bit direct derivative: d/dp D(p)|_{p=0} = 12 * d1_direct
    d1_walsh = float(4.0 / (B * V) * np.sum(POPCOUNT * spec_energy))
    assert abs(d1_direct - d1_walsh) <= 1e-11, f"Walsh vs direct 1-bit mismatch: {d1_direct} vs {d1_walsh}"

    bsc_d = {}
    for p in BSC_P_LIST:
        eig = (1.0 - 2.0 * p) ** POPCOUNT
        bsc_d[p] = float((2.0 / V) * np.sum((1.0 - eig) * spec_energy))
    return dict(d1_sq_l2=d1_direct, cos1_mean=cos1_direct, bsc_sq_l2=bsc_d)


def exact_weighted_1bit_and_bsc_mc(E_ordered, prior_w):
    """Exact 1-bit distortion under empirical prior w_i (exact sum) + deterministic BSC(p) under prior w_i."""
    E = np.asarray(E_ordered, dtype=np.float64)
    w = np.asarray(prior_w, dtype=np.float64)
    w = w / w.sum()
    idx = np.arange(V, dtype=np.int64)
    d1_w = 0.0
    for bit in range(B):
        nbr = idx ^ (1 << bit)
        d1_w += float(np.sum(w * np.sum((E - E[nbr]) ** 2, axis=1)))
    d1_w /= float(B)

    # Exact weighted BSC(p) via Walsh transform of (w_i * e_i), (w_i * ||e_i||^2), and (w_i)!
    # E_{I~w, J|I}[||e_I - e_J||^2] = sum_i w_i ||e_i||^2 + sum_j (T_p w)_j ||e_j||^2 - 2 sum_i w_i <e_i, (T_p e)_i>
    # Since T_p is self-adjoint and diagonal in Walsh basis:
    # sum_j (T_p w)_j ||e_j||^2 = <w_hat, eig * norm2_hat>, sum_i w_i <e_i, (T_p e)_i> = sum_s eig_s < (w*E)_hat_s, E_hat_s >
    norm2 = np.sum(E ** 2, axis=1, keepdims=True)
    w_hat = fwht_rows(w[:, None])[:, 0]
    norm2_hat = fwht_rows(norm2)[:, 0]
    E_hat = fwht_rows(E)
    wE_hat = fwht_rows(w[:, None] * E)
    term_i = float(np.sum(w * norm2[:, 0]))
    cross_s = np.sum(wE_hat * E_hat, axis=1)
    wn2_s = w_hat * norm2_hat

    bsc_w = {}
    for p in BSC_P_LIST:
        eig = (1.0 - 2.0 * p) ** POPCOUNT
        bsc_w[p] = float(term_i + np.sum(eig * wn2_s) - 2.0 * np.sum(eig * cross_s))
    return dict(d1_sq_l2_weighted=d1_w, bsc_sq_l2_weighted=bsc_w)


def recursive_pca_assignment(E):
    """12-level balanced recursive PCA bisection (returns perm: bit_index -> original_token_id)."""
    perm = np.empty(V, dtype=np.int64)

    def _rec(indices, prefix, depth):
        if depth == B:
            perm[prefix] = indices[0]
            return
        sub = E[indices]
        Xc = sub - sub.mean(axis=0, keepdims=True)
        # Top right singular vector via covariance eigen/SVD (d=32 -> instantaneous!)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        proj = Xc @ vt[0]
        order = np.argsort(proj, kind="mergesort")
        mid = len(indices) // 2
        _rec(indices[order[:mid]], (prefix << 1) | 0, depth + 1)
        _rec(indices[order[mid:]], (prefix << 1) | 1, depth + 1)

    _rec(np.arange(V, dtype=np.int64), 0, 0)
    return perm


def recursive_spectral_rsgp_assignment(E, k_nn=16):
    """
    RSGP-style 12-level Recursive Spectral Graph Partitioning (arXiv:2611.21238v1):
    Builds symmetric cosine k-NN similarity graph on each partition and recursively bisects
    along the Fiedler vector (2nd smallest eigenvector of normalized Laplacian) for large nodes,
    falling back to exact dense eigh for small subgraphs (<= 128).
    """
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    sim_full = np.maximum(En @ En.T, 0.0)
    np.fill_diagonal(sim_full, 0.0)
    perm = np.empty(V, dtype=np.int64)

    def _rec(indices, prefix, depth):
        m = len(indices)
        if depth == B:
            perm[prefix] = indices[0]
            return
        if m == 2:
            perm[(prefix << 1) | 0] = indices[0]
            perm[(prefix << 1) | 1] = indices[1]
            return
        sub_sim = sim_full[np.ix_(indices, indices)]
        kk = min(k_nn, m - 1)
        # Keep top-kk neighbors per node and symmetrize
        rows, cols, vals = [], [], []
        if m <= 128:
            W = np.zeros((m, m), dtype=np.float64)
            part = np.argpartition(sub_sim, -kk, axis=1)[:, -kk:]
            for i in range(m):
                js = part[i]
                W[i, js] = sub_sim[i, js]
            W = 0.5 * (W + W.T)
            deg = W.sum(axis=1)
            inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            L_norm = np.eye(m) - (inv_sqrt_d[:, None] * W * inv_sqrt_d[None, :])
            L_norm = 0.5 * (L_norm + L_norm.T)
            evals, evecs = np.linalg.eigh(L_norm)
            fiedler = evecs[:, 1]
        else:
            part = np.argpartition(sub_sim, -kk, axis=1)[:, -kk:]
            r_idx = np.repeat(np.arange(m, dtype=np.int64), kk)
            c_idx = part.reshape(-1)
            v_arr = sub_sim[r_idx, c_idx]
            W = csr_matrix((v_arr, (r_idx, c_idx)), shape=(m, m), dtype=np.float64)
            W = 0.5 * (W + W.T)
            deg = np.asarray(W.sum(axis=1)).ravel()
            inv_sqrt_d = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            D_inv = csr_matrix((inv_sqrt_d, (np.arange(m), np.arange(m))), shape=(m, m))
            # Largest 2 eigenvalues of normalized adjacency S = D^{-1/2} W D^{-1/2} correspond to smallest 2 of L_norm!
            S_mat = D_inv @ W @ D_inv
            v0 = np.ones(m, dtype=np.float64)
            evals, evecs = eigsh(S_mat, k=2, which="LA", v0=v0, tol=1e-6, maxiter=2000)
            # eigsh returns ascending order -> evecs[:, 0] is 2nd largest = Fiedler!
            fiedler = evecs[:, 0]

        order = np.argsort(fiedler, kind="mergesort")
        mid = m // 2
        _rec(indices[order[:mid]], (prefix << 1) | 0, depth + 1)
        _rec(indices[order[mid:]], (prefix << 1) | 1, depth + 1)

    _rec(np.arange(V, dtype=np.int64), 0, 0)
    return perm


def greedy_2opt_polish(E, perm_init, n_sweeps=3, seed=4601):
    """
    Fast deterministic 2-opt swap polish reducing 1-bit Hamming neighbor squared-L2 distortion:
    For each position u, tests swapping with neighbors-of-neighbors and random candidates.
    """
    perm = perm_init.copy()
    E_cur = E[perm].astype(np.float64)
    rng = np.random.default_rng(seed)
    nbrs = np.arange(V, dtype=np.int64)[:, None] ^ (1 << np.arange(B, dtype=np.int64)[None, :])  # (V, 12)
    swaps = 0
    for _sw in range(n_sweeps):
        order = rng.permutation(V)
        for u in order:
            nu = nbrs[u]
            sum_nu = E_cur[nu].sum(axis=0)  # (d,)
            eu = E_cur[u]
            # Test 12 direct 1-bit neighbors + 12 random candidates
            cands = np.concatenate([nu, rng.integers(0, V, size=12)])
            best_v = -1
            best_gain = 1e-12
            for v in cands:
                if v == u:
                    continue
                nv = nbrs[v]
                ev = E_cur[v]
                sum_nv = E_cur[nv].sum(axis=0)
                # Correct if u and v are direct 1-bit neighbors (their mutual edge doesn't change!)
                if ((u ^ v) & ((u ^ v) - 1)) == 0:
                    gain = float(2.0 * np.dot(ev - eu, (sum_nu - ev) - (sum_nv - eu)))
                else:
                    gain = float(2.0 * np.dot(ev - eu, sum_nu - sum_nv))
                if gain > best_gain:
                    best_gain = gain
                    best_v = int(v)
            if best_v >= 0:
                perm[u], perm[best_v] = perm[best_v], perm[u]
                tmp = E_cur[u].copy()
                E_cur[u] = E_cur[best_v]
                E_cur[best_v] = tmp
                swaps += 1
    return perm, swaps


def eval_bpsk_awgn_hard_vs_mmse(E_ordered, prior_w, n_samples=4096, seed=4602):
    """
    Evaluate exact Hard-Decision ML vs Exact Bayesian MMSE token embedding MSE under
    matched BPSK/AWGN channel (12 binary channel uses, E_s = 1.0, noise var = sigma^2 = 1/(2*SNR_lin)):
      - Hard decision: bit-wise sign(y) -> token j_hard -> e_{j_hard}
      - Bayesian MMSE (uniform prior & empirical scale-6 prior):
            e_hat_mmse(y) = sum_j P(j | y) e_j, where log P(y | j) = (y @ x_j) / sigma^2
    Uses PAIRED source tokens & PAIRED Gaussian noise across all assignments!
    """
    E = np.asarray(E_ordered, dtype=np.float64)
    w = np.asarray(prior_w, dtype=np.float64)
    w = w / w.sum()
    log_w = np.log(np.maximum(w, 1e-300))

    rng = np.random.default_rng(seed)
    # Sample n_samples tokens from empirical prior w AND draw standard normal noise Z (n_samples, 12)
    src_idx = rng.choice(V, size=n_samples, p=w)
    X_tx = BPSK_MAT[src_idx]        # (N, 12) in {+1, -1}
    E_true = E[src_idx]             # (N, 32)
    Z = rng.standard_normal((n_samples, B))

    out = {}
    pow2 = (1 << np.arange(B, dtype=np.int64))
    chunk = 256
    for snr_db in SNR_DB_LIST:
        snr_lin = 10.0 ** (snr_db / 10.0)
        sigma = 1.0 / math.sqrt(2.0 * snr_lin)  # E_b/N_0 = snr_lin -> noise variance per dim = N_0/2 = 1/(2*snr_lin)
        Y = X_tx + sigma * Z
        # Hard bit decision: y < 0 -> bit 1, y >= 0 -> bit 0
        hard_bits = (Y < 0.0).astype(np.int64)
        j_hard = hard_bits @ pow2
        mse_hard = float(np.mean(np.sum((E[j_hard] - E_true) ** 2, axis=1)))
        ser_hard = float(np.mean(j_hard != src_idx))

        # Exact Bayesian MMSE (uniform prior & empirical scale-6 prior) + MAP symbol error rate!
        inv_var = 1.0 / (sigma * sigma)
        se_mmse_unif = 0.0
        se_mmse_emp = 0.0
        se_map_emp = 0.0
        err_map_emp = 0
        for st in range(0, n_samples, chunk):
            yc = Y[st:st + chunk]
            et = E_true[st:st + chunk]
            si = src_idx[st:st + chunk]
            # Exact log-likelihood up to constant: (y @ x_j) / sigma^2
            ll = (yc @ BPSK_MAT.T) * inv_var  # (chunk, 4096)
            # Uniform-prior MMSE
            ll_u = ll - ll.max(axis=1, keepdims=True)
            pu = np.exp(ll_u)
            pu /= pu.sum(axis=1, keepdims=True)
            eu_hat = pu @ E
            se_mmse_unif += float(np.sum((eu_hat - et) ** 2))
            # Empirical-prior MMSE & MAP
            lp_e = ll + log_w[None, :]
            j_map = np.argmax(lp_e, axis=1)
            err_map_emp += int(np.sum(j_map != si))
            se_map_emp += float(np.sum((E[j_map] - et) ** 2))
            lp_e = lp_e - lp_e.max(axis=1, keepdims=True)
            pe = np.exp(lp_e)
            pe /= pe.sum(axis=1, keepdims=True)
            ee_hat = pe @ E
            se_mmse_emp += float(np.sum((ee_hat - et) ** 2))

        out[snr_db] = dict(
            snr_db=snr_db,
            ber_bpsk=float(0.5 * math.erfc(math.sqrt(snr_lin))),
            ser_hard=ser_hard,
            ser_map_emp=err_map_emp / float(n_samples),
            mse_hard=mse_hard,
            mse_map_emp=se_map_emp / float(n_samples),
            mse_mmse_unif=se_mmse_unif / float(n_samples),
            mse_mmse_emp=se_mmse_emp / float(n_samples),
        )
    return out


def main():
    vae_sha = sha256_file(VAE_CKPT)
    sd = torch.load(str(VAE_CKPT), map_location="cpu")
    E_raw = sd["quantize.embedding.weight"].detach().cpu().numpy().astype(np.float64)
    hits_sv = sd["quantize.ema_vocab_hit_SV"].detach().cpu().numpy().astype(np.float64)
    assert E_raw.shape == (V, 32) and hits_sv.shape == (10, V)

    # 1. Per-scale token entropy from frozen ImageNet training EMA counts
    patch_nums = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
    entropy_rows = []
    for s_idx, pn in enumerate(patch_nums):
        cnt = hits_sv[s_idx]
        p = cnt / np.maximum(cnt.sum(), 1e-12)
        pos = p > 0
        H_bits = float(-np.sum(p[pos] * np.log2(p[pos])))
        eff_vocab = float(2.0 ** H_bits)
        active_vocab = int(np.sum(cnt > 0))
        redundancy_bits = 12.0 - H_bits
        entropy_rows.append(dict(
            scale_1based=s_idx + 1,
            patch_grid=f"{pn}x{pn}",
            n_tokens=pn * pn,
            fixed_bits_total=12 * pn * pn,
            shannon_entropy_bits_per_tok=H_bits,
            redundancy_bits_per_tok=redundancy_bits,
            redundancy_frac=redundancy_bits / 12.0,
            max_fec_code_rate_R=H_bits / 12.0,
            effective_vocab_2powH=eff_vocab,
            active_tokens_gt0=active_vocab,
        ))
        print(f"[R46-V0] Scale {s_idx+1:2d} ({pn:2d}x{pn:2d}, {pn*pn:3d} tok): H={H_bits:.4f} b/tok (redundancy={redundancy_bits:.4f} b = {redundancy_bits/12*100:.2f}%, 2^H={eff_vocab:.1f}/4096)", flush=True)

    # Scale-6 empirical prior (0-based index 5 = 6x6 = 36 tokens!)
    p_scale6 = hits_sv[5] / hits_sv[5].sum()

    # Exact analytical random-assignment average pairwise squared-L2 distance
    mean_e = E_raw.mean(axis=0)
    var_e = float(np.mean(np.sum((E_raw - mean_e) ** 2, axis=1)))
    d_pair_all = (2.0 * V / (V - 1.0)) * var_e  # exact mean_{i!=j} ||e_i - e_j||^2
    # Empirical 50-seed random check
    rng_r = np.random.default_rng(4600)
    rand_d1s = []
    for _ in range(50):
        pr = rng_r.permutation(V)
        rand_d1s.append(exact_uniform_bsc_metrics(E_raw[pr])["d1_sq_l2"])
    rand_d1_mean = float(np.mean(rand_d1s))
    rand_d1_std = float(np.std(rand_d1s))
    print(f"[R46-V0] Pairwise random d1^2: analytical={d_pair_all:.6f} | 50-seed={rand_d1_mean:.6f} +/- {rand_d1_std:.6f}", flush=True)

    # 2. Build all 5 zero-extra-bit binary index assignments
    t1 = time.monotonic()
    perm_native = np.arange(V, dtype=np.int64)
    perm_pca = recursive_pca_assignment(E_raw)
    print(f"[R46-V0] PCA tree built in {time.monotonic()-t1:.2f}s", flush=True)
    t2 = time.monotonic()
    perm_rsgp = recursive_spectral_rsgp_assignment(E_raw, k_nn=16)
    print(f"[R46-V0] RSGP k=16 spectral tree built in {time.monotonic()-t2:.2f}s", flush=True)
    t3 = time.monotonic()
    perm_pca_2opt, swaps_pca = greedy_2opt_polish(E_raw, perm_pca, n_sweeps=3, seed=4601)
    perm_rsgp_2opt, swaps_rsgp = greedy_2opt_polish(E_raw, perm_rsgp, n_sweeps=3, seed=4602)
    print(f"[R46-V0] 2-opt polish done in {time.monotonic()-t3:.2f}s (swaps: pca={swaps_pca}, rsgp={swaps_rsgp})", flush=True)

    assignments = [
        ("native_0_4095", perm_native),
        ("pca_tree_12lvl", perm_pca),
        ("rsgp_knn16_12lvl", perm_rsgp),
        ("pca_tree_2opt", perm_pca_2opt),
        ("rsgp_knn16_2opt", perm_rsgp_2opt),
    ]

    geom_rows = []
    geom_summary = {}
    for name, perm in assignments:
        assert len(np.unique(perm)) == V, f"Not a bijection: {name}"
        E_ord = E_raw[perm]
        w_ord = p_scale6[perm]
        u_res = exact_uniform_bsc_metrics(E_ord)
        w_res = exact_weighted_1bit_and_bsc_mc(E_ord, w_ord)
        geom_summary[name] = dict(
            d1_sq_l2_uniform=u_res["d1_sq_l2"],
            d1_ratio_vs_random=u_res["d1_sq_l2"] / d_pair_all,
            cos1_mean_uniform=u_res["cos1_mean"],
            d1_sq_l2_scale6_weighted=w_res["d1_sq_l2_weighted"],
            bsc_uniform={str(k): v for k, v in u_res["bsc_sq_l2"].items()},
            bsc_scale6_weighted={str(k): v for k, v in w_res["bsc_sq_l2_weighted"].items()},
        )
        print(
            f"  [{name:18s}] d1_unif={u_res['d1_sq_l2']:.4f} ({u_res['d1_sq_l2']/d_pair_all*100:5.2f}% of rand, cos1={u_res['cos1_mean']:+.4f}) | "
            f"d1_s6w={w_res['d1_sq_l2_weighted']:.4f} | BSC(0.05) unif={u_res['bsc_sq_l2'][0.05]:.4f} s6w={w_res['bsc_sq_l2_weighted'][0.05]:.4f} | "
            f"BSC(0.10) unif={u_res['bsc_sq_l2'][0.10]:.4f}",
            flush=True,
        )
        for p in BSC_P_LIST:
            d_rand_p = (1.0 - (1.0 - p) ** B) * d_pair_all
            geom_rows.append(dict(
                assignment=name, bsc_p=p,
                d1_sq_l2_uniform=u_res["d1_sq_l2"],
                d1_ratio_vs_random=u_res["d1_sq_l2"] / d_pair_all,
                cos1_mean_uniform=u_res["cos1_mean"],
                d1_sq_l2_scale6_weighted=w_res["d1_sq_l2_weighted"],
                bsc_sq_l2_uniform=u_res["bsc_sq_l2"][p],
                bsc_sq_l2_random_analytical=d_rand_p,
                bsc_ratio_vs_random=u_res["bsc_sq_l2"][p] / d_rand_p,
                bsc_sq_l2_scale6_weighted=w_res["bsc_sq_l2_weighted"][p],
            ))

    # 3. Matched BPSK/AWGN Hard vs Exact Bayesian MMSE (Native vs RSGP-2opt & PCA-2opt!)
    awgn_rows = []
    for name, perm in (("native_0_4095", perm_native), ("rsgp_knn16_2opt", perm_rsgp_2opt), ("pca_tree_2opt", perm_pca_2opt)):
        E_ord = E_raw[perm]
        w_ord = p_scale6[perm]
        res_a = eval_bpsk_awgn_hard_vs_mmse(E_ord, w_ord, n_samples=4096, seed=4602)
        for snr_db in SNR_DB_LIST:
            r = res_a[snr_db]
            awgn_rows.append(dict(assignment=name, **r))
            if snr_db in (-2.0, 0.0, 2.0, 4.0):
                print(
                    f"  AWGN {name:16s} SNR={snr_db:+4.1f}dB (BER={r['ber_bpsk']:.4f}): "
                    f"Hard={r['mse_hard']:.4f} | MAP={r['mse_map_emp']:.4f} | MMSE_unif={r['mse_mmse_unif']:.4f} | MMSE_emp={r['mse_mmse_emp']:.4f}",
                    flush=True,
                )

    def write_csv(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv(OUT_DIR / "r46_v0_scale_entropies.csv", entropy_rows)
    write_csv(OUT_DIR / "r46_v0_codebook_bsc_geometry.csv", geom_rows)
    write_csv(OUT_DIR / "r46_v0_awgn_hard_vs_mmse.csv", awgn_rows)

    summary = dict(
        experiment="R46-V0",
        compute=dict(gpu_minutes=0.0, wall_seconds=round(time.monotonic() - T0, 3), device="cpu_only"),
        vae_ckpt_sha256=vae_sha,
        codebook_shape=[V, 32],
        mean_l2_norm_sq=float(np.mean(np.sum(E_raw ** 2, axis=1))),
        analytical_random_d1_sq_l2=d_pair_all,
        empirical_50seed_random_d1_sq_l2=dict(mean=rand_d1_mean, std=rand_d1_std),
        native_z_score_vs_random=(geom_summary["native_0_4095"]["d1_sq_l2_uniform"] - rand_d1_mean) / max(rand_d1_std, 1e-12),
        scale6_entropy=entropy_rows[5],
        geometry_summary=geom_summary,
    )
    (OUT_DIR / "r46_v0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[R46-V0] DONE in {time.monotonic()-T0:.2f}s (0.0 GPU-min)!", flush=True)


if __name__ == "__main__":
    main()
