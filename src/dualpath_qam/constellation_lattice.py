"""2D 64x64 Square 64-QAM Product-Lattice Bijection and 3GPP TS 38.211/38.212 Constellation Tables."""

from __future__ import annotations

import math
import numpy as np
import torch


def build_square_64qam_gray(device: torch.device | str = "cpu") -> tuple[torch.Tensor, np.ndarray]:
    """Construct unit-energy Gray-coded 8x8 Square 64-QAM constellation (`E[|s|^2] == 1.0`)."""
    gray_to_level = {
        0b000: -7.0,
        0b001: -5.0,
        0b011: -3.0,
        0b010: -1.0,
        0b110: +1.0,
        0b111: +3.0,
        0b101: +5.0,
        0b100: +7.0,
    }
    pts = np.zeros((64, 2), dtype=np.float64)
    for sym in range(64):
        pts[sym, 0] = gray_to_level[(sym >> 3) & 0b111]
        pts[sym, 1] = gray_to_level[sym & 0b111]
    pts /= math.sqrt(42.0)
    return torch.from_numpy(pts).float().to(device), pts


def build_square_16qam_gray(device: torch.device | str = "cpu") -> torch.Tensor:
    """Construct unit-energy Gray-coded 4x4 Square 16-QAM constellation (`E[|s|^2] == 1.0`)."""
    g2l = {0b00: -3.0, 0b01: -1.0, 0b11: +1.0, 0b10: +3.0}
    pts = np.zeros((16, 2), dtype=np.float64)
    for sym in range(16):
        pts[sym, 0] = g2l[(sym >> 2) & 0b11]
        pts[sym, 1] = g2l[sym & 0b11]
    pts /= math.sqrt(10.0)
    return torch.from_numpy(pts).float().to(device)


def build_3gpp_64qam_bit_tables(const_64: torch.Tensor | None = None, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Map 6 coded bits `(b0..b5)` verbatim per 3GPP TS 38.211 Section 5.1.5 Eq. (5.1.5-1) & TS 38.212 Section 5.4.2.2:
        u_j = (1 - 2*b_j) * [4 - (1 - 2*b_{j+2}) * (2 - (1 - 2*b_{j+4}))],  j in {0 (I), 1 (Q)},
    normalized by `1 / sqrt(42)` so uniform average symbol energy is strictly `1.0`.
    Note: Standard reflected-binary Gray 8-PAM is the exact bitwise complement `b_k -> 1 - b_k` of TS 38.211 Section 5.1.5
    (e.g., `000000 -> (+3 + 3j)/sqrt(42)` in TS 38.211 vs `(-7 - 7j)/sqrt(42)` in reflected Gray), preserving identical
    3-tier bit-reliability ordering (`b0,b1` sign MSBs; `b2,b3` outer/inner amplitude bits; `b4,b5` fine amplitude LSBs).
    """
    dev = const_64.device if const_64 is not None else torch.device(device)
    bits_np = np.zeros((64, 6), dtype=np.float32)
    coords_np = np.zeros((64, 2), dtype=np.float32)
    inv_norm = 1.0 / math.sqrt(42.0)
    for u in range(64):
        b = [(u >> (5 - k)) & 1 for k in range(6)]
        bits_np[u] = b
        s = [1.0 - 2.0 * bit for bit in b]
        u_i = s[0] * (4.0 - s[2] * (2.0 - s[4]))
        u_q = s[1] * (4.0 - s[3] * (2.0 - s[5]))
        coords_np[u, 0] = u_i * inv_norm
        coords_np[u, 1] = u_q * inv_norm
    return torch.from_numpy(coords_np).to(dev), torch.from_numpy(bits_np).to(dev)


def balanced_2d_grid_assignment_64(
    vecs_64xd: np.ndarray,
    qam_64x2: np.ndarray,
    rng: np.random.Generator,
    n_swaps: int = 8000,
) -> np.ndarray:
    """Bijectively assign 64 vectors in `R^d` onto 64 2D 64-QAM points via 2D PCA init + QAP 2-opt swaps."""
    vc = vecs_64xd - vecs_64xd.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(vc, full_matrices=False)
    p2 = vc @ vt[:min(2, vt.shape[0])].T
    if p2.shape[1] < 2:
        p2 = np.pad(p2, ((0, 0), (0, 2 - p2.shape[1])))

    qam_grid_order = np.lexsort((qam_64x2[:, 1], qam_64x2[:, 0]))
    perm = np.zeros(64, dtype=np.int64)
    x_order = np.argsort(p2[:, 0])
    for col in range(8):
        col_items = x_order[col * 8 : (col + 1) * 8]
        y_sub = col_items[np.argsort(p2[col_items, 1])]
        for row in range(8):
            perm[qam_grid_order[col * 8 + row]] = y_sub[row]

    dq = ((qam_64x2[:, None, :] - qam_64x2[None, :, :]) ** 2).sum(axis=-1)
    w_mat = np.exp(-dq / 0.065)
    np.fill_diagonal(w_mat, 0.0)
    w_mat /= w_mat.sum()
    d_mat = ((vecs_64xd[:, None, :] - vecs_64xd[None, :, :]) ** 2).sum(axis=-1)

    for _ in range(n_swaps):
        a, b = int(rng.integers(0, 64)), int(rng.integers(0, 64))
        if a == b:
            continue
        ia, ib = perm[a], perm[b]
        diff_w = w_mat[a] - w_mat[b]
        diff_d = d_mat[ib, perm] - d_mat[ia, perm]
        diff_w[a] = 0.0
        diff_w[b] = 0.0
        if np.dot(diff_w, diff_d) < 0.0:
            perm[a], perm[b] = ib, ia
    return perm


def build_codebook_index_maps(
    cb_np: np.ndarray,
    seed: int = 20261226,
    sym1_swaps: int = 12000,
    sym2_swaps: int = 4000,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build bijective `(enc_map, dec_map)` tables for `K = 4096` VQ codewords:
      - `native`: identity indexing
      - `pca_binary_gray`: 12-level recursive balanced PCA Gray hypercube assignment
      - `const2d_64x64`: 64 balanced semantic clusters on 64-QAM Symbol-1 x 64 intra-cluster residuals on Symbol-2.
    """
    k_sz = cb_np.shape[0]
    if k_sz != 4096:
        raise ValueError(f"Expected 4096 codewords, got {k_sz}")
    rng = np.random.default_rng(seed)
    _, qam_np = build_square_64qam_gray("cpu")
    id_arr = np.arange(k_sz, dtype=np.int64)

    def recursive_pca_split(indices: np.ndarray, depth: int) -> list[int]:
        if depth == 0:
            return [int(indices[0])]
        sub = cb_np[indices]
        sub_c = sub - sub.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(sub_c, full_matrices=False)
        order = np.argsort(sub_c @ vt[0])
        h = len(indices) // 2
        return recursive_pca_split(indices[order[:h]], depth - 1) + recursive_pca_split(indices[order[h:]], depth - 1)[::-1]

    leaves = np.array(recursive_pca_split(id_arr, 12), dtype=np.int64)
    pam_gray_seq = [0b000, 0b001, 0b011, 0b010, 0b110, 0b111, 0b101, 0b100]
    tx_order_pca = [
        (((i1 << 3) | q1) << 6) | ((i2 << 3) | q2)
        for i1 in pam_gray_seq
        for q1 in pam_gray_seq
        for i2 in pam_gray_seq
        for q2 in pam_gray_seq
    ]
    dec_pca = np.zeros(k_sz, dtype=np.int64)
    for pos, tx_c in enumerate(tx_order_pca):
        dec_pca[tx_c] = leaves[pos]
    enc_pca = np.argsort(dec_pca)

    def split_64_clusters(indices: np.ndarray, depth: int) -> list[np.ndarray]:
        if depth == 0:
            return [indices]
        sub = cb_np[indices]
        sc = sub - sub.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(sc, full_matrices=False)
        ord_i = np.argsort(sc @ vt[0])
        h = len(indices) // 2
        return split_64_clusters(indices[ord_i[:h]], depth - 1) + split_64_clusters(indices[ord_i[h:]], depth - 1)

    clusters_64 = split_64_clusters(id_arr, 6)
    centroids = np.stack([cb_np[c].mean(axis=0) for c in clusters_64], axis=0)
    cluster_of = np.zeros(k_sz, dtype=np.int64)
    for cid, carr in enumerate(clusters_64):
        cluster_of[carr] = cid
    for _ in range(4):
        for _ in range(6000):
            u, v = int(rng.integers(0, k_sz)), int(rng.integers(0, k_sz))
            cu, cv = cluster_of[u], cluster_of[v]
            if cu == cv:
                continue
            old_c = np.sum((cb_np[u] - centroids[cu]) ** 2) + np.sum((cb_np[v] - centroids[cv]) ** 2)
            new_c = np.sum((cb_np[u] - centroids[cv]) ** 2) + np.sum((cb_np[v] - centroids[cu]) ** 2)
            if new_c < old_c:
                cluster_of[u], cluster_of[v] = cv, cu
        for cid in range(64):
            centroids[cid] = cb_np[cluster_of == cid].mean(axis=0)
    clusters_64 = [np.where(cluster_of == cid)[0] for cid in range(64)]

    perm_sym1 = balanced_2d_grid_assignment_64(centroids, qam_np, rng, n_swaps=sym1_swaps)
    dec_2d = np.zeros(k_sz, dtype=np.int64)
    for sym1 in range(64):
        cid = int(perm_sym1[sym1])
        members = clusters_64[cid]
        res_vecs = cb_np[members] - centroids[cid : cid + 1]
        perm_sym2 = balanced_2d_grid_assignment_64(res_vecs, qam_np, rng, n_swaps=sym2_swaps)
        for sym2 in range(64):
            dec_2d[(sym1 << 6) | sym2] = int(members[perm_sym2[sym2]])
    enc_2d = np.argsort(dec_2d)
    return {
        "native": (id_arr.copy(), id_arr.copy()),
        "pca_binary_gray": (enc_pca, dec_pca),
        "const2d_64x64": (enc_2d, dec_2d),
    }


def compute_1step_qam_neighbor_distortion(cb_np: np.ndarray, dec_map: np.ndarray) -> dict[str, float]:
    """Compute Proposition 3.1 Eq. (3.13) 1-step horizontal/vertical 64-QAM neighbor squared embedding distortion."""
    _, qam_np = build_square_64qam_gray("cpu")
    dq = ((qam_np[:, None, :] - qam_np[None, :, :]) ** 2).sum(axis=-1)
    nearest_mask = (dq > 1e-6) & (dq < (4.5 / 42.0))
    d_s1, d_s2 = [], []
    for s1 in range(64):
        nbrs1 = np.where(nearest_mask[s1])[0]
        for s2 in range(64):
            v0 = cb_np[dec_map[(s1 << 6) | s2]]
            for n1 in nbrs1:
                d_s1.append(float(np.sum((v0 - cb_np[dec_map[(int(n1) << 6) | s2]]) ** 2)))
            for n2 in np.where(nearest_mask[s2])[0]:
                d_s2.append(float(np.sum((v0 - cb_np[dec_map[(s1 << 6) | int(n2)]]) ** 2)))
    m1, m2 = float(np.mean(d_s1)), float(np.mean(d_s2))
    return {"sym1_1step_sq_err": m1, "sym2_1step_sq_err": m2, "avg_1step_sq_err": 0.5 * (m1 + m2)}
