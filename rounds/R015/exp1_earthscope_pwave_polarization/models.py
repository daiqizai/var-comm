"""Strict dev_train fitting, dev_cal multi-choice knapsack DP, and pure-bytes codecs for R015-EXP1."""

from __future__ import annotations

import math
import struct
import numpy as np
from scipy.fft import dct

from rotations import (
    canonical_so3_from_axis,
    encode_so3_3byte,
    event_svd_so3_frame,
    fit_so3_codebook_256,
    LATTICE_65536,
    quantize_hemisphere_axis,
    so3_from_axis_and_angle,
)
from wire import (
    pack_packet,
    pack_variable_bits,
    unpack_packet_no_event_slot,
    unpack_variable_bits,
    WireFormatError,
)


BIT_OPTIONS = (0, 1, 2, 4, 6, 8)
FP16_FLOOR = 2.0 ** -24

METHOD_SPECS = (
    (0, "K0_ZeroPayload"),
    (1, "K1_Joint192_MixedBit_KLT"),
    (2, "K2_Kronecker_SpaceTime_KLT"),
    (3, "K3_FixedZNE_AsymTime_KLT"),
    (4, "K4_VerticalOnly_Time_KLT"),
    (5, "K5_StationPrior_StaticRot_KLT"),
    (6, "K6_Fixed_3Axis_DCT"),
    (7, "K7_Fixed_3Axis_Haar"),
    (8, "K8_LearnedRotCodebook_1B_KLT"),
    (9, "R1_2BAxis_PureRank1"),
    (10, "R2_2BAxis_CanonicalFrame_MultiComp"),
    (11, "R3_3BFullSO3_Rank2"),
    (12, "R4_3BFullSO3_FreeMultiComp"),
)
METHOD_ID_BY_NAME = {name: mid for mid, name in METHOD_SPECS}
METHOD_NAME_BY_ID = {mid: name for mid, name in METHOD_SPECS}
DIAG_ORACLE_METHOD = "Diag_OracleFreeRot"


def fp16_scale(x_3x64: np.ndarray) -> tuple[bytes, float]:
    norm = max(float(np.linalg.norm(x_3x64)), FP16_FLOOR)
    s16 = np.float16(min(norm, 65504.0))
    if float(s16) <= 0.0 or not math.isfinite(float(s16)):
        s16 = np.float16(FP16_FLOOR)
    raw2 = struct.pack(">e", float(s16))
    val = float(struct.unpack(">e", raw2)[0])
    return raw2, val


def build_dct64_basis() -> np.ndarray:
    eye = np.eye(64, dtype=np.float64)
    return np.ascontiguousarray(dct(eye, type=2, norm="ortho", axis=0), dtype=np.float64)


def build_haar64_basis() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(6):
        n = h.shape[0]
        top = np.kron(h, np.array([[1.0, 1.0]])) / math.sqrt(2.0)
        bot = np.kron(np.eye(n), np.array([[1.0, -1.0]])) / math.sqrt(2.0)
        h = np.vstack([top, bot])
    return np.ascontiguousarray(h, dtype=np.float64)


def fit_1d_lloyd_max(samples_1d: np.ndarray, bits: int, n_iters: int = 24) -> np.ndarray:
    """Deterministic 1D Lloyd-Max scalar quantizer centroids (sorted ascending) fitted strictly on dev_train."""
    if bits == 0:
        return np.array([float(np.mean(samples_1d))], dtype=np.float64)
    n_levels = 1 << bits
    x = np.asarray(samples_1d, dtype=np.float64)
    std = float(np.std(x))
    mean = float(np.mean(x))
    if std < 1e-12:
        return np.linspace(mean - 1e-6, mean + 1e-6, n_levels, dtype=np.float64)

    # Quantile initialization blended slightly with widest range to cover tails cleanly
    probs = (np.arange(n_levels, dtype=np.float64) + 0.5) / float(n_levels)
    q_init = np.quantile(x, probs)
    lin_init = np.linspace(float(np.min(x)), float(np.max(x)), n_levels)
    centers = np.sort(0.8 * q_init + 0.2 * lin_init)
    # Enforce strict monotonicity in case of tied quantiles
    for k in range(1, n_levels):
        if centers[k] <= centers[k - 1]:
            centers[k] = centers[k - 1] + 1e-7 * std

    for _ in range(n_iters):
        mids = 0.5 * (centers[:-1] + centers[1:])
        assign = np.searchsorted(mids, x)
        new_centers = centers.copy()
        for k in range(n_levels):
            mask = assign == k
            if np.any(mask):
                new_centers[k] = float(np.mean(x[mask]))
        new_centers.sort()
        if float(np.max(np.abs(new_centers - centers))) < 1e-9 * std:
            centers = new_centers
            break
        centers = new_centers
    return np.ascontiguousarray(centers, dtype=np.float64)


def fit_mode_quantizer_bank(z_train: np.ndarray, zero_bit_use_zero: bool = False) -> dict[int, list[np.ndarray]]:
    """Fit 1D Lloyd-Max centroids for every mode m=0..M-1 and b in BIT_OPTIONS on dev_train."""
    n_modes = z_train.shape[1]
    bank: dict[int, list[np.ndarray]] = {b: [] for b in BIT_OPTIONS}
    for m in range(n_modes):
        col = z_train[:, m]
        for b in BIT_OPTIONS:
            if b == 0 and zero_bit_use_zero:
                bank[0].append(np.array([0.0], dtype=np.float64))
            else:
                bank[b].append(fit_1d_lloyd_max(col, b))
    return bank


def quantize_vector(z: np.ndarray, bit_widths: np.ndarray, bank: dict[int, list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    m_len = len(bit_widths)
    q_idx = np.zeros(m_len, dtype=np.int32)
    z_hat = np.empty(m_len, dtype=np.float64)
    for m in range(m_len):
        b = int(bit_widths[m])
        centers = bank[b][m]
        if b == 0:
            q_idx[m] = 0
            z_hat[m] = float(centers[0])
        else:
            mids = 0.5 * (centers[:-1] + centers[1:])
            idx = int(np.searchsorted(mids, float(z[m])))
            q_idx[m] = idx
            z_hat[m] = float(centers[idx])
    return q_idx, z_hat


def dequantize_vector(q_idx: np.ndarray, bit_widths: np.ndarray, bank: dict[int, list[np.ndarray]]) -> np.ndarray:
    m_len = len(bit_widths)
    z_hat = np.empty(m_len, dtype=np.float64)
    for m in range(m_len):
        b = int(bit_widths[m])
        z_hat[m] = float(bank[b][m][int(q_idx[m])])
    return z_hat


def solve_exact_knapsack_bit_allocation(
    z_cal: np.ndarray,
    bank: dict[int, list[np.ndarray]],
    bit_budget: int,
) -> np.ndarray:
    """Exact Multi-Choice Knapsack DP on dev_cal selecting b_m in {0,1,2,4,6,8} with sum(b_m) <= bit_budget."""
    n_cal, n_modes = z_cal.shape
    costs = np.empty((n_modes, len(BIT_OPTIONS)), dtype=np.float64)
    for m in range(n_modes):
        col = z_cal[:, m]
        for j, b in enumerate(BIT_OPTIONS):
            centers = bank[b][m]
            if b == 0:
                rec = np.full_like(col, centers[0])
            else:
                mids = 0.5 * (centers[:-1] + centers[1:])
                idx = np.searchsorted(mids, col)
                rec = centers[idx]
            costs[m, j] = float(np.mean((col - rec) ** 2))

    inf = 1e30
    dp = np.full((n_modes + 1, bit_budget + 1), inf, dtype=np.float64)
    choice = np.zeros((n_modes, bit_budget + 1), dtype=np.int32)
    dp[0, :] = 0.0

    for m in range(n_modes):
        prev = dp[m]
        cur = dp[m + 1]
        for j, b in enumerate(BIT_OPTIONS):
            c_mj = costs[m, j]
            if b == 0:
                cand = prev + c_mj
                better = cand < cur
                cur[better] = cand[better]
                choice[m, better] = j
            elif b <= bit_budget:
                cand = prev[: bit_budget + 1 - b] + c_mj
                sl = cur[b:]
                better = cand < sl
                sl[better] = cand[better]
                choice[m, b:][better] = j

    b_cur = int(np.argmin(dp[n_modes]))
    alloc = np.zeros(n_modes, dtype=np.int32)
    for m in range(n_modes - 1, -1, -1):
        j = int(choice[m, b_cur])
        b = BIT_OPTIONS[j]
        alloc[m] = b
        b_cur -= b
    assert int(np.sum(alloc)) <= bit_budget
    return alloc


def _normalized_waveforms(xs: np.ndarray) -> np.ndarray:
    out = np.empty_like(xs, dtype=np.float64)
    for i, x in enumerate(xs):
        _, s = fp16_scale(x)
        out[i] = x / s
    return out


def _pca_orthobasis(mat_n_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal eigenvectors (rows sorted by descending second-moment energy) of X^T X / N."""
    gram = (mat_n_d.T @ mat_n_d) / float(len(mat_n_d))
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    basis = eigvecs[:, order].T  # rows are principal basis vectors, shape (D, D)
    # Deterministic sign convention: largest magnitude coordinate in each basis vector is positive
    for k in range(basis.shape[0]):
        pk = int(np.argmax(np.abs(basis[k])))
        if basis[k, pk] < 0.0:
            basis[k] *= -1.0
    return np.ascontiguousarray(basis, dtype=np.float64), np.ascontiguousarray(eigvals[order], dtype=np.float64)


def fit_all_exp1_models(
    x_train: np.ndarray,
    sta_train: list[str],
    x_cal: np.ndarray,
    sta_cal: list[str],
) -> dict:
    """Fit all bases & quantizers strictly on dev_train and lock DP bit allocations strictly on dev_cal."""
    xn_train = _normalized_waveforms(x_train)  # (N_tr, 3, 64)
    xn_cal = _normalized_waveforms(x_cal)      # (N_cal, 3, 64)

    # 1. K1: 192x192 Joint KLT
    flat_tr = xn_train.reshape(len(xn_train), 192)
    flat_cal = xn_cal.reshape(len(xn_cal), 192)
    k1_basis, k1_eigs = _pca_orthobasis(flat_tr)

    # 2. K2: Global 3x3 spatial KLT x Global 64x64 temporal KLT
    sp_gram = np.mean(np.einsum("nij,nkj->nik", xn_train, xn_train), axis=0)
    sp_evals, sp_evecs = np.linalg.eigh(sp_gram)
    sp_ord = np.argsort(sp_evals)[::-1]
    u_glob = sp_evecs[:, sp_ord].T  # (3, 3)
    for r in range(3):
        if u_glob[r, int(np.argmax(np.abs(u_glob[r])))] < 0.0:
            u_glob[r] *= -1.0
    if np.linalg.det(u_glob) < 0.0:
        u_glob[2] *= -1.0
    sp_evals_sorted = sp_evals[sp_ord]

    t_all_tr = xn_train.reshape(-1, 64)
    v_time, t_eigs = _pca_orthobasis(t_all_tr)  # (64, 64)

    # 3. K3 & K4: Axis-specific Z, N, E temporal KLTs
    vz, _ = _pca_orthobasis(xn_train[:, 0, :])
    vn, _ = _pca_orthobasis(xn_train[:, 1, :])
    ve, _ = _pca_orthobasis(xn_train[:, 2, :])

    # 4. K5: Station-conditioned static 3x3 rotation (slots 1..255 for seen dev_train stations, 0 fallback = u_glob)
    uniq_sta = sorted(set(sta_train))
    assert len(uniq_sta) <= 254, f"Too many stations {len(uniq_sta)} for u8 slot"
    sta_to_slot = {s: idx + 1 for idx, s in enumerate(uniq_sta)}
    slot_to_rot: dict[int, np.ndarray] = {0: u_glob.copy()}
    for s, slot in sta_to_slot.items():
        idxs = [i for i, st in enumerate(sta_train) if st == s]
        g_s = np.mean(np.einsum("nij,nkj->nik", xn_train[idxs], xn_train[idxs]), axis=0)
        # Mild shrinkage toward global spatial covariance for single-event stations so K5 never overfits noise
        alpha = len(idxs) / float(len(idxs) + 1.0)
        g_reg = alpha * g_s + (1.0 - alpha) * sp_gram
        ev_s, ec_s = np.linalg.eigh(g_reg)
        ord_s = np.argsort(ev_s)[::-1]
        u_s = ec_s[:, ord_s].T
        for r in range(3):
            if np.dot(u_s[r], u_glob[r]) < 0.0:
                u_s[r] *= -1.0
        if np.linalg.det(u_s) < 0.0:
            u_s[2] *= -1.0
        slot_to_rot[slot] = np.ascontiguousarray(u_s, dtype=np.float64)

    # 5. K6 & K7: Fixed 3-axis DCT-II and Haar
    dct_basis = build_dct64_basis()
    haar_basis = build_haar64_basis()

    # 6. Local rotated temporal KLTs for instance-rotated frames (fit on dev_train SVD-aligned waveforms!)
    rot_tr_oracle = np.stack([event_svd_so3_frame(x)[0] @ x for x in xn_train], axis=0)
    v_rot0, _ = _pca_orthobasis(rot_tr_oracle[:, 0, :])
    v_rot1, _ = _pca_orthobasis(rot_tr_oracle[:, 1, :])
    v_rot2, _ = _pca_orthobasis(rot_tr_oracle[:, 2, :])

    # Also specific R2 local frame temporal KLTs on dev_train (since R2 secondary axes are canonical-frame axes!)
    rot_tr_r2 = np.stack(
        [canonical_so3_from_axis(quantize_hemisphere_axis(event_svd_so3_frame(x)[0][0])[1]) @ x for x in xn_train],
        axis=0,
    )
    v_r2_0, _ = _pca_orthobasis(rot_tr_r2[:, 0, :])
    v_r2_1, _ = _pca_orthobasis(rot_tr_r2[:, 1, :])
    v_r2_2, _ = _pca_orthobasis(rot_tr_r2[:, 2, :])

    # 7. K8: 256-entry learned SO(3) rotation codebook on dev_train
    so3_codebook = fit_so3_codebook_256(xn_train, n_entries=256, n_iters=14)
    # Initial nearest-frame transform on dev_train to fit K8 quantizers
    def _k8_project_stack(xs_norm: np.ndarray) -> np.ndarray:
        out_z = np.empty((len(xs_norm), 192), dtype=np.float64)
        for i, x in enumerate(xs_norm):
            r_true, _ = event_svd_so3_frame(x)
            # Pick codebook entry maximizing primary + secondary projected energy
            y_all = np.einsum("krc,ct->krt", so3_codebook, x)  # (256, 3, 64)
            row_e = np.sum(y_all ** 2, axis=2)  # (256, 3)
            k_init = int(np.argmax(3.0 * row_e[:, 0] + 1.5 * row_e[:, 1] + 0.01 * np.einsum("kij,ij->k", so3_codebook, r_true)))
            loc = so3_codebook[k_init] @ x
            out_z[i] = np.concatenate([v_rot0 @ loc[0], v_rot1 @ loc[1], v_rot2 @ loc[2]])
        return out_z

    # Helper transforms from normalized (3, 64) -> coefficient vector z
    def _proj_k2(xs_n: np.ndarray) -> np.ndarray:
        loc = np.einsum("rc,nct->nrt", u_glob, xs_n)
        return np.einsum("mt,nrt->nrm", v_time, loc).reshape(len(xs_n), 192)

    def _proj_k3(xs_n: np.ndarray) -> np.ndarray:
        return np.hstack([xs_n[:, 0, :] @ vz.T, xs_n[:, 1, :] @ vn.T, xs_n[:, 2, :] @ ve.T])

    def _proj_k5(xs_n: np.ndarray, stas: list[str]) -> np.ndarray:
        out = np.empty((len(xs_n), 192), dtype=np.float64)
        for i, (x, st) in enumerate(zip(xs_n, stas)):
            sl = sta_to_slot.get(st, 0)
            loc = slot_to_rot[sl] @ x
            out[i] = (loc @ v_time.T).reshape(192)
        return out

    def _proj_basis3(xs_n: np.ndarray, b64: np.ndarray) -> np.ndarray:
        return np.einsum("mt,nrt->nrm", b64, xs_n).reshape(len(xs_n), 192)

    def _proj_r1(xs_n: np.ndarray) -> np.ndarray:
        out = np.empty((len(xs_n), 64), dtype=np.float64)
        for i, x in enumerate(xs_n):
            _, u_hat = quantize_hemisphere_axis(event_svd_so3_frame(x)[0][0])
            out[i] = v_rot0 @ (u_hat @ x)
        return out

    def _proj_r2(xs_n: np.ndarray) -> np.ndarray:
        out = np.empty((len(xs_n), 192), dtype=np.float64)
        for i, x in enumerate(xs_n):
            _, u_hat = quantize_hemisphere_axis(event_svd_so3_frame(x)[0][0])
            loc = canonical_so3_from_axis(u_hat) @ x
            out[i] = np.concatenate([v_r2_0 @ loc[0], v_r2_1 @ loc[1], v_r2_2 @ loc[2]])
        return out

    def _proj_r3(xs_n: np.ndarray) -> np.ndarray:
        out = np.empty((len(xs_n), 128), dtype=np.float64)
        for i, x in enumerate(xs_n):
            _, _, r4 = encode_so3_3byte(x)
            loc = r4 @ x
            out[i] = np.concatenate([v_rot0 @ loc[0], v_rot1 @ loc[1]])
        return out

    def _proj_r4(xs_n: np.ndarray) -> np.ndarray:
        out = np.empty((len(xs_n), 192), dtype=np.float64)
        for i, x in enumerate(xs_n):
            _, _, r4 = encode_so3_3byte(x)
            loc = r4 @ x
            out[i] = np.concatenate([v_rot0 @ loc[0], v_rot1 @ loc[1], v_rot2 @ loc[2]])
        return out

    def _proj_oracle(xs_n: np.ndarray) -> np.ndarray:
        out = np.empty((len(xs_n), 192), dtype=np.float64)
        for i, x in enumerate(xs_n):
            r_true, _ = event_svd_so3_frame(x)
            loc = r_true @ x
            out[i] = np.concatenate([v_rot0 @ loc[0], v_rot1 @ loc[1], v_rot2 @ loc[2]])
        return out

    z_tr_map = {
        "K1_Joint192_MixedBit_KLT": flat_tr @ k1_basis.T,
        "K2_Kronecker_SpaceTime_KLT": _proj_k2(xn_train),
        "K3_FixedZNE_AsymTime_KLT": _proj_k3(xn_train),
        "K4_VerticalOnly_Time_KLT": xn_train[:, 0, :] @ vz.T,
        "K5_StationPrior_StaticRot_KLT": _proj_k5(xn_train, sta_train),
        "K6_Fixed_3Axis_DCT": _proj_basis3(xn_train, dct_basis),
        "K7_Fixed_3Axis_Haar": _proj_basis3(xn_train, haar_basis),
        "K8_LearnedRotCodebook_1B_KLT": _k8_project_stack(xn_train),
        "R1_2BAxis_PureRank1": _proj_r1(xn_train),
        "R2_2BAxis_CanonicalFrame_MultiComp": _proj_r2(xn_train),
        "R3_3BFullSO3_Rank2": _proj_r3(xn_train),
        "R4_3BFullSO3_FreeMultiComp": _proj_r4(xn_train),
        DIAG_ORACLE_METHOD: _proj_oracle(xn_train),
    }
    z_cal_map = {
        "K1_Joint192_MixedBit_KLT": flat_cal @ k1_basis.T,
        "K2_Kronecker_SpaceTime_KLT": _proj_k2(xn_cal),
        "K3_FixedZNE_AsymTime_KLT": _proj_k3(xn_cal),
        "K4_VerticalOnly_Time_KLT": xn_cal[:, 0, :] @ vz.T,
        "K5_StationPrior_StaticRot_KLT": _proj_k5(xn_cal, sta_cal),
        "K6_Fixed_3Axis_DCT": _proj_basis3(xn_cal, dct_basis),
        "K7_Fixed_3Axis_Haar": _proj_basis3(xn_cal, haar_basis),
        "K8_LearnedRotCodebook_1B_KLT": _k8_project_stack(xn_cal),
        "R1_2BAxis_PureRank1": _proj_r1(xn_cal),
        "R2_2BAxis_CanonicalFrame_MultiComp": _proj_r2(xn_cal),
        "R3_3BFullSO3_Rank2": _proj_r3(xn_cal),
        "R4_3BFullSO3_FreeMultiComp": _proj_r4(xn_cal),
        DIAG_ORACLE_METHOD: _proj_oracle(xn_cal),
    }

    dir_bytes_map = {
        "K1_Joint192_MixedBit_KLT": 0,
        "K2_Kronecker_SpaceTime_KLT": 0,
        "K3_FixedZNE_AsymTime_KLT": 0,
        "K4_VerticalOnly_Time_KLT": 0,
        "K5_StationPrior_StaticRot_KLT": 0,
        "K6_Fixed_3Axis_DCT": 0,
        "K7_Fixed_3Axis_Haar": 0,
        "K8_LearnedRotCodebook_1B_KLT": 1,
        "R1_2BAxis_PureRank1": 2,
        "R2_2BAxis_CanonicalFrame_MultiComp": 2,
        "R3_3BFullSO3_Rank2": 3,
        "R4_3BFullSO3_FreeMultiComp": 3,
        DIAG_ORACLE_METHOD: 0,
    }

    quant_banks: dict[str, dict[int, list[np.ndarray]]] = {}
    bit_allocs: dict[tuple[str, int], np.ndarray] = {}
    for mname, z_tr in z_tr_map.items():
        qbank = fit_mode_quantizer_bank(z_tr, zero_bit_use_zero=False)
        quant_banks[mname] = qbank
        d_bytes = dir_bytes_map[mname]
        for B in (20, 28, 44):
            coeff_bits = (B - 8 - 2 - d_bytes) * 8
            bit_allocs[(mname, B)] = solve_exact_knapsack_bit_allocation(z_cal_map[mname], qbank, coeff_bits)

    fitted = {
        "k1_basis": k1_basis,
        "k1_eigs": k1_eigs,
        "u_glob": u_glob,
        "spatial_evals": sp_evals_sorted,
        "v_time": v_time,
        "time_eigs": t_eigs,
        "vz": vz,
        "vn": vn,
        "ve": ve,
        "sta_to_slot": sta_to_slot,
        "slot_to_rot": slot_to_rot,
        "dct_basis": dct_basis,
        "haar_basis": haar_basis,
        "v_rot0": v_rot0,
        "v_rot1": v_rot1,
        "v_rot2": v_rot2,
        "v_r2_0": v_r2_0,
        "v_r2_1": v_r2_1,
        "v_r2_2": v_r2_2,
        "so3_codebook": so3_codebook,
        "quant_banks": quant_banks,
        "bit_allocs": bit_allocs,
    }

    # Lock Proposed_InstanceRot_KLT strictly on dev_cal at primary budget 28 B (R2 vs R4)!
    cal_nmse = {}
    for cand in ("R2_2BAxis_CanonicalFrame_MultiComp", "R4_3BFullSO3_FreeMultiComp"):
        errs = []
        for idx, (x, st) in enumerate(zip(x_cal, sta_cal)):
            pkt = encode_pwave_packet(x, st, idx, cand, 28, fitted)
            x_hat = decode_pwave_packet(pkt, fitted)
            errs.append(float(np.sum((x - x_hat) ** 2) / np.sum(x ** 2)))
        cal_nmse[cand] = float(np.mean(errs))
    locked_winner = (
        "R2_2BAxis_CanonicalFrame_MultiComp"
        if cal_nmse["R2_2BAxis_CanonicalFrame_MultiComp"] <= cal_nmse["R4_3BFullSO3_FreeMultiComp"]
        else "R4_3BFullSO3_FreeMultiComp"
    )
    fitted["dev_cal_28B_nmse_R2_vs_R4"] = cal_nmse
    fitted["locked_proposed_method"] = locked_winner
    return fitted


def encode_pwave_packet(
    x_3x64: np.ndarray,
    station_key: str,
    event_slot: int,
    method_name: str,
    budget_bytes: int,
    fitted: dict,
) -> bytes:
    """Serialize X in R^{3x64} into a strictly closed 20 B / 28 B / 44 B packet."""
    mid = METHOD_ID_BY_NAME[method_name]
    payload_bytes = budget_bytes - 8
    if method_name == "K0_ZeroPayload":
        return pack_packet(mid, budget_bytes, 0, event_slot, bytes(payload_bytes))

    s_raw2, s_val = fp16_scale(x_3x64)
    xn = x_3x64 / s_val
    qbank = fitted["quant_banks"][method_name]
    alloc = fitted["bit_allocs"][(method_name, budget_bytes)]
    flags = 0

    if method_name == "K1_Joint192_MixedBit_KLT":
        z = fitted["k1_basis"] @ xn.reshape(192)
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K2_Kronecker_SpaceTime_KLT":
        loc = fitted["u_glob"] @ xn
        z = (loc @ fitted["v_time"].T).reshape(192)
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K3_FixedZNE_AsymTime_KLT":
        z = np.concatenate([fitted["vz"] @ xn[0], fitted["vn"] @ xn[1], fitted["ve"] @ xn[2]])
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K4_VerticalOnly_Time_KLT":
        z = fitted["vz"] @ xn[0]
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K5_StationPrior_StaticRot_KLT":
        flags = int(fitted["sta_to_slot"].get(station_key, 0))
        loc = fitted["slot_to_rot"][flags] @ xn
        z = (loc @ fitted["v_time"].T).reshape(192)
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K6_Fixed_3Axis_DCT":
        z = (xn @ fitted["dct_basis"].T).reshape(192)
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K7_Fixed_3Axis_Haar":
        z = (xn @ fitted["haar_basis"].T).reshape(192)
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = pack_variable_bits(q_idx, alloc, payload_bytes - 2)
    elif method_name == "K8_LearnedRotCodebook_1B_KLT":
        # End-to-end rate-distortion optimal selection across all 256 SO(3) codebook entries!
        cb = fitted["so3_codebook"]  # (256, 3, 3)
        v0, v1, v2 = fitted["v_rot0"], fitted["v_rot1"], fitted["v_rot2"]
        loc_all = np.einsum("krc,ct->krt", cb, xn)  # (256, 3, 64)
        z_all = np.concatenate(
            [
                loc_all[:, 0, :] @ v0.T,
                loc_all[:, 1, :] @ v1.T,
                loc_all[:, 2, :] @ v2.T,
            ],
            axis=1,
        )  # (256, 192)
        # Vectorized quantization across all 256 candidates for allocated modes
        z_rec_all = np.zeros_like(z_all)
        for m in range(192):
            b = int(alloc[m])
            centers = qbank[b][m]
            if b == 0:
                z_rec_all[:, m] = centers[0]
            else:
                mids = 0.5 * (centers[:-1] + centers[1:])
                z_rec_all[:, m] = centers[np.searchsorted(mids, z_all[:, m])]
        # By orthogonal invariance of SO(3) and V_rot0,1,2, ||xn - x_hat||_F^2 == ||z_all - z_rec_all||_2^2!
        dists = np.sum((z_all - z_rec_all) ** 2, axis=1)
        best_k = int(np.argmin(dists))
        q_idx, _ = quantize_vector(z_all[best_k], alloc, qbank)
        body = struct.pack(">B", best_k) + pack_variable_bits(q_idx, alloc, payload_bytes - 3)
    elif method_name == "R1_2BAxis_PureRank1":
        idx16, u_hat = quantize_hemisphere_axis(event_svd_so3_frame(xn)[0][0])
        z = fitted["v_rot0"] @ (u_hat @ xn)
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = struct.pack(">H", idx16) + pack_variable_bits(q_idx, alloc, payload_bytes - 4)
    elif method_name == "R2_2BAxis_CanonicalFrame_MultiComp":
        idx16, u_hat = quantize_hemisphere_axis(event_svd_so3_frame(xn)[0][0])
        loc = canonical_so3_from_axis(u_hat) @ xn
        z = np.concatenate([fitted["v_r2_0"] @ loc[0], fitted["v_r2_1"] @ loc[1], fitted["v_r2_2"] @ loc[2]])
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = struct.pack(">H", idx16) + pack_variable_bits(q_idx, alloc, payload_bytes - 4)
    elif method_name == "R3_3BFullSO3_Rank2":
        idx16, idx8, r4 = encode_so3_3byte(xn)
        loc = r4 @ xn
        z = np.concatenate([fitted["v_rot0"] @ loc[0], fitted["v_rot1"] @ loc[1]])
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = struct.pack(">HB", idx16, idx8) + pack_variable_bits(q_idx, alloc, payload_bytes - 5)
    elif method_name == "R4_3BFullSO3_FreeMultiComp":
        idx16, idx8, r4 = encode_so3_3byte(xn)
        loc = r4 @ xn
        z = np.concatenate([fitted["v_rot0"] @ loc[0], fitted["v_rot1"] @ loc[1], fitted["v_rot2"] @ loc[2]])
        q_idx, _ = quantize_vector(z, alloc, qbank)
        body = struct.pack(">HB", idx16, idx8) + pack_variable_bits(q_idx, alloc, payload_bytes - 5)
    else:
        raise ValueError(f"Unknown method {method_name}")

    return pack_packet(mid, budget_bytes, flags, event_slot, s_raw2 + body)


def decode_pwave_packet(pkt: bytes, fitted: dict) -> np.ndarray:
    """Side-channel-free decoder: reconstructs X_hat in R^{3x64} strictly from packet bytes + frozen fitted dict."""
    mid, budget_bytes, station_or_flags, payload = unpack_packet_no_event_slot(pkt)
    if mid not in METHOD_NAME_BY_ID:
        raise WireFormatError(f"Unknown method_id {mid}")
    method_name = METHOD_NAME_BY_ID[mid]
    if method_name == "K0_ZeroPayload":
        return np.zeros((3, 64), dtype=np.float64)

    s_val = float(struct.unpack_from(">e", payload, 0)[0])
    if not math.isfinite(s_val) or s_val <= 0.0:
        raise WireFormatError(f"Invalid fp16 scale {s_val}")
    qbank = fitted["quant_banks"][method_name]
    alloc = fitted["bit_allocs"][(method_name, budget_bytes)]

    if method_name == "K1_Joint192_MixedBit_KLT":
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        xn_hat = (fitted["k1_basis"].T @ z_hat).reshape(3, 64)
    elif method_name == "K2_Kronecker_SpaceTime_KLT":
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank).reshape(3, 64)
        loc_hat = z_hat @ fitted["v_time"]
        xn_hat = fitted["u_glob"].T @ loc_hat
    elif method_name == "K3_FixedZNE_AsymTime_KLT":
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        xn_hat = np.vstack(
            [
                fitted["vz"].T @ z_hat[0:64],
                fitted["vn"].T @ z_hat[64:128],
                fitted["ve"].T @ z_hat[128:192],
            ]
        )
    elif method_name == "K4_VerticalOnly_Time_KLT":
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        xn_hat = np.zeros((3, 64), dtype=np.float64)
        xn_hat[0] = fitted["vz"].T @ z_hat
    elif method_name == "K5_StationPrior_StaticRot_KLT":
        rot = fitted["slot_to_rot"].get(station_or_flags, fitted["slot_to_rot"][0])
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank).reshape(3, 64)
        loc_hat = z_hat @ fitted["v_time"]
        xn_hat = rot.T @ loc_hat
    elif method_name == "K6_Fixed_3Axis_DCT":
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank).reshape(3, 64)
        xn_hat = z_hat @ fitted["dct_basis"]
    elif method_name == "K7_Fixed_3Axis_Haar":
        q_idx = unpack_variable_bits(payload[2:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank).reshape(3, 64)
        xn_hat = z_hat @ fitted["haar_basis"]
    elif method_name == "K8_LearnedRotCodebook_1B_KLT":
        k_idx = payload[2]
        q_idx = unpack_variable_bits(payload[3:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        loc_hat = np.vstack(
            [
                fitted["v_rot0"].T @ z_hat[0:64],
                fitted["v_rot1"].T @ z_hat[64:128],
                fitted["v_rot2"].T @ z_hat[128:192],
            ]
        )
        xn_hat = fitted["so3_codebook"][k_idx].T @ loc_hat
    elif method_name == "R1_2BAxis_PureRank1":
        (idx16,) = struct.unpack_from(">H", payload, 2)
        q_idx = unpack_variable_bits(payload[4:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        s0_hat = fitted["v_rot0"].T @ z_hat
        xn_hat = np.outer(LATTICE_65536[idx16], s0_hat)
    elif method_name == "R2_2BAxis_CanonicalFrame_MultiComp":
        (idx16,) = struct.unpack_from(">H", payload, 2)
        q_idx = unpack_variable_bits(payload[4:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        r2 = canonical_so3_from_axis(LATTICE_65536[idx16])
        loc_hat = np.vstack(
            [
                fitted["v_r2_0"].T @ z_hat[0:64],
                fitted["v_r2_1"].T @ z_hat[64:128],
                fitted["v_r2_2"].T @ z_hat[128:192],
            ]
        )
        xn_hat = r2.T @ loc_hat
    elif method_name == "R3_3BFullSO3_Rank2":
        idx16, idx8 = struct.unpack_from(">HB", payload, 2)
        q_idx = unpack_variable_bits(payload[5:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        r4 = so3_from_axis_and_angle(idx16, idx8)
        loc_hat = np.vstack(
            [
                fitted["v_rot0"].T @ z_hat[0:64],
                fitted["v_rot1"].T @ z_hat[64:128],
                np.zeros(64, dtype=np.float64),
            ]
        )
        xn_hat = r4.T @ loc_hat
    elif method_name == "R4_3BFullSO3_FreeMultiComp":
        idx16, idx8 = struct.unpack_from(">HB", payload, 2)
        q_idx = unpack_variable_bits(payload[5:], alloc)
        z_hat = dequantize_vector(q_idx, alloc, qbank)
        r4 = so3_from_axis_and_angle(idx16, idx8)
        loc_hat = np.vstack(
            [
                fitted["v_rot0"].T @ z_hat[0:64],
                fitted["v_rot1"].T @ z_hat[64:128],
                fitted["v_rot2"].T @ z_hat[128:192],
            ]
        )
        xn_hat = r4.T @ loc_hat
    else:
        raise WireFormatError(f"Unhandled method {method_name}")

    return np.ascontiguousarray(s_val * xn_hat, dtype=np.float64)


def eval_diag_oracle_free_rot(x_3x64: np.ndarray, budget_bytes: int, fitted: dict) -> np.ndarray:
    """Diagnostic-only 0 B oracle rotation upper bound (excluded from engineering rankings)."""
    _, s_val = fp16_scale(x_3x64)
    xn = x_3x64 / s_val
    r_true, _ = event_svd_so3_frame(xn)
    loc = r_true @ xn
    z = np.concatenate([fitted["v_rot0"] @ loc[0], fitted["v_rot1"] @ loc[1], fitted["v_rot2"] @ loc[2]])
    qbank = fitted["quant_banks"][DIAG_ORACLE_METHOD]
    alloc = fitted["bit_allocs"][(DIAG_ORACLE_METHOD, budget_bytes)]
    _, z_hat = quantize_vector(z, alloc, qbank)
    loc_hat = np.vstack(
        [
            fitted["v_rot0"].T @ z_hat[0:64],
            fitted["v_rot1"].T @ z_hat[64:128],
            fitted["v_rot2"].T @ z_hat[128:192],
        ]
    )
    return np.ascontiguousarray(s_val * (r_true.T @ loc_hat), dtype=np.float64)
