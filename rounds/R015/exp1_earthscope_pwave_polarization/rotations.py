"""Hemisphere Fibonacci lattice, SO(3) canonical frames, and Haar SO(3) sampling for R015-EXP1."""

from __future__ import annotations

import math
import numpy as np


def build_hemisphere_fibonacci_lattice(n_points: int = 65536) -> np.ndarray:
    """Deterministic upper-hemisphere (Z >= 0) spherical Fibonacci lattice of shape (n_points, 3)."""
    idx = np.arange(n_points, dtype=np.float64)
    phi_gold = (1.0 + math.sqrt(5.0)) * 0.5
    # Upper hemisphere z in (0, 1] with equal-area spacing
    z = 1.0 - (idx + 0.5) / float(n_points)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = (2.0 * math.pi / phi_gold) * idx
    n_comp = r * np.cos(theta)
    e_comp = r * np.sin(theta)
    lat = np.column_stack([z, n_comp, e_comp])
    lat /= np.linalg.norm(lat, axis=1, keepdims=True)
    return np.ascontiguousarray(lat, dtype=np.float64)


LATTICE_65536 = build_hemisphere_fibonacci_lattice(65536)
ANGLES_256 = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False, dtype=np.float64)
COS_256 = np.cos(ANGLES_256)
SIN_256 = np.sin(ANGLES_256)


def canonicalize_hemisphere_sign(u: np.ndarray) -> np.ndarray:
    v = np.asarray(u, dtype=np.float64)
    v = v / max(float(np.linalg.norm(v)), 1e-18)
    if v[0] < -1e-15:
        return -v
    if abs(v[0]) <= 1e-15 and v[1] < -1e-15:
        return -v
    if abs(v[0]) <= 1e-15 and abs(v[1]) <= 1e-15 and v[2] < 0.0:
        return -v
    return v


def quantize_hemisphere_axis(u: np.ndarray) -> tuple[int, np.ndarray]:
    v = canonicalize_hemisphere_sign(u)
    dots = LATTICE_65536 @ v
    idx16 = int(np.argmax(dots))
    return idx16, LATTICE_65536[idx16]


def canonical_so3_from_axis(u_hat: np.ndarray) -> np.ndarray:
    """Construct right-handed SO(3) rows [u_hat, e2, e3] using least-parallel coordinate axis."""
    u1 = u_hat / max(float(np.linalg.norm(u_hat)), 1e-18)
    least_axis_idx = int(np.argmin(np.abs(u1)))
    a = np.zeros(3, dtype=np.float64)
    a[least_axis_idx] = 1.0
    e2 = a - float(np.dot(u1, a)) * u1
    e2 /= max(float(np.linalg.norm(e2)), 1e-18)
    e3 = np.cross(u1, e2)
    e3 /= max(float(np.linalg.norm(e3)), 1e-18)
    r_mat = np.vstack([u1, e2, e3])
    return np.ascontiguousarray(r_mat, dtype=np.float64)


def so3_from_axis_and_angle(idx16: int, idx8: int) -> np.ndarray:
    """Decode 3 B (16-bit axis + 8-bit in-plane angle) into SO(3) rows [u_hat, r2, r3]."""
    r_base = canonical_so3_from_axis(LATTICE_65536[int(idx16)])
    c = float(COS_256[int(idx8) & 0xFF])
    s = float(SIN_256[int(idx8) & 0xFF])
    e2 = r_base[1]
    e3 = r_base[2]
    r2 = c * e2 + s * e3
    r3 = -s * e2 + c * e3
    return np.ascontiguousarray(np.vstack([r_base[0], r2, r3]), dtype=np.float64)


def event_svd_so3_frame(x_3x64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonical proper-orthogonal SO(3) spatial SVD rows [u1, u2, u3] for X in R^{3x64}."""
    u, sv, vt = np.linalg.svd(x_3x64, full_matrices=False)
    u1 = canonicalize_hemisphere_sign(u[:, 0])
    # Fix sign of u2 deterministically so largest-magnitude sample of u2^T X is positive
    u2 = u[:, 1].copy()
    proj2 = u2 @ x_3x64
    pk = int(np.argmax(np.abs(proj2)))
    if proj2[pk] < 0.0:
        u2 = -u2
    u3 = np.cross(u1, u2)
    u3 /= max(float(np.linalg.norm(u3)), 1e-18)
    return np.ascontiguousarray(np.vstack([u1, u2, u3]), dtype=np.float64), sv


def encode_so3_3byte(x_3x64: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Quantize event SO(3) frame into 16-bit hemisphere axis + optimal 8-bit secondary plane angle."""
    r_true, _ = event_svd_so3_frame(x_3x64)
    idx16, u_hat = quantize_hemisphere_axis(r_true[0])
    r_base = canonical_so3_from_axis(u_hat)
    # Candidate secondary axes in tangent plane perpendicular to u_hat
    # Maximize captured secondary energy ||r2(phi)^T X||_2^2 while breaking pi symmetry toward r_true[1]
    y2 = r_base[1] @ x_3x64  # (64,)
    y3 = r_base[2] @ x_3x64  # (64,)
    e22 = float(np.dot(y2, y2))
    e33 = float(np.dot(y3, y3))
    e23 = float(np.dot(y2, y3))
    energies = (COS_256 ** 2) * e22 + 2.0 * COS_256 * SIN_256 * e23 + (SIN_256 ** 2) * e33
    # Align half-plane with r_true[1] so temporal polarity is consistent
    align = COS_256 * float(np.dot(r_base[1], r_true[1])) + SIN_256 * float(np.dot(r_base[2], r_true[1]))
    scores = np.where(align >= 0.0, energies, -1.0)
    idx8 = int(np.argmax(scores))
    return idx16, idx8, so3_from_axis_and_angle(idx16, idx8)


def fit_so3_codebook_256(train_norm_waveforms: np.ndarray, n_entries: int = 256, n_iters: int = 12) -> np.ndarray:
    """Learn a 256-entry SO(3) rotation codebook on dev_train minimizing directional energy order mismatch."""
    n_train = len(train_norm_waveforms)
    train_frames = np.stack([event_svd_so3_frame(x)[0] for x in train_norm_waveforms], axis=0)  # (N, 3, 3)

    # Deterministic initialization: all dev_train SO(3) frames + evenly spaced Fibonacci canonical frames
    init_list = [train_frames[i] for i in range(min(n_train, n_entries))]
    if len(init_list) < n_entries:
        need = n_entries - len(init_list)
        step = max(1, len(LATTICE_65536) // need)
        for k in range(need):
            ang_idx = (k * 37) & 0xFF
            init_list.append(so3_from_axis_and_angle((k * step) % len(LATTICE_65536), ang_idx))
    codebook = np.stack(init_list[:n_entries], axis=0)  # (256, 3, 3)

    # Weighted energy-concentration K-means on SO(3): maximize weighted directional energy w=(3, 2, 1)
    # Equivalently align Q_k rows with weighted spatial Gram matrices C_i = X_i X_i^T
    grams = np.einsum("nij,nkj->nik", train_norm_waveforms, train_norm_waveforms)  # (N, 3, 3)
    weights = np.array([3.0, 1.5, 0.25], dtype=np.float64)

    for _ in range(n_iters):
        # Score(n, k) = sum_{r=0..2} w_r * (Q_{k,r}^T C_n Q_{k,r}) + 0.05 * trace(Q_k R_true_n^T)
        # q_c_q[k, n, r] = sum_{a,b} Q[k,r,a] * C[n,a,b] * Q[k,r,b]
        qc = np.einsum("kra,nab->knrb", codebook, grams)
        diag_e = np.einsum("knrb,krb->knr", qc, codebook)
        tr_align = np.einsum("kij,nij->kn", codebook, train_frames)
        scores = np.tensordot(diag_e, weights, axes=([2], [0])) + 0.02 * tr_align  # (K, N)
        assign = np.argmax(scores, axis=0)  # (N,)

        for k in range(n_entries):
            members = np.where(assign == k)[0]
            if len(members) == 0:
                continue
            mean_frame = np.sum(train_frames[members], axis=0)
            u, _, vt = np.linalg.svd(mean_frame)
            q_new = u @ vt
            if np.linalg.det(q_new) < 0.0:
                u[:, 2] *= -1.0
                q_new = u @ vt
            codebook[k] = q_new

    return np.ascontiguousarray(codebook, dtype=np.float64)


def sample_haar_so3(rng: np.random.Generator, count: int) -> np.ndarray:
    """Draw exact Haar-uniform random rotations in SO(3) via Mezzadri QR sign-corrected normal decomposition."""
    out = np.empty((count, 3, 3), dtype=np.float64)
    for i in range(count):
        z = rng.standard_normal((3, 3))
        q, r = np.linalg.qr(z)
        d = np.diag(r)
        ph = np.where(d >= 0.0, 1.0, -1.0)
        q = q * ph[None, :]
        if np.linalg.det(q) < 0.0:
            q[:, 0] *= -1.0
        out[i] = q
    return out
