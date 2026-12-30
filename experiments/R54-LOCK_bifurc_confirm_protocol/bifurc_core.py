#!/usr/bin/env python3
"""
bifurc_core.py — R54–R55 Authoritative Exact-Rational, Frozen-Bitmap & Tamper-Checked Core.

Guarantees:
  1. ZERO float rounding in exact policy freezing (`Fraction` + integer cross-multiplication).
  2. Explicit serialization & SHA-256 verification of EVERY H=16 decision bitmap
     (`full_bits` [289], `six_bits` [194,769], `d_bits` [33], `static_bit`, `oracle_bits`).
  3. Direct consumption of frozen bitmaps in blind confirmation (`consume_frozen_policy_entry`) —
     NEVER refits beta, NEVER re-solves policies, structurally immune to R49 Gate-C reversals!
  4. Hard tamper rejection (`TamperVerificationError`) on any 1-bit mutation in bundle metadata,
     bitmaps, expected rates, or saved model weights.
  5. Exact paired object-level statistics: sign-flip permutation p-values (`100,000` draws),
     Holm-Bonferroni FWER adjustment, paired percentile bootstrap (`20,000` draws; 95% & 97.5% CIs),
     exact BSC(eps) 1-bit feedback degradation, and exact-integer-tie Markov HMM simulation.
"""
from __future__ import annotations

import base64
import hashlib
import itertools
import json
import math
import zlib
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq

MASKS: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
    (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
)
M_ARR = np.array(MASKS, dtype=np.int64)

P_ENV_NUM = (
    (11, 1, 1, 3, 1, 3, 3, 9),   # E: P(111) = 9/32
    (9, 3, 3, 1, 3, 1, 1, 11),   # O: P(111) = 11/32
)
P_ENV_FRAC = (
    tuple(Fraction(x, 32) for x in P_ENV_NUM[0]),
    tuple(Fraction(x, 32) for x in P_ENV_NUM[1]),
)
P_ENV_F64 = np.array(P_ENV_NUM, dtype=np.float64) / 32.0

ALOI_TAR_EXPECTED_BYTES = 1_913_379_328
ALOI_TAR_EXPECTED_SHA256 = "4439e76259179587935e7b124b89e83ef703fb4b5d74fe040bd7f097975cc34f"
SLOPE_TOL_FRAC = Fraction(1, 10**12)


class TamperVerificationError(RuntimeError):
    """Raised immediately whenever any frozen bitmap, digest, manifest, or weight fails verification."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def r28_ranked_aloi_ids() -> List[int]:
    """Deterministic R28 SHA-256 permutation over ALOI-VIEW 1..1000."""
    return sorted(range(1, 1001), key=lambda oid: (hashlib.sha256(f"R28-ALOI-v1/{oid:04d}".encode("ascii")).hexdigest(), oid))


def aloi_bifurc_confirm_ids_201_300() -> List[int]:
    """Ranks 201..300 (0-indexed 200:300) of deterministic R28 permutation — ZERO overlap with CALIB(1..100) & CONFIRM(101..200)."""
    return r28_ranked_aloi_ids()[200:300]


EXPECTED_HEAD_WEIGHT_FILES = frozenset({
    "VGGT_DINOv2_L_LearnedAttn_COIL.pt",
    "VGGT_DINOv2_L_QualityGate_COIL.pt",
    "DINOv2_B_LearnedAttn_COIL.pt",
    "DINOv2_B_QualityGate_COIL.pt",
})

EXPECTED_BACKBONE_FILES = frozenset({
    "dinov2_wreg_base/model.safetensors",
    "dinov2_wreg_base/config.json",
    "dinov2_wreg_base/preprocessor_config.json",
    "vggt_1b/model.safetensors",
})


def _is_conditionally_allowed_none(path: str, parent: object, key: Optional[str]) -> bool:
    """Context-aware conditional null validation (closes R49 P0-08 & R54-AUDIT-GO-v2 P1)."""
    if not isinstance(parent, dict):
        # Allow [None, None] inside M2/M3 ci95 ONLY when explicitly checked at dict level below
        return False
    if key == "error":
        return parent.get("status") == "COMPLETED"
    if key == "auth_receipt":
        return parent.get("cohort") == "rehearsal_calib"
    if key == "sr_route":
        rx = str(parent.get("receiver", ""))
        return not rx.endswith("_Frozen_SR")
    if key == "weight_file":
        rx = str(parent.get("receiver", ""))
        return "_Frozen_" in rx
    if key == "d_retention":
        fs = parent.get("full_minus_static")
        return isinstance(fs, (int, float)) and fs <= 1e-12
    if key in ("g2", "g3", "kappa3"):
        u1 = parent.get("u1")
        return isinstance(u1, (int, float)) and u1 <= 1e-12
    if key in ("w_E", "w_O", "w_lo", "w_hi", "width", "w_mid", "w_mid_frac", "K", "oracle_mid_gain"):
        return parent.get("valid") is False
    segs = path.split(".")
    if key == "point" and len(segs) >= 2 and segs[-2] in ("M2_delta_width", "M3_delta_w_mid"):
        return parent.get("observed_roots_valid") is False
    return False


def assert_all_finite_tree(obj: object, path: str = "$", parent: object = None, key: Optional[str] = None) -> None:
    """Reject NaN, Inf, complex nonfinites, object-array nonfinites, and uncontextualized None recursively."""
    if obj is None:
        if not _is_conditionally_allowed_none(path, parent, key):
            raise ValueError(f"Disallowed None at {path}")
        return
    if isinstance(obj, (bool, str, int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Nonfinite float at {path}: {obj!r}")
        return
    if isinstance(obj, (complex, np.complexfloating)):
        if not (math.isfinite(obj.real) and math.isfinite(obj.imag)):
            raise ValueError(f"Nonfinite complex at {path}: {obj!r}")
        return
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for idx, v in np.ndenumerate(obj):
                assert_all_finite_tree(v, f"{path}{list(idx)}", parent=obj, key=None)
        elif np.issubdtype(obj.dtype, np.complexfloating):
            if not (np.all(np.isfinite(obj.real)) and np.all(np.isfinite(obj.imag))):
                raise ValueError(f"Nonfinite complex ndarray at {path}")
        elif np.issubdtype(obj.dtype, np.floating):
            if not np.all(np.isfinite(obj)):
                raise ValueError(f"Nonfinite float ndarray at {path}")
        return
    if isinstance(obj, dict):
        leaf_seg = path.split(".")[-1]
        for k, v in obj.items():
            # Legitimate zero-valid-draw M2/M3 ci95 == [None, None] ONLY inside exact segment M2_delta_width / M3_delta_w_mid!
            if (
                k == "ci95"
                and leaf_seg in ("M2_delta_width", "M3_delta_w_mid")
                and isinstance(v, list)
                and v == [None, None]
                and obj.get("valid_boot_draws") == 0
            ):
                continue
            assert_all_finite_tree(v, f"{path}.{k}", parent=obj, key=k)
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite_tree(v, f"{path}[{i}]", parent=obj, key=None)
        return


def to_exact_fraction(x: Union[Fraction, int, float, np.floating, np.integer, str]) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, str):
        return Fraction(x)
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x), 1)
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Nonfinite value cannot convert to Fraction: {x!r}")
    return Fraction(xf)


def fit_beta_bounded_brentq_cpu(
    scores_2d: np.ndarray,
    labels_1d: np.ndarray,
    b_lo: float = 1e-3,
    b_hi: float = 5000.0,
) -> Tuple[float, str]:
    """Single canonical CPU float64 bounded Brent solver minimizing NLL (DEV-ONLY!)."""
    s = np.asarray(scores_2d, dtype=np.float64)
    y = np.asarray(labels_1d, dtype=np.int64)
    if s.ndim != 2 or y.ndim != 1 or s.shape[0] != y.shape[0] or s.shape[0] == 0:
        raise ValueError("Invalid score/label shapes for brentq")
    if not np.all(np.isfinite(s)):
        raise ValueError("Nonfinite scores in brentq")
    s_true = s[np.arange(s.shape[0]), y]
    s_max = np.max(s, axis=1)

    def grad(beta: float) -> float:
        scaled = beta * (s - s_max[:, None])
        w = np.exp(scaled)
        ws = np.sum(w, axis=1)
        exp_s = np.sum(w * s, axis=1) / ws
        return float(np.mean(exp_s - s_true))

    g_lo = grad(b_lo)
    g_hi = grad(b_hi)
    if not (math.isfinite(g_lo) and math.isfinite(g_hi)):
        raise ValueError("Nonfinite gradient at brentq bounds")
    if g_lo >= 0.0:
        return b_lo, "lower_bound"
    if g_hi <= 0.0:
        return b_hi, "upper_bound"
    beta_star = float(brentq(grad, b_lo, b_hi, xtol=1e-12, rtol=1e-12, maxiter=200))
    return beta_star, "interior"


def eval_logprob_utility_nat(scores_2d: np.ndarray, labels_1d: np.ndarray, beta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per-sample log-likelihood improvement over uniform log(C) in nats + tie-averaged top-1 accuracy."""
    s = np.asarray(scores_2d, dtype=np.float64)
    y = np.asarray(labels_1d, dtype=np.int64)
    if not (np.all(np.isfinite(s)) and math.isfinite(float(beta))):
        raise ValueError("Nonfinite input to eval_logprob_utility_nat")
    n, C = s.shape
    s_max = np.max(s, axis=1)
    scaled = beta * (s - s_max[:, None])
    lse = s_max * beta + np.log(np.sum(np.exp(scaled), axis=1))
    u = beta * s[np.arange(n), y] - lse + math.log(float(C))
    is_top = (s == s_max[:, None])
    n_top = np.sum(is_top, axis=1).astype(np.float64)
    acc = is_top[np.arange(n), y].astype(np.float64) / n_top
    return u, acc


def compute_r28_g2_g3_k3(u8: np.ndarray) -> dict:
    u = np.asarray(u8, dtype=np.float64)
    u1 = float(np.mean([u[1], u[2], u[4]]))
    u2 = float(np.mean([u[3], u[5], u[6]]))
    u3 = float(u[7])
    if u1 <= 1e-12:
        return dict(u1=u1, u2=u2, u3=u3, g2=None, g3=None, kappa3=None)
    g2 = (u2 - u1) / u1
    g3 = (u3 - u2) / u1
    kappa3 = 1.0 - 2.0 * g2 + g3
    return dict(u1=u1, u2=u2, u3=u3, g2=float(g2), g3=float(g3), kappa3=float(kappa3))


def mask_split_indices(plabel: str) -> List[Tuple[int, int]]:
    out = []
    for m in range(8):
        b0, b1, b2 = MASKS[m]
        if plabel == "110":
            mp_m, mb_m = (b0 << 2) | (b1 << 1), b2
        elif plabel == "101":
            mp_m, mb_m = (b0 << 2) | b2, (b1 << 1)
        elif plabel == "011":
            mp_m, mb_m = (b1 << 1) | b2, (b0 << 2)
        else:
            raise ValueError(f"Unknown pair: {plabel}")
        out.append((mp_m, mb_m))
    return out


def pair_aligned_abc_exact(u8: Iterable, plabel: str = "110") -> Tuple[Fraction, Fraction, Fraction]:
    """Return exact (a = u_aux, b = d2_bar, c = d3) for arbitrary u8 with u0 = 0."""
    u = [to_exact_fraction(x) for x in u8]
    if u[0] != 0:
        raise ValueError(f"Expected u[0] == 0, got {u[0]}")
    if plabel == "110":
        mb, s1, s2, mp = 1, 4, 2, 6
    elif plabel == "101":
        mb, s1, s2, mp = 2, 4, 1, 5
    elif plabel == "011":
        mb, s1, s2, mp = 4, 2, 1, 3
    else:
        raise ValueError(f"Unknown pair: {plabel}")
    a = u[mb]
    b = ((u[s1 | mb] - u[s1]) + (u[s2 | mb] - u[s2])) / 2
    c = u[7] - u[mp]
    return a, b, c


def action_diffs_exact_frac(u8: Iterable, w: Union[Fraction, int, float, str], plabel: str = "110") -> Tuple[Fraction, Fraction, Fraction]:
    u_f = [to_exact_fraction(x) for x in u8]
    w_f = to_exact_fraction(w)
    splits = mask_split_indices(plabel)
    f_m = [u_f[m] - (u_f[mp] + w_f * u_f[mb]) for m, (mp, mb) in enumerate(splits)]
    dc_e = sum(P_ENV_FRAC[0][m] * f_m[m] for m in range(8))
    dc_o = sum(P_ENV_FRAC[1][m] * f_m[m] for m in range(8))
    k_val = sum((1 if (3 - sum(MASKS[m])) % 2 == 0 else -1) * f_m[m] for m in range(8))
    return dc_e, dc_o, k_val


def action_diffs_f64(u8: np.ndarray, w: float, plabel: str = "110") -> Tuple[np.ndarray, np.ndarray]:
    u = np.asarray(u8, dtype=np.float64)
    aab = np.zeros_like(u)
    for m, (mp_m, mb_m) in enumerate(mask_split_indices(plabel)):
        aab[..., m] = u[..., mp_m] + w * u[..., mb_m]
    return u - aab, aab


def compute_switching_roots_exact(u8: Iterable, plabel: str = "110") -> dict:
    u_f = [to_exact_fraction(x) for x in u8]
    splits = mask_split_indices(plabel)
    num_e = sum(P_ENV_FRAC[0][m] * (u_f[m] - u_f[mp]) for m, (mp, _) in enumerate(splits))
    num_o = sum(P_ENV_FRAC[1][m] * (u_f[m] - u_f[mp]) for m, (mp, _) in enumerate(splits))
    slp_e = sum(P_ENV_FRAC[0][m] * u_f[mb] for m, (_, mb) in enumerate(splits))
    slp_o = sum(P_ENV_FRAC[1][m] * u_f[mb] for m, (_, mb) in enumerate(splits))
    if slp_e <= SLOPE_TOL_FRAC or slp_o <= SLOPE_TOL_FRAC:
        return dict(
            valid=False, reason="nonpositive_slope",
            w_E=None, w_O=None, w_lo=None, w_hi=None, width=None, w_mid=None,
            w_mid_frac=None, K=None, oracle_mid_gain=None,
        )
    w_e, w_o = num_e / slp_e, num_o / slp_o
    w_lo, w_hi = (w_e, w_o) if w_e <= w_o else (w_o, w_e)
    w_mid = (w_lo + w_hi) / 2
    _, _, k_val = action_diffs_exact_frac(u_f, w_mid, plabel)
    return dict(
        valid=True,
        reason="ok",
        w_E=float(w_e), w_O=float(w_o), w_lo=float(w_lo), w_hi=float(w_hi),
        width=float(w_hi - w_lo), w_mid=float(w_mid),
        w_E_frac=str(w_e), w_O_frac=str(w_o), w_mid_frac=str(w_mid),
        w_mid_exact=w_mid,
        K=float(k_val), K_frac=str(k_val),
        oracle_mid_gain=float(abs(k_val) / 64),
        oracle_mid_gain_frac=str(abs(k_val) / 64),
        nondegenerate_band=bool(k_val != 0),
    )


def exact_off_midpoint_oracle_gain(u8: Iterable, w: Union[Fraction, int, float, str], plabel: str = "110") -> Fraction:
    """Exact theoretical off-midpoint Oracle gain max(0, |K|/64 - (a/4)*|w - w_mid|)."""
    roots = compute_switching_roots_exact(u8, plabel)
    if not roots["valid"]:
        raise ValueError("Invalid switching slope")
    a, b, c = pair_aligned_abc_exact(u8, plabel)
    k_val = a - 2 * b + c
    w_f = to_exact_fraction(w)
    delta = abs(w_f - roots["w_mid_exact"])
    val = abs(k_val) / 64 - (a / 4) * delta
    return val if val > 0 else Fraction(0, 1)


@lru_cache(maxsize=4)
def build_exact_horizon_table(H: int) -> dict:
    """Exact arbitrary-precision integer histogram table for Full, Six, and D=N1-N2."""
    fact = [math.factorial(i) for i in range(H + 1)]
    p0, p1, den = P_ENV_NUM[0], P_ENV_NUM[1], 32 ** H
    fh = fact[H]
    p0_pow = [[p0[k] ** c for c in range(H + 1)] for k in range(8)]
    p1_pow = [[p1[k] ** c for c in range(H + 1)] for k in range(8)]
    full_buckets: Dict[Tuple[int, int], List[int]] = {}
    six_groups: Dict[Tuple[int, ...], List[int]] = {}
    d_groups: Dict[int, List[int]] = {}

    for bars in itertools.combinations(range(H + 7), 7):
        n0 = bars[0]
        n1 = bars[1] - bars[0] - 1
        n2 = bars[2] - bars[1] - 1
        n3 = bars[3] - bars[2] - 1
        n4 = bars[4] - bars[3] - 1
        n5 = bars[5] - bars[4] - 1
        n6 = bars[6] - bars[5] - 1
        n7 = H + 6 - bars[6]
        mult = fh // (fact[n0] * fact[n1] * fact[n2] * fact[n3] * fact[n4] * fact[n5] * fact[n6] * fact[n7])
        we = mult * p0_pow[0][n0] * p0_pow[1][n1] * p0_pow[2][n2] * p0_pow[3][n3] * p0_pow[4][n4] * p0_pow[5][n5] * p0_pow[6][n6] * p0_pow[7][n7]
        wo = mult * p1_pow[0][n0] * p1_pow[1][n1] * p1_pow[2][n2] * p1_pow[3][n3] * p1_pow[4][n4] * p1_pow[5][n5] * p1_pow[6][n6] * p1_pow[7][n7]
        g = math.gcd(we, wo)
        fk = (we // g, wo // g)
        if fk in full_buckets:
            full_buckets[fk][0] += we; full_buckets[fk][1] += wo
        else:
            full_buckets[fk] = [we, wo]
        s6 = (n4 + n5 + n6 + n7, n2 + n3 + n6 + n7, n1 + n3 + n5 + n7, n6 + n7, n5 + n7, n3 + n7)
        if s6 in six_groups:
            six_groups[s6][0] += we; six_groups[s6][1] += wo
        else:
            six_groups[s6] = [we, wo]
        dv = (n1 + n2 + n4) - (n3 + n5 + n6)
        if dv in d_groups:
            d_groups[dv][0] += we; d_groups[dv][1] += wo
        else:
            d_groups[dv] = [we, wo]

    fks, sks, dks = sorted(full_buckets), sorted(six_groups), sorted(d_groups)
    full_we = [full_buckets[k][0] for k in fks]
    full_wo = [full_buckets[k][1] for k in fks]
    six_we = [six_groups[k][0] for k in sks]
    six_wo = [six_groups[k][1] for k in sks]
    d_we = [d_groups[k][0] for k in dks]
    d_wo = [d_groups[k][1] for k in dks]

    tv_full = Fraction(sum(abs(a - b) for a, b in zip(full_we, full_wo)), 2 * den)
    tv_six = Fraction(sum(abs(a - b) for a, b in zip(six_we, six_wo)), 2 * den)
    tv_d = Fraction(sum(abs(a - b) for a, b in zip(d_we, d_wo)), 2 * den)

    return dict(
        H=H, den=den,
        n_full=len(fks), n_six=len(sks), n_d=len(dks),
        full_we=full_we, full_wo=full_wo,
        six_we=six_we, six_wo=six_wo,
        d_we=d_we, d_wo=d_wo,
        tv_full_frac=tv_full, tv_six_frac=tv_six, tv_d_frac=tv_d,
    )


def _encode_bits(bits: Sequence[int]) -> Tuple[str, str]:
    raw = bytes(bits)
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"), sha256_bytes(raw)


def _decode_bits(b64_s: str, expected_len: int, expected_sha256: str, label: str) -> bytes:
    try:
        raw = zlib.decompress(base64.b64decode(b64_s.encode("ascii"), validate=True))
    except Exception as exc:
        raise TamperVerificationError(f"Corrupted compressed bitmap for {label}: {exc}") from exc
    if len(raw) != expected_len:
        raise TamperVerificationError(f"Bitmap length mismatch for {label}: got {len(raw)}, expected {expected_len}")
    if any(b not in (0, 1) for b in raw):
        raise TamperVerificationError(f"Non-binary value inside bitmap for {label}")
    got_sha = sha256_bytes(raw)
    if got_sha != expected_sha256:
        raise TamperVerificationError(f"Bitmap SHA-256 mismatch for {label}: got {got_sha}, expected {expected_sha256}")
    return raw


def rates_from_bitmap(bits: bytes, we_list: Sequence[int], wo_list: Sequence[int], den: int) -> Tuple[Fraction, Fraction]:
    """Compute exact (P(AAA|E), P(AAA|O)) DIRECTLY by consuming the frozen decision bitmap."""
    ae = 0
    ao = 0
    for b, we, wo in zip(bits, we_list, wo_list):
        if b == 1:
            ae += we
            ao += wo
    return Fraction(ae, den), Fraction(ao, den)


def freeze_exact_policy_entry(tbl: dict, u_dev_8: Iterable, w_exact: Union[Fraction, int, float, str], plabel: str = "110") -> dict:
    """
    DEV-ONLY: Compute exact Fraction `(dc_e, dc_o)`, solve exact H=16 decision bitmaps ONCE,
    and serialize compressed bitmaps + SHA-256 digests + exact expected rates!
    """
    w_f = to_exact_fraction(w_exact)
    dce, dco, k_val = action_diffs_exact_frac(u_dev_8, w_f, plabel)
    ce = dce.numerator * dco.denominator
    co = dco.numerator * dce.denominator
    den = tbl["den"]

    def _solve(we_l, wo_l):
        bits = [1 if (we * ce + wo * co >= 0) else 0 for we, wo in zip(we_l, wo_l)]
        b64, digest = _encode_bits(bits)
        re, ro = rates_from_bitmap(bytes(bits), we_l, wo_l, den)
        return b64, digest, (str(re), str(ro)), (float(re), float(ro))

    fb64, fsha, ffrac, frates = _solve(tbl["full_we"], tbl["full_wo"])
    sb64, ssha, sfrac, srates = _solve(tbl["six_we"], tbl["six_wo"])
    db64, dsha, dfrac, drates = _solve(tbl["d_we"], tbl["d_wo"])
    st_bit = 1 if (ce + co >= 0) else 0
    or_bits = [1 if dce >= 0 else 0, 1 if dco >= 0 else 0]

    return dict(
        H=tbl["H"],
        plabel=plabel,
        w_frac=str(w_f),
        w_float=float(w_f),
        dc_e_dev_frac=str(dce),
        dc_o_dev_frac=str(dco),
        K_dev_frac=str(k_val),
        static_bit=st_bit,
        best_static_action=("AAA" if st_bit == 1 else "AAB"),
        oracle_bits=or_bits,
        full_bits_b64=fb64,
        full_sha256=fsha,
        full_frac=list(ffrac),
        full_rates=list(frates),
        six_bits_b64=sb64,
        six_sha256=ssha,
        six_frac=list(sfrac),
        six_rates=list(srates),
        d_bits_b64=db64,
        d_sha256=dsha,
        d_frac=list(dfrac),
        d_rates=list(drates),
    )


def consume_frozen_policy_entry(tbl: dict, entry: dict, manifest_entry: Optional[dict] = None, label: str = "") -> dict:
    """
    BLIND-EVAL CONSUMER: Directly consumes serialized frozen bitmaps (ZERO policy re-solving!).
    Verifies every bitmap length, binary domain, SHA-256, exact rate consistency, and manifest parity.
    Raises `TamperVerificationError` on ANY 1-bit mismatch!
    """
    if entry.get("H") != tbl["H"]:
        raise TamperVerificationError(f"Horizon mismatch for {label}: {entry.get('H')} vs {tbl['H']}")
    den = tbl["den"]

    f_raw = _decode_bits(entry["full_bits_b64"], tbl["n_full"], entry["full_sha256"], f"{label}.full")
    s_raw = _decode_bits(entry["six_bits_b64"], tbl["n_six"], entry["six_sha256"], f"{label}.six")
    d_raw = _decode_bits(entry["d_bits_b64"], tbl["n_d"], entry["d_sha256"], f"{label}.d")

    fe, fo = rates_from_bitmap(f_raw, tbl["full_we"], tbl["full_wo"], den)
    se, so = rates_from_bitmap(s_raw, tbl["six_we"], tbl["six_wo"], den)
    de, do = rates_from_bitmap(d_raw, tbl["d_we"], tbl["d_wo"], den)

    if [str(fe), str(fo)] != list(entry["full_frac"]):
        raise TamperVerificationError(f"Full rate/bitmap tamper detected for {label}")
    if [str(se), str(so)] != list(entry["six_frac"]):
        raise TamperVerificationError(f"Six rate/bitmap tamper detected for {label}")
    if [str(de), str(do)] != list(entry["d_frac"]):
        raise TamperVerificationError(f"D rate/bitmap tamper detected for {label}")

    st_bit = entry.get("static_bit")
    if st_bit not in (0, 1):
        raise TamperVerificationError(f"Invalid static_bit for {label}: {st_bit!r}")
    if entry.get("best_static_action") != ("AAA" if st_bit == 1 else "AAB"):
        raise TamperVerificationError(f"static_bit vs best_static_action mismatch for {label}")

    or_bits = entry.get("oracle_bits")
    if not (isinstance(or_bits, list) and len(or_bits) == 2 and all(x in (0, 1) for x in or_bits)):
        raise TamperVerificationError(f"Invalid oracle_bits for {label}: {or_bits!r}")

    if manifest_entry is not None:
        for k in ("w_frac", "static_bit", "oracle_bits", "full_sha256", "six_sha256", "d_sha256", "full_frac", "six_frac", "d_frac"):
            if entry.get(k) != manifest_entry.get(k):
                raise TamperVerificationError(f"Manifest mismatch on {label}.{k}: bundle={entry.get(k)!r} vs manifest={manifest_entry.get(k)!r}")

    p_bar_full = float((fe + fo) / 2)
    return dict(
        w_float=float(Fraction(entry["w_frac"])),
        w_frac=entry["w_frac"],
        plabel=entry["plabel"],
        full=(float(fe), float(fo)),
        six=(float(se), float(so)),
        d=(float(de), float(do)),
        static=(float(st_bit), float(st_bit)),
        oracle=(float(or_bits[0]), float(or_bits[1])),
        marg_rand=(p_bar_full, p_bar_full),
        aaa=(1.0, 1.0),
        aab=(0.0, 0.0),
        full_sha256=entry["full_sha256"],
        six_sha256=entry["six_sha256"],
        d_sha256=entry["d_sha256"],
        static_bit=st_bit,
    )


def verify_bundle_and_weights(
    bundle_path: Path,
    manifest_path: Path,
    weights_dir: Path,
    prereg_path: Optional[Path] = None,
    amendment_path: Optional[Path] = None,
) -> Tuple[dict, dict]:
    """Full end-to-end cryptographic verification of frozen bundle + public manifest + 4 .pt weights + protocol docs."""
    if not bundle_path.exists():
        raise TamperVerificationError(f"Missing frozen bundle: {bundle_path}")
    if not manifest_path.exists():
        raise TamperVerificationError(f"Missing public manifest: {manifest_path}")

    bundle_bytes = bundle_path.read_bytes()
    bundle_file_sha = sha256_bytes(bundle_bytes)
    try:
        bundle = json.loads(bundle_bytes.decode("utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TamperVerificationError(f"Malformed JSON in frozen bundle or manifest: {exc}") from exc

    if not isinstance(bundle, dict) or not isinstance(manifest, dict):
        raise TamperVerificationError("Bundle and manifest must be JSON objects")

    if bundle_file_sha != manifest.get("bundle_file_sha256"):
        raise TamperVerificationError(
            f"Frozen bundle file SHA-256 mismatch: actual={bundle_file_sha}, manifest={manifest.get('bundle_file_sha256')}"
        )

    payload = bundle.get("payload")
    if not isinstance(payload, dict):
        raise TamperVerificationError("Missing payload dict in frozen bundle")
    content_sha = sha256_bytes(canonical_json_bytes(payload))
    if content_sha != bundle.get("bundle_content_sha256") or content_sha != manifest.get("bundle_content_sha256"):
        raise TamperVerificationError(
            f"Frozen bundle content SHA-256 mismatch: computed={content_sha}, "
            f"bundle={bundle.get('bundle_content_sha256')}, manifest={manifest.get('bundle_content_sha256')}"
        )

    # P0-A: Cross-bind ALL top-level protocol metadata, backbone hashes, and head-weight hashes between bundle & manifest!
    for key in ("beta_cap", "l2_cfg", "seeds", "horizon_H", "pair_label"):
        if payload.get(key) != manifest.get(key):
            raise TamperVerificationError(f"Protocol metadata mismatch on {key}: bundle={payload.get(key)!r} vs manifest={manifest.get(key)!r}")

    bun_heads = payload.get("head_weights_sha256")
    man_heads = manifest.get("head_weights_sha256")
    if not isinstance(bun_heads, dict) or bun_heads != man_heads:
        raise TamperVerificationError("head_weights_sha256 mismatch between authenticated bundle and manifest")
    if set(bun_heads.keys()) != EXPECTED_HEAD_WEIGHT_FILES:
        raise TamperVerificationError(f"Unexpected head weight set: {sorted(bun_heads.keys())}")

    bun_bb = payload.get("backbone_sha256")
    man_bb = manifest.get("backbone_sha256")
    if not isinstance(bun_bb, dict) or bun_bb != man_bb:
        raise TamperVerificationError("backbone_sha256 mismatch between authenticated bundle and manifest")
    if set(bun_bb.keys()) != EXPECTED_BACKBONE_FILES:
        raise TamperVerificationError(f"Unexpected backbone file set: {sorted(bun_bb.keys())}")

    if prereg_path is not None:
        if not prereg_path.exists():
            raise TamperVerificationError(f"Missing preregistration file: {prereg_path}")
        if sha256_file(prereg_path) != manifest.get("preregistration_sha256"):
            raise TamperVerificationError("Preregistration file SHA-256 mismatch against manifest")
    if amendment_path is not None:
        if not amendment_path.exists():
            raise TamperVerificationError(f"Missing amendment file: {amendment_path}")
        if sha256_file(amendment_path) != manifest.get("preregistration_amendment_sha256"):
            raise TamperVerificationError("Preregistration amendment SHA-256 mismatch against manifest")

    # Verify all 4 .pt head checkpoints against authenticated bundle mapping
    for fname, meta in bun_heads.items():
        fp = weights_dir / fname
        if not fp.exists():
            raise TamperVerificationError(f"Missing frozen weight checkpoint: {fp}")
        if fp.stat().st_size != meta["bytes"]:
            raise TamperVerificationError(f"Weight byte length mismatch for {fname}")
        actual_sha = sha256_file(fp)
        if actual_sha != meta["sha256"]:
            raise TamperVerificationError(f"Weight SHA-256 tamper detected for {fname}: actual={actual_sha}, expected={meta['sha256']}")

    # Verify every receiver's betas, weight_file, sr_route & policy entries against manifest
    tbl16 = build_exact_horizon_table(16)
    man_rxs = manifest["receivers"]
    bun_rxs = payload["receivers"]
    if set(bun_rxs.keys()) != set(man_rxs.keys()):
        raise TamperVerificationError("Receiver set mismatch between bundle and manifest")

    consumed = {}
    for rname, b_rx in bun_rxs.items():
        m_rx = man_rxs[rname]
        if b_rx["betas"] != m_rx["betas"] or b_rx["beta_status"] != m_rx["beta_status"]:
            raise TamperVerificationError(f"Beta tamper detected for {rname}")
        if b_rx.get("sr_route") != m_rx.get("sr_route") or b_rx.get("weight_file") != m_rx.get("weight_file"):
            raise TamperVerificationError(f"Receiver binding tamper detected for {rname}")
        if b_rx.get("weight_file") is not None and b_rx["weight_file"] not in bun_heads:
            raise TamperVerificationError(f"Unbound weight_file {b_rx['weight_file']} for {rname}")
        if set(b_rx["policies"].keys()) != set(m_rx["policies"].keys()):
            raise TamperVerificationError(f"Policy weight-key mismatch for {rname}")
        consumed[rname] = dict(
            betas={int(k): float(v) for k, v in b_rx["betas"].items()},
            beta_status=b_rx["beta_status"],
            sr_route=b_rx.get("sr_route"),
            weight_file=b_rx.get("weight_file"),
            dev_w_mid_frac=b_rx["dev_roots"]["w_mid_frac"],
            dev_w_mid_float=float(b_rx["dev_roots"]["w_mid"]),
            policies={},
        )
        for wkey, p_ent in b_rx["policies"].items():
            consumed[rname]["policies"][wkey] = consume_frozen_policy_entry(
                tbl16, p_ent, m_rx["policies"][wkey], label=f"{rname}[{wkey}]"
            )
    return bundle, consumed


def eval_consumed_policy_per_object(u_eval_obj_8: np.ndarray, consumed_pol: dict) -> Dict[str, np.ndarray]:
    """Apply already-verified consumed frozen policy rates to (N_obj, 8) utilities — ZERO refit/re-solve!"""
    f_obj, aab_obj = action_diffs_f64(u_eval_obj_8, consumed_pol["w_float"], consumed_pol["plabel"])
    f_env = f_obj @ P_ENV_F64.T
    aab_env = aab_obj @ P_ENV_F64.T

    out = {}
    for pk in ("full", "six", "d", "static", "oracle", "marg_rand", "aaa", "aab"):
        r_e, r_o = consumed_pol[pk]
        out[pk] = 0.5 * ((aab_env[:, 0] + r_e * f_env[:, 0]) + (aab_env[:, 1] + r_o * f_env[:, 1]))
    return out


def eval_bsc_1bit_decision_rates(rates: Tuple[float, float], eps: float) -> Tuple[float, float]:
    """1-bit action feedback corrupted by BSC(eps): P(rx_act=AAA|env) = (1-eps)*r + eps*(1-r)."""
    r_e, r_o = rates
    return (1.0 - eps) * r_e + eps * (1.0 - r_e), (1.0 - eps) * r_o + eps * (1.0 - r_o)


def simulate_markov_exact_tie_rates(rho_stay: float, H: int = 16, n_steps: int = 200_000, burn_in: int = 5_000, seed: int = 5501) -> dict:
    """
    Exact-integer-tie causal Markov HMM & H-window discrimination (R53 v2 P1-01 fix!).
    Returns realized (P(act=AAA|E), P(act=AAA|O)) for symmetric midpoint threshold (LR >= 1):
      - `causal_hmm`: exact causal Forward filter over binary Markov states
      - `win_full`: exact integer (E=N3-N0, D=N1-N2) sliding window test `11^E+ * 9^E- * 3^D+ >= 9^E+ * 11^E- * 3^D-`
      - `win_d`: exact sliding window `D >= 0`
    """
    rng = np.random.default_rng(seed)
    total = burn_in + n_steps
    states = np.empty(total, dtype=np.int8)
    s = int(rng.integers(0, 2))
    flips = rng.random(total) > rho_stay
    for t in range(total):
        if t > 0 and flips[t]:
            s = 1 - s
        states[t] = s

    cdf_e = np.cumsum(P_ENV_F64[0])
    cdf_o = np.cumsum(P_ENV_F64[1])
    u = rng.random(total)
    masks = np.where(
        states == 0,
        np.searchsorted(cdf_e, u),
        np.searchsorted(cdf_o, u),
    ).clip(0, 7)

    # Exact integer deltas for sliding window
    e_delta = np.where(masks == 7, 1, np.where(masks == 0, -1, 0)).astype(np.int32)
    d_delta = np.where((masks == 1) | (masks == 2) | (masks == 4), 1,
                       np.where((masks == 3) | (masks == 5) | (masks == 6), -1, 0)).astype(np.int32)

    # Exact integer LUT for (E, D) in [-H, H] x [-H, H]
    lut_full = {}
    for ev in range(-H, H + 1):
        for dv in range(-H, H + 1):
            lhs = (11 ** max(ev, 0)) * (9 ** max(-ev, 0)) * (3 ** max(dv, 0))
            rhs = (9 ** max(ev, 0)) * (11 ** max(-ev, 0)) * (3 ** max(-dv, 0))
            # At symmetric midpoint K > 0: dc_O = +K/32, dc_E = -K/32 -> AAA iff P(O|h) >= P(E|h) iff lhs >= rhs
            lut_full[(ev, dv)] = 1 if lhs >= rhs else 0

    pe_arr = P_ENV_F64[0]
    po_arr = P_ENV_F64[1]

    # Causal Forward filter (prior before block t -> predict AAA iff p_O >= 0.5)
    p_o = 0.5
    cnt_e = 0
    cnt_o = 0
    hmm_e = hmm_o = 0
    wf_e = wf_o = 0
    wd_e = wd_o = 0

    # Prefix sums for exact O(1) window
    ps_e = np.concatenate(([0], np.cumsum(e_delta)))
    ps_d = np.concatenate(([0], np.cumsum(d_delta)))

    for t in range(total):
        if t >= burn_in:
            st = int(states[t])
            act_hmm = 1 if p_o >= 0.5 else 0
            # Causal window uses strictly past H blocks [t-H, t)
            ew = int(ps_e[t] - ps_e[t - H])
            dw = int(ps_d[t] - ps_d[t - H])
            act_wf = lut_full[(ew, dw)]
            act_wd = 1 if dw >= 0 else 0
            if st == 0:
                cnt_e += 1
                hmm_e += act_hmm
                wf_e += act_wf
                wd_e += act_wd
            else:
                cnt_o += 1
                hmm_o += act_hmm
                wf_o += act_wf
                wd_o += act_wd

        # Posterior update after observing masks[t], then Markov transition to t+1
        m = int(masks[t])
        num_o = p_o * po_arr[m]
        num_e = (1.0 - p_o) * pe_arr[m]
        post_o = num_o / (num_o + num_e)
        p_o = post_o * rho_stay + (1.0 - post_o) * (1.0 - rho_stay)

    return dict(
        rho_stay=rho_stay,
        n_steps=n_steps,
        cnt_e=cnt_e,
        cnt_o=cnt_o,
        causal_hmm=(hmm_e / cnt_e, hmm_o / cnt_o),
        win_full=(wf_e / cnt_e, wf_o / cnt_o),
        win_d=(wd_e / cnt_e, wd_o / cnt_o),
    )


def build_bootstrap_counts(n_obj: int = 100, n_draws: int = 20_000, seed: int = 20261255) -> np.ndarray:
    """Exact integer bootstrap multiplicity matrix (n_draws, n_obj) — eliminates 1/N binary rounding."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_obj, size=(n_draws, n_obj))
    bc_int = np.zeros((n_draws, n_obj), dtype=np.int64)
    for d in range(n_draws):
        np.add.at(bc_int[d], idx[d], 1)
    return bc_int


def build_bootstrap_weights(n_obj: int = 100, n_draws: int = 20_000, seed: int = 20261255) -> np.ndarray:
    return build_bootstrap_counts(n_obj=n_obj, n_draws=n_draws, seed=seed).astype(np.float64) / float(n_obj)


def exact_bootstrap_quantiles_from_counts(
    bc_int: np.ndarray,
    d: np.ndarray,
    probs: Sequence[Tuple[int, int]] = ((1, 40), (39, 40)),
) -> List[Fraction]:
    """
    P0-C exact binary64-scaled integer bootstrap linear quantiles (ZERO floating-point cancellation!).
    Every float64 entry d[j] converts losslessly to an exact dyadic Fraction with denominator 2^k,
    so multiplying by L = max(denom) yields exact Python integers `d_int`.
    We use float64 pre-screening with a wide safety guard band around each target order statistic
    and evaluate EVERY candidate inside the guard band in exact integer arithmetic!
    """
    n_draws, n_obj = bc_int.shape
    d_arr = np.asarray(d, dtype=np.float64)
    if np.all(d_arr == d_arr[0]):
        c_exact = Fraction(float(d_arr[0]))
        return [c_exact for _ in probs]
    d_fracs = [Fraction(float(x)) for x in d_arr]
    L = 1
    for f in d_fracs:
        if f.denominator > L:
            L = f.denominator
    d_int = [int(f * L) for f in d_fracs]
    denom_total = L * n_obj

    approx = (bc_int @ d_arr) / float(n_obj)
    scale = float(np.max(np.abs(d_arr)))
    # Maximum IEEE-754 dot-product error across n_obj terms is <= n_obj * 2^-52 * scale ~ 2e-14 * scale;
    # 1e-11 * scale gives ~500x safety margin while keeping the exact-integer guard band tiny!
    eps_guard = max(1e-11 * scale, 1e-300)

    results: List[Fraction] = []
    for p_num, p_den in probs:
        # Linear quantile position pos = (p_num / p_den) * (n_draws - 1)
        pos_frac = Fraction(p_num * (n_draws - 1), p_den)
        k_lo = int(math.floor(pos_frac))
        k_hi = int(math.ceil(pos_frac))
        alpha_frac = pos_frac - k_lo

        # Partition approx array at k_lo and k_hi to find approximate thresholds
        part = np.partition(approx, [k_lo, k_hi])
        v_lo_est = float(part[k_lo])
        v_hi_est = float(part[k_hi])

        # Strictly below band, inside band, strictly above band
        below_mask = approx < (v_lo_est - eps_guard)
        above_mask = approx > (v_hi_est + eps_guard)
        band_idx = np.flatnonzero(~(below_mask | above_mask))
        n_below = int(np.sum(below_mask))

        # Exact integer dot product for EVERY draw inside the guard band!
        exact_band = []
        for r_idx in band_idx:
            row = bc_int[r_idx]
            nz = np.flatnonzero(row)
            s_val = 0
            for j in nz:
                s_val += int(row[j]) * d_int[int(j)]
            exact_band.append(s_val)
        exact_band.sort()

        idx_lo_in_band = k_lo - n_below
        idx_hi_in_band = k_hi - n_below
        if not (0 <= idx_lo_in_band <= idx_hi_in_band < len(exact_band)):
            # Fallback: exact integer sort over ALL draws (guaranteed exact even for pathological scales)
            all_exact = []
            for r_idx in range(n_draws):
                row = bc_int[r_idx]
                nz = np.flatnonzero(row)
                s_val = 0
                for j in nz:
                    s_val += int(row[j]) * d_int[int(j)]
                all_exact.append(s_val)
            all_exact.sort()
            q_lo_int = all_exact[k_lo]
            q_hi_int = all_exact[k_hi]
        else:
            q_lo_int = exact_band[idx_lo_in_band]
            q_hi_int = exact_band[idx_hi_in_band]

        q_exact = Fraction(q_lo_int, denom_total) * (1 - alpha_frac) + Fraction(q_hi_int, denom_total) * alpha_frac
        results.append(q_exact)
    return results


def paired_object_inference(
    diff_vec: np.ndarray,
    bw: np.ndarray,
    perm_seed: int = 20261254,
    n_perm: int = 100_000,
    direction: str = "greater",
    bc_int: Optional[np.ndarray] = None,
) -> dict:
    """
    Paired object-level inference (N physical objects) with 100% EXACT integer/rational decision boundaries (P0-C):
      - Exact dyadic-scaled integer mean `pt_exact` (no binary64 rounding before MME adjudication!)
      - Exact dyadic-scaled integer sign-flip permutation exceedances (ZERO `1e-15` float tolerance!)
      - Exact integer-multiplicity bootstrap 95% CI & 97.5% CI (ZERO floating-point cancellation!)
    """
    d = np.asarray(diff_vec, dtype=np.float64)
    if d.ndim != 1 or not np.all(np.isfinite(d)):
        raise ValueError("Invalid diff_vec for paired_object_inference")
    n = len(d)
    d_fracs = [Fraction(float(x)) for x in d]
    L = 1
    for f in d_fracs:
        if f.denominator > L:
            L = f.denominator
    d_int = [int(f * L) for f in d_fracs]
    s_obs_int = sum(d_int)
    abs_obs_int = abs(s_obs_int)
    pt_exact = Fraction(s_obs_int, L * n)
    pt = float(pt_exact)
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)

    if bc_int is None:
        bc_int = np.rint(bw * float(n)).astype(np.int64)
    q025, q975, q0125, q9875 = exact_bootstrap_quantiles_from_counts(
        bc_int, d, probs=((1, 40), (39, 40), (1, 80), (79, 80))
    )
    ci95 = [float(q025), float(q975)]
    ci975 = [float(q0125), float(q9875)]

    # Exact sign-flip permutation using float64 pre-screen + exact integer evaluation on guard band!
    rng = np.random.default_rng(perm_seed)
    ge_1s = 0
    ge_2s = 0
    chunk = 10_000
    f_obs = float(s_obs_int) / float(L)
    abs_f_obs = abs(f_obs)
    scale = float(np.max(np.abs(d))) if n > 0 else 0.0
    eps_guard = max(1e-11 * scale * n, 1e-300) if scale > 0.0 else 0.0
    nz_idx = [j for j, v in enumerate(d_int) if v != 0]

    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(m, n))
        f_sums = signs @ d

        if direction == "greater":
            def_yes = f_sums > (f_obs + eps_guard)
            def_no = f_sums < (f_obs - eps_guard)
        elif direction == "less":
            def_yes = f_sums < (f_obs - eps_guard)
            def_no = f_sums > (f_obs + eps_guard)
        else:
            raise ValueError(f"Unknown direction: {direction}")
        ge_1s += int(np.sum(def_yes))
        band_1s = np.flatnonzero(~(def_yes | def_no))
        for r in band_1s:
            row = signs[r]
            s_perm = sum((d_int[j] if row[j] > 0.0 else -d_int[j]) for j in nz_idx)
            if (direction == "greater" and s_perm >= s_obs_int) or (direction == "less" and s_perm <= s_obs_int):
                ge_1s += 1

        af = np.abs(f_sums)
        def_yes2 = af > (abs_f_obs + eps_guard)
        def_no2 = af < (abs_f_obs - eps_guard)
        ge_2s += int(np.sum(def_yes2))
        band_2s = np.flatnonzero(~(def_yes2 | def_no2))
        for r in band_2s:
            row = signs[r]
            s_perm = sum((d_int[j] if row[j] > 0.0 else -d_int[j]) for j in nz_idx)
            if abs(s_perm) >= abs_obs_int:
                ge_2s += 1

    p_1s_exact = Fraction(1 + ge_1s, n_perm + 1)
    p_2s_exact = Fraction(1 + ge_2s, n_perm + 1)

    return dict(
        n_obj=n,
        mean=pt,
        mean_frac=str(pt_exact),
        sd=sd,
        se=se,
        ci95=ci95,
        ci95_frac=[str(q025), str(q975)],
        ci975=ci975,
        pos_ci95=bool(q025 > 0),
        neg_ci95=bool(q975 < 0),
        p_1s=float(p_1s_exact),
        p_1s_frac=str(p_1s_exact),
        p_2s=float(p_2s_exact),
        p_2s_frac=str(p_2s_exact),
        n_pos_obj=int(np.sum(d > 0.0)),
        n_neg_obj=int(np.sum(d < 0.0)),
        q10_obj=float(np.quantile(d, 0.10)),
        median_obj=float(np.median(d)),
        q90_obj=float(np.quantile(d, 0.90)),
    )


def holm_bonferroni_exact(pvals: Sequence[Union[Fraction, float, str]]) -> List[Fraction]:
    """Exact rational Holm-Bonferroni step-down adjusted p-values (ZERO float rounding)."""
    pf = [p if isinstance(p, Fraction) else (Fraction(p) if isinstance(p, str) else Fraction(float(p))) for p in pvals]
    m = len(pf)
    order = sorted(range(m), key=lambda i: pf[i])
    adj = [Fraction(0, 1)] * m
    running_max = Fraction(0, 1)
    for rank, idx in enumerate(order):
        val = min(Fraction(1, 1), pf[idx] * (m - rank))
        if val > running_max:
            running_max = val
        adj[idx] = running_max
    return adj


def holm_bonferroni(pvals: Sequence[Union[Fraction, float, str]]) -> List[float]:
    return [float(x) for x in holm_bonferroni_exact(pvals)]


def adjudicate_primary_endpoint(
    stat: dict,
    p_holm2_1s: Union[Fraction, float, str],
    mme: Union[Fraction, str, float],
    alpha: Union[Fraction, str, float] = Fraction(1, 20),
) -> str:
    """
    100% Exact-Rational 4-way primary adjudication (closes R54-AUDIT-GO-v2 P0-C C1 & C2):
      - Uses exact rational `mean_frac`, `ci95_frac`, `p_holm2_1s`, `mme`, and `alpha`!
      - Floating-point conversion is restricted purely to display/reporting!
    """
    pt_exact = Fraction(stat["mean_frac"]) if "mean_frac" in stat else Fraction(float(stat["mean"]))
    if "ci95_frac" in stat:
        q_lo = Fraction(stat["ci95_frac"][0])
        q_hi = Fraction(stat["ci95_frac"][1])
    else:
        q_lo = Fraction(float(stat["ci95"][0]))
        q_hi = Fraction(float(stat["ci95"][1]))
    p_exact = p_holm2_1s if isinstance(p_holm2_1s, Fraction) else Fraction(str(p_holm2_1s)) if isinstance(p_holm2_1s, str) else Fraction(float(p_holm2_1s))
    mme_exact = mme if isinstance(mme, Fraction) else Fraction(str(mme))
    alpha_exact = alpha if isinstance(alpha, Fraction) else Fraction(str(alpha))

    pos_ci = (q_lo > 0)
    if p_exact <= alpha_exact and pos_ci and pt_exact >= mme_exact:
        return "CONFIRMED"
    if p_exact <= alpha_exact and pos_ci and 0 < pt_exact < mme_exact:
        return "STATISTICALLY_POSITIVE_BELOW_MME"
    if p_exact > alpha_exact and q_hi < mme_exact:
        return "FALSIFIED_OR_BELOW_MME"
    return "INCONCLUSIVE"
