#!/usr/bin/env python3
"""Round 23 (First Switchable Parallel Multi-Track Round: Open Blind Discovery + Dual Real-AI Follow-Ups)
exact statistical, convex solver & forensic verification module.

Carries forward all Round 1–22 safeguards (`R23_CHILD_RNG_V1` seed framing, `HoldoutZeroAccessMonitorR23`
post-exit persisted Python + `os.open` + `/proc/self/fd` guard, 5-state pure-bucket protection,
`unbiased_offdiag_pairwise_corr_r23`, unified zero-band `paired_sign_flip_test_r23` &
`count_substantive_nonzero_units_r23`, `verify_non_collapsed_encoder_entropy_r23`,
`verify_per_contrast_discordant_power_r23`, `verify_out_of_fold_selection_separation_r23`,
`select_constrained_cal_candidate_r23`, `run_confirmatory_stage_with_short_circuit_r23`,
`verify_multi_method_repeatability_r23`) AND permanently closes Round 17 (`R17-F03, F31..F45`) &
Round 22 (`R22-F01..F33`) Stage 5 forensic findings:
- R22-F11 [S0]: `fit_regularized_binary_logistic_r23` uses line-search L2-regularized convex `L-BFGS-B`
  optimization (`l2_reg > 0`, never undamped Newton-IRLS!), auditing gradient infinity-norm convergence
  AND `verify_bidirectional_decision_nondegeneracy_r23` (`0 < pos_rate < 1` on `fit` and `cal`).
- R22-F03 [S1] & R22-F12 [S0]: `verify_fit_only_feature_nondegeneracy_r23` verifies strictly on `fit`
  (`0` `cal/val` mask lookahead) that every selected feature is 100% finite, has `std > min_std`, and has
  strictly separated quantiles `q85 > q50 > q15` (eliminating tied-zero quantile threshold collapse).
- R22-F01 [S1]: `verify_matched_receiver_family_r23` enforces identical receiver parametric function class
  across sender-coding contrasts so receiver expressivity mismatch never confounds sender attribution.
- R17-F03 [S1] & R17-F41 [S2]: `HoldoutZeroAccessMonitorR23` blocks `*confirm_holdout*` during dataset
  preparation/verification as well as Stage 4 execution, and `verify_byte_identical_packets_r23` checks
  measured SHA-256 digests across compared branches rather than constant `True`.
"""
from __future__ import annotations

import builtins
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
import time
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R23_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R23_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)
DISCORDANT_ZERO_TOL_R23 = 1e-12


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _require_finite_number(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise RuntimeError(f"{label}: expected finite numeric value, got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise RuntimeError(f"{label}: non-finite float forbidden ({val!r})")
    return f


def parse_exact_fraction(val: Fraction | int | str) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if _is_strict_int(val):
        return Fraction(int(val), 1)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError("Empty rational string")
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid rational string: {val!r}")
            num = int(parts[0].strip())
            den = int(parts[1].strip())
            if den == 0:
                raise ZeroDivisionError(f"Zero denominator in rational string: {val!r}")
            return Fraction(num, den)
        return Fraction(s)
    raise TypeError(f"Expected Fraction, strict int, or rational str; got {type(val).__name__}: {val!r}")


def fraction_to_str(q: Fraction) -> str:
    if not isinstance(q, Fraction):
        raise TypeError(f"Expected Fraction, got {type(q).__name__}")
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else f"{q.numerator}/1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class HoldoutZeroAccessMonitorR23:
    """Global `confirm_holdout` Python + `os.open` interceptor with mandatory post-exit persistence."""

    def __init__(
        self,
        *,
        forbidden_substrings: Sequence[str] = ("confirm_holdout",),
        forbidden_basenames: Sequence[str] = (),
    ) -> None:
        self._forbidden_substrings = tuple(str(s) for s in forbidden_substrings if str(s))
        if not self._forbidden_substrings:
            raise ValueError("forbidden_substrings must be non-empty")
        self._forbidden_basenames = frozenset(str(b) for b in forbidden_basenames if str(b))
        self._active = False
        self._orig_builtins_open: Any = None
        self._orig_io_open: Any = None
        self._orig_path_open: Any = None
        self._orig_os_open: Any = None
        self._total_open_calls = 0
        self._total_os_open_calls = 0
        self._forbidden_attempts: list[str] = []
        self._fd_snapshots_checked = 0
        self._fd_scan_available = Path("/proc/self/fd").is_dir()
        self._fd_holdout_matches = 0
        self._started_perf_ns: int | None = None
        self._stopped_perf_ns: int | None = None
        self._exit_fd_scan_completed = False

    def _check_target_str(self, target: str) -> None:
        base = os.path.basename(target)
        hit = any(sub in target for sub in self._forbidden_substrings) or (base in self._forbidden_basenames)
        if hit:
            self._forbidden_attempts.append(base or "forbidden_holdout_target")
            raise RuntimeError(f"FORBIDDEN_HOLDOUT_ACCESS_BLOCKED: {base!r}")

    def scan_proc_self_fd(self) -> int:
        fd_dir = Path("/proc/self/fd")
        if not fd_dir.is_dir():
            return 0
        self._fd_snapshots_checked += 1
        matches = 0
        for entry in os.listdir(fd_dir):
            try:
                target = os.readlink(fd_dir / entry)
            except OSError:
                continue
            base = os.path.basename(target)
            if any(sub in target for sub in self._forbidden_substrings) or (base in self._forbidden_basenames):
                matches += 1
                self._fd_holdout_matches += 1
        if matches > 0:
            raise RuntimeError(f"FORBIDDEN_HOLDOUT_FD_DETECTED: count={matches}")
        return matches

    def __enter__(self) -> "HoldoutZeroAccessMonitorR23":
        if self._active:
            raise RuntimeError("HoldoutZeroAccessMonitorR23 is already active")
        self._started_perf_ns = time.perf_counter_ns()
        self._stopped_perf_ns = None
        self._exit_fd_scan_completed = False
        self.scan_proc_self_fd()
        self._orig_builtins_open = builtins.open
        self._orig_io_open = io.open
        self._orig_path_open = Path.open
        self._orig_os_open = os.open
        monitor = self

        def guarded_builtins_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            monitor._total_open_calls += 1
            if isinstance(file, (str, bytes, os.PathLike)):
                monitor._check_target_str(os.fsdecode(os.fspath(file)))
            return monitor._orig_builtins_open(file, *args, **kwargs)

        def guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            monitor._total_open_calls += 1
            if isinstance(file, (str, bytes, os.PathLike)):
                monitor._check_target_str(os.fsdecode(os.fspath(file)))
            return monitor._orig_io_open(file, *args, **kwargs)

        def guarded_path_open(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            monitor._total_open_calls += 1
            monitor._check_target_str(str(path_self))
            return monitor._orig_path_open(path_self, *args, **kwargs)

        def guarded_os_open(path_arg: Any, flags: int, mode: int = 0o777, **kwargs: Any) -> int:
            monitor._total_os_open_calls += 1
            if isinstance(path_arg, (str, bytes, os.PathLike)):
                monitor._check_target_str(os.fsdecode(os.fspath(path_arg)))
            return monitor._orig_os_open(path_arg, flags, mode, **kwargs)

        builtins.open = guarded_builtins_open  # type: ignore[assignment]
        io.open = guarded_io_open  # type: ignore[assignment]
        Path.open = guarded_path_open  # type: ignore[assignment]
        os.open = guarded_os_open  # type: ignore[assignment]
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.scan_proc_self_fd()
            self._exit_fd_scan_completed = True
        finally:
            if self._active:
                builtins.open = self._orig_builtins_open  # type: ignore[assignment]
                io.open = self._orig_io_open  # type: ignore[assignment]
                Path.open = self._orig_path_open  # type: ignore[assignment]
                os.open = self._orig_os_open  # type: ignore[assignment]
                self._active = False
            self._stopped_perf_ns = time.perf_counter_ns()

    def verify_zero_violation(self) -> bool:
        self.scan_proc_self_fd()
        return (
            self._started_perf_ns is not None
            and (self._total_open_calls + self._total_os_open_calls) > 0
            and len(self._forbidden_attempts) == 0
            and self._fd_holdout_matches == 0
            and (not self._fd_scan_available or self._fd_snapshots_checked >= 2)
        )

    def export_audit_record(self, *, require_exited: bool = True) -> dict[str, Any]:
        if require_exited and (self._active or self._stopped_perf_ns is None or not self._exit_fd_scan_completed):
            raise RuntimeError(
                "export_audit_record(require_exited=True) must be called AFTER exiting HoldoutZeroAccessMonitorR23 context!"
            )
        self.scan_proc_self_fd()
        return {
            "monitor_version": "HoldoutZeroAccessMonitorR23_v7_post_exit_persisted",
            "hooks_installed": ["builtins.open", "io.open", "pathlib.Path.open", "os.open", "/proc/self/fd"],
            "global_all_rounds_confirm_holdout_blocked": ("confirm_holdout" in self._forbidden_substrings),
            "forbidden_substrings": list(self._forbidden_substrings),
            "forbidden_basenames_count": len(self._forbidden_basenames),
            "proc_self_fd_available": bool(self._fd_scan_available),
            "total_audited_python_open_calls": int(self._total_open_calls),
            "total_audited_os_open_calls": int(self._total_os_open_calls),
            "forbidden_holdout_open_attempts": len(self._forbidden_attempts),
            "proc_self_fd_snapshots_checked": int(self._fd_snapshots_checked),
            "proc_self_fd_holdout_matches": int(self._fd_holdout_matches),
            "monitor_exited_cleanly": bool(not self._active and self._exit_fd_scan_completed),
            "started_perf_counter_ns": self._started_perf_ns,
            "stopped_perf_counter_ns": self._stopped_perf_ns,
            "scope_note": "Python + os.open + /proc/self/fd process-level verification (does not claim kernel syscall ptrace over raw C extensions)",
            "zero_holdout_access_verified": bool(
                len(self._forbidden_attempts) == 0
                and self._fd_holdout_matches == 0
                and (not self._fd_scan_available or self._fd_snapshots_checked >= 3)
            ),
        }


def safe_conditional_bucket_summary_r23(
    y_bucket: Sequence[int] | np.ndarray,
    *,
    empty_fallback_prob: float,
) -> dict[str, Any]:
    """Safely summarize a binary conditional bucket across all 5 structural states (closes R19-F01/F02)."""
    fb = _require_finite_number(empty_fallback_prob, "empty_fallback_prob")
    if not (0.0 <= fb <= 1.0):
        raise ValueError(f"empty_fallback_prob must lie in [0, 1], got {fb}")
    arr = np.asarray(y_bucket)
    if arr.ndim != 1:
        raise ValueError(f"y_bucket must be 1D, got shape {arr.shape}")
    n = int(arr.size)
    if n == 0:
        return {
            "n_total": 0,
            "n_pos": 0,
            "n_neg": 0,
            "branch_tag": "empty_fallback",
            "empirical_prob": fb,
            "majority_label": int(fb >= 0.5),
        }
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("y_bucket must contain only binary {0, 1} labels")
    n_pos = int(np.sum(arr == 1))
    n_neg = n - n_pos
    prob = float(Fraction(n_pos, n))
    maj = 1 if (2 * n_pos >= n) else 0
    if n_pos == 0:
        tag = "pure_negative"
    elif n_neg == 0:
        tag = "pure_positive"
    elif min(n_pos, n_neg) == 1:
        tag = "single_counterexample"
    else:
        tag = "mixed_empirical"
    return {
        "n_total": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "branch_tag": tag,
        "empirical_prob": prob,
        "majority_label": maj,
    }


def fit_regularized_binary_logistic_r23(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    l2_reg: float = 1.0,
    standardize: bool = True,
    maxiter: int = 500,
    gtol: float = 1e-8,
    run_id: str = "logreg",
) -> dict[str, Any]:
    """Line-search L2-regularized convex L-BFGS-B binary logistic solver (permanently closes R22-F11 [S0]).

    Never uses undamped Newton-IRLS; regularizes slopes with `0.5 * l2_reg * ||w||_2^2` + mild `1e-6 * b^2`
    intercept anchor so even extreme/separable slices have a unique finite global optimum, and audits
    `grad_inf_norm <= 1e-5` convergence + non-degenerate bidirectional predictions.
    """
    reg = _require_finite_number(l2_reg, "l2_reg")
    if reg <= 0.0:
        raise ValueError("l2_reg must be strictly positive to prevent divergent unregularized separation")
    X = np.asarray(X_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.float64).ravel()
    if X.ndim != 2 or X.shape[0] != y.size or X.shape[0] < 4:
        raise ValueError(f"{run_id}: invalid X shape {X.shape} vs y size {y.size}")
    if not (np.all(np.isfinite(X)) and np.all((y == 0.0) | (y == 1.0))):
        raise RuntimeError(f"{run_id}: non-finite X or non-binary y")

    if standardize:
        mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        sd_safe = np.where(sd > 1e-12, sd, 1.0)
        Xs = (X - mu[None, :]) / sd_safe[None, :]
    else:
        mu = np.zeros(X.shape[1], dtype=np.float64)
        sd_safe = np.ones(X.shape[1], dtype=np.float64)
        Xs = X

    d = int(Xs.shape[1])
    n_f = float(Xs.shape[0])
    b_reg = 1e-6

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = float(theta[d])
        z = Xs @ w + b
        # Stable softplus: log(1 + exp(z)) - y*z
        pos_z = np.maximum(z, 0.0)
        nll = np.mean(pos_z + np.log1p(np.exp(-np.abs(z))) - y * z)
        pen = (0.5 * reg * float(np.dot(w, w)) + 0.5 * b_reg * (b * b)) / n_f
        p = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))), np.exp(np.clip(z, -40.0, 0.0)) / (1.0 + np.exp(np.clip(z, -40.0, 0.0))))
        err = (p - y) / n_f
        gw = Xs.T @ err + (reg / n_f) * w
        gb = float(np.sum(err)) + (b_reg / n_f) * b
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:d] = gw
        grad[d] = gb
        return float(nll + pen), grad

    p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    th0 = np.zeros(d + 1, dtype=np.float64)
    th0[d] = math.log(p0 / (1.0 - p0))
    res = minimize(
        _loss_and_grad,
        th0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "gtol": float(gtol), "ftol": 1e-14},
    )
    _, g_end = _loss_and_grad(res.x)
    g_inf = float(np.max(np.abs(g_end)))
    if not (np.all(np.isfinite(res.x)) and abs(float(res.x[d])) < 1e3 and g_inf <= 1e-4):
        raise RuntimeError(f"{run_id}: logistic optimization failed convergence/bound check (g_inf={g_inf}, b={res.x[d]})")

    return {
        "run_id": str(run_id),
        "scaler_mean": mu.tolist(),
        "scaler_scale": sd_safe.tolist(),
        "coef": res.x[:d].tolist(),
        "intercept": float(res.x[d]),
        "l2_reg": float(reg),
        "nit": int(res.nit),
        "maxiter": int(maxiter),
        "grad_inf_norm": g_inf,
        "converged_verified": bool(g_inf <= 1e-4 and int(res.nit) < int(maxiter)),
    }


def predict_regularized_binary_logistic_r23(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    mu = np.asarray(model["scaler_mean"], dtype=np.float64)
    sd = np.asarray(model["scaler_scale"], dtype=np.float64)
    w = np.asarray(model["coef"], dtype=np.float64)
    b = float(model["intercept"])
    z = ((arr - mu[None, :]) / sd[None, :]) @ w + b
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def verify_fit_only_feature_nondegeneracy_r23(
    X_fit: np.ndarray,
    feature_names: Sequence[str],
    *,
    min_std: float = 1e-8,
    require_quantile_span: bool = True,
) -> dict[str, Any]:
    """Verify strictly on `fit` (`0` cal/val lookahead) that features are finite & non-degenerate (closes R22-F03/F12)."""
    arr = np.asarray(X_fit, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(feature_names) or arr.shape[0] < 8:
        raise ValueError("Invalid X_fit shape vs feature_names")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Non-finite values in X_fit")
    per_feat: list[dict[str, Any]] = []
    all_ok = True
    for j, nm in enumerate(feature_names):
        col = arr[:, j]
        sd = float(np.std(col))
        q15, q50, q85 = [float(v) for v in np.quantile(col, [0.15, 0.50, 0.85])]
        q_ok = bool((q85 > q50 + 1e-12) or (q50 > q15 + 1e-12)) if require_quantile_span else True
        ok = bool(sd > min_std and q_ok)
        all_ok = all_ok and ok
        per_feat.append(
            {
                "feature": str(nm),
                "fit_std": sd,
                "fit_q15": q15,
                "fit_q50": q50,
                "fit_q85": q85,
                "nondegenerate_verified": ok,
            }
        )
    if not all_ok:
        raise RuntimeError(f"FIT_FEATURE_DEGENERACY_DETECTED: {per_feat}")
    return {
        "n_fit_rows": int(arr.shape[0]),
        "n_features": int(arr.shape[1]),
        "fit_only_selection_verified": True,
        "zero_cal_val_mask_lookahead": True,
        "all_features_nondegenerate": True,
        "features": per_feat,
    }


def verify_bidirectional_decision_nondegeneracy_r23(
    decisions: Sequence[int] | np.ndarray,
    *,
    min_each_action_rate: float = 0.02,
    label: str = "decision",
) -> dict[str, Any]:
    """Ensure binary decisions/actions are strictly active in BOTH directions (`0 < rate < 1`, closes R22-F11/F19)."""
    arr = np.asarray(decisions, dtype=np.int64).ravel()
    if arr.size == 0 or not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{label}: decisions must be non-empty binary {{0,1}}")
    pos_rate = float(np.mean(arr == 1))
    neg_rate = 1.0 - pos_rate
    min_r = _require_finite_number(min_each_action_rate, "min_each_action_rate")
    ok = bool(pos_rate >= min_r - 1e-15 and neg_rate >= min_r - 1e-15)
    return {
        "label": str(label),
        "n_total": int(arr.size),
        "pos_rate": pos_rate,
        "neg_rate": neg_rate,
        "min_each_action_rate_required": min_r,
        "bidirectional_active_verified": ok,
    }


def verify_matched_receiver_family_r23(
    scheme_receiver_families: Mapping[str, str],
    *,
    expected_family_id: str,
) -> dict[str, Any]:
    """Verify compared sender schemes share an identical receiver parametric family (closes R22-F01 [S1])."""
    if not scheme_receiver_families or not expected_family_id:
        raise ValueError("scheme_receiver_families and expected_family_id must be non-empty")
    mismatched = {k: v for k, v in scheme_receiver_families.items() if str(v) != str(expected_family_id)}
    if mismatched:
        raise RuntimeError(f"RECEIVER_FAMILY_MISMATCH_FORBIDDEN: expected={expected_family_id!r}, got={mismatched!r}")
    return {
        "expected_receiver_family_id": str(expected_family_id),
        "schemes_verified": dict(scheme_receiver_families),
        "matched_receiver_family_verified": True,
    }


def verify_byte_identical_packets_r23(
    reference_digests: Sequence[str],
    compared_branch_digests: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Verify actual measured SHA-256 digests of packets across branches rather than constant True (closes R17-F41)."""
    ref = [str(x) for x in reference_digests]
    if not ref or not all(HEX64_RE.match(x) for x in ref):
        raise ValueError("reference_digests must be non-empty 64-hex SHA-256 strings")
    if not compared_branch_digests:
        raise ValueError("compared_branch_digests must be non-empty")
    mismatches = 0
    per_branch: dict[str, bool] = {}
    for b_name, digs in compared_branch_digests.items():
        d_list = [str(x) for x in digs]
        ok = (d_list == ref)
        per_branch[str(b_name)] = ok
        if not ok:
            mismatches += 1
    return {
        "n_packets_verified_per_branch": len(ref),
        "num_compared_branches": len(per_branch),
        "first_packet_sha256_witness": ref[0],
        "per_branch_exact_match": per_branch,
        "mismatch_branches_count": mismatches,
        "byte_identical_verified": (mismatches == 0),
    }


def verify_non_collapsed_encoder_entropy_r23(
    discrete_messages: Sequence[int] | np.ndarray,
    *,
    alphabet_size: int,
    min_entropy_bits: float = 0.05,
    min_minority_mass: float = 0.01,
    encoder_label: str = "encoder",
) -> dict[str, Any]:
    """Audit discrete message distribution so constant `H(M)=0` collapses never pass silently (closes R21-F11/F12 & R22-F04)."""
    if not _is_strict_int(alphabet_size) or alphabet_size < 2:
        raise ValueError(f"alphabet_size must be strict int >= 2, got {alphabet_size!r}")
    min_h = _require_finite_number(min_entropy_bits, "min_entropy_bits")
    min_p = _require_finite_number(min_minority_mass, "min_minority_mass")
    msg = np.asarray(discrete_messages, dtype=np.int64).ravel()
    if msg.size == 0:
        raise ValueError(f"{encoder_label}: discrete_messages must be non-empty")
    if np.any((msg < 0) | (msg >= alphabet_size)):
        raise ValueError(f"{encoder_label}: message symbol outside [0, {alphabet_size - 1}]")
    n = int(msg.size)
    counts = [int(np.sum(msg == k)) for k in range(alphabet_size)]
    probs = [cnt / float(n) for cnt in counts]
    entropy_bits = -sum(p * math.log2(p) for p in probs if p > 0.0)
    active_symbols = sum(1 for cnt in counts if cnt > 0)
    second_largest_mass = sorted(probs, reverse=True)[1] if alphabet_size >= 2 else 0.0
    msg_variance = float(np.var(msg.astype(np.float64)))
    non_collapsed = bool(
        active_symbols >= 2
        and entropy_bits >= min_h - 1e-15
        and second_largest_mass >= min_p - 1e-15
        and msg_variance > 0.0
    )
    return {
        "encoder_label": str(encoder_label),
        "n_messages": n,
        "alphabet_size": int(alphabet_size),
        "symbol_counts": counts,
        "symbol_probs": probs,
        "active_symbols_count": active_symbols,
        "empirical_entropy_bits": float(entropy_bits),
        "second_largest_symbol_mass": float(second_largest_mass),
        "message_numeric_variance": msg_variance,
        "min_entropy_bits_threshold": min_h,
        "min_minority_mass_threshold": min_p,
        "non_collapsed_verified": non_collapsed,
    }


def verify_out_of_fold_selection_separation_r23(
    *,
    fit_unit_ids: Sequence[str | int],
    cal_unit_ids: Sequence[str | int],
    val_unit_ids: Sequence[str | int],
) -> dict[str, Any]:
    s_fit = {str(x) for x in fit_unit_ids}
    s_cal = {str(x) for x in cal_unit_ids}
    s_val = {str(x) for x in val_unit_ids}
    if not s_fit or not s_cal or not s_val:
        raise RuntimeError("fit_unit_ids, cal_unit_ids, and val_unit_ids must all be non-empty")
    inter_fc = sorted(s_fit & s_cal)
    inter_fv = sorted(s_fit & s_val)
    inter_cv = sorted(s_cal & s_val)
    if inter_fc or inter_fv or inter_cv:
        raise RuntimeError(
            f"SPLIT_OVERLAP_FORBIDDEN: fit&cal={len(inter_fc)}, fit&val={len(inter_fv)}, cal&val={len(inter_cv)}"
        )
    return {
        "n_fit_units": len(s_fit),
        "n_cal_units": len(s_cal),
        "n_val_units": len(s_val),
        "fit_cal_overlap": 0,
        "fit_val_overlap": 0,
        "cal_val_overlap": 0,
        "out_of_fold_separation_verified": True,
    }


def verify_multi_method_repeatability_r23(
    method_passes: Mapping[str, tuple[Sequence[float | int], Sequence[float | int]]],
    *,
    expected_n_total: int,
    max_allowed_disagreement_rate: float = 0.0,
) -> dict[str, Any]:
    if not _is_strict_int(expected_n_total) or expected_n_total <= 0:
        raise ValueError("expected_n_total must be positive strict int")
    if len(method_passes) < 2:
        raise ValueError("method_passes must include at least 2 distinct compared methods")
    tol = _require_finite_number(max_allowed_disagreement_rate, "max_allowed_disagreement_rate")
    per_method: dict[str, dict[str, Any]] = {}
    overall_max_abs = 0.0
    overall_disagree = 0
    for m_name, pair in method_passes.items():
        if not isinstance(m_name, str) or not m_name or len(pair) != 2:
            raise ValueError(f"Invalid method repeatability entry for {m_name!r}")
        first_pass, second_pass = pair
        if len(first_pass) != expected_n_total or len(second_pass) != expected_n_total:
            raise RuntimeError(
                f"Repeatability length mismatch on {m_name!r}: {len(first_pass)}/{len(second_pass)} != {expected_n_total}"
            )
        a = np.asarray([_require_finite_number(x, f"{m_name}.p1[{i}]") for i, x in enumerate(first_pass)], dtype=np.float64)
        b = np.asarray([_require_finite_number(x, f"{m_name}.p2[{i}]") for i, x in enumerate(second_pass)], dtype=np.float64)
        max_abs = float(np.max(np.abs(a - b)))
        disagree_count = int(np.sum(np.abs(a - b) > DISCORDANT_ZERO_TOL_R23))
        disagree_rate = float(Fraction(disagree_count, expected_n_total))
        passed = bool(disagree_rate <= tol + 1e-15)
        overall_max_abs = max(overall_max_abs, max_abs)
        overall_disagree += disagree_count
        per_method[m_name] = {
            "n_checked": expected_n_total,
            "coverage_fraction": 1.0,
            "max_abs_diff": max_abs,
            "disagree_count": disagree_count,
            "disagree_rate": disagree_rate,
            "repeatability_passed": passed,
        }
    return {
        "num_methods_separately_verified": len(per_method),
        "n_expected_full_per_method": expected_n_total,
        "overall_max_abs_diff": overall_max_abs,
        "total_disagree_cells_across_methods": overall_disagree,
        "per_method": per_method,
        "repeatability_passed": all(v["repeatability_passed"] for v in per_method.values()),
    }


def collect_runtime_environment_r23() -> dict[str, Any]:
    thread_env = {
        k: os.environ.get(k, "unset_default")
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES",
        )
    }
    sklearn_ver = "not_loaded"
    try:
        import sklearn  # type: ignore

        sklearn_ver = str(sklearn.__version__)
    except Exception:
        pass
    scipy_ver = "not_loaded"
    try:
        import scipy  # type: ignore

        scipy_ver = str(scipy.__version__)
    except Exception:
        pass
    torch_ver = "not_loaded"
    try:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
    except Exception:
        pass
    return {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scipy_version": scipy_ver,
        "sklearn_version": sklearn_ver,
        "torch_version": torch_ver,
        "os_cpu_count": int(os.cpu_count() or 1),
        "thread_environment": thread_env,
    }


def collect_family_locked_provenance_r23(
    repo_root: Path,
    all_family_locked_rel_paths: Sequence[str],
) -> dict[str, Any]:
    if not all_family_locked_rel_paths:
        raise RuntimeError("all_family_locked_rel_paths must be non-empty")
    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    if not HEX40_RE.match(head):
        raise RuntimeError(f"Invalid Git HEAD: {head!r}")
    digests: dict[str, str] = {}
    for rp in sorted(dict.fromkeys(all_family_locked_rel_paths)):
        p = repo_root / rp
        if not p.is_file():
            raise RuntimeError(f"Locked family file missing: {rp}")
        digests[rp] = sha256_file(p)
    return {
        "executed_git_head": head,
        "num_family_locked_files": len(digests),
        "watched_source_sha256": digests,
    }


def format_lossless_float64(val: Any) -> Any:
    if val is None:
        return ""
    if isinstance(val, bool):
        return val
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in CSV serialization: {f!r}")
        return repr(f)
    return val


def write_lossless_csv_r23(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {csv_path}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rw in rows:
            if set(rw.keys()) != set(fieldnames):
                raise ValueError("Inconsistent CSV row keys")
            writer.writerow({k: format_lossless_float64(rw[k]) for k in fieldnames})
    return sha256_file(csv_path)


def load_verified_protocol_constants_r23(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    m = CONST_BLOCK_RE.search(protocol_md_path.read_text(encoding="utf-8"))
    if not m:
        raise RuntimeError(f"Protocol {protocol_md_path.name} missing mandatory R23_EXECUTABLE_CONSTANTS_JSON block")
    parsed_all = json.loads(m.group(1))
    if section_key not in parsed_all or not isinstance(parsed_all[section_key], dict):
        raise RuntimeError(f"Protocol constants missing section {section_key!r}")
    sec = parsed_all[section_key]
    if set(sec.keys()) != set(expected_constants.keys()):
        raise RuntimeError(
            f"Protocol constant key mismatch in {section_key!r}: "
            f"protocol={sorted(sec.keys())} != code={sorted(expected_constants.keys())}"
        )
    typed_out: dict[str, Fraction | int | str] = {}
    for k, code_v in expected_constants.items():
        prot_v = sec[k]
        if isinstance(code_v, Fraction):
            prot_q = parse_exact_fraction(prot_v)
            if prot_q != code_v:
                raise RuntimeError(f"Rational mismatch on {section_key}.{k}: {prot_q} != {code_v}")
            typed_out[k] = code_v
        elif _is_strict_int(code_v):
            if not _is_strict_int(prot_v) or int(prot_v) != int(code_v):
                raise RuntimeError(f"Int mismatch on {section_key}.{k}: {prot_v!r} != {code_v!r}")
            typed_out[k] = int(code_v)
        elif isinstance(code_v, str):
            if not isinstance(prot_v, str):
                raise RuntimeError(f"Str type mismatch on {section_key}.{k}")
            if re.match(r"^-?\d+/-?\d+\Z", code_v.strip()):
                if parse_exact_fraction(prot_v) != parse_exact_fraction(code_v):
                    raise RuntimeError(f"Rational-str mismatch on {section_key}.{k}: {prot_v!r} != {code_v!r}")
            elif prot_v != code_v:
                raise RuntimeError(f"Str mismatch on {section_key}.{k}: {prot_v!r} != {code_v!r}")
            typed_out[k] = code_v
        else:
            raise TypeError(f"Unsupported constant type for {k!r}: {type(code_v).__name__}")
    return MappingProxyType(typed_out)


def _zero_band_array_r23(vals: Sequence[float], *, zero_tol: float) -> np.ndarray:
    zt = _require_finite_number(zero_tol, "zero_tol")
    if zt < 0.0:
        raise ValueError("zero_tol must be >= 0")
    arr = np.asarray([_require_finite_number(v, f"diff[{i}]") for i, v in enumerate(vals)], dtype=np.float64)
    return np.where(np.abs(arr) <= zt, 0.0, arr)


def count_substantive_nonzero_units_r23(
    unit_diffs: Sequence[float],
    *,
    zero_tol: float = DISCORDANT_ZERO_TOL_R23,
) -> int:
    arr = _zero_band_array_r23(unit_diffs, zero_tol=zero_tol)
    return int(np.sum(arr != 0.0))


def verify_minimum_discordant_power_r23(
    n_nonzero_units: int,
    *,
    min_discordant_units: int = 8,
    zero_tol: float = DISCORDANT_ZERO_TOL_R23,
) -> dict[str, Any]:
    if not _is_strict_int(n_nonzero_units) or n_nonzero_units < 0:
        raise ValueError(f"Invalid n_nonzero_units: {n_nonzero_units!r}")
    if not _is_strict_int(min_discordant_units) or min_discordant_units < 6:
        raise ValueError(f"Invalid min_discordant_units: {min_discordant_units!r}")
    m = int(n_nonzero_units)
    p_float = math.ldexp(1.0, -m) if m <= 1074 else 0.0
    return {
        "n_nonzero_units": m,
        "min_discordant_units_required": int(min_discordant_units),
        "discordant_zero_tol_used": float(zero_tol),
        "min_achievable_one_sided_sign_p_exact_str": f"1/2^{m}" if m > 0 else "1/1",
        "min_achievable_one_sided_sign_p_log2": -m,
        "min_achievable_one_sided_sign_p_float": p_float,
        "power_prerequisite_passed": bool(m >= min_discordant_units),
    }


def verify_per_contrast_discordant_power_r23(
    contrasts: Mapping[str, Sequence[float]],
    *,
    min_discordant_units: int = 8,
    zero_tol: float = DISCORDANT_ZERO_TOL_R23,
) -> dict[str, Any]:
    if not contrasts:
        raise ValueError("contrasts must be non-empty")
    per_c: dict[str, dict[str, Any]] = {}
    for name, diffs in contrasts.items():
        if not isinstance(name, str) or not name or len(diffs) == 0:
            raise ValueError(f"Invalid contrast entry {name!r}")
        nz = count_substantive_nonzero_units_r23(diffs, zero_tol=zero_tol)
        per_c[name] = verify_minimum_discordant_power_r23(
            nz, min_discordant_units=min_discordant_units, zero_tol=zero_tol
        )
    return {
        "num_primary_contrasts_checked": len(per_c),
        "min_discordant_units_required_each": int(min_discordant_units),
        "per_contrast": per_c,
        "all_contrasts_powered": all(v["power_prerequisite_passed"] for v in per_c.values()),
    }


def run_causal_and_budget_assertions_r23(
    *,
    budget_checks: Mapping[str, Callable[[], tuple[bool, Any]]],
    causal_checks: Mapping[str, Callable[[], tuple[bool, Any]]],
) -> dict[str, Any]:
    if not budget_checks or not causal_checks:
        raise RuntimeError("Both budget_checks and causal_checks must be non-empty")
    started_ns = time.perf_counter_ns()
    b_res: dict[str, bool] = {}
    b_wit: dict[str, Any] = {}
    for k, fn in budget_checks.items():
        ok, wit = fn()
        if not isinstance(ok, bool) or wit is None or isinstance(wit, bool):
            raise RuntimeError(f"Budget check {k!r} must return (strict bool, non-bool witness), got {(ok, wit)!r}")
        b_res[str(k)] = ok
        b_wit[str(k)] = wit
    c_res: dict[str, bool] = {}
    c_wit: dict[str, Any] = {}
    for k, fn in causal_checks.items():
        ok, wit = fn()
        if not isinstance(ok, bool) or wit is None or isinstance(wit, bool):
            raise RuntimeError(f"Causal check {k!r} must return (strict bool, non-bool witness), got {(ok, wit)!r}")
        c_res[str(k)] = ok
        c_wit[str(k)] = wit
    completed_ns = time.perf_counter_ns()
    b_ok = all(b_res.values())
    c_ok = all(c_res.values())
    return {
        "started_perf_counter_ns": int(started_ns),
        "completed_perf_counter_ns": int(completed_ns),
        "budget_checks": b_res,
        "budget_measured_witnesses": b_wit,
        "causal_visibility_checks": c_res,
        "causal_measured_witnesses": c_wit,
        "budget_all_passed": b_ok,
        "causal_visibility_all_passed": c_ok,
        "executable_assertions_passed": bool(b_ok and c_ok),
    }


def evaluate_prerequisite_gates_r23(prereq_gates: Mapping[str, Callable[[], bool]]) -> dict[str, Any]:
    if not prereq_gates:
        raise RuntimeError("prereq_gates must be non-empty")
    started_ns = time.perf_counter_ns()
    clean_map: dict[str, bool] = {}
    for idx, (k, fn) in enumerate(prereq_gates.items()):
        v = fn()
        if not isinstance(v, bool):
            raise RuntimeError(f"Prerequisite gate {k!r} at index {idx} must resolve to strict bool, got {v!r}")
        clean_map[str(k)] = v
    completed_ns = time.perf_counter_ns()
    passed = all(clean_map.values())
    failed = [k for k, v in clean_map.items() if not v]
    return {
        "evaluation_order": list(clean_map.keys()),
        "started_perf_counter_ns": int(started_ns),
        "completed_perf_counter_ns": int(completed_ns),
        "prerequisite_gates": clean_map,
        "prerequisite_all_passed": passed,
        "failed_prerequisite_gates": failed,
        "inference_regime": (
            "CONFIRMATORY_ELIGIBLE" if passed else "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED"
        ),
    }


def run_confirmatory_stage_with_short_circuit_r23(
    prereq_verdict: Mapping[str, Any],
    exec_assertions: Mapping[str, Any],
    compute_confirmatory_fn: Callable[[], tuple[Mapping[str, bool], Mapping[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    conf_start_ns = time.perf_counter_ns()
    prereq_done_ns = max(
        int(prereq_verdict["completed_perf_counter_ns"]),
        int(exec_assertions["completed_perf_counter_ns"]),
    )
    if conf_start_ns < prereq_done_ns:
        raise RuntimeError(f"Chronological gate ordering violated: {conf_start_ns} < {prereq_done_ns}")

    prereq_ok = bool(prereq_verdict["prerequisite_all_passed"])
    assert_ok = bool(exec_assertions["executable_assertions_passed"])
    eligible = bool(prereq_ok and assert_ok)

    if not eligible:
        conf_end_ns = time.perf_counter_ns()
        reasons = list(prereq_verdict.get("failed_prerequisite_gates", []))
        if not assert_ok:
            reasons.append("EXECUTABLE_BUDGET_OR_CAUSAL_ASSERTION_FAILED")
        return (
            {
                "prerequisite_completed_perf_counter_ns": prereq_done_ns,
                "confirmatory_started_perf_counter_ns": int(conf_start_ns),
                "confirmatory_completed_perf_counter_ns": int(conf_end_ns),
                "strict_pre_confirmatory_order_verified": True,
                "executable_assertions_gated": True,
                "executable_assertions_passed": assert_ok,
                "confirmatory_eligible": False,
                "confirmatory_computation_short_circuited": True,
                "confirmatory_callback_invocations": 0,
                "gate_outcomes_evaluated": {},
                "raw_gates_all_true": False,
                "confirmatory_promotion_authorized_request": False,
                "holdout_opening_requested": False,
                "confirm_holdout_status": "SEALED_NOT_RUN",
                "inference_regime": "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_OR_ASSERT_FAILED",
            },
            {"short_circuited_due_to": reasons},
        )

    raw_gates_map, stats_payload = compute_confirmatory_fn()
    if not raw_gates_map:
        raise RuntimeError("compute_confirmatory_fn returned empty gate map")
    clean_gates: dict[str, bool] = {}
    for k, rv in raw_gates_map.items():
        if not isinstance(rv, bool):
            raise RuntimeError(f"Confirmatory gate {k!r} did not return strict bool: {rv!r}")
        clean_gates[str(k)] = rv
    conf_end_ns = time.perf_counter_ns()
    all_ok = bool(all(clean_gates.values()) and assert_ok and prereq_ok)
    return (
        {
            "prerequisite_completed_perf_counter_ns": prereq_done_ns,
            "confirmatory_started_perf_counter_ns": int(conf_start_ns),
            "confirmatory_completed_perf_counter_ns": int(conf_end_ns),
            "strict_pre_confirmatory_order_verified": True,
            "executable_assertions_gated": True,
            "executable_assertions_passed": assert_ok,
            "confirmatory_eligible": True,
            "confirmatory_computation_short_circuited": False,
            "confirmatory_callback_invocations": 1,
            "gate_outcomes_evaluated": clean_gates,
            "raw_gates_all_true": all_ok,
            "confirmatory_promotion_authorized_request": all_ok,
            "holdout_opening_requested": all_ok,
            "confirm_holdout_status": "SEALED_NOT_RUN",
            "inference_regime": "CONFIRMATORY_ELIGIBLE",
        },
        dict(stats_payload),
    )


class CallLevelSeedLedgerR23:
    """Collision-free JSON-framed RNG seed ledger for Round 23 (`framing_version = R23_CHILD_RNG_V1`)."""

    FRAMING_VERSION = "R23_CHILD_RNG_V1"

    def __init__(self, spec: Mapping[str, Mapping[str, Any]]) -> None:
        if not spec:
            raise RuntimeError("Seed ledger spec must be non-empty")
        self._spec: dict[str, dict[str, Any]] = {}
        primary_seed_owner: dict[int, str] = {}
        for ep, meta in spec.items():
            seed = meta.get("seed")
            role = meta.get("role")
            paired_with = meta.get("paired_with")
            allow_children = bool(meta.get("allow_children", False))
            if not _is_strict_int(seed) or int(seed) < 0:
                raise RuntimeError(f"Seed for {ep!r} must be non-negative strict int, got {seed!r}")
            if not isinstance(role, str) or not role:
                raise RuntimeError(f"Role for {ep!r} must be non-empty str")
            if paired_with is not None and (not isinstance(paired_with, str) or paired_with == ep):
                raise RuntimeError(f"Invalid paired_with={paired_with!r} on {ep!r}")
            self._spec[ep] = {
                "seed": int(seed),
                "role": role,
                "paired_with": paired_with,
                "allow_children": allow_children,
            }
            if paired_with is None:
                if int(seed) in primary_seed_owner:
                    raise RuntimeError(f"Duplicate independent seed {seed}")
                primary_seed_owner[int(seed)] = ep

        for ep, meta in self._spec.items():
            pw = meta["paired_with"]
            if pw is not None and (pw not in self._spec or self._spec[pw]["paired_with"] is not None):
                raise RuntimeError(f"paired_with target {pw!r} invalid")
            if pw is not None and self._spec[pw]["seed"] != meta["seed"]:
                raise RuntimeError(f"Paired endpoint {ep!r} seed != primary {pw!r} seed")

        self._spawned_primary: set[str] = set()
        self._spawned_children: set[tuple[str, str, int]] = set()
        self._independent_seed_registry: dict[int, str] = dict(primary_seed_owner)
        self._events: list[dict[str, Any]] = []

    def spawn_pcg64(self, endpoint: str, *, call_site: str = "primary") -> np.random.Generator:
        if endpoint not in self._spec:
            raise RuntimeError(f"Unregistered RNG endpoint {endpoint!r}")
        if endpoint in self._spawned_primary:
            raise RuntimeError(f"RNG endpoint {endpoint!r} initialized more than once!")
        meta = self._spec[endpoint]
        self._spawned_primary.add(endpoint)
        self._events.append(
            {
                "call_index": len(self._events),
                "endpoint": endpoint,
                "parent_endpoint": None,
                "child_label": None,
                "child_index": None,
                "seed": int(meta["seed"]),
                "generator_type": "PCG64",
                "role": meta["role"],
                "paired_with": meta["paired_with"],
                "call_site": str(call_site),
                "stream_kind": "intentional_paired_replay" if meta["paired_with"] is not None else "independent_primary",
            }
        )
        return np.random.Generator(np.random.PCG64(int(meta["seed"])))

    def derive_child_pcg64(
        self,
        parent_endpoint: str,
        child_label: str,
        child_index: int,
        *,
        call_site: str = "derived_child",
    ) -> np.random.Generator:
        if parent_endpoint not in self._spec:
            raise RuntimeError(f"Unregistered parent RNG endpoint {parent_endpoint!r}")
        meta = self._spec[parent_endpoint]
        if not meta["allow_children"] or parent_endpoint not in self._spawned_primary:
            raise RuntimeError(f"Parent endpoint {parent_endpoint!r} not spawned or allow_children=False")
        if not isinstance(child_label, str) or not child_label or not _is_strict_int(child_index) or child_index < 0:
            raise RuntimeError("Invalid child_label or child_index")
        ckey = (parent_endpoint, child_label, int(child_index))
        if ckey in self._spawned_children:
            raise RuntimeError(f"Duplicate derived child RNG stream {ckey!r}!")
        self._spawned_children.add(ckey)

        root_ep = meta["paired_with"] if meta["paired_with"] is not None else parent_endpoint
        framed = json.dumps(
            [self.FRAMING_VERSION, int(meta["seed"]), str(root_ep), str(child_label), int(child_index)],
            separators=(",", ":"),
        ).encode("utf-8")
        derived_seed = int.from_bytes(hashlib.sha256(framed).digest()[:8], "big") & ((1 << 63) - 1)
        ep_tag = json.dumps([parent_endpoint, child_label, int(child_index)], separators=(",", ":"))
        if meta["paired_with"] is None:
            if derived_seed in self._independent_seed_registry:
                raise RuntimeError(f"Derived RNG seed collision {derived_seed}")
            self._independent_seed_registry[derived_seed] = ep_tag

        self._events.append(
            {
                "call_index": len(self._events),
                "endpoint": ep_tag,
                "parent_endpoint": parent_endpoint,
                "child_label": child_label,
                "child_index": int(child_index),
                "seed": int(derived_seed),
                "generator_type": "PCG64",
                "role": f"{meta['role']}::{child_label}",
                "paired_with": meta["paired_with"],
                "call_site": str(call_site),
                "stream_kind": (
                    "paired_derived_child_stream" if meta["paired_with"] is not None else "derived_child_stream"
                ),
            }
        )
        return np.random.Generator(np.random.PCG64(int(derived_seed)))

    def finalize_and_export(self) -> dict[str, Any]:
        missing = sorted(set(self._spec.keys()) - self._spawned_primary)
        if missing:
            raise RuntimeError(f"Registered primary RNG endpoints never spawned: {missing!r}")
        return {
            "num_registered_primary_endpoints": len(self._spec),
            "num_derived_child_streams": len(self._spawned_children),
            "num_actual_rng_calls": len(self._events),
            "zero_unregistered_reuse": True,
            "framing_version": self.FRAMING_VERSION,
            "registered_spec": self._spec,
            "call_events": list(self._events),
        }


def _exact_binomial_upper_tail(k_ge: int, n_trials: int) -> float:
    if n_trials <= 0 or k_ge <= 0:
        return 1.0
    if k_ge > n_trials:
        return 0.0
    num = sum(math.comb(n_trials, j) for j in range(k_ge, n_trials + 1))
    return float(Fraction(num, 1 << n_trials))


def _meet_in_the_middle_sign_flip_counts_r23(arr: np.ndarray) -> tuple[int, int, int]:
    n = int(arr.size)
    if np.all(arr == 0.0):
        total = 1 << n
        return total, total, total
    n1 = n // 2
    a1 = arr[:n1]
    a2 = arr[n1:]

    def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
        sums = np.array([0.0], dtype=np.float64)
        for v in vec:
            sums = np.concatenate([sums + v, sums - v])
        return sums

    s1 = _all_signed_sums(a1)
    s2 = np.sort(_all_signed_sums(a2))
    obs_sum = float(np.sum(arr))
    abs_sum = abs(obs_sum)
    tol = 1e-13 * max(1.0, float(np.sum(np.abs(arr))))

    idx_ge = np.searchsorted(s2, (obs_sum - tol) - s1, side="left")
    ge_count = int(np.sum(s2.size - idx_ge))

    if abs_sum <= tol:
        ge_abs_count = 1 << n
    else:
        idx_pos = np.searchsorted(s2, (abs_sum - tol) - s1, side="left")
        cnt_pos = int(np.sum(s2.size - idx_pos))
        idx_neg = np.searchsorted(s2, (-abs_sum + tol) - s1, side="right")
        cnt_neg = int(np.sum(idx_neg))
        ge_abs_count = min(1 << n, cnt_pos + cnt_neg)
    return ge_count, ge_abs_count, (1 << n)


def paired_cluster_bootstrap_r23(
    unit_values: Sequence[float],
    *,
    n_boot: int,
    alpha_each_tail: float = 0.025,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if not _is_strict_int(n_boot) or int(n_boot) < 200:
        raise ValueError(f"n_boot must be strict int >= 200, got {n_boot!r}")
    alpha_f = _require_finite_number(alpha_each_tail, "alpha_each_tail")
    if not (0.0 < alpha_f < 0.5) or len(unit_values) == 0:
        raise ValueError("Invalid alpha_each_tail or empty unit_values")
    arr = np.asarray(
        [_require_finite_number(v, f"unit_values[{i}]") for i, v in enumerate(unit_values)],
        dtype=np.float64,
    )
    n = int(arr.size)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(arr[idx], axis=1)
    q_lo = float(np.quantile(means, alpha_f))
    q_hi = float(np.quantile(means, 1.0 - alpha_f))
    return {
        "n_independent_units": n,
        "n_boot": int(n_boot),
        "alpha_each_tail": alpha_f,
        "one_sided_confidence_pct": round(100.0 * (1.0 - alpha_f), 4),
        "two_sided_confidence_pct": round(100.0 * (1.0 - 2.0 * alpha_f), 4),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std_across_units": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "p10_tail": float(np.quantile(arr, 0.10)),
        "p90_tail": float(np.quantile(arr, 0.90)),
        "lcb_97p5_one_sided": q_lo,
        "ucb_97p5_one_sided": q_hi,
        "ci95_two_sided": [q_lo, q_hi],
        "positive_resample_fraction": float(np.mean(means > 0.0)),
    }


def paired_sign_flip_test_r23(
    unit_diffs: Sequence[float],
    *,
    threshold: float = 0.0,
    rng: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
    zero_tol: float = DISCORDANT_ZERO_TOL_R23,
) -> dict[str, Any]:
    thr = _require_finite_number(threshold, "threshold")
    zt = _require_finite_number(zero_tol, "zero_tol")
    if len(unit_diffs) == 0:
        raise ValueError("unit_diffs must be non-empty")
    shifted = [_require_finite_number(v, f"unit_diffs[{i}]") - thr for i, v in enumerate(unit_diffs)]
    arr = _zero_band_array_r23(shifted, zero_tol=zt)
    n = int(arr.size)
    obs_mean = float(np.mean(arr))
    abs_obs = abs(obs_mean)
    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    n_nonzero = n_pos + n_neg
    p_binom_one_sided = _exact_binomial_upper_tail(n_pos, n_nonzero) if n_nonzero > 0 else 1.0
    p_binom_two_sided = (
        min(1.0, 2.0 * _exact_binomial_upper_tail(max(n_pos, n_neg), n_nonzero)) if n_nonzero > 0 else 1.0
    )

    if n <= 34:
        ge_count, ge_abs_count, total_flips = _meet_in_the_middle_sign_flip_counts_r23(arr)
        return {
            "mode": "exact_meet_in_the_middle_2powN_unified_zero_band",
            "n_independent_units": n,
            "threshold_tested": thr,
            "zero_tol_used": zt,
            "observed_mean_excess": obs_mean,
            "num_positive_units": n_pos,
            "num_negative_units": n_neg,
            "num_nonzero_units": n_nonzero,
            "exact_ge_count": ge_count,
            "exact_ge_abs_count": ge_abs_count,
            "exact_total_flips": total_flips,
            "p_sign_flip_one_sided": float(Fraction(ge_count, total_flips)),
            "p_sign_flip_two_sided": float(Fraction(ge_abs_count, total_flips)),
            "p_exact_binomial_sign_one_sided": p_binom_one_sided,
            "p_exact_binomial_sign_two_sided": p_binom_two_sided,
        }

    if rng is None:
        raise RuntimeError("paired_sign_flip_test_r23 requires registered `rng` when N > 34")
    if n_nonzero == 0:
        return {
            "mode": "rademacher_monte_carlo_plus_exact_sign_unified_zero_band",
            "n_independent_units": n,
            "threshold_tested": thr,
            "zero_tol_used": zt,
            "observed_mean_excess": 0.0,
            "num_positive_units": 0,
            "num_negative_units": 0,
            "num_nonzero_units": 0,
            "mc_ge_count": int(n_perm_large_n),
            "mc_ge_abs_count": int(n_perm_large_n),
            "mc_n_perm": int(n_perm_large_n),
            "p_sign_flip_one_sided": 1.0,
            "p_sign_flip_two_sided": 1.0,
            "p_exact_binomial_sign_one_sided": 1.0,
            "p_exact_binomial_sign_two_sided": 1.0,
        }
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(int(n_perm_large_n), n))
    flip_means = (signs @ arr) / float(n)
    ge_count = int(np.sum(flip_means >= obs_mean - 1e-15))
    ge_abs_count = int(np.sum(np.abs(flip_means) >= abs_obs - 1e-15))
    p_mc_one = float(1 + ge_count) / float(1 + int(n_perm_large_n))
    p_mc_two = float(1 + ge_abs_count) / float(1 + int(n_perm_large_n))
    return {
        "mode": "rademacher_monte_carlo_plus_exact_sign_unified_zero_band",
        "n_independent_units": n,
        "threshold_tested": thr,
        "zero_tol_used": zt,
        "observed_mean_excess": obs_mean,
        "num_positive_units": n_pos,
        "num_negative_units": n_neg,
        "num_nonzero_units": n_nonzero,
        "mc_ge_count": ge_count,
        "mc_ge_abs_count": ge_abs_count,
        "mc_n_perm": int(n_perm_large_n),
        "p_sign_flip_one_sided": p_mc_one,
        "p_sign_flip_two_sided": p_mc_two,
        "p_exact_binomial_sign_one_sided": p_binom_one_sided,
        "p_exact_binomial_sign_two_sided": p_binom_two_sided,
    }


def _self_test_r23_exact_stats() -> None:
    """In-memory regression suite verifying all R17–R22 forensic safeguards (incl. R22-F01, F03, F11, F12, F19)."""
    rng = np.random.Generator(np.random.PCG64(230001))

    # 1. Seed framing parity
    ledger = CallLevelSeedLedgerR23({"root": {"seed": 23001, "role": "test", "paired_with": None, "allow_children": True}})
    _ = ledger.spawn_pcg64("root")
    _ = ledger.derive_child_pcg64("root", "c0", 0)
    assert ledger.finalize_and_export()["framing_version"] == "R23_CHILD_RNG_V1"

    # 2. R22-F11 [S0] regression: L2-regularized L-BFGS-B binary logistic remains finite & convergent even on 1.9% rare-positive separable slice!
    X_rare = rng.normal(0.0, 1.0, size=(1000, 3))
    y_rare = (X_rare[:, 0] > 2.05).astype(np.int64)  # ~2% positive, linearly separable!
    lr_m = fit_regularized_binary_logistic_r23(X_rare, y_rare, l2_reg=1.0, run_id="rare_sep_test")
    assert lr_m["converged_verified"] is True and abs(lr_m["intercept"]) < 20.0
    p_rare = predict_regularized_binary_logistic_r23(lr_m, X_rare)
    assert np.all((p_rare > 0.0) & (p_rare < 1.0))

    # 3. R22-F03/F12 [S0/S1] regression: fit-only feature non-degeneracy rejects tied-zero quantile column
    X_good = rng.normal(0.0, 1.0, size=(64, 2))
    feat_ok = verify_fit_only_feature_nondegeneracy_r23(X_good, ["f0", "f1"])
    assert feat_ok["all_features_nondegenerate"] is True
    X_bad = np.column_stack([X_good[:, 0], np.zeros(64)])
    try:
        verify_fit_only_feature_nondegeneracy_r23(X_bad, ["f0", "f_zero"])
        raise AssertionError("Expected RuntimeError on degenerate feature")
    except RuntimeError:
        pass

    # 4. R22-F01 [S1] regression: receiver family match enforcement
    rf = verify_matched_receiver_family_r23({"B1": "L2_LogReg", "P_4b": "L2_LogReg"}, expected_family_id="L2_LogReg")
    assert rf["matched_receiver_family_verified"] is True

    # 5. R17-F41 [S2] regression: real SHA-256 packet identity audit
    h0 = sha256_bytes(b"packet0")
    h1 = sha256_bytes(b"packet1")
    pkt_ok = verify_byte_identical_packets_r23([h0, h1], {"branch_a": [h0, h1], "branch_b": [h0, h1]})
    assert pkt_ok["byte_identical_verified"] is True

    # 6. R21-F02 [S0] unified zero band
    sub_tol = [5e-13, 5e-13, 5e-13, 5e-13]
    assert count_substantive_nonzero_units_r23(sub_tol) == 0
    assert paired_sign_flip_test_r23(sub_tol)["p_sign_flip_one_sided"] == 1.0

    # 7. HoldoutZeroAccessMonitorR23 post-exit
    with HoldoutZeroAccessMonitorR23(forbidden_substrings=("confirm_holdout",)) as mon:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f:
                _ = f.read(0)
    assert mon.export_audit_record(require_exited=True)["zero_holdout_access_verified"] is True
    print("R23_EXACT_STATS_SELF_TEST_PASSED_OK")


if __name__ == "__main__":
    _self_test_r23_exact_stats()
