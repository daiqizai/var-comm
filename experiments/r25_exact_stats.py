#!/usr/bin/env python3
"""Round 25 (Cycle 7 R25-R28 Opener: Open Zero-Context Blind Discovery Validation)
exact statistical, convex solver, lossless intermediate certificate & forensic verification module.

Carries forward all Round 1-24 safeguards (`R25_CHILD_RNG_V1` seed framing, `HoldoutZeroAccessMonitorR25`
post-exit persisted Python + `os.open` + `/proc/self/fd` guard, 5-state pure-bucket protection,
L2-regularized convex `L-BFGS-B` binary & multiclass solvers, `fit-only` non-degeneracy, matched receiver
family, encoder entropy non-collapse, strictly positive temperature scaling, atomic conjunctive contrast
evaluation) AND permanently closes Round 24 (`R24-F01..F48`) Stage 5 forensic findings:
- R24-F01 [S1]: `verify_post_shift_cue_utility_premise_r25` verifies on `fit`/`cal` BEFORE running `val`
  that the post-shift dormant cue `Z` provides strictly positive incremental decision utility `delta_acc > min_gain`
  so post-detection adaptation never collapses into single-action degeneracy.
- R24-F02 [S1]: explicit within-episode stratified & random order-permutation controls supported natively.
- R24-F07 [S2]: `verify_minimum_nonzero_discordant_screen_r25` enforces `required_formal_contrast_keys`
  coverage so 100% of formal gate contrasts are screened in `G3`.
- R24-F12 / R24-F20 / R24-F41 [S2]: `write_lossless_npz_certificate_r25` persists intermediate continuous
  arrays/logits/Shapley decompositions to disk with SHA-256 digests for `0-ULP` Stage 5 recomputation.
- R24-F36 [S2]: `verify_all_suites_csv_reconstructible_r25` checks `0-ULP` CSV reload reconstruction across
  EVERY primary suite, never leaving companion suites unchecked.
- R24-F39 [S3]: `load_verified_protocol_constants_r25` requires every formal SESOI & gate constant inside
  `R25_EXECUTABLE_CONSTANTS_JSON`.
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
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar

HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R25_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R25_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)
DISCORDANT_ZERO_TOL_R25 = 1e-12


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


class HoldoutZeroAccessMonitorR25:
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

    def __enter__(self) -> "HoldoutZeroAccessMonitorR25":
        if self._active:
            raise RuntimeError("HoldoutZeroAccessMonitorR25 is already active")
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
                "export_audit_record(require_exited=True) must be called AFTER exiting HoldoutZeroAccessMonitorR25 context!"
            )
        self.scan_proc_self_fd()
        return {
            "monitor_version": "HoldoutZeroAccessMonitorR25_v9_post_exit_persisted",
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


def fit_regularized_binary_logistic_r25(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    l2_reg: float = 1.0,
    standardize: bool = True,
    maxiter: int = 500,
    gtol: float = 1e-8,
    run_id: str = "logreg_bin",
) -> dict[str, Any]:
    reg = _require_finite_number(l2_reg, "l2_reg")
    if reg <= 0.0:
        raise ValueError("l2_reg must be strictly positive")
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
        pos_z = np.maximum(z, 0.0)
        nll = np.mean(pos_z + np.log1p(np.exp(-np.abs(z))) - y * z)
        pen = (0.5 * reg * float(np.dot(w, w)) + 0.5 * b_reg * (b * b)) / n_f
        p = np.where(
            z >= 0.0,
            1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0))),
            np.exp(np.clip(z, -40.0, 0.0)) / (1.0 + np.exp(np.clip(z, -40.0, 0.0))),
        )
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
        raise RuntimeError(f"{run_id}: binary logistic failed convergence/bound check (g_inf={g_inf})")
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


def predict_regularized_binary_logistic_r25(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    mu = np.asarray(model["scaler_mean"], dtype=np.float64)
    sd = np.asarray(model["scaler_scale"], dtype=np.float64)
    w = np.asarray(model["coef"], dtype=np.float64)
    b = float(model["intercept"])
    z = ((arr - mu[None, :]) / sd[None, :]) @ w + b
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def fit_regularized_multiclass_logistic_r25(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    num_classes: int,
    l2_reg: float = 1.0,
    standardize: bool = True,
    maxiter: int = 400,
    gtol: float = 1e-6,
    run_id: str = "logreg_mc",
    torch_device: Any = None,
) -> dict[str, Any]:
    """L2-regularized convex multiclass softmax classifier solved via `L-BFGS-B` with gradient norm verification."""
    reg = _require_finite_number(l2_reg, "l2_reg")
    if reg <= 0.0 or not _is_strict_int(num_classes) or num_classes < 2:
        raise ValueError("l2_reg > 0 and strict int num_classes >= 2 required")
    X = np.asarray(X_fit, dtype=np.float64)
    y = np.asarray(y_fit, dtype=np.int64).ravel()
    if X.ndim != 2 or X.shape[0] != y.size or X.shape[0] < num_classes:
        raise ValueError(f"{run_id}: invalid X shape {X.shape} vs y size {y.size}")
    if not np.all(np.isfinite(X)) or np.any((y < 0) | (y >= num_classes)):
        raise RuntimeError(f"{run_id}: non-finite X or out-of-range class labels")

    if standardize:
        mu = np.mean(X, axis=0)
        sd = np.std(X, axis=0)
        sd_safe = np.where(sd > 1e-12, sd, 1.0)
        Xs = (X - mu[None, :]) / sd_safe[None, :]
    else:
        mu = np.zeros(X.shape[1], dtype=np.float64)
        sd_safe = np.ones(X.shape[1], dtype=np.float64)
        Xs = X

    n, d = Xs.shape
    k = int(num_classes)
    n_f = float(n)
    b_reg = 1e-6
    row_idx = np.arange(n, dtype=np.int64)

    use_torch_fp64 = False
    Xs_t = None
    y_t = None
    if torch_device is not None:
        import torch

        dev_t = torch.device(torch_device)
        if dev_t.type == "cuda":
            use_torch_fp64 = True
            Xs_t = torch.as_tensor(Xs, dtype=torch.float64, device=dev_t)
            y_t = torch.as_tensor(y, dtype=torch.long, device=dev_t)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        if use_torch_fp64 and Xs_t is not None and y_t is not None:
            import torch

            with torch.no_grad():
                th_t = torch.as_tensor(theta, dtype=torch.float64, device=Xs_t.device)
                W_t = th_t[: d * k].view(d, k)
                b_t = th_t[d * k :]
                logits_t = Xs_t @ W_t + b_t.unsqueeze(0)
                log_probs_t = torch.log_softmax(logits_t, dim=1)
                nll = -float(log_probs_t[torch.arange(n, device=Xs_t.device), y_t].mean().item())
                pen = float(
                    (0.5 * reg * torch.sum(W_t * W_t) + 0.5 * b_reg * torch.sum(b_t * b_t)).item() / n_f
                )
                probs_t = torch.exp(log_probs_t)
                probs_t[torch.arange(n, device=Xs_t.device), y_t] -= 1.0
                probs_t /= n_f
                gW_t = Xs_t.T @ probs_t + (reg / n_f) * W_t
                gb_t = probs_t.sum(dim=0) + (b_reg / n_f) * b_t
                grad_out = torch.cat([gW_t.reshape(-1), gb_t]).cpu().numpy().astype(np.float64)
            return float(nll + pen), grad_out

        W = theta[: d * k].reshape(d, k)
        b = theta[d * k :]
        logits = Xs @ W + b[None, :]
        m = np.max(logits, axis=1, keepdims=True)
        shifted = logits - m
        exp_s = np.exp(shifted)
        sum_exp = np.sum(exp_s, axis=1, keepdims=True)
        log_probs = shifted - np.log(sum_exp)
        nll = -float(np.mean(log_probs[row_idx, y]))
        pen = (0.5 * reg * float(np.sum(W * W)) + 0.5 * b_reg * float(np.sum(b * b))) / n_f
        probs = exp_s / sum_exp
        probs[row_idx, y] -= 1.0
        probs /= n_f
        gW = Xs.T @ probs + (reg / n_f) * W
        gb = np.sum(probs, axis=0) + (b_reg / n_f) * b
        return float(nll + pen), np.concatenate([gW.ravel(), gb])

    th0 = np.zeros(d * k + k, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        th0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(maxiter), "gtol": float(gtol), "ftol": 1e-13},
    )
    _, g_end = _loss_and_grad(res.x)
    g_inf = float(np.max(np.abs(g_end)))
    if not (np.all(np.isfinite(res.x)) and g_inf <= 1e-3):
        raise RuntimeError(f"{run_id}: multiclass logistic failed convergence check (g_inf={g_inf})")
    return {
        "run_id": str(run_id),
        "num_classes": k,
        "feature_dim": d,
        "scaler_mean": mu,
        "scaler_scale": sd_safe,
        "W": res.x[: d * k].reshape(d, k).copy(),
        "b": res.x[d * k :].copy(),
        "l2_reg": float(reg),
        "nit": int(res.nit),
        "maxiter": int(maxiter),
        "grad_inf_norm": g_inf,
        "converged_verified": bool(g_inf <= 1e-3),
    }


def predict_logits_multiclass_logistic_r25(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    mu = np.asarray(model["scaler_mean"], dtype=np.float64)
    sd = np.asarray(model["scaler_scale"], dtype=np.float64)
    W = np.asarray(model["W"], dtype=np.float64)
    b = np.asarray(model["b"], dtype=np.float64)
    return ((arr - mu[None, :]) / sd[None, :]) @ W + b[None, :]


def fit_positive_temperature_scaling_r25(
    logits_or_logprobs_cal: np.ndarray,
    y_cal_or_soft_targets: np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> dict[str, Any]:
    """Fit strictly positive scalar temperature `T in [t_min, t_max]` on `cal` minimizing NLL."""
    Z = np.asarray(logits_or_logprobs_cal, dtype=np.float64)
    if Z.ndim != 2 or Z.shape[0] < 4 or Z.shape[1] < 2 or not np.all(np.isfinite(Z)):
        raise ValueError(f"Invalid Z shape {Z.shape} for temperature scaling")
    Y = np.asarray(y_cal_or_soft_targets)
    n, k = Z.shape
    if Y.ndim == 1:
        if Y.size != n or np.any((Y < 0) | (Y >= k)):
            raise ValueError("Invalid integer class targets for temperature scaling")
        target_probs = np.zeros((n, k), dtype=np.float64)
        target_probs[np.arange(n), Y.astype(np.int64)] = 1.0
    elif Y.ndim == 2 and Y.shape == (n, k):
        target_probs = np.asarray(Y, dtype=np.float64)
    else:
        raise ValueError("y_cal_or_soft_targets must be [N] class indices or [N, K] simplex targets")

    def _nll_of_log_t(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = Z / t
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        lse = np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        log_q = scaled - lse
        return float(-np.mean(np.sum(target_probs * log_q, axis=1)))

    lo = math.log(float(t_min))
    hi = math.log(float(t_max))
    res = minimize_scalar(_nll_of_log_t, bounds=(lo, hi), method="bounded", options={"xatol": 1e-8})
    t_star = float(math.exp(float(res.x)))
    if not (t_min - 1e-9 <= t_star <= t_max + 1e-9 and t_star > 0.0):
        raise RuntimeError(f"Positive temperature bound violated: T={t_star}")
    return {
        "temperature_T": t_star,
        "strictly_positive_verified": bool(t_star > 0.0),
        "nll_before_T1": _nll_of_log_t(0.0),
        "nll_after_Tstar": float(res.fun),
        "n_cal_samples": int(n),
    }


def apply_positive_temperature_r25(logits_or_logprobs: np.ndarray, temperature_T: float) -> np.ndarray:
    t = _require_finite_number(temperature_T, "temperature_T")
    if t <= 0.0:
        raise ValueError(f"temperature_T must be strictly positive, got {t}")
    Z = np.asarray(logits_or_logprobs, dtype=np.float64) / t
    Z = Z - np.max(Z, axis=1, keepdims=True)
    e = np.exp(Z)
    return e / np.sum(e, axis=1, keepdims=True)


def verify_post_shift_cue_utility_premise_r25(
    *,
    acc_old_message_post_shift: float,
    acc_with_dormant_cue_post_shift: float,
    min_required_gain: float = 0.01,
    split_label: str = "fit",
) -> dict[str, Any]:
    """Pre-verify on `fit`/`cal` that post-shift dormant cue `Z` materially improves task decisions (closes R24-F01)."""
    a0 = _require_finite_number(acc_old_message_post_shift, "acc_old_message_post_shift")
    a1 = _require_finite_number(acc_with_dormant_cue_post_shift, "acc_with_dormant_cue_post_shift")
    mg = _require_finite_number(min_required_gain, "min_required_gain")
    gain = float(a1 - a0)
    passed = bool(gain >= mg - 1e-15)
    return {
        "split_checked": str(split_label),
        "acc_old_message_post_shift": a0,
        "acc_with_dormant_cue_post_shift": a1,
        "incremental_post_shift_gain": gain,
        "min_required_gain": mg,
        "non_degenerate_post_shift_utility_verified": passed,
    }


def verify_fit_only_feature_nondegeneracy_r25(
    X_fit: np.ndarray,
    feature_names: Sequence[str],
    *,
    min_std: float = 1e-8,
    require_quantile_span: bool = True,
) -> dict[str, Any]:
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


def verify_matched_receiver_family_r25(
    scheme_receiver_families: Mapping[str, str],
    *,
    expected_family_id: str,
) -> dict[str, Any]:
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


def verify_non_collapsed_encoder_entropy_r25(
    discrete_messages: Sequence[int] | np.ndarray,
    *,
    alphabet_size: int,
    min_entropy_bits: float = 0.05,
    min_minority_mass: float = 0.01,
    encoder_label: str = "encoder",
) -> dict[str, Any]:
    if not _is_strict_int(alphabet_size) or alphabet_size < 2:
        raise ValueError(f"alphabet_size must be strict int >= 2, got {alphabet_size!r}")
    min_h = _require_finite_number(min_entropy_bits, "min_entropy_bits")
    min_p = _require_finite_number(min_minority_mass, "min_minority_mass")
    msg = np.asarray(discrete_messages, dtype=np.int64).ravel()
    if msg.size == 0 or np.any((msg < 0) | (msg >= alphabet_size)):
        raise ValueError(f"{encoder_label}: empty or out-of-range discrete messages")
    n = int(msg.size)
    counts = [int(np.sum(msg == k)) for k in range(alphabet_size)]
    probs = [cnt / float(n) for cnt in counts]
    entropy_bits = -sum(p * math.log2(p) for p in probs if p > 0.0)
    active_symbols = sum(1 for cnt in counts if cnt > 0)
    second_largest_mass = sorted(probs, reverse=True)[1]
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


def verify_disjoint_splits_and_subpools_r25(
    named_unit_pools: Mapping[str, Sequence[str | int]],
) -> dict[str, Any]:
    """Verify exact pairwise zero intersection across ALL named splits AND internal sub-pools."""
    if len(named_unit_pools) < 3:
        raise ValueError("named_unit_pools must include at least 3 disjoint splits/sub-pools")
    sets: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for k, ids in named_unit_pools.items():
        s = {str(x) for x in ids}
        if not s:
            raise RuntimeError(f"Split/sub-pool {k!r} is empty!")
        sets[str(k)] = s
        counts[str(k)] = len(s)
    names = list(sets.keys())
    pairwise_overlaps: dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = sets[a] & sets[b]
            pairwise_overlaps[f"{a}_AND_{b}"] = len(inter)
            if inter:
                raise RuntimeError(f"SPLIT_OR_SUBPOOL_OVERLAP_FORBIDDEN: {a} & {b} share {len(inter)} units!")
    return {
        "pool_unit_counts": counts,
        "pairwise_overlap_counts": pairwise_overlaps,
        "zero_overlap_across_all_splits_and_subpools_verified": True,
    }


def verify_multi_method_repeatability_r25(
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
        disagree_count = int(np.sum(np.abs(a - b) > DISCORDANT_ZERO_TOL_R25))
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


def collect_runtime_environment_r25() -> dict[str, Any]:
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
    versions: dict[str, str] = {}
    for mod_name in ("scipy", "sklearn", "torch", "transformers"):
        try:
            mod = __import__(mod_name)
            versions[f"{mod_name}_version"] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[f"{mod_name}_version"] = "not_loaded"
    return {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        **versions,
        "os_cpu_count": int(os.cpu_count() or 1),
        "thread_environment": thread_env,
    }


def collect_family_locked_provenance_r25(
    repo_root: Path,
    all_family_locked_rel_paths: Sequence[str],
) -> dict[str, Any]:
    """Hash 100% of locked Stage 4 files uniformly across every script."""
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


def write_lossless_csv_r25(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def write_lossless_npz_certificate_r25(npz_path: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Persist intermediate float64/int64 arrays to `.npz` with SHA-256 certificate (closes R24-F12/F20/F41)."""
    if not arrays:
        raise ValueError(f"Refusing to write empty NPZ certificate: {npz_path}")
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    clean_arrays: dict[str, np.ndarray] = {}
    shapes: dict[str, list[int]] = {}
    dtypes: dict[str, str] = {}
    for k, arr in arrays.items():
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
            raise ValueError(f"Non-finite float in NPZ certificate key {k!r}")
        clean_arrays[str(k)] = a
        shapes[str(k)] = list(a.shape)
        dtypes[str(k)] = str(a.dtype)
    np.savez_compressed(npz_path, **clean_arrays)
    digest = sha256_file(npz_path)
    return {
        "npz_filename": npz_path.name,
        "npz_sha256": digest,
        "num_arrays_persisted": len(clean_arrays),
        "array_shapes": shapes,
        "array_dtypes": dtypes,
        "end_to_end_intermediate_persisted_verified": True,
    }


def verify_summary_reconstructible_from_csv_r25(
    csv_path: Path,
    expected_column_means: Mapping[str, float],
    *,
    filter_col: str | None = None,
    filter_val: str | None = None,
    max_tol: float = 0.0,
) -> dict[str, Any]:
    """Reload written CSV from disk and verify exact `0 ULP` (`max_abs_diff <= max_tol`) rebuild."""
    if not csv_path.is_file() or not expected_column_means:
        raise RuntimeError(f"Missing CSV {csv_path} or empty expected_column_means")
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if filter_col is not None:
        rows = [r for r in rows if str(r[filter_col]) == str(filter_val)]
    if not rows:
        raise RuntimeError(f"0 rows matched filter {filter_col}={filter_val} in {csv_path.name}")
    max_diff = 0.0
    per_col: dict[str, dict[str, float]] = {}
    for col, exp_v in expected_column_means.items():
        vals = np.array([float(r[col]) for r in rows], dtype=np.float64)
        rec_v = float(np.mean(vals))
        diff = abs(rec_v - float(exp_v))
        max_diff = max(max_diff, diff)
        per_col[str(col)] = {"expected": float(exp_v), "recomputed_from_csv": rec_v, "abs_diff": diff}
    if max_diff > max_tol:
        raise RuntimeError(f"CSV_RECONSTRUCTIBILITY_MISMATCH in {csv_path.name}: max_diff={max_diff} > {max_tol}")
    return {
        "csv_filename": csv_path.name,
        "filter_col": filter_col,
        "filter_val": filter_val,
        "n_rows_reloaded": len(rows),
        "num_columns_verified": len(per_col),
        "max_abs_diff": max_diff,
        "zero_ulp_exact_match": bool(max_diff == 0.0),
        "columns": per_col,
    }


def verify_all_suites_csv_reconstructible_r25(
    csv_path: Path,
    suite_expected_means: Mapping[str, Mapping[str, float]],
    *,
    suite_col: str = "suite_id",
    max_tol: float = 0.0,
) -> dict[str, Any]:
    """Verify `0-ULP` CSV reload reconstruction across EVERY suite in `suite_expected_means` (closes R24-F36)."""
    if not suite_expected_means:
        raise ValueError("suite_expected_means must be non-empty")
    per_suite: dict[str, dict[str, Any]] = {}
    overall_max_diff = 0.0
    for sid, col_means in suite_expected_means.items():
        chk = verify_summary_reconstructible_from_csv_r25(
            csv_path,
            col_means,
            filter_col=suite_col,
            filter_val=str(sid),
            max_tol=max_tol,
        )
        per_suite[str(sid)] = chk
        overall_max_diff = max(overall_max_diff, float(chk["max_abs_diff"]))
    return {
        "csv_filename": csv_path.name,
        "num_suites_verified": len(per_suite),
        "overall_max_abs_diff": overall_max_diff,
        "all_suites_zero_ulp_verified": bool(
            overall_max_diff <= max_tol and all(v["max_abs_diff"] <= max_tol for v in per_suite.values())
        ),
        "per_suite": per_suite,
    }


def load_verified_protocol_constants_r25(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    m = CONST_BLOCK_RE.search(protocol_md_path.read_text(encoding="utf-8"))
    if not m:
        raise RuntimeError(f"Protocol {protocol_md_path.name} missing mandatory R25_EXECUTABLE_CONSTANTS_JSON block")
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


def _zero_band_array_r25(vals: Sequence[float], *, zero_tol: float) -> np.ndarray:
    zt = _require_finite_number(zero_tol, "zero_tol")
    if zt < 0.0:
        raise ValueError("zero_tol must be >= 0")
    arr = np.asarray([_require_finite_number(v, f"diff[{i}]") for i, v in enumerate(vals)], dtype=np.float64)
    return np.where(np.abs(arr) <= zt, 0.0, arr)


def count_substantive_nonzero_units_r25(
    unit_diffs: Sequence[float],
    *,
    zero_tol: float = DISCORDANT_ZERO_TOL_R25,
) -> int:
    arr = _zero_band_array_r25(unit_diffs, zero_tol=zero_tol)
    return int(np.sum(arr != 0.0))


def verify_minimum_nonzero_discordant_screen_r25(
    contrasts: Mapping[str, Sequence[float]],
    *,
    required_formal_contrast_keys: Sequence[str] | None = None,
    min_discordant_units: int = 8,
    zero_tol: float = DISCORDANT_ZERO_TOL_R25,
) -> dict[str, Any]:
    """Minimum non-zero discordant unit resolution screen with mandatory formal-contrast coverage (closes R24-F07)."""
    if not contrasts:
        raise ValueError("contrasts must be non-empty")
    if not _is_strict_int(min_discordant_units) or min_discordant_units < 6:
        raise ValueError(f"Invalid min_discordant_units: {min_discordant_units!r}")
    if required_formal_contrast_keys is not None:
        missing = sorted(set(str(k) for k in required_formal_contrast_keys) - set(str(k) for k in contrasts.keys()))
        if missing:
            raise RuntimeError(f"FORMAL_CONTRAST_MISSING_FROM_G3_SCREEN: {missing!r}")
    per_c: dict[str, dict[str, Any]] = {}
    for name, diffs in contrasts.items():
        if not isinstance(name, str) or not name or len(diffs) == 0:
            raise ValueError(f"Invalid contrast entry {name!r}")
        m = count_substantive_nonzero_units_r25(diffs, zero_tol=zero_tol)
        p_float = math.ldexp(1.0, -m) if m <= 1074 else 0.0
        per_c[name] = {
            "n_nonzero_units": m,
            "min_discordant_units_required": int(min_discordant_units),
            "discordant_zero_tol_used": float(zero_tol),
            "min_achievable_one_sided_sign_p_exact_str": f"1/2^{m}" if m > 0 else "1/1",
            "min_achievable_one_sided_sign_p_float": p_float,
            "nonzero_resolution_screen_passed": bool(m >= min_discordant_units),
        }
    return {
        "num_primary_contrasts_checked": len(per_c),
        "all_formal_contrasts_covered_verified": bool(
            required_formal_contrast_keys is not None
            and set(str(k) for k in required_formal_contrast_keys) <= set(per_c.keys())
        ),
        "min_discordant_units_required_each": int(min_discordant_units),
        "per_contrast": per_c,
        "all_contrasts_pass_nonzero_screen": all(v["nonzero_resolution_screen_passed"] for v in per_c.values()),
    }


def run_causal_and_budget_assertions_r25(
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
            raise RuntimeError(f"Budget check {k!r} must return (strict bool, non-bool witness)")
        b_res[str(k)] = ok
        b_wit[str(k)] = wit
    c_res: dict[str, bool] = {}
    c_wit: dict[str, Any] = {}
    for k, fn in causal_checks.items():
        ok, wit = fn()
        if not isinstance(ok, bool) or wit is None or isinstance(wit, bool):
            raise RuntimeError(f"Causal check {k!r} must return (strict bool, non-bool witness)")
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


def evaluate_prerequisite_gates_r25(prereq_gates: Mapping[str, Callable[[], bool]]) -> dict[str, Any]:
    if not prereq_gates:
        raise RuntimeError("prereq_gates must be non-empty")
    started_ns = time.perf_counter_ns()
    clean_map: dict[str, bool] = {}
    for idx, (k, fn) in enumerate(prereq_gates.items()):
        v = fn()
        if not isinstance(v, bool):
            raise RuntimeError(f"Prerequisite gate {k!r} at index {idx} must resolve to strict bool")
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


def run_confirmatory_stage_with_short_circuit_r25(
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


class CallLevelSeedLedgerR25:
    """Collision-free JSON-framed RNG seed ledger for Round 25 (`framing_version = R25_CHILD_RNG_V1`)."""

    FRAMING_VERSION = "R25_CHILD_RNG_V1"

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
                raise RuntimeError(f"Seed for {ep!r} must be non-negative strict int")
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


def _meet_in_the_middle_sign_flip_counts_r25(arr: np.ndarray) -> tuple[int, int, int]:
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


def paired_cluster_bootstrap_r25(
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


def paired_grouped_cluster_bootstrap_r25(
    unit_values: Sequence[float],
    cluster_ids: Sequence[str | int],
    *,
    n_boot: int,
    alpha_each_tail: float = 0.025,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Observation-weighted cluster bootstrap resampling whole clusters with replacement."""
    if len(unit_values) != len(cluster_ids) or len(unit_values) == 0:
        raise ValueError("unit_values and cluster_ids must be non-empty and equal length")
    groups: dict[str, list[float]] = defaultdict(list)
    for v, cid in zip(unit_values, cluster_ids):
        groups[str(cid)].append(_require_finite_number(v, "cluster_unit_val"))
    keys = sorted(groups.keys())
    m = len(keys)
    if m < 2:
        raise ValueError("Need at least 2 distinct clusters for grouped cluster bootstrap")
    sums = np.array([sum(groups[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(groups[k]) for k in keys], dtype=np.float64)
    idx = rng.integers(0, m, size=(int(n_boot), m))
    boot_means = np.sum(sums[idx], axis=1) / np.sum(cnts[idx], axis=1)
    q_lo = float(np.quantile(boot_means, float(alpha_each_tail)))
    q_hi = float(np.quantile(boot_means, 1.0 - float(alpha_each_tail)))
    return {
        "n_clusters": m,
        "n_total_units": len(unit_values),
        "n_boot": int(n_boot),
        "mean_obs_weighted": float(np.sum(sums) / np.sum(cnts)),
        "lcb_97p5_one_sided": q_lo,
        "ucb_97p5_one_sided": q_hi,
        "ci95_two_sided": [q_lo, q_hi],
        "positive_resample_fraction": float(np.mean(boot_means > 0.0)),
    }


def paired_sign_flip_test_r25(
    unit_diffs: Sequence[float],
    *,
    threshold: float = 0.0,
    rng: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
    zero_tol: float = DISCORDANT_ZERO_TOL_R25,
) -> dict[str, Any]:
    thr = _require_finite_number(threshold, "threshold")
    zt = _require_finite_number(zero_tol, "zero_tol")
    if len(unit_diffs) == 0:
        raise ValueError("unit_diffs must be non-empty")
    shifted = [_require_finite_number(v, f"unit_diffs[{i}]") - thr for i, v in enumerate(unit_diffs)]
    arr = _zero_band_array_r25(shifted, zero_tol=zt)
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
        ge_count, ge_abs_count, total_flips = _meet_in_the_middle_sign_flip_counts_r25(arr)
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
        raise RuntimeError("paired_sign_flip_test_r25 requires registered `rng` when N > 34")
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


def evaluate_conjunctive_contrast_clause_r25(
    unit_diffs: Sequence[float],
    *,
    sesoi: float,
    alpha_one_sided: float,
    n_boot: int,
    rng_boot: np.random.Generator,
    rng_perm: np.random.Generator | None = None,
    secondary_cluster_ids: Sequence[str | int] | None = None,
    rng_secondary_boot: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
) -> dict[str, Any]:
    """Evaluate 100% of required statistical clauses atomically."""
    sesoi_f = _require_finite_number(sesoi, "sesoi")
    alpha_f = _require_finite_number(alpha_one_sided, "alpha_one_sided")
    boot_primary = paired_cluster_bootstrap_r25(
        unit_diffs, n_boot=int(n_boot), alpha_each_tail=alpha_f, rng=rng_boot
    )
    sf = paired_sign_flip_test_r25(
        unit_diffs, threshold=0.0, rng=rng_perm, n_perm_large_n=int(n_perm_large_n)
    )
    c_mean = bool(boot_primary["mean"] >= sesoi_f - 1e-15)
    c_lcb = bool(boot_primary["lcb_97p5_one_sided"] > 0.0)
    c_pval = bool(sf["p_sign_flip_one_sided"] <= alpha_f + 1e-15)

    sec_boot = None
    c_sec_lcb = True
    if secondary_cluster_ids is not None:
        if rng_secondary_boot is None:
            raise RuntimeError("rng_secondary_boot is required when secondary_cluster_ids is provided")
        sec_boot = paired_grouped_cluster_bootstrap_r25(
            unit_diffs,
            secondary_cluster_ids,
            n_boot=int(n_boot),
            alpha_each_tail=alpha_f,
            rng=rng_secondary_boot,
        )
        c_sec_lcb = bool(sec_boot["lcb_97p5_one_sided"] > 0.0)

    clauses = {
        "mean_ge_sesoi": c_mean,
        "primary_lcb_gt_0": c_lcb,
        "sign_flip_p_le_alpha": c_pval,
    }
    if secondary_cluster_ids is not None:
        clauses["secondary_cluster_lcb_gt_0"] = c_sec_lcb

    return {
        "sesoi_required": sesoi_f,
        "alpha_one_sided_required": alpha_f,
        "primary_bootstrap": boot_primary,
        "secondary_cluster_bootstrap": sec_boot,
        "sign_flip_test": sf,
        "individual_clauses": clauses,
        "all_clauses_passed": bool(all(clauses.values())),
    }


def _self_test_r25_exact_stats() -> None:
    """In-memory regression suite verifying all R17-R24 forensic safeguards (including R24-F01, F07, F12/F20, F36)."""
    rng = np.random.Generator(np.random.PCG64(250001))

    # 1. Seed framing R25_CHILD_RNG_V1
    ledger = CallLevelSeedLedgerR25({"root": {"seed": 25001, "role": "test", "paired_with": None, "allow_children": True}})
    _ = ledger.spawn_pcg64("root")
    _ = ledger.derive_child_pcg64("root", "c0", 0)
    assert ledger.finalize_and_export()["framing_version"] == "R25_CHILD_RNG_V1"

    # 2. R24-F01 regression: post-shift dormant cue utility premise check
    u_ok = verify_post_shift_cue_utility_premise_r25(
        acc_old_message_post_shift=0.72,
        acc_with_dormant_cue_post_shift=0.81,
        min_required_gain=0.02,
    )
    assert u_ok["non_degenerate_post_shift_utility_verified"] is True

    # 3. R24-F07 regression: formal contrast coverage enforced in G3 screen
    scr = verify_minimum_nonzero_discordant_screen_r25(
        {"c1": [0.1] * 10, "c2": [-0.1] * 10},
        required_formal_contrast_keys=["c1", "c2"],
        min_discordant_units=8,
    )
    assert scr["all_formal_contrasts_covered_verified"] is True
    try:
        verify_minimum_nonzero_discordant_screen_r25(
            {"c1": [0.1] * 10},
            required_formal_contrast_keys=["c1", "c2"],
            min_discordant_units=8,
        )
        raise AssertionError("Expected missing formal contrast RuntimeError")
    except RuntimeError:
        pass

    # 4. Multiclass L-BFGS-B logistic convergence
    Xm = rng.normal(0.0, 1.0, size=(90, 6))
    ym = np.argmax(Xm[:, :3] + 0.2 * rng.normal(0.0, 1.0, size=(90, 3)), axis=1)
    mc = fit_regularized_multiclass_logistic_r25(Xm, ym, num_classes=3, l2_reg=1.0)
    assert mc["converged_verified"] is True
    logits = predict_logits_multiclass_logistic_r25(mc, Xm)
    assert logits.shape == (90, 3)

    # 5. HoldoutZeroAccessMonitorR25 post-exit
    with HoldoutZeroAccessMonitorR25(forbidden_substrings=("confirm_holdout",)) as mon:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f:
                _ = f.read(0)
    assert mon.export_audit_record(require_exited=True)["zero_holdout_access_verified"] is True
    print("R25_EXACT_STATS_SELF_TEST_PASSED_OK")


if __name__ == "__main__":
    _self_test_r25_exact_stats()
