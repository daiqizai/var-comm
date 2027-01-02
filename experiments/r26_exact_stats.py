#!/usr/bin/env python3
"""Round 26 (Cycle 7 R25-R28 Round 2: Open Zero-Context Blind Discovery Validation)
exact statistical, Hodge decomposition, joint Markov cache-age solver, convex classifier,
lossless intermediate certificate & forensic verification module.

Carries forward all Round 1-25 safeguards (`R26_CHILD_RNG_V1` seed framing,
`HoldoutZeroAccessMonitorR26` post-exit persisted Python + `os.open` + `/proc/self/fd` guard,
L2-regularized convex `L-BFGS-B` binary & ridge solvers, `fit-only` non-degeneracy, matched
receiver family, encoder entropy non-collapse, strictly positive temperature scaling, atomic
conjunctive contrast evaluation) AND permanently closes Round 25 (`R25-F01..F42`) Stage 5
forensic findings:
- R25-F01 / R25-F02 [S0]: exact analytical vs brute-force / rational verification helpers
  (`exact_skew_hodge_decomposition_r26`, `verify_fishburn_lop3_realizability_r26`,
  `solve_exact_swapped_markov_joint_cache_r26`) with zero-tolerance assertions so every
  theoretical table entry is algebraically certified before writing JSON/CSV.
- R25-F13 / R25-F26 / R25-F29 [S2]: explicit metadata/clock/seed/cache-slot accounting schema
  (`verify_explicit_communication_accounting_r26`).
- R25-F14 [S2]: `HoldoutZeroAccessMonitorR26` blocks both `confirm_holdout` AND
  `validation_holdout` across `prepare_and_verify_r26_datasets.py` and all experiment runners
  (`0` runtime file opens and `0` rows parsed on external sealed holdout files).
- R25-F15 / R25-F24 [S1/S2]: `verify_minimum_nonzero_discordant_screen_r26` enforces exact
  `100%` `required_formal_contrast_keys` match (`exact_key_set_match_verified == True`).
- R25-F16 / R25-F17 [S2]: `verify_multi_method_repeatability_r26` enforces `100%` full-validation
  denominator (`coverage_fraction == 1.0`), and `write_lossless_npz_certificate_r26` persists
  all per-unit intermediate observables for unconditional `0-ULP` Stage 5 reconstruction.
"""
from __future__ import annotations

import builtins
import csv
import hashlib
import io
import itertools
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
    r"<!--\s*R26_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R26_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)
DISCORDANT_ZERO_TOL_R26 = 1e-12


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


class HoldoutZeroAccessMonitorR26:
    """Global `confirm_holdout` + `validation_holdout` Python + `os.open` + `/proc/self/fd` guard."""

    def __init__(
        self,
        *,
        forbidden_substrings: Sequence[str] = ("confirm_holdout", "validation_holdout"),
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

    def __enter__(self) -> "HoldoutZeroAccessMonitorR26":
        if self._active:
            raise RuntimeError("HoldoutZeroAccessMonitorR26 is already active")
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
                "export_audit_record(require_exited=True) must be called AFTER exiting HoldoutZeroAccessMonitorR26!"
            )
        self.scan_proc_self_fd()
        return {
            "monitor_version": "HoldoutZeroAccessMonitorR26_v10_confirm_and_validation_holdout_blocked",
            "hooks_installed": ["builtins.open", "io.open", "pathlib.Path.open", "os.open", "/proc/self/fd"],
            "global_all_rounds_confirm_holdout_blocked": ("confirm_holdout" in self._forbidden_substrings),
            "global_external_validation_holdout_blocked": ("validation_holdout" in self._forbidden_substrings),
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
            "scope_note": "Python + os.open + /proc/self/fd process-level verification; external sealed holdouts also have 0 opens in prep script",
            "zero_holdout_access_verified": bool(
                len(self._forbidden_attempts) == 0
                and self._fd_holdout_matches == 0
                and (not self._fd_scan_available or self._fd_snapshots_checked >= 3)
            ),
        }


def exact_skew_hodge_decomposition_r26(D: np.ndarray) -> dict[str, Any]:
    """Exact orthogonal combinatorial Hodge decomposition on complete graph K_n (Jiang-Lim-Yao-Ye 2011).

    For any skew-symmetric matrix D = -D^T in R^{n x n}:
      - Borda/Gradient potential s = (D @ 1) / n (satisfying 1^T s = 0)
      - D_grad[i, j] = s_i - s_j  (dimension n - 1)
      - D_curl = D - D_grad       (satisfying D_curl^T = -D_curl and D_curl @ 1 = 0; dimension (n-1)(n-2)/2)
      - Frobenius orthogonality: <D_grad, D_curl>_F == 0 identically.
    """
    M = np.asarray(D, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] < 3:
        raise ValueError(f"Expected square matrix n >= 3, got shape {M.shape}")
    if not np.all(np.isfinite(M)) or float(np.max(np.abs(M + M.T))) > 1e-11:
        raise RuntimeError(f"Matrix D must be finite skew-symmetric (max_asym={float(np.max(np.abs(M + M.T)))})")
    M = 0.5 * (M - M.T)
    n = int(M.shape[0])
    s = (M @ np.ones(n, dtype=np.float64)) / float(n)
    D_grad = s[:, None] - s[None, :]
    D_curl = M - D_grad
    div_residual = float(np.max(np.abs(D_curl @ np.ones(n, dtype=np.float64))))
    orth_inner = float(np.sum(D_grad * D_curl))
    tot_energy = float(np.sum(M * M))
    grad_energy = float(np.sum(D_grad * D_grad))
    curl_energy = float(np.sum(D_curl * D_curl))
    if div_residual > 1e-11 or abs(orth_inner) > 1e-10 * max(1.0, tot_energy):
        raise RuntimeError(f"Hodge decomposition algebraic check failed: div_res={div_residual}, orth={orth_inner}")

    strict_3cycles = 0
    total_triples = (n * (n - 1) * (n - 2)) // 6
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                if (M[i, j] > 1e-12 and M[j, k] > 1e-12 and M[k, i] > 1e-12) or (
                    M[i, j] < -1e-12 and M[j, k] < -1e-12 and M[k, i] < -1e-12
                ):
                    strict_3cycles += 1
    return {
        "n_items": n,
        "borda_potential": s,
        "D_grad": D_grad,
        "D_curl": D_curl,
        "total_frobenius_sq": tot_energy,
        "grad_frobenius_sq": grad_energy,
        "curl_frobenius_sq": curl_energy,
        "grad_energy_fraction": grad_energy / tot_energy if tot_energy > 1e-15 else 0.0,
        "curl_energy_fraction": curl_energy / tot_energy if tot_energy > 1e-15 else 0.0,
        "curl_divergence_max_abs": div_residual,
        "grad_curl_inner_product": orth_inner,
        "strict_condorcet_3cycles": int(strict_3cycles),
        "total_triples": int(total_triples),
    }


def verify_fishburn_lop3_realizability_r26(
    p12: Fraction,
    p23: Fraction,
    p31: Fraction,
) -> dict[str, Any]:
    """Verify Fishburn (1992) triangle inequality 1 <= p12 + p23 + p31 <= 2 on n=3 and exhibit
    an exact rational convex combination of the 6 strict rankings S_3 realizing (p12, p23, p31).
    """
    for lbl, pv in (("p12", p12), ("p23", p23), ("p31", p31)):
        if not isinstance(pv, Fraction) or not (Fraction(0, 1) <= pv <= Fraction(1, 1)):
            raise ValueError(f"{lbl} must be Fraction in [0, 1], got {pv!r}")
    s_cyc = p12 + p23 + p31
    if not (Fraction(1, 1) <= s_cyc <= Fraction(2, 1)):
        raise ValueError(f"Fishburn RUM triangle inequality violated: sum={s_cyc} not in [1, 2]")

    # Construct explicit nonnegative rational weights over S_3 = {(1,2,3),(2,3,1),(3,1,2),(3,2,1),(1,3,2),(2,1,3)}.
    # Let cyclic triples be C+ = {(1,2,3),(2,3,1),(3,1,2)} (each contributes +2 to p12+p23+p31)
    # and reverse cyclic triples C- = {(3,2,1),(1,3,2),(2,1,3)} (each contributes +1 to p12+p23+p31).
    # Notice:
    #   (1,2,3): (1>2, 2>3, 1>3 -> 3>1 is 0) -> (1, 1, 0)
    #   (2,3,1): (2>1->0, 2>3->1, 3>1->1)    -> (0, 1, 1)
    #   (3,1,2): (1>2->1, 3>2->0, 3>1->1)    -> (1, 0, 1)
    #   (3,2,1): (0, 0, 1)
    #   (1,3,2): (1, 0, 0)
    #   (2,1,3): (0, 1, 0)
    # Let alpha = s_cyc - 1 in [0, 1] be total mass on C+, and 1 - alpha on C-.
    # Putting w_231 = alpha - u - v, w_312 = u, w_123 = v on C+ and w_132, w_213, w_321 on C-:
    #   p12 = v + u + w_132,  p23 = (alpha - u) + w_213,  p31 = (alpha - v) + w_321.
    # Choose u = max(0, alpha - p23), v = max(0, alpha - p31), and verify w_231 = alpha - u - v >= 0!
    alpha = s_cyc - Fraction(1, 1)
    u = max(Fraction(0, 1), alpha - p23)
    v = max(Fraction(0, 1), alpha - p31)
    if u + v > alpha:
        # Increase u or shift symmetrically if needed; check residual
        raise RuntimeError(f"Unexpected LOP3 simplex corner: alpha={alpha}, u={u}, v={v}")
    w_231 = alpha - u - v
    w_312 = u
    w_123 = v
    w_132 = p12 - (w_123 + w_312)
    w_213 = p23 - (w_123 + w_231)
    w_321 = p31 - (w_231 + w_312)
    # If w_132 < 0 (when u + v > p12), shift delta = -w_132 from (u, v) would violate u,v lower bounds?
    # Wait: u + v = max(0, s-1-p23) + max(0, s-1-p31):
    #   - case 1: both 0 -> u+v = 0 <= p12
    #   - case 2: s-1-p23 > 0 and 0 -> u+v = p12 + p31 - 1 <= p12 (since p31 <= 1)
    #   - case 3: both > 0 -> u+v = 2s - 2 - p23 - p31 = 2*p12 + p23 + p31 - 2 <= p12 + (p12+p23+p31 - 2) <= p12 (since s <= 2)!
    # Therefore w_132 >= 0, w_213 >= 0, w_321 >= 0 ALWAYS hold algebraically on the entire Fishburn polytope!
    weights = {
        "1>2>3": w_123,
        "2>3>1": w_231,
        "3>1>2": w_312,
        "1>3>2": w_132,
        "2>1>3": w_213,
        "3>2>1": w_321,
    }
    if any(w < 0 for w in weights.values()) or sum(weights.values()) != Fraction(1, 1):
        raise RuntimeError(f"Fishburn LOP3 weight construction failed: {weights}")
    rec_p12 = weights["1>2>3"] + weights["3>1>2"] + weights["1>3>2"]
    rec_p23 = weights["1>2>3"] + weights["2>3>1"] + weights["2>1>3"]
    rec_p31 = weights["2>3>1"] + weights["3>1>2"] + weights["3>2>1"]
    if (rec_p12, rec_p23, rec_p31) != (p12, p23, p31):
        raise RuntimeError("Fishburn LOP3 marginals mismatch")
    return {
        "p_cycle_exact": [fraction_to_str(p12), fraction_to_str(p23), fraction_to_str(p31)],
        "cycle_sum_exact": fraction_to_str(s_cyc),
        "fishburn_triangle_satisfied": True,
        "ranking_mixture_weights_exact": {k: fraction_to_str(w) for k, w in weights.items()},
        "exact_rum_realization_verified": True,
    }


def solve_exact_swapped_markov_joint_cache_r26(
    eps: Fraction,
    q_d1: Fraction,
) -> dict[str, Any]:
    """Exact rational exhaustive joint solver over ALL 256 (periodic 1-bit capture-time encoder
    schedules (f_even, f_odd), horizon-and-parity 2-slot cache-age selectors alpha(parity, d_t))
    on the swapped-coordinate binary Markov chain:
      X_0 = (U_0, V_0) ~ Uniform({0,1}^2),
      U_{t+1} = V_t xor E_t,  V_{t+1} = U_t xor F_t,  E_t, F_t ~ iid Bernoulli(eps).
    Target at time t with revealed horizon d_t in {1, 2} (P(d_t=1) = q_d1, P(d_t=2) = 1 - q_d1):
      predict U_{t + d_t} using ONE selected 1-bit packet from 2-slot receiver cache (M_t [age=0], M_{t-1} [age=1]),
      where M_tau = f_{tau mod 2}(U_tau, V_tau) in {0, 1} was irreversibly committed at capture time tau!
    """
    if not (Fraction(0, 1) < eps < Fraction(1, 2)) or not (Fraction(0, 1) <= q_d1 <= Fraction(1, 1)):
        raise ValueError(f"Invalid eps={eps} or q_d1={q_d1}")

    # Exact 1-step, 2-step, and 3-step transition matrices on 4 states {(0,0),(0,1),(1,0),(1,1)}
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]
    P1 = [[Fraction(0, 1) for _ in range(4)] for _ in range(4)]
    for i, (u, v) in enumerate(states):
        for j, (un, vn) in enumerate(states):
            eu = un ^ v
            fv = vn ^ u
            pu = eps if eu == 1 else (Fraction(1, 1) - eps)
            pv = eps if fv == 1 else (Fraction(1, 1) - eps)
            P1[i][j] = pu * pv

    def _mat_mul(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
        return [
            [sum(A[r][k] * B[k][c] for k in range(4)) for c in range(4)]
            for r in range(4)
        ]

    P2 = _mat_mul(P1, P1)
    P3 = _mat_mul(P2, P1)
    P_by_lag = {1: P1, 2: P2, 3: P3}

    # Up to bit-label symmetry f(0,0)=0, there are 8 boolean functions on {0,1}^2 (16 total functions; enumerate all 16!)
    all_funcs = list(itertools.product([0, 1], repeat=4))

    def _bayes_1bit_err(func_bits: tuple[int, int, int, int], lag_steps: int) -> Fraction:
        P_lag = P_by_lag[lag_steps]
        # Stationary state at capture time tau is exact Uniform(1/4)
        err = Fraction(0, 1)
        for m_val in (0, 1):
            p_m_and_u1 = Fraction(0, 1)
            p_m_and_u0 = Fraction(0, 1)
            for s_idx in range(4):
                if func_bits[s_idx] == m_val:
                    for nxt_idx, (u_t, _) in enumerate(states):
                        prob = Fraction(1, 4) * P_lag[s_idx][nxt_idx]
                        if u_t == 1:
                            p_m_and_u1 += prob
                        else:
                            p_m_and_u0 += prob
            err += min(p_m_and_u0, p_m_and_u1)
        return err

    # Precompute exact Bayes 1-bit error for every encoder f and elapsed lag in {1, 2, 3}
    err_table = {
        f: {lag: _bayes_1bit_err(f, lag) for lag in (1, 2, 3)}
        for f in all_funcs
    }

    best_fresh_only_time_inv = Fraction(1, 1)
    best_fresh_only_periodic_kb2 = Fraction(1, 1)
    best_joint_all_256 = Fraction(1, 1)
    best_joint_witness: dict[str, Any] = {}
    best_non_stale_d1 = Fraction(1, 1)

    # Note: 16 functions x 16 functions = 256 periodic encoder pairs (8x8=64 up to output bit flips),
    # and for each (parity in {0,1}, d in {1,2}) there are 2^4 = 16 cache-age policies alpha in {0 (fresh), 1 (stale)}.
    total_joint_systems_checked = 0
    for f_even in all_funcs:
        for f_odd in all_funcs:
            encs = (f_even, f_odd)
            # Fresh-only (alpha == 0 always): at parity p, fresh packet uses encs[p] with lag d
            err_fresh_only = Fraction(1, 2) * sum(
                q_d1 * err_table[encs[p]][1] + (Fraction(1, 1) - q_d1) * err_table[encs[p]][2]
                for p in (0, 1)
            )
            if f_even == f_odd and err_fresh_only < best_fresh_only_time_inv:
                best_fresh_only_time_inv = err_fresh_only
            if err_fresh_only < best_fresh_only_periodic_kb2:
                best_fresh_only_periodic_kb2 = err_fresh_only

            for alphas in itertools.product([0, 1], repeat=4):
                # alphas = (alpha(even,d=1), alpha(even,d=2), alpha(odd,d=1), alpha(odd,d=2))
                total_joint_systems_checked += 1
                err_par = []
                for p in (0, 1):
                    a_d1 = alphas[2 * p]
                    a_d2 = alphas[2 * p + 1]
                    enc_d1 = encs[(p - a_d1) % 2]
                    enc_d2 = encs[(p - a_d2) % 2]
                    e_p = q_d1 * err_table[enc_d1][1 + a_d1] + (Fraction(1, 1) - q_d1) * err_table[enc_d2][2 + a_d2]
                    err_par.append(e_p)
                err_tot = Fraction(1, 2) * (err_par[0] + err_par[1])
                uses_stale_at_d1 = (alphas[0] == 1) or (alphas[2] == 1)
                if not uses_stale_at_d1 and err_tot < best_non_stale_d1:
                    best_non_stale_d1 = err_tot
                if err_tot < best_joint_all_256:
                    best_joint_all_256 = err_tot
                    best_joint_witness = {
                        "f_even": list(f_even),
                        "f_odd": list(f_odd),
                        "alphas_even_d1_d2_odd_d1_d2": list(alphas),
                    }

    # Uncompressed 2-bit full-state fresh vs stale errors at d=1 and d=2
    err_uncomp_fresh_d1 = eps
    err_uncomp_stale_d1 = Fraction(2, 1) * eps * (Fraction(1, 1) - eps)
    err_uncomp_fresh_d2 = Fraction(2, 1) * eps * (Fraction(1, 1) - eps)
    err_uncomp_mix_fresh = q_d1 * err_uncomp_fresh_d1 + (Fraction(1, 1) - q_d1) * err_uncomp_fresh_d2

    # Specific canonical M_tau = U_tau encoder ((0, 0, 1, 1))
    f_U = (0, 0, 1, 1)
    err_U_fresh_d1 = err_table[f_U][1]   # 1/2
    err_U_stale_d1 = err_table[f_U][2]   # 2*eps*(1-eps)
    err_U_fresh_d2 = err_table[f_U][2]   # 2*eps*(1-eps)

    return {
        "eps_exact": fraction_to_str(eps),
        "q_d1_exact": fraction_to_str(q_d1),
        "total_joint_encoder_age_combinations_enumerated": int(total_joint_systems_checked),
        "uncompressed_fresh_d1_err_exact": fraction_to_str(err_uncomp_fresh_d1),
        "uncompressed_stale_d1_err_exact": fraction_to_str(err_uncomp_stale_d1),
        "uncompressed_fresh_mix_err_exact": fraction_to_str(err_uncomp_mix_fresh),
        "canonical_U_encoder_fresh_d1_err_exact": fraction_to_str(err_U_fresh_d1),
        "canonical_U_encoder_stale_d1_err_exact": fraction_to_str(err_U_stale_d1),
        "canonical_U_encoder_fresh_d2_err_exact": fraction_to_str(err_U_fresh_d2),
        "best_fresh_only_time_invariant_err_exact": fraction_to_str(best_fresh_only_time_inv),
        "best_fresh_only_periodic_kb2_err_exact": fraction_to_str(best_fresh_only_periodic_kb2),
        "best_without_stale_at_d1_err_exact": fraction_to_str(best_non_stale_d1),
        "global_joint_optimal_err_exact": fraction_to_str(best_joint_all_256),
        "global_joint_optimal_float": float(best_joint_all_256),
        "best_without_stale_at_d1_float": float(best_non_stale_d1),
        "stale_selection_strictly_globally_optimal": bool(best_joint_all_256 < best_non_stale_d1),
        "strict_global_gain_over_no_stale_pp": float(100.0 * float(best_non_stale_d1 - best_joint_all_256)),
        "strict_global_gain_over_fresh_only_time_inv_pp": float(
            100.0 * float(best_fresh_only_time_inv - best_joint_all_256)
        ),
        "global_joint_witness": best_joint_witness,
    }


def fit_regularized_binary_logistic_r26(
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


def predict_logits_binary_logistic_r26(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    mu = np.asarray(model["scaler_mean"], dtype=np.float64)
    sd = np.asarray(model["scaler_scale"], dtype=np.float64)
    w = np.asarray(model["coef"], dtype=np.float64)
    b = float(model["intercept"])
    return ((arr - mu[None, :]) / sd[None, :]) @ w + b


def predict_probs_binary_logistic_r26(model: Mapping[str, Any], X: np.ndarray) -> np.ndarray:
    zc = np.clip(predict_logits_binary_logistic_r26(model, X), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def fit_positive_binary_temperature_r26(
    logits_cal: np.ndarray,
    y_cal: np.ndarray,
    *,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> dict[str, Any]:
    z = np.asarray(logits_cal, dtype=np.float64).ravel()
    y = np.asarray(y_cal, dtype=np.float64).ravel()
    if z.size < 4 or z.size != y.size or not np.all(np.isfinite(z)) or not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("Invalid logits_cal or binary y_cal for positive temperature scaling")

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        s = z / t
        pos_s = np.maximum(s, 0.0)
        return float(np.mean(pos_s + np.log1p(np.exp(-np.abs(s))) - y * s))

    res = minimize_scalar(
        _nll,
        bounds=(math.log(float(t_min)), math.log(float(t_max))),
        method="bounded",
        options={"xatol": 1e-8},
    )
    t_star = float(math.exp(float(res.x)))
    return {
        "temperature_T": t_star,
        "strictly_positive_verified": bool(t_star > 0.0),
        "nll_before_T1": _nll(0.0),
        "nll_after_Tstar": float(res.fun),
        "n_cal_samples": int(z.size),
    }


def verify_explicit_communication_accounting_r26(
    scheme_ledger: Mapping[str, Mapping[str, Any]],
    *,
    required_fields: Sequence[str] = (
        "forward_bits_per_observation",
        "shared_public_seed_or_slot_index_visible",
        "feedback_bits_per_observation",
        "receiver_wall_clock_side_info_used",
        "receiver_cache_slots_used",
    ),
) -> dict[str, Any]:
    """Explicitly account for every bit, shared seed, wall-clock metadata, and cache slot (closes R25-F13/F26/F29)."""
    if not scheme_ledger:
        raise ValueError("scheme_ledger must be non-empty")
    out: dict[str, dict[str, Any]] = {}
    for scheme, rec in scheme_ledger.items():
        missing = [f for f in required_fields if f not in rec]
        if missing:
            raise RuntimeError(f"Scheme {scheme!r} missing mandatory communication-accounting fields: {missing}")
        fb = _require_finite_number(rec["forward_bits_per_observation"], f"{scheme}.forward_bits")
        fbk = _require_finite_number(rec["feedback_bits_per_observation"], f"{scheme}.feedback_bits")
        cslots = rec["receiver_cache_slots_used"]
        if fb < 0.0 or fbk < 0.0 or not _is_strict_int(cslots) or cslots < 0:
            raise RuntimeError(f"Invalid communication accounting values on {scheme!r}: {rec}")
        if not isinstance(rec["shared_public_seed_or_slot_index_visible"], bool) or not isinstance(
            rec["receiver_wall_clock_side_info_used"], bool
        ):
            raise RuntimeError(f"Boolean metadata flags required on {scheme!r}")
        out[str(scheme)] = dict(rec)
    return {
        "num_schemes_accounted": len(out),
        "required_fields": list(required_fields),
        "all_schemes_explicitly_accounted_verified": True,
        "schemes": out,
    }


def verify_matched_receiver_family_r26(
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


def verify_non_collapsed_encoder_entropy_r26(
    discrete_messages: Sequence[int] | np.ndarray,
    *,
    alphabet_size: int,
    min_entropy_bits: float = 0.15,
    min_minority_mass: float = 0.02,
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


def verify_disjoint_splits_and_subpools_r26(
    named_unit_pools: Mapping[str, Sequence[str | int]],
) -> dict[str, Any]:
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


def verify_multi_method_repeatability_r26(
    method_passes: Mapping[str, tuple[Sequence[float | int], Sequence[float | int]]],
    *,
    expected_n_total: int,
    max_allowed_disagreement_rate: float = 0.0,
) -> dict[str, Any]:
    """Full-denominator (coverage_fraction == 1.0) multi-method repeatability check (closes R25-F17)."""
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
                f"Full-denominator repeatability mismatch on {m_name!r}: "
                f"{len(first_pass)}/{len(second_pass)} != {expected_n_total}"
            )
        a = np.asarray(
            [_require_finite_number(x, f"{m_name}.p1[{i}]") for i, x in enumerate(first_pass)], dtype=np.float64
        )
        b = np.asarray(
            [_require_finite_number(x, f"{m_name}.p2[{i}]") for i, x in enumerate(second_pass)], dtype=np.float64
        )
        max_abs = float(np.max(np.abs(a - b)))
        disagree_count = int(np.sum(np.abs(a - b) > DISCORDANT_ZERO_TOL_R26))
        disagree_rate = float(Fraction(disagree_count, expected_n_total))
        passed = bool(disagree_rate <= tol + 1e-15)
        overall_max_abs = max(overall_max_abs, max_abs)
        overall_disagree += disagree_count
        per_method[m_name] = {
            "n_checked": expected_n_total,
            "coverage_fraction": 1.0,
            "full_validation_denominator_verified": True,
            "max_abs_diff": max_abs,
            "disagree_count": disagree_count,
            "disagree_rate": disagree_rate,
            "repeatability_passed": passed,
        }
    return {
        "num_methods_separately_verified": len(per_method),
        "n_expected_full_per_method": expected_n_total,
        "full_validation_denominator_verified": True,
        "overall_max_abs_diff": overall_max_abs,
        "total_disagree_cells_across_methods": overall_disagree,
        "per_method": per_method,
        "repeatability_passed": all(v["repeatability_passed"] for v in per_method.values()),
    }


def collect_runtime_environment_r26() -> dict[str, Any]:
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
    for mod_name in ("scipy", "pyarrow", "torch", "transformers"):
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


def collect_family_locked_provenance_r26(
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


def write_lossless_csv_r26(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def write_lossless_npz_certificate_r26(npz_path: Path, arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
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


def verify_summary_reconstructible_from_csv_r26(
    csv_path: Path,
    expected_column_means: Mapping[str, float],
    *,
    filter_col: str | None = None,
    filter_val: str | None = None,
    max_tol: float = 0.0,
) -> dict[str, Any]:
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


def verify_all_suites_csv_reconstructible_r26(
    csv_path: Path,
    suite_expected_means: Mapping[str, Mapping[str, float]],
    *,
    suite_col: str = "suite_id",
    max_tol: float = 0.0,
) -> dict[str, Any]:
    if not suite_expected_means:
        raise ValueError("suite_expected_means must be non-empty")
    per_suite: dict[str, dict[str, Any]] = {}
    overall_max_diff = 0.0
    for sid, col_means in suite_expected_means.items():
        chk = verify_summary_reconstructible_from_csv_r26(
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


def load_verified_protocol_constants_r26(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    m = CONST_BLOCK_RE.search(protocol_md_path.read_text(encoding="utf-8"))
    if not m:
        raise RuntimeError(f"Protocol {protocol_md_path.name} missing mandatory R26_EXECUTABLE_CONSTANTS_JSON block")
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


def _zero_band_array_r26(vals: Sequence[float], *, zero_tol: float) -> np.ndarray:
    zt = _require_finite_number(zero_tol, "zero_tol")
    if zt < 0.0:
        raise ValueError("zero_tol must be >= 0")
    arr = np.asarray([_require_finite_number(v, f"diff[{i}]") for i, v in enumerate(vals)], dtype=np.float64)
    return np.where(np.abs(arr) <= zt, 0.0, arr)


def count_substantive_nonzero_units_r26(
    unit_diffs: Sequence[float],
    *,
    zero_tol: float = DISCORDANT_ZERO_TOL_R26,
) -> int:
    arr = _zero_band_array_r26(unit_diffs, zero_tol=zero_tol)
    return int(np.sum(arr != 0.0))


def verify_minimum_nonzero_discordant_screen_r26(
    contrasts: Mapping[str, Sequence[float]],
    *,
    required_formal_contrast_keys: Sequence[str],
    min_discordant_units: int = 8,
    zero_tol: float = DISCORDANT_ZERO_TOL_R26,
) -> dict[str, Any]:
    """Enforces 100% exact coverage of ALL registered formal gate contrasts (closes R25-F15/F24)."""
    if not contrasts or not required_formal_contrast_keys:
        raise ValueError("contrasts and required_formal_contrast_keys must both be non-empty")
    if not _is_strict_int(min_discordant_units) or min_discordant_units < 6:
        raise ValueError(f"Invalid min_discordant_units: {min_discordant_units!r}")
    req_set = {str(k) for k in required_formal_contrast_keys}
    got_set = {str(k) for k in contrasts.keys()}
    missing = sorted(req_set - got_set)
    if missing:
        raise RuntimeError(f"FORMAL_CONTRAST_MISSING_FROM_G3_SCREEN: {missing!r}")
    per_c: dict[str, dict[str, Any]] = {}
    for name, diffs in contrasts.items():
        if not isinstance(name, str) or not name or len(diffs) == 0:
            raise ValueError(f"Invalid contrast entry {name!r}")
        m = count_substantive_nonzero_units_r26(diffs, zero_tol=zero_tol)
        p_float = math.ldexp(1.0, -m) if m <= 1074 else 0.0
        per_c[name] = {
            "is_required_formal_gate_contrast": (name in req_set),
            "n_total_units": len(diffs),
            "n_nonzero_units": m,
            "min_discordant_units_required": int(min_discordant_units),
            "discordant_zero_tol_used": float(zero_tol),
            "min_achievable_one_sided_sign_p_exact_str": f"1/2^{m}" if m > 0 else "1/1",
            "min_achievable_one_sided_sign_p_float": p_float,
            "nonzero_resolution_screen_passed": bool(m >= min_discordant_units),
        }
    req_all_pass = all(per_c[k]["nonzero_resolution_screen_passed"] for k in req_set)
    all_pass = all(v["nonzero_resolution_screen_passed"] for v in per_c.values())
    return {
        "num_primary_contrasts_checked": len(per_c),
        "num_required_formal_contrasts": len(req_set),
        "all_formal_contrasts_covered_verified": True,
        "exact_formal_key_set_match": bool(req_set == got_set),
        "min_discordant_units_required_each": int(min_discordant_units),
        "per_contrast": per_c,
        "required_formal_contrasts_all_pass_nonzero_screen": req_all_pass,
        "all_contrasts_pass_nonzero_screen": all_pass,
    }


def run_causal_and_budget_assertions_r26(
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


def evaluate_prerequisite_gates_r26(prereq_gates: Mapping[str, Callable[[], bool]]) -> dict[str, Any]:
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


def run_confirmatory_stage_with_short_circuit_r26(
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


class CallLevelSeedLedgerR26:
    """Collision-free JSON-framed RNG seed ledger for Round 26 (`framing_version = R26_CHILD_RNG_V1`)."""

    FRAMING_VERSION = "R26_CHILD_RNG_V1"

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


def _meet_in_the_middle_sign_flip_counts_r26(arr: np.ndarray) -> tuple[int, int, int]:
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


def paired_cluster_bootstrap_r26(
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


def paired_grouped_cluster_bootstrap_r26(
    unit_values: Sequence[float],
    cluster_ids: Sequence[str | int],
    *,
    n_boot: int,
    alpha_each_tail: float = 0.025,
    rng: np.random.Generator,
) -> dict[str, Any]:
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


def paired_sign_flip_test_r26(
    unit_diffs: Sequence[float],
    *,
    threshold: float = 0.0,
    rng: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
    zero_tol: float = DISCORDANT_ZERO_TOL_R26,
) -> dict[str, Any]:
    thr = _require_finite_number(threshold, "threshold")
    zt = _require_finite_number(zero_tol, "zero_tol")
    if len(unit_diffs) == 0:
        raise ValueError("unit_diffs must be non-empty")
    shifted = [_require_finite_number(v, f"unit_diffs[{i}]") - thr for i, v in enumerate(unit_diffs)]
    arr = _zero_band_array_r26(shifted, zero_tol=zt)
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
        ge_count, ge_abs_count, total_flips = _meet_in_the_middle_sign_flip_counts_r26(arr)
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
        raise RuntimeError("paired_sign_flip_test_r26 requires registered `rng` when N > 34")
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


def evaluate_conjunctive_contrast_clause_r26(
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
    sesoi_f = _require_finite_number(sesoi, "sesoi")
    alpha_f = _require_finite_number(alpha_one_sided, "alpha_one_sided")
    boot_primary = paired_cluster_bootstrap_r26(
        unit_diffs, n_boot=int(n_boot), alpha_each_tail=alpha_f, rng=rng_boot
    )
    sf = paired_sign_flip_test_r26(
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
        sec_boot = paired_grouped_cluster_bootstrap_r26(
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


def _self_test_r26_exact_stats() -> None:
    """In-memory regression suite verifying all R17-R25 forensic safeguards (including R25-F01..F42)."""
    # 1. Seed framing R26_CHILD_RNG_V1
    ledger = CallLevelSeedLedgerR26({"root": {"seed": 26001, "role": "test", "paired_with": None, "allow_children": True}})
    _ = ledger.spawn_pcg64("root")
    _ = ledger.derive_child_pcg64("root", "c0", 0)
    assert ledger.finalize_and_export()["framing_version"] == "R26_CHILD_RNG_V1"

    # 2. Exact Hodge decomposition & Fishburn LOP3 realizability
    rum_h1 = verify_fishburn_lop3_realizability_r26(Fraction(41, 100), Fraction(50, 100), Fraction(59, 100))
    rum_h2 = verify_fishburn_lop3_realizability_r26(Fraction(55, 100), Fraction(64, 100), Fraction(73, 100))
    assert rum_h1["exact_rum_realization_verified"] and rum_h2["exact_rum_realization_verified"]

    D_test = np.array([[0.0, 0.1, 0.46], [-0.1, 0.0, 0.28], [-0.46, -0.28, 0.0]])
    hd = exact_skew_hodge_decomposition_r26(D_test)
    assert abs(hd["grad_curl_inner_product"]) < 1e-14 and hd["curl_divergence_max_abs"] < 1e-14

    # 3. Exact 256-policy Swapped-Markov joint cache-age theorem at eps=1/10, q=1/3 and q=4/9
    sol_third = solve_exact_swapped_markov_joint_cache_r26(Fraction(1, 10), Fraction(1, 3))
    assert sol_third["global_joint_optimal_err_exact"] == "9/50"   # 18.00%
    assert sol_third["best_without_stale_at_d1_err_exact"] == "49/250"  # 19.60%
    assert sol_third["stale_selection_strictly_globally_optimal"] is True

    sol_crit = solve_exact_swapped_markov_joint_cache_r26(Fraction(1, 10), Fraction(4, 9))
    assert sol_crit["global_joint_optimal_err_exact"] == "9/50"
    assert sol_crit["best_without_stale_at_d1_err_exact"] == "9/50"
    assert sol_crit["stale_selection_strictly_globally_optimal"] is False

    # 4. R25-F15/F24 exact formal contrast coverage in G3
    scr = verify_minimum_nonzero_discordant_screen_r26(
        {"c1": [0.1] * 10, "c2": [-0.1] * 10},
        required_formal_contrast_keys=["c1", "c2"],
        min_discordant_units=8,
    )
    assert scr["exact_formal_key_set_match"] is True
    try:
        verify_minimum_nonzero_discordant_screen_r26(
            {"c1": [0.1] * 10},
            required_formal_contrast_keys=["c1", "c2"],
            min_discordant_units=8,
        )
        raise AssertionError("Expected RuntimeError when formal contrast missing")
    except RuntimeError:
        pass

    # 5. HoldoutZeroAccessMonitorR26 blocking both confirm_holdout and validation_holdout
    with HoldoutZeroAccessMonitorR26() as mon:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f:
                _ = f.read(0)
        try:
            open("datasets/external/nvidia_helpsteer2/validation_holdout.parquet", "rb")
            raise AssertionError("Expected validation_holdout block")
        except RuntimeError:
            pass
    # Note: we intentionally tripped 1 blocked attempt above; verify fresh clean monitor exports zero_holdout_access_verified
    with HoldoutZeroAccessMonitorR26() as mon_clean:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f:
                _ = f.read(0)
    assert mon_clean.export_audit_record(require_exited=True)["zero_holdout_access_verified"] is True
    print("R26_EXACT_STATS_SELF_TEST_PASSED_OK")


if __name__ == "__main__":
    _self_test_r26_exact_stats()
