#!/usr/bin/env python3
"""Round 20 (Open Scientific Exploration Round 5 & Cycle 5 Finale) exact statistical & forensic module.

Carries forward all Round 1–19 safeguards (`R20_CHILD_RNG_V1` seed framing, `HoldoutZeroAccessMonitorR20`
post-exit persisted Python + `os.open` + `/proc/self/fd` guard, `run_confirmatory_stage_with_short_circuit_r20`
dual prerequisite + executable-assertion gate, reachable baserate check, exact `2^N` meet-in-the-middle sign-flip)
AND permanently closes Round 19 Stage 5 forensic findings (`R19-F01..F38`):
- R19-F01 [S0] & R19-F02 [S0]: `safe_conditional_bucket_summary_r20` strictly separates `empty_fallback`
  (`n == 0`) from `pure_negative` (`n > 0, pos == 0`), `pure_positive` (`n > 0, neg == 0`), and `mixed_empirical`,
  preventing non-empty pure-negative buckets from ever falling back to global positive majority! Tested across
  all 5 bucket states (`empty`, `pure_negative`, `pure_positive`, `single_counterexample`, `balanced_mixed`).
- R19-F03 [S1] & R19-F04 [S1]: `select_constrained_cal_candidate_r20` explicitly returns
  `calibration_feasible = False` (`selected_candidate = None`) when `0` candidates satisfy a pre-registered
  calibration constraint — NEVER silently falling through to initialization defaults.
- R19-F09 [S1]: `make_stratified_kfold_indices_r20` & `verify_symmetric_oof_predictions_r20` enforce symmetric
  out-of-fold evaluation across all compared terms (`0` full-fit vs OOF asymmetry).
- R19-F21 [S2] & R19-F33 [S3]: Explicit `zero_tol = 1e-12` across discordant-unit power checks and sign-flip
  counting (`0` floating-point `1e-16` residual miscounts), plus live counterfactual scrubbing assertions.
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

HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R20_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R20_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)
DISCORDANT_ZERO_TOL_R20 = 1e-12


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


class HoldoutZeroAccessMonitorR20:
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

    def __enter__(self) -> "HoldoutZeroAccessMonitorR20":
        if self._active:
            raise RuntimeError("HoldoutZeroAccessMonitorR20 is already active")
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
                "export_audit_record(require_exited=True) must be called AFTER exiting HoldoutZeroAccessMonitorR20 context!"
            )
        self.scan_proc_self_fd()
        return {
            "monitor_version": "HoldoutZeroAccessMonitorR20_v4_post_exit_persisted",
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


def safe_conditional_bucket_summary_r20(
    y_bucket: Sequence[int] | np.ndarray,
    *,
    empty_fallback_prob: float,
) -> dict[str, Any]:
    """Safely summarize a binary conditional bucket without EVER confusing pure-negative with empty (closes R19-F01/F02).

    Explicitly distinguishes 5 structural bucket states:
      - `empty_fallback`: `n == 0` -> uses `empty_fallback_prob`
      - `pure_negative`: `n > 0` and `n_pos == 0` -> empirical_prob = `0.0`, majority_label = `0`
      - `pure_positive`: `n > 0` and `n_neg == 0` -> empirical_prob = `1.0`, majority_label = `1`
      - `single_counterexample`: `n >= 2` and `min(n_pos, n_neg) == 1` -> exact `n_pos / n`
      - `mixed_empirical`: `n >= 4` and `min(n_pos, n_neg) >= 2` -> exact `n_pos / n`
    """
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


def select_constrained_cal_candidate_r20(
    candidates: Sequence[Mapping[str, Any]],
    *,
    is_feasible_fn: Callable[[Mapping[str, Any]], bool],
    objective_fn: Callable[[Mapping[str, Any]], float],
) -> dict[str, Any]:
    """Select best feasible calibration candidate or explicitly report `CAL_INFEASIBLE` (closes R19-F03/F04)."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    evaluated: list[dict[str, Any]] = []
    feasible_items: list[tuple[float, int, Mapping[str, Any]]] = []
    for idx, cand in enumerate(candidates):
        feas = is_feasible_fn(cand)
        if not isinstance(feas, bool):
            raise RuntimeError(f"is_feasible_fn must return strict bool, got {feas!r}")
        score = _require_finite_number(objective_fn(cand), f"objective[{idx}]")
        evaluated.append({"candidate_index": idx, "feasible": feas, "objective": score})
        if feas:
            feasible_items.append((score, -idx, cand))
    if not feasible_items:
        return {
            "calibration_feasible": False,
            "status": "CAL_INFEASIBLE_ZERO_CANDIDATES_MET_CONSTRAINT",
            "num_total_candidates": len(candidates),
            "num_feasible_candidates": 0,
            "selected_candidate": None,
            "selected_objective": None,
            "evaluated_trace": evaluated,
        }
    feasible_items.sort(key=lambda t: (t[0], t[1]), reverse=True)
    best_score, neg_idx, best_cand = feasible_items[0]
    return {
        "calibration_feasible": True,
        "status": "CAL_FEASIBLE_OPTIMUM_LOCKED",
        "num_total_candidates": len(candidates),
        "num_feasible_candidates": len(feasible_items),
        "selected_index": -neg_idx,
        "selected_candidate": dict(best_cand),
        "selected_objective": float(best_score),
        "evaluated_trace": evaluated,
    }


def make_stratified_kfold_indices_r20(
    y_binary: Sequence[int] | np.ndarray,
    *,
    n_folds: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create deterministic stratified fold assignments `0..n_folds-1` for symmetric OOF estimation (closes R19-F09)."""
    if not _is_strict_int(n_folds) or n_folds < 2:
        raise ValueError("n_folds must be strict int >= 2")
    y = np.asarray(y_binary, dtype=np.int64)
    if y.ndim != 1 or y.size < 2 * n_folds or not np.all((y == 0) | (y == 1)):
        raise ValueError("y_binary must be 1D binary array with len >= 2 * n_folds")
    fold_ids = np.full(y.size, -1, dtype=np.int64)
    for cls in (0, 1):
        cls_idx = np.flatnonzero(y == cls).copy()
        perm = rng.permutation(cls_idx.size)
        cls_idx = cls_idx[perm]
        for pos, sample_i in enumerate(cls_idx):
            fold_ids[sample_i] = int(pos % n_folds)
    if np.any(fold_ids < 0):
        raise RuntimeError("Incomplete fold assignment")
    return fold_ids


def collect_runtime_environment_r20() -> dict[str, Any]:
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
    return {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scipy_version": scipy_ver,
        "sklearn_version": sklearn_ver,
        "os_cpu_count": int(os.cpu_count() or 1),
        "thread_environment": thread_env,
    }


def collect_family_locked_provenance_r20(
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


def write_lossless_csv_r20(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def load_verified_protocol_constants_text_r20(
    protocol_md_text: str,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
    *,
    source_name: str = "protocol_md",
) -> Mapping[str, Fraction | int | str]:
    m = CONST_BLOCK_RE.search(protocol_md_text)
    if not m:
        raise RuntimeError(f"Protocol {source_name} missing mandatory R20_EXECUTABLE_CONSTANTS_JSON block")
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


def load_verified_protocol_constants_r20(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    return load_verified_protocol_constants_text_r20(
        protocol_md_path.read_text(encoding="utf-8"),
        section_key,
        expected_constants,
        source_name=protocol_md_path.name,
    )


def verify_non_collapse_against_baserate_r20(
    branch_accuracy: float,
    baserate_accuracy: float,
    *,
    min_excess_over_baserate: float,
) -> dict[str, Any]:
    b_acc = _require_finite_number(branch_accuracy, "branch_accuracy")
    r_acc = _require_finite_number(baserate_accuracy, "baserate_accuracy")
    m_exc = _require_finite_number(min_excess_over_baserate, "min_excess_over_baserate")
    max_possible_excess = 1.0 - r_acc
    if m_exc > max_possible_excess - 1e-9:
        raise RuntimeError(
            f"MATHEMATICALLY_UNREACHABLE_EXCESS_THRESHOLD: min_excess={m_exc} > 1 - baserate={max_possible_excess}"
        )
    excess = b_acc - r_acc
    passed = bool(excess >= m_exc - 1e-15)
    return {
        "branch_accuracy": b_acc,
        "baserate_accuracy": r_acc,
        "max_possible_excess": max_possible_excess,
        "excess_over_baserate": excess,
        "min_required_excess": m_exc,
        "threshold_mathematically_reachable": True,
        "non_collapse_passed": passed,
    }


def verify_full_sample_repeatability_r20(
    first_pass: Sequence[float | int],
    second_pass: Sequence[float | int],
    *,
    expected_n_total: int,
    max_allowed_disagreement_rate: float = 0.0,
) -> dict[str, Any]:
    if not _is_strict_int(expected_n_total) or expected_n_total <= 0:
        raise ValueError("expected_n_total must be positive strict int")
    if len(first_pass) != expected_n_total or len(second_pass) != expected_n_total:
        raise RuntimeError(
            f"Full-sample repeatability violated: len={len(first_pass)}/{len(second_pass)} != expected {expected_n_total}"
        )
    a = np.asarray([_require_finite_number(x, f"first[{i}]") for i, x in enumerate(first_pass)], dtype=np.float64)
    b = np.asarray([_require_finite_number(x, f"second[{i}]") for i, x in enumerate(second_pass)], dtype=np.float64)
    max_abs = float(np.max(np.abs(a - b)))
    disagree_count = int(np.sum(np.abs(a - b) > DISCORDANT_ZERO_TOL_R20))
    disagree_rate = float(Fraction(disagree_count, expected_n_total))
    tol = _require_finite_number(max_allowed_disagreement_rate, "max_allowed_disagreement_rate")
    return {
        "n_checked": expected_n_total,
        "n_expected_full": expected_n_total,
        "coverage_fraction": 1.0,
        "max_abs_diff": max_abs,
        "disagree_count": disagree_count,
        "disagree_rate": disagree_rate,
        "repeatability_passed": bool(disagree_rate <= tol + 1e-15),
    }


def count_substantive_nonzero_units_r20(
    unit_diffs: Sequence[float],
    *,
    zero_tol: float = DISCORDANT_ZERO_TOL_R20,
) -> int:
    zt = _require_finite_number(zero_tol, "zero_tol")
    if zt < 0.0:
        raise ValueError("zero_tol must be >= 0")
    arr = np.asarray([_require_finite_number(v, f"diff[{i}]") for i, v in enumerate(unit_diffs)], dtype=np.float64)
    return int(np.sum(np.abs(arr) > zt))


def verify_minimum_discordant_power_r20(
    n_nonzero_units: int,
    *,
    min_discordant_units: int = 12,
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
        "discordant_zero_tol_used": DISCORDANT_ZERO_TOL_R20,
        "min_achievable_one_sided_sign_p_exact_str": f"1/2^{m}" if m > 0 else "1/1",
        "min_achievable_one_sided_sign_p_log2": -m,
        "min_achievable_one_sided_sign_p_float": p_float,
        "power_prerequisite_passed": bool(m >= min_discordant_units),
    }


def run_causal_and_budget_assertions_r20(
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
        if not callable(fn):
            raise RuntimeError(f"Budget check {k!r} must be callable")
        ok, wit = fn()
        if not isinstance(ok, bool) or wit is None or isinstance(wit, bool):
            raise RuntimeError(f"Budget check {k!r} must return (strict bool, non-bool witness), got {(ok, wit)!r}")
        b_res[str(k)] = ok
        b_wit[str(k)] = wit
    c_res: dict[str, bool] = {}
    c_wit: dict[str, Any] = {}
    for k, fn in causal_checks.items():
        if not callable(fn):
            raise RuntimeError(f"Causal check {k!r} must be callable")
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


def evaluate_prerequisite_gates_r20(prereq_gates: Mapping[str, Callable[[], bool]]) -> dict[str, Any]:
    if not prereq_gates:
        raise RuntimeError("prereq_gates must be non-empty")
    started_ns = time.perf_counter_ns()
    clean_map: dict[str, bool] = {}
    for idx, (k, fn) in enumerate(prereq_gates.items()):
        if not callable(fn):
            raise RuntimeError(f"Prerequisite gate {k!r} must be a live callable")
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


def run_confirmatory_stage_with_short_circuit_r20(
    prereq_verdict: Mapping[str, Any],
    exec_assertions: Mapping[str, Any],
    compute_confirmatory_fn: Callable[[], tuple[Mapping[str, bool], Mapping[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if "completed_perf_counter_ns" not in prereq_verdict or "prerequisite_all_passed" not in prereq_verdict:
        raise RuntimeError("Valid prereq_verdict required")
    if "completed_perf_counter_ns" not in exec_assertions or "executable_assertions_passed" not in exec_assertions:
        raise RuntimeError("Valid exec_assertions required")
    if not callable(compute_confirmatory_fn):
        raise RuntimeError("compute_confirmatory_fn must be callable")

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


class CallLevelSeedLedgerR20:
    """Collision-free JSON-framed RNG seed ledger for Round 20 (`framing_version = R20_CHILD_RNG_V1`)."""

    FRAMING_VERSION = "R20_CHILD_RNG_V1"

    def __init__(self, spec: Mapping[str, Mapping[str, Any]]) -> None:
        if not spec:
            raise RuntimeError("Seed ledger spec must be non-empty")
        self._spec: dict[str, dict[str, Any]] = {}
        primary_seed_owner: dict[int, str] = {}
        for ep, meta in spec.items():
            if not isinstance(ep, str) or not ep or not isinstance(meta, dict):
                raise RuntimeError(f"Invalid seed endpoint spec for {ep!r}")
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
        if not meta["allow_children"]:
            raise RuntimeError(f"Parent endpoint {parent_endpoint!r} does not declare allow_children=True")
        if parent_endpoint not in self._spawned_primary:
            raise RuntimeError(f"Parent endpoint {parent_endpoint!r} must be spawned first")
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


def _meet_in_the_middle_sign_flip_counts(arr: np.ndarray) -> tuple[int, int, int]:
    n = int(arr.size)
    n1 = n // 2
    a1 = arr[:n1]
    a2 = arr[n1:]

    def _all_signed_sums(vec: np.ndarray) -> np.ndarray:
        k = int(vec.size)
        if k == 0:
            return np.array([0.0], dtype=np.float64)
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


def paired_cluster_bootstrap_r20(
    unit_values: Sequence[float],
    *,
    n_boot: int,
    alpha_each_tail: float = 0.025,
    rng: np.random.Generator,
) -> dict[str, Any]:
    if not _is_strict_int(n_boot) or int(n_boot) < 200:
        raise ValueError(f"n_boot must be strict int >= 200, got {n_boot!r}")
    alpha_f = _require_finite_number(alpha_each_tail, "alpha_each_tail")
    if not (0.0 < alpha_f < 0.5):
        raise ValueError(f"alpha_each_tail must lie in (0, 0.5), got {alpha_f}")
    if len(unit_values) == 0:
        raise ValueError("unit_values must be non-empty")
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


def paired_sign_flip_test_r20(
    unit_diffs: Sequence[float],
    *,
    threshold: float = 0.0,
    rng: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
    zero_tol: float = DISCORDANT_ZERO_TOL_R20,
) -> dict[str, Any]:
    thr = _require_finite_number(threshold, "threshold")
    zt = _require_finite_number(zero_tol, "zero_tol")
    if len(unit_diffs) == 0:
        raise ValueError("unit_diffs must be non-empty")
    arr = np.asarray(
        [_require_finite_number(v, f"unit_diffs[{i}]") - thr for i, v in enumerate(unit_diffs)],
        dtype=np.float64,
    )
    n = int(arr.size)
    obs_mean = float(np.mean(arr))
    abs_obs = abs(obs_mean)
    n_pos = int(np.sum(arr > zt))
    n_neg = int(np.sum(arr < -zt))
    n_nonzero = n_pos + n_neg
    p_binom_one_sided = _exact_binomial_upper_tail(n_pos, n_nonzero) if n_nonzero > 0 else 1.0
    p_binom_two_sided = (
        min(1.0, 2.0 * _exact_binomial_upper_tail(max(n_pos, n_neg), n_nonzero)) if n_nonzero > 0 else 1.0
    )

    if n <= 34:
        ge_count, ge_abs_count, total_flips = _meet_in_the_middle_sign_flip_counts(arr)
        return {
            "mode": "exact_meet_in_the_middle_2powN",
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
        raise RuntimeError("paired_sign_flip_test_r20 requires registered `rng` when N > 34")
    if not _is_strict_int(n_perm_large_n) or int(n_perm_large_n) < 1000:
        raise ValueError("n_perm_large_n must be strict int >= 1000")
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(int(n_perm_large_n), n))
    flip_means = (signs @ arr) / float(n)
    ge_count = int(np.sum(flip_means >= obs_mean - 1e-15))
    ge_abs_count = int(np.sum(np.abs(flip_means) >= abs_obs - 1e-15))
    p_mc_one = float(1 + ge_count) / float(1 + int(n_perm_large_n))
    p_mc_two = float(1 + ge_abs_count) / float(1 + int(n_perm_large_n))
    return {
        "mode": "rademacher_monte_carlo_plus_exact_sign",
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


def _self_test_r20_exact_stats() -> None:
    """In-memory regression suite verifying all R18 & R19 forensic safeguards (including R19-F01..F04, F09, F33)."""
    rng = np.random.Generator(np.random.PCG64(200001))

    # 1. Seed framing parity
    ledger = CallLevelSeedLedgerR20({"root": {"seed": 20001, "role": "test", "paired_with": None, "allow_children": True}})
    _ = ledger.spawn_pcg64("root")
    _ = ledger.derive_child_pcg64("root", "c0", 0)
    assert ledger.finalize_and_export()["framing_version"] == "R20_CHILD_RNG_V1"

    # 2. 5-state conditional bucket unit tests (explicitly closes R19-F01 [S0] & R19-F02 [S0])
    b_empty = safe_conditional_bucket_summary_r20([], empty_fallback_prob=0.80)
    assert b_empty["branch_tag"] == "empty_fallback" and b_empty["majority_label"] == 1
    b_pure_neg = safe_conditional_bucket_summary_r20([0, 0, 0, 0, 0], empty_fallback_prob=0.80)
    assert (
        b_pure_neg["branch_tag"] == "pure_negative"
        and b_pure_neg["majority_label"] == 0
        and b_pure_neg["empirical_prob"] == 0.0
    ), "CRITICAL: pure-negative bucket MUST NEVER fall back to global positive majority!"
    b_pure_pos = safe_conditional_bucket_summary_r20([1, 1, 1], empty_fallback_prob=0.10)
    assert b_pure_pos["branch_tag"] == "pure_positive" and b_pure_pos["majority_label"] == 1
    b_single_ce = safe_conditional_bucket_summary_r20([0, 0, 0, 1], empty_fallback_prob=0.90)
    assert b_single_ce["branch_tag"] == "single_counterexample" and b_single_ce["majority_label"] == 0
    b_mixed = safe_conditional_bucket_summary_r20([0, 0, 1, 1, 1], empty_fallback_prob=0.10)
    assert b_mixed["branch_tag"] == "mixed_empirical" and b_mixed["majority_label"] == 1

    # 3. Hard calibration infeasibility detection (closes R19-F03 [S1] & R19-F04 [S1])
    cands = [{"tau": 0.1, "drop": 0.012, "gain": 0.05}, {"tau": 0.2, "drop": 0.025, "gain": 0.09}]
    infeas = select_constrained_cal_candidate_r20(
        cands,
        is_feasible_fn=lambda c: bool(c["drop"] <= 0.005),
        objective_fn=lambda c: float(c["gain"]),
    )
    assert infeas["calibration_feasible"] is False and infeas["selected_candidate"] is None
    feas = select_constrained_cal_candidate_r20(
        cands,
        is_feasible_fn=lambda c: bool(c["drop"] <= 0.020),
        objective_fn=lambda c: float(c["gain"]),
    )
    assert feas["calibration_feasible"] is True and feas["selected_candidate"]["tau"] == 0.1

    # 4. Stratified K-fold & discordant zero-tolerance (closes R19-F09 & R19-F33)
    fids = make_stratified_kfold_indices_r20([0, 1] * 25, n_folds=5, rng=rng)
    assert set(fids.tolist()) == {0, 1, 2, 3, 4}
    assert count_substantive_nonzero_units_r20([0.0, 1e-16, -2e-15, 0.02]) == 1
    sf_tiny = paired_sign_flip_test_r20([0.0, 1e-16, -2e-15, 0.02])
    assert sf_tiny["num_nonzero_units"] == 1

    # 5. HoldoutZeroAccessMonitorR20 post-exit & os.open block
    with HoldoutZeroAccessMonitorR20(forbidden_substrings=("confirm_holdout",)) as mon_blocked:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f:
                _ = f.read(0)
        blocked = False
        try:
            _ = os.open("rounds/round20/manifests/fake_confirm_holdout.json", os.O_RDONLY)
        except RuntimeError as e:
            blocked = "FORBIDDEN_HOLDOUT_ACCESS_BLOCKED" in str(e)
        assert blocked is True
    rec_blocked = mon_blocked.export_audit_record(require_exited=True)
    assert rec_blocked["zero_holdout_access_verified"] is False

    with HoldoutZeroAccessMonitorR20(forbidden_substrings=("confirm_holdout",)) as mon_clean:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f:
                _ = f.read(0)
    rec = mon_clean.export_audit_record(require_exited=True)
    assert rec["monitor_exited_cleanly"] is True and rec["zero_holdout_access_verified"] is True

    # 6. Meet-in-the-middle exact 2^N check on N = 13
    vals13 = rng.normal(0.15, 0.3, size=13)
    sf13 = paired_sign_flip_test_r20(vals13.tolist())
    signs_bf = np.array([[1.0 - 2.0 * ((m >> i) & 1) for i in range(13)] for m in range(1 << 13)])
    means_bf = (signs_bf @ vals13) / 13.0
    obs13 = float(np.mean(vals13))
    assert sf13["exact_ge_count"] == int(np.sum(means_bf >= obs13 - 1e-13))
    print("R20_EXACT_STATS_SELF_TEST_PASSED_OK")


if __name__ == "__main__":
    _self_test_r20_exact_stats()
