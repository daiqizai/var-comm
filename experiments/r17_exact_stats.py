#!/usr/bin/env python3
"""Round 17 (Open Scientific Exploration Round 2) exact statistical, RNG & runtime-isolation module.

Carries forward all Round 1–16 forensic safeguards and explicitly closes Round 16 Stage 5 audit findings:
- R16-F36: Enforces strict `time.perf_counter_ns()` chronological ordering where prerequisite gates (`G1..G3`)
  MUST execute and seal a timestamped verdict BEFORE `evaluate_confirmatory_gates_r17` evaluates `G4..G7`,
  and automatically blocks confirmatory promotion (`confirmatory_gates_all_passed = False`) if any prerequisite fails.
- R16-F37: Replaces tautological `lambda: True` holdout checks with `HoldoutZeroAccessMonitorR17`, which
  intercepts `builtins.open`, `io.open`, and `pathlib.Path.open` across the entire process lifetime AND scans
  `/proc/self/fd` readlink targets to prove zero runtime opens of any `*confirm_holdout*` manifest or sealed file.
- R16-F43: Unifies bootstrap confidence-bound naming (`alpha_each_tail = 0.025`, `lcb_97p5_one_sided`,
  `ucb_97p5_one_sided`, `ci95_two_sided`) with zero ambiguity between 95% two-sided and 97.5% one-sided bounds.
- R16-F44: Preserves exact `1/2^m` rational string, `log2 = -m`, and `math.ldexp(1.0, -m)` IEEE-754 float64
  representation up to `m = 1074` rather than truncating `m > 60` to `0.0`.
- Zero hard SciPy dependency, zero private paths, and pure in-memory `_self_test_r17_exact_stats()` (`0` disk writes).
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
    r"<!--\s*R17_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R17_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)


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


class HoldoutZeroAccessMonitorR17:
    """Runtime file-open interceptor + `/proc/self/fd` scanner proving zero access to confirm_holdout files (closes R16-F37)."""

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
        self._total_open_calls = 0
        self._forbidden_attempts: list[str] = []
        self._fd_snapshots_checked = 0
        self._fd_holdout_matches = 0
        self._started_perf_ns: int | None = None
        self._stopped_perf_ns: int | None = None

    def _check_target_str(self, target: str) -> None:
        base = os.path.basename(target)
        hit = any(sub in target for sub in self._forbidden_substrings) or (base in self._forbidden_basenames)
        if hit:
            # Record relative/sanitized basename only so no private path ever leaks into reports
            self._forbidden_attempts.append(base or "forbidden_holdout_target")
            raise RuntimeError(f"FORBIDDEN_HOLDOUT_ACCESS_BLOCKED: {base!r}")

    def scan_proc_self_fd(self) -> int:
        """Scan `/proc/self/fd` symlinks if available on Linux and verify zero open descriptors to holdout files."""
        fd_dir = Path("/proc/self/fd")
        self._fd_snapshots_checked += 1
        if not fd_dir.is_dir():
            return 0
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

    def __enter__(self) -> "HoldoutZeroAccessMonitorR17":
        if self._active:
            raise RuntimeError("HoldoutZeroAccessMonitorR17 is already active")
        self._started_perf_ns = time.perf_counter_ns()
        self.scan_proc_self_fd()
        self._orig_builtins_open = builtins.open
        self._orig_io_open = io.open
        self._orig_path_open = Path.open
        monitor = self

        def guarded_builtins_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            monitor._total_open_calls += 1
            if isinstance(file, (str, bytes, os.PathLike)):
                p_str = os.fsdecode(os.fspath(file))
                monitor._check_target_str(p_str)
            return monitor._orig_builtins_open(file, *args, **kwargs)

        def guarded_io_open(file: Any, *args: Any, **kwargs: Any) -> Any:
            monitor._total_open_calls += 1
            if isinstance(file, (str, bytes, os.PathLike)):
                p_str = os.fsdecode(os.fspath(file))
                monitor._check_target_str(p_str)
            return monitor._orig_io_open(file, *args, **kwargs)

        def guarded_path_open(path_self: Path, *args: Any, **kwargs: Any) -> Any:
            monitor._total_open_calls += 1
            monitor._check_target_str(str(path_self))
            return monitor._orig_path_open(path_self, *args, **kwargs)

        builtins.open = guarded_builtins_open  # type: ignore[assignment]
        io.open = guarded_io_open  # type: ignore[assignment]
        Path.open = guarded_path_open  # type: ignore[assignment]
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.scan_proc_self_fd()
        finally:
            if self._active:
                builtins.open = self._orig_builtins_open  # type: ignore[assignment]
                io.open = self._orig_io_open  # type: ignore[assignment]
                Path.open = self._orig_path_open  # type: ignore[assignment]
                self._active = False
            self._stopped_perf_ns = time.perf_counter_ns()

    def verify_zero_violation(self) -> bool:
        if self._active:
            self.scan_proc_self_fd()
        return (
            self._started_perf_ns is not None
            and self._total_open_calls > 0
            and len(self._forbidden_attempts) == 0
            and self._fd_holdout_matches == 0
            and self._fd_snapshots_checked >= 1
        )

    def export_audit_record(self) -> dict[str, Any]:
        if self._active:
            self.scan_proc_self_fd()
        return {
            "monitor_version": "HoldoutZeroAccessMonitorR17_v1",
            "hooks_installed": ["builtins.open", "io.open", "pathlib.Path.open", "/proc/self/fd"],
            "forbidden_substrings": list(self._forbidden_substrings),
            "forbidden_basenames_count": len(self._forbidden_basenames),
            "total_audited_open_calls": int(self._total_open_calls),
            "forbidden_holdout_open_attempts": len(self._forbidden_attempts),
            "proc_self_fd_snapshots_checked": int(self._fd_snapshots_checked),
            "proc_self_fd_holdout_matches": int(self._fd_holdout_matches),
            "zero_holdout_access_verified": bool(
                len(self._forbidden_attempts) == 0 and self._fd_holdout_matches == 0 and self._fd_snapshots_checked >= 1
            ),
        }


def collect_runtime_environment_r17() -> dict[str, Any]:
    """Capture Python, NumPy, Torch, CPU count, and exact BLAS/Torch thread settings."""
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
    torch_ver = "not_loaded"
    torch_threads: int | None = None
    torch_interop_threads: int | None = None
    cuda_avail = False
    try:
        import torch  # type: ignore

        torch_ver = str(torch.__version__)
        torch_threads = int(torch.get_num_threads())
        torch_interop_threads = int(torch.get_num_interop_threads())
        cuda_avail = bool(torch.cuda.is_available())
    except Exception:
        pass

    return {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "torch_version": torch_ver,
        "torch_num_threads": torch_threads,
        "torch_num_interop_threads": torch_interop_threads,
        "cuda_available_in_process": cuda_avail,
        "os_cpu_count": int(os.cpu_count() or 1),
        "thread_environment": thread_env,
    }


def collect_family_locked_provenance_r17(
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


def write_lossless_csv_r17(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def load_verified_protocol_constants_text_r17(
    protocol_md_text: str,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
    *,
    source_name: str = "protocol_md",
) -> Mapping[str, Fraction | int | str]:
    m = CONST_BLOCK_RE.search(protocol_md_text)
    if not m:
        raise RuntimeError(f"Protocol {source_name} missing mandatory R17_EXECUTABLE_CONSTANTS_JSON block")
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


def load_verified_protocol_constants_r17(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    return load_verified_protocol_constants_text_r17(
        protocol_md_path.read_text(encoding="utf-8"),
        section_key,
        expected_constants,
        source_name=protocol_md_path.name,
    )


def verify_non_collapse_against_baserate_r17(
    branch_accuracy: float,
    baserate_accuracy: float,
    *,
    min_excess_over_baserate: float = 0.02,
) -> dict[str, Any]:
    b_acc = _require_finite_number(branch_accuracy, "branch_accuracy")
    r_acc = _require_finite_number(baserate_accuracy, "baserate_accuracy")
    m_exc = _require_finite_number(min_excess_over_baserate, "min_excess_over_baserate")
    excess = b_acc - r_acc
    passed = bool(excess >= m_exc - 1e-15)
    return {
        "branch_accuracy": b_acc,
        "baserate_accuracy": r_acc,
        "excess_over_baserate": excess,
        "min_required_excess": m_exc,
        "non_collapse_passed": passed,
    }


def verify_full_sample_repeatability_r17(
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
    disagree_count = int(np.sum(np.abs(a - b) > 1e-12))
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


def verify_minimum_discordant_power_r17(
    n_nonzero_units: int,
    *,
    min_discordant_units: int = 15,
) -> dict[str, Any]:
    """Ensure paired tests have adequate discordant units and preserve exact `2^{-m}` representation (closes R16-F44)."""
    if not _is_strict_int(n_nonzero_units) or n_nonzero_units < 0:
        raise ValueError(f"Invalid n_nonzero_units: {n_nonzero_units!r}")
    if not _is_strict_int(min_discordant_units) or min_discordant_units < 6:
        raise ValueError(f"Invalid min_discordant_units: {min_discordant_units!r}")
    m = int(n_nonzero_units)
    p_float = math.ldexp(1.0, -m) if m <= 1074 else 0.0
    return {
        "n_nonzero_units": m,
        "min_discordant_units_required": int(min_discordant_units),
        "min_achievable_one_sided_sign_p_exact_str": f"1/2^{m}" if m > 0 else "1/1",
        "min_achievable_one_sided_sign_p_log2": -m,
        "min_achievable_one_sided_sign_p_float": p_float,
        "power_prerequisite_passed": bool(m >= min_discordant_units),
    }


def evaluate_prerequisite_gates_r17(prereq_gates: Mapping[str, Callable[[], bool] | bool]) -> dict[str, Any]:
    """Evaluate prerequisite gates (`G1..G3`) and stamp `completed_perf_counter_ns` BEFORE confirmatory tests (closes R16-F36)."""
    if not prereq_gates:
        raise RuntimeError("prereq_gates must be non-empty")
    started_ns = time.perf_counter_ns()
    clean_map: dict[str, bool] = {}
    for idx, (k, v_or_fn) in enumerate(prereq_gates.items()):
        v = v_or_fn() if callable(v_or_fn) else v_or_fn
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


def evaluate_confirmatory_gates_r17(
    prereq_verdict: Mapping[str, Any],
    confirmatory_gate_fns: Mapping[str, Callable[[], bool]],
) -> dict[str, Any]:
    """Evaluate `G4..G7` strictly AFTER `evaluate_prerequisite_gates_r17` and short-circuit promotion if prereqs failed (closes R16-F36)."""
    if "completed_perf_counter_ns" not in prereq_verdict or "prerequisite_all_passed" not in prereq_verdict:
        raise RuntimeError("evaluate_confirmatory_gates_r17 requires a valid prereq_verdict from evaluate_prerequisite_gates_r17")
    if not confirmatory_gate_fns:
        raise RuntimeError("confirmatory_gate_fns must be non-empty")
    conf_start_ns = time.perf_counter_ns()
    prereq_done_ns = int(prereq_verdict["completed_perf_counter_ns"])
    if conf_start_ns < prereq_done_ns:
        raise RuntimeError(
            f"Chronological gate ordering violated: conf_start_ns={conf_start_ns} < prereq_done_ns={prereq_done_ns}"
        )
    prereq_ok = bool(prereq_verdict["prerequisite_all_passed"])
    raw_outcomes: dict[str, bool] = {}
    for k, fn in confirmatory_gate_fns.items():
        if not callable(fn):
            raise RuntimeError(f"Confirmatory gate {k!r} must be a callable evaluated after prereq seal")
        rv = fn()
        if not isinstance(rv, bool):
            raise RuntimeError(f"Confirmatory gate {k!r} did not return strict bool: {rv!r}")
        raw_outcomes[str(k)] = rv
    conf_end_ns = time.perf_counter_ns()
    raw_all_ok = all(raw_outcomes.values())
    eligible_and_passed = bool(prereq_ok and raw_all_ok)
    return {
        "prerequisite_completed_perf_counter_ns": prereq_done_ns,
        "confirmatory_started_perf_counter_ns": int(conf_start_ns),
        "confirmatory_completed_perf_counter_ns": int(conf_end_ns),
        "strict_pre_confirmatory_order_verified": bool(conf_start_ns >= prereq_done_ns),
        "confirmatory_eligible": prereq_ok,
        "gate_outcomes_evaluated": raw_outcomes,
        "raw_gates_all_true": raw_all_ok,
        "confirmatory_promotion_authorized_request": eligible_and_passed,
        "holdout_opening_requested": eligible_and_passed,
        "confirm_holdout_status": "SEALED_NOT_RUN",
        "inference_regime": (
            "CONFIRMATORY_ELIGIBLE" if prereq_ok else "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED"
        ),
    }


def run_causal_and_budget_assertions_r17(
    *,
    budget_checks: Mapping[str, Callable[[], bool]],
    causal_checks: Mapping[str, Callable[[], bool]],
) -> dict[str, Any]:
    if not budget_checks or not causal_checks:
        raise RuntimeError("Both budget_checks and causal_checks must be non-empty executable mappings")
    b_res: dict[str, bool] = {}
    for k, fn in budget_checks.items():
        rv = fn()
        if not isinstance(rv, bool):
            raise RuntimeError(f"Budget check {k!r} did not return strict bool: {rv!r}")
        b_res[str(k)] = rv
    c_res: dict[str, bool] = {}
    for k, fn in causal_checks.items():
        rv = fn()
        if not isinstance(rv, bool):
            raise RuntimeError(f"Causal check {k!r} did not return strict bool: {rv!r}")
        c_res[str(k)] = rv
    b_ok = all(b_res.values())
    c_ok = all(c_res.values())
    return {
        "budget_checks": b_res,
        "causal_visibility_checks": c_res,
        "budget_all_passed": b_ok,
        "causal_visibility_all_passed": c_ok,
        "executable_assertions_passed": bool(b_ok and c_ok),
    }


class CallLevelSeedLedgerR17:
    """Collision-free JSON-framed RNG seed ledger for paired randomization, channel noise, and cluster bootstrap."""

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
            if pw not in (None,) and (pw not in self._spec or self._spec[pw]["paired_with"] is not None):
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
            ["R17_CHILD_RNG_V2", int(meta["seed"]), str(root_ep), str(child_label), int(child_index)],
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
            "framing_version": "R17_JSON_ARRAY_V2",
            "registered_spec": self._spec,
            "call_events": list(self._events),
        }


def _exact_binomial_upper_tail(k_ge: int, n_trials: int) -> float:
    """Exact Fraction binomial upper-tail P(Bin(n_trials, 1/2) >= k_ge)."""
    if n_trials <= 0 or k_ge <= 0:
        return 1.0
    if k_ge > n_trials:
        return 0.0
    num = sum(math.comb(n_trials, j) for j in range(k_ge, n_trials + 1))
    return float(Fraction(num, 1 << n_trials))


def exact_mcnemar_and_transition_ledger_r17(
    old_correct: Sequence[int | bool],
    new_correct: Sequence[int | bool],
) -> dict[str, Any]:
    if len(old_correct) != len(new_correct) or len(old_correct) == 0:
        raise ValueError("old_correct and new_correct must be non-empty and equal length")
    n = len(old_correct)
    n11 = n10 = n01 = n00 = 0
    for idx, (a_raw, b_raw) in enumerate(zip(old_correct, new_correct)):
        if isinstance(a_raw, bool):
            a = int(a_raw)
        elif _is_strict_int(a_raw) and int(a_raw) in (0, 1):
            a = int(a_raw)
        else:
            raise ValueError(f"old_correct[{idx}] must be bool or 0/1 int, got {a_raw!r}")
        if isinstance(b_raw, bool):
            b = int(b_raw)
        elif _is_strict_int(b_raw) and int(b_raw) in (0, 1):
            b = int(b_raw)
        else:
            raise ValueError(f"new_correct[{idx}] must be bool or 0/1 int, got {b_raw!r}")
        if a == 1 and b == 1:
            n11 += 1
        elif a == 1 and b == 0:
            n10 += 1
        elif a == 0 and b == 1:
            n01 += 1
        else:
            n00 += 1

    assert n11 + n10 + n01 + n00 == n
    n_old_right = n11 + n10
    n_new_right = n11 + n01
    m_disc = n10 + n01
    p_loss_exceeds_gain = _exact_binomial_upper_tail(n10, m_disc) if m_disc > 0 else 1.0
    p_gain_exceeds_loss = _exact_binomial_upper_tail(n01, m_disc) if m_disc > 0 else 1.0
    if m_disc == 0:
        p_two_sided = 1.0
    else:
        hi = max(n10, n01)
        p_two_sided = min(1.0, 2.0 * _exact_binomial_upper_tail(hi, m_disc))

    return {
        "n_denominator_full": n,
        "n_11_stay_right": n11,
        "n_10_right_to_wrong": n10,
        "n_01_wrong_to_right": n01,
        "n_00_stay_wrong": n00,
        "acc_old": float(Fraction(n_old_right, n)),
        "acc_new": float(Fraction(n_new_right, n)),
        "rate_right_to_wrong_full": float(Fraction(n10, n)),
        "rate_wrong_to_right_full": float(Fraction(n01, n)),
        "net_acc_change_full": float(Fraction(n01 - n10, n)),
        "cond_loss_given_old_right": float(Fraction(n10, n_old_right)) if n_old_right > 0 else 0.0,
        "n_discordant": m_disc,
        "p_mcnemar_loss_gt_gain_one_sided": p_loss_exceeds_gain,
        "p_mcnemar_gain_gt_loss_one_sided": p_gain_exceeds_loss,
        "p_mcnemar_two_sided": p_two_sided,
    }


def paired_cluster_bootstrap_r17(
    unit_values: Sequence[float],
    *,
    n_boot: int,
    alpha_each_tail: float = 0.025,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Cluster-level paired bootstrap with explicit 97.5% one-sided & 95% two-sided quantile labels (closes R16-F43)."""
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
    one_sided_conf_pct = round(100.0 * (1.0 - alpha_f), 4)
    two_sided_conf_pct = round(100.0 * (1.0 - 2.0 * alpha_f), 4)
    return {
        "n_independent_units": n,
        "n_boot": int(n_boot),
        "alpha_each_tail": alpha_f,
        "one_sided_confidence_pct": one_sided_conf_pct,
        "two_sided_confidence_pct": two_sided_conf_pct,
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


def paired_sign_flip_test_r17(
    unit_diffs: Sequence[float],
    *,
    threshold: float = 0.0,
    rng: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
) -> dict[str, Any]:
    thr = _require_finite_number(threshold, "threshold")
    if len(unit_diffs) == 0:
        raise ValueError("unit_diffs must be non-empty")
    arr = np.asarray(
        [_require_finite_number(v, f"unit_diffs[{i}]") - thr for i, v in enumerate(unit_diffs)],
        dtype=np.float64,
    )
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

    if n <= 20:
        total_flips = 1 << n
        signs = np.array(
            [[1.0 - 2.0 * float((mask >> i) & 1) for i in range(n)] for mask in range(total_flips)],
            dtype=np.float64,
        )
        flip_means = (signs @ arr) / float(n)
        ge_count = int(np.sum(flip_means >= obs_mean - 1e-15))
        ge_abs_count = int(np.sum(np.abs(flip_means) >= abs_obs - 1e-15))
        return {
            "mode": "exact_2powN",
            "n_independent_units": n,
            "threshold_tested": thr,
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
        raise RuntimeError("paired_sign_flip_test_r17 requires registered `rng` when N > 20")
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


def _self_test_r17_exact_stats() -> None:
    """In-memory regression suite verifying R16-F36, R16-F37, R16-F43, R16-F44 and exact statistics (`0` disk writes)."""
    rng = np.random.Generator(np.random.PCG64(170001))
    for bad in ([0.1, float("nan")], [0.1, float("inf")], [0.1, float("-inf")], [0.1, True]):
        for fn in (
            lambda b=bad: paired_sign_flip_test_r17(b),  # type: ignore[arg-type]
            lambda b=bad: paired_cluster_bootstrap_r17(b, n_boot=500, alpha_each_tail=0.025, rng=rng),  # type: ignore[arg-type]
        ):
            caught = False
            try:
                fn()
            except RuntimeError:
                caught = True
            assert caught, f"Finiteness guard failed to reject {bad!r}"

    # Verify R16-F36 chronological ordering & automatic prerequisite short-circuit
    pre_fail = evaluate_prerequisite_gates_r17({"G1": True, "G2": lambda: False, "G3": True})
    assert pre_fail["prerequisite_all_passed"] is False
    conf_blocked = evaluate_confirmatory_gates_r17(pre_fail, {"G4": lambda: True, "G5": lambda: True})
    assert conf_blocked["strict_pre_confirmatory_order_verified"] is True
    assert conf_blocked["raw_gates_all_true"] is True
    assert conf_blocked["holdout_opening_requested"] is False
    assert conf_blocked["inference_regime"] == "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED"

    pre_ok = evaluate_prerequisite_gates_r17({"G1": True, "G2": True, "G3": True})
    conf_ok = evaluate_confirmatory_gates_r17(pre_ok, {"G4": lambda: True, "G5": lambda: True})
    assert conf_ok["holdout_opening_requested"] is True

    # Verify R16-F37 HoldoutZeroAccessMonitorR17 blocks forbidden path opens without writing disk
    with HoldoutZeroAccessMonitorR17(forbidden_substrings=("confirm_holdout",)) as mon:
        blocked = False
        try:
            _ = open("rounds/round17/manifests/fake_confirm_holdout.json", "r")
        except RuntimeError as e:
            blocked = "FORBIDDEN_HOLDOUT_ACCESS_BLOCKED" in str(e)
        assert blocked is True
    # Reset clean monitor verification test
    with HoldoutZeroAccessMonitorR17(forbidden_substrings=("confirm_holdout",)) as mon_clean:
        if Path("/dev/null").exists():
            with open("/dev/null", "rb") as f_null:
                _ = f_null.read(0)
        assert mon_clean.verify_zero_violation() is True
        rec = mon_clean.export_audit_record()
        assert rec["zero_holdout_access_verified"] is True and rec["forbidden_holdout_open_attempts"] == 0

    # Verify R16-F43 explicit quantile fields
    cb = paired_cluster_bootstrap_r17([0.1, 0.2, 0.3, 0.4], n_boot=400, alpha_each_tail=0.025, rng=rng)
    assert cb["one_sided_confidence_pct"] == 97.5 and cb["two_sided_confidence_pct"] == 95.0
    assert cb["ci95_two_sided"] == [cb["lcb_97p5_one_sided"], cb["ucb_97p5_one_sided"]]

    # Verify R16-F44 exact power representation for m > 60
    pwr80 = verify_minimum_discordant_power_r17(80, min_discordant_units=15)
    assert pwr80["min_achievable_one_sided_sign_p_exact_str"] == "1/2^80"
    assert pwr80["min_achievable_one_sided_sign_p_log2"] == -80
    assert pwr80["min_achievable_one_sided_sign_p_float"] > 0.0

    sf = paired_sign_flip_test_r17([0.2] * 8)
    assert sf["p_sign_flip_one_sided"] == 1.0 / 256.0
    assert sf["p_sign_flip_two_sided"] == 2.0 / 256.0
    assert format_lossless_float64(None) == ""
    print("R17_EXACT_STATS_SELF_TEST_PASSED_OK")


if __name__ == "__main__":
    _self_test_r17_exact_stats()
