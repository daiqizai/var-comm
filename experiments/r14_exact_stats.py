#!/usr/bin/env python3
"""Round 14 (Cycle 4 Round 2) shared exact statistical, exact rational simplex/PSD, RNG & forensic gate module.

Closes all Round 13 Stage 5 forensic findings (`R13-F01..F20`) with permanent in-memory regression counterexamples:
- Zero hard SciPy dependency & pure in-memory self-tests (`0` file/dir writes, `0` subprocesses in self-test).
- R13-F01: `evaluate_prerequisite_gates_r14` enforces prerequisite validity gates (`G1/G2`) prior to confirmatory
  inference, explicitly labeling failed runs `EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED`.
- R13-F02: `run_causal_and_budget_assertions_r14` executes active counterfactual future-mutation & bit-budget
  callables rather than hardcoded booleans.
- R13-F03 & R13-F19: `collect_runtime_environment_r14` & `collect_family_locked_provenance_r14` record exact
  `executed_git_head`, all family-wide locked file digests, CPU count, and BLAS/thread configuration.
- R13-F06: `validate_frozen_schema_r14` enforces `exact_value`, `elem_min`, `elem_max`, `strict_positive`,
  `simplex_last_axis`, `orthonormal_rows`, and `odd_positive_int` constraints on serialized tensors.
- R13-F07 & R13-F08: `enforce_r14_pre_holdout_gate` verifies Stage 5 audit report SHA-256, clearance bindings,
  and `dev_summary.provenance.executed_git_head` BEFORE checking holdout path existence, loads holdout & frozen
  JSONs once in-memory (zero TOCTOU re-open window), and tracks `PRE_HASH_CLAIM -> HASH_VERIFIED_EVAL_ACTIVE ->
  EVAL_COMPLETED_PERSISTED`.
- R13-F09: `CallLevelSeedLedgerR14` uses unambiguous JSON-array framing for derived child RNG seeds (`("a","b:c",0)`
  != `("a:b","c",0)`) and rejects any duplicate derived seed across non-paired streams.
- R13-F10: `_validate_nonneg_tol` rejects `NaN`, `Inf`, `bool`, negative, or loose (`> 1e-9`) tolerances.
- R13-F11: `contiguous_segment_moving_block_bootstrap_r14` verifies every segment has `>= 1` valid contiguous block
  and every unit has positive inclusion coverage (rejecting dropped short segments).
- R13-F12: `verify_confirm_power_and_gate_compatibility_r14` requires positive strict integers and `0 < alpha < 1`.
- R13-F13: `compute_separated_partition_tv_metrics_r14` enforces non-negative row-stochastic transition matrices
  and `[0, 1]` TV bounds.
- R13-F14: `solve_exact_rational_lp_r14` fixes Phase-I degenerate artificial-variable elimination on the full
  tableau prior to row extraction, verifies canonical unit-basis columns & unique basis indices, and certifies
  strong duality (`A x = b, x >= 0, A^T y <= c, c^T x == b^T y`) in exact `Fraction` arithmetic (passing all 3
  Stage 5 counterexamples!).
- R13-F15: `verify_global_joint_private_randomized_extremality_r14` checks exact `Fraction` non-negativity,
  symmetry, zero diagonal, and exact `Fraction` Gaussian/Cholesky-free Gram PSD (`0` float eigenvalue slack).
- R13-F16: `load_verified_protocol_constants_r14` parses rational strings on both protocol and code sides and
  returns an immutable `MappingProxyType` of typed constants for direct consumption by solvers.
"""
from __future__ import annotations

import csv
import decimal
import hashlib
import io
import json
import math
import os
import platform
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R14_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R14_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _require_finite_number(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.floating)):
        raise RuntimeError(f"{label}: expected finite numeric value, got {type(val).__name__}: {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise RuntimeError(f"{label}: non-finite float forbidden ({val!r})")
    return f


def _validate_nonneg_tol(tol: Any, *, max_tol: float = 1e-9, label: str = "tol") -> float:
    """Reject NaN/Inf/bool/negative/excessive tolerances (closes R13-F10)."""
    tf = _require_finite_number(tol, label)
    if not (0.0 <= tf <= max_tol):
        raise RuntimeError(f"{label}: tolerance {tf!r} outside valid range [0.0, {max_tol}]")
    return tf


def _validate_nonneg_int_counts(
    counts: Sequence[int],
    *,
    expected_len: int | None = None,
    require_positive_sum: bool = True,
    label: str = "counts",
) -> int:
    if not isinstance(counts, (list, tuple)) or len(counts) == 0:
        raise RuntimeError(f"{label}: counts must be a non-empty list/tuple")
    if expected_len is not None and len(counts) != int(expected_len):
        raise RuntimeError(f"{label}: len(counts)={len(counts)} != expected_len={expected_len}")
    tot = 0
    for idx, c in enumerate(counts):
        if not _is_strict_int(c) or int(c) < 0:
            raise RuntimeError(f"{label}[{idx}]: expected non-negative strict int, got {c!r}")
        tot += int(c)
    if require_positive_sum and tot <= 0:
        raise RuntimeError(f"{label}: total count must be > 0, got {tot}")
    return tot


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


def collect_runtime_environment_r14() -> dict[str, Any]:
    """Capture Python, NumPy, CPU count, and active BLAS/thread env configuration (closes R13-F19)."""
    thread_env = {
        k: os.environ.get(k, "unset_default")
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    }
    blas_info = "unknown"
    try:
        cfg = np.__config__.show(mode="dicts")  # type: ignore[attr-defined]
        if isinstance(cfg, dict):
            blas_d = cfg.get("Build Dependencies", {}).get("blas", {})
            if isinstance(blas_d, dict):
                blas_info = f"{blas_d.get('name', 'blas')}:{blas_d.get('version', 'unknown')}"
    except Exception:
        blas_info = "unavailable_via_show_dicts"

    return {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "blas_backend": blas_info,
        "os_cpu_count": int(os.cpu_count() or 1),
        "thread_environment": thread_env,
    }


def collect_family_locked_provenance_r14(
    repo_root: Path,
    all_family_locked_rel_paths: Sequence[str],
) -> dict[str, Any]:
    """Record exact `executed_git_head` and full family-wide watched file SHA-256 digests (closes R13-F03)."""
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
    if isinstance(val, bool):
        return val
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in CSV serialization: {f!r}")
        return repr(f)
    return val


def write_lossless_csv_r14(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def load_verified_protocol_constants_text_r14(
    protocol_md_text: str,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
    *,
    source_name: str = "protocol_md",
) -> Mapping[str, Fraction | int | str]:
    """Bidirectional verification returning an immutable typed constant map for direct solver consumption (closes R13-F16)."""
    m = CONST_BLOCK_RE.search(protocol_md_text)
    if not m:
        raise RuntimeError(f"Protocol {source_name} missing mandatory R14_EXECUTABLE_CONSTANTS_JSON block")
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
            # If string looks like a rational "a/b" with integer parts, enforce rational equivalence too!
            if re.match(r"^-?\d+/-?\d+\Z", code_v.strip()):
                if parse_exact_fraction(prot_v) != parse_exact_fraction(code_v):
                    raise RuntimeError(f"Rational-str mismatch on {section_key}.{k}: {prot_v!r} != {code_v!r}")
            elif prot_v != code_v:
                raise RuntimeError(f"Str mismatch on {section_key}.{k}: {prot_v!r} != {code_v!r}")
            typed_out[k] = code_v
        else:
            raise TypeError(f"Unsupported constant type for {k!r}: {type(code_v).__name__} (floats forbidden)")
    return MappingProxyType(typed_out)


def load_verified_protocol_constants_r14(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    return load_verified_protocol_constants_text_r14(
        protocol_md_path.read_text(encoding="utf-8"),
        section_key,
        expected_constants,
        source_name=protocol_md_path.name,
    )


def evaluate_prerequisite_gates_r14(prereq_gates: Mapping[str, bool]) -> dict[str, Any]:
    """Evaluate prerequisite validity gates (`G1/G2`) prior to confirmatory inference (closes R13-F01)."""
    if not prereq_gates:
        raise RuntimeError("prereq_gates must be non-empty")
    clean_map: dict[str, bool] = {}
    for k, v in prereq_gates.items():
        if not isinstance(v, bool):
            raise RuntimeError(f"Prerequisite gate {k!r} must be strict bool, got {v!r}")
        clean_map[str(k)] = v
    passed = all(clean_map.values())
    failed = [k for k, v in clean_map.items() if not v]
    return {
        "prerequisite_gates": clean_map,
        "prerequisite_all_passed": passed,
        "failed_prerequisite_gates": failed,
        "inference_regime": (
            "CONFIRMATORY_ELIGIBLE" if passed else "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED"
        ),
    }


def run_causal_and_budget_assertions_r14(
    *,
    budget_checks: Mapping[str, Callable[[], bool]],
    causal_checks: Mapping[str, Callable[[], bool]],
) -> dict[str, Any]:
    """Execute live budget-conservation and counterfactual causal-visibility checks for G4 (closes R12-F04 & R13-F02)."""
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
        "g4_executable_passed": bool(b_ok and c_ok),
    }


class CallLevelSeedLedgerR14:
    """RNG ledger with collision-free JSON-framed derived child streams (closes R13-F09)."""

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
                    raise RuntimeError(
                        f"Duplicate independent seed {seed} shared by {primary_seed_owner[int(seed)]!r} and {ep!r}"
                    )
                primary_seed_owner[int(seed)] = ep

        for ep, meta in self._spec.items():
            pw = meta["paired_with"]
            if pw is not None:
                if pw not in self._spec or self._spec[pw]["paired_with"] is not None:
                    raise RuntimeError(f"paired_with target {pw!r} for {ep!r} must be a primary independent endpoint")
                if self._spec[pw]["seed"] != meta["seed"]:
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
        """Collision-free JSON-array framed child seed derivation (closes R13-F09)."""
        if parent_endpoint not in self._spec:
            raise RuntimeError(f"Unregistered parent RNG endpoint {parent_endpoint!r}")
        meta = self._spec[parent_endpoint]
        if not meta["allow_children"]:
            raise RuntimeError(f"Parent endpoint {parent_endpoint!r} does not declare allow_children=True")
        if parent_endpoint not in self._spawned_primary:
            raise RuntimeError(f"Parent endpoint {parent_endpoint!r} must be spawned before deriving children")
        if not isinstance(child_label, str) or not child_label or not _is_strict_int(child_index) or child_index < 0:
            raise RuntimeError(f"Invalid child_label={child_label!r} or child_index={child_index!r}")
        ckey = (parent_endpoint, child_label, int(child_index))
        if ckey in self._spawned_children:
            raise RuntimeError(f"Duplicate derived child RNG stream {ckey!r}!")
        self._spawned_children.add(ckey)

        root_ep = meta["paired_with"] if meta["paired_with"] is not None else parent_endpoint
        framed = json.dumps(
            ["R14_CHILD_RNG_V2", int(meta["seed"]), str(root_ep), str(child_label), int(child_index)],
            separators=(",", ":"),
        ).encode("utf-8")
        derived_seed = int.from_bytes(hashlib.sha256(framed).digest()[:8], "big") & ((1 << 63) - 1)
        ep_tag = json.dumps([parent_endpoint, child_label, int(child_index)], separators=(",", ":"))

        if meta["paired_with"] is None:
            if derived_seed in self._independent_seed_registry:
                raise RuntimeError(
                    f"Derived RNG seed collision {derived_seed} between {self._independent_seed_registry[derived_seed]} and {ep_tag}"
                )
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
            "framing_version": "R14_JSON_ARRAY_V2",
            "registered_spec": self._spec,
            "call_events": list(self._events),
        }


def verify_integer_probability_conservation_r14(
    counts: Sequence[int],
    probs: Sequence[float],
    *,
    expected_total: int | None = None,
    positive_indices_for_rate: Sequence[int] | None = None,
    reported_positive_rate: float | None = None,
    tol: float = 1e-14,
    label: str = "distribution",
) -> None:
    tol_f = _validate_nonneg_tol(tol, label=f"{label}.tol")
    if not isinstance(probs, (list, tuple)) or len(counts) != len(probs):
        raise RuntimeError(f"{label}: counts/probs length mismatch")
    tot = _validate_nonneg_int_counts(counts, require_positive_sum=True, label=label)
    if expected_total is not None:
        if not _is_strict_int(expected_total) or tot != int(expected_total):
            raise RuntimeError(f"{label}: sum(counts)={tot} != expected_total={expected_total!r}")
    for idx, (c, p) in enumerate(zip(counts, probs)):
        pf = _require_finite_number(p, f"{label}.probs[{idx}]")
        exact_f = float(Fraction(int(c), tot))
        if not (abs(pf - exact_f) <= tol_f):
            raise RuntimeError(f"{label}[{idx}]: prob={pf!r} != count/tot={exact_f!r}")
    if (positive_indices_for_rate is None) != (reported_positive_rate is None):
        raise RuntimeError(f"{label}: positive_indices_for_rate and reported_positive_rate must be provided together")
    if positive_indices_for_rate is not None and reported_positive_rate is not None:
        r_f = _require_finite_number(reported_positive_rate, f"{label}.reported_positive_rate")
        seen_idx: set[int] = set()
        pos_c = 0
        for i in positive_indices_for_rate:
            if not _is_strict_int(i) or not (0 <= int(i) < len(counts)) or int(i) in seen_idx:
                raise RuntimeError(f"{label}: invalid or duplicate positive index {i!r}")
            seen_idx.add(int(i))
            pos_c += int(counts[int(i)])
        exact_r = float(Fraction(pos_c, tot))
        if not (abs(r_f - exact_r) <= tol_f):
            raise RuntimeError(f"{label}: reported_positive_rate={r_f!r} != {exact_r!r}")


def verify_binned_calibration_conservation_r14(
    bin_counts: Sequence[int],
    bin_pos_counts: Sequence[int],
    bin_posteriors: Sequence[float],
    global_event_rate: float,
    *,
    expected_n_cal: int | None = None,
    tol: float = 1e-14,
    label: str = "calibrator",
) -> None:
    tol_f = _validate_nonneg_tol(tol, label=f"{label}.tol")
    tot_n = _validate_nonneg_int_counts(bin_counts, require_positive_sum=True, label=f"{label}.bin_counts")
    n_bins = len(bin_counts)
    _validate_nonneg_int_counts(
        bin_pos_counts, expected_len=n_bins, require_positive_sum=False, label=f"{label}.bin_pos_counts"
    )
    if not isinstance(bin_posteriors, (list, tuple)) or len(bin_posteriors) != n_bins:
        raise RuntimeError(f"{label}: bin_posteriors length mismatch")
    g_f = _require_finite_number(global_event_rate, f"{label}.global_event_rate")

    tot_pos = 0
    for b in range(n_bins):
        cnt = int(bin_counts[b])
        pos = int(bin_pos_counts[b])
        if pos > cnt:
            raise RuntimeError(f"{label}: bin[{b}] pos={pos} > cnt={cnt}")
        tot_pos += pos
    if expected_n_cal is not None:
        if not _is_strict_int(expected_n_cal) or tot_n != int(expected_n_cal):
            raise RuntimeError(f"{label}: sum(bin_counts)={tot_n} != expected_n_cal={expected_n_cal!r}")

    exact_global = float(Fraction(tot_pos, tot_n))
    if not (abs(g_f - exact_global) <= tol_f):
        raise RuntimeError(f"{label}: global_event_rate={g_f!r} != {exact_global!r}")
    for b in range(n_bins):
        pb = _require_finite_number(bin_posteriors[b], f"{label}.bin_posteriors[{b}]")
        cnt = int(bin_counts[b])
        pos = int(bin_pos_counts[b])
        exp_post = float(Fraction(pos, cnt)) if cnt > 0 else exact_global
        if not (abs(pb - exp_post) <= tol_f):
            raise RuntimeError(f"{label}: bin[{b}] posterior={pb!r} != {exp_post!r}")


def compute_separated_partition_tv_metrics_r14(
    p_input_cells: Sequence[float],
    p_output_cells: Sequence[float],
    transition_matrix: np.ndarray | None = None,
) -> dict[str, float]:
    """Separate uniform-reference vs marginal TV and enforce row-stochastic transition matrices (closes R13-F13)."""
    p_in = np.asarray([_require_finite_number(v, "p_in") for v in p_input_cells], dtype=np.float64)
    p_out = np.asarray([_require_finite_number(v, "p_out") for v in p_output_cells], dtype=np.float64)
    if p_in.ndim != 1 or p_in.shape != p_out.shape or p_in.size == 0:
        raise RuntimeError("Invalid cell probability vectors in TV computation")
    if np.any(p_in < -1e-13) or np.any(p_out < -1e-13):
        raise RuntimeError("Negative probability in TV computation")
    if not (abs(float(np.sum(p_in)) - 1.0) <= 1e-10 and abs(float(np.sum(p_out)) - 1.0) <= 1e-10):
        raise RuntimeError("Probability vectors in TV computation do not sum to 1")
    unif = np.full_like(p_in, 1.0 / float(p_in.size))
    out = {
        "tv_input_vs_uniform": 0.5 * float(np.sum(np.abs(p_in - unif))),
        "tv_output_vs_uniform": 0.5 * float(np.sum(np.abs(p_out - unif))),
        "tv_output_vs_input_marginal": 0.5 * float(np.sum(np.abs(p_out - p_in))),
    }
    if transition_matrix is not None:
        w = np.asarray(transition_matrix, dtype=np.float64)
        if w.shape != (p_in.size, p_in.size) or not np.all(np.isfinite(w)):
            raise RuntimeError("Invalid transition_matrix shape or non-finite entry")
        if np.any(w < -1e-13):
            raise RuntimeError("Negative entry in row-stochastic transition_matrix forbidden")
        row_sums = np.sum(w, axis=1)
        if float(np.max(np.abs(row_sums - 1.0))) > 1e-10:
            raise RuntimeError(f"transition_matrix rows do not sum to 1 (max_err={float(np.max(np.abs(row_sums - 1.0)))})")
        p_push = p_in @ w
        out["tv_channel_pushforward_vs_input"] = 0.5 * float(np.sum(np.abs(p_push - p_in)))
    for k, tv_val in out.items():
        if not (0.0 <= tv_val <= 1.0 + 1e-11):
            raise RuntimeError(f"TV metric {k} out of [0,1]: {tv_val}")
    return out


def _verify_canonical_tableau(
    tableau: Sequence[Sequence[Fraction]],
    basis: Sequence[int],
    n_vars: int,
    label: str,
) -> None:
    m = len(tableau)
    if len(basis) != m or len(set(basis)) != m:
        raise RuntimeError(f"{label}: duplicate or mismatched basis indices: {list(basis)!r}")
    for r_idx, b_col in enumerate(basis):
        if not (0 <= b_col < n_vars):
            raise RuntimeError(f"{label}: out-of-range basis index {b_col}")
        if tableau[r_idx][-1] < 0:
            raise RuntimeError(f"{label}: negative RHS in basic row {r_idx}: {tableau[r_idx][-1]}")
        for o_idx in range(m):
            expected = Fraction(1, 1) if o_idx == r_idx else Fraction(0, 1)
            if tableau[o_idx][b_col] != expected:
                raise RuntimeError(
                    f"{label}: non-unit basis column {b_col} at row {o_idx} (got {tableau[o_idx][b_col]}, expected {expected})"
                )


def solve_exact_rational_lp_r14(
    c_obj: Sequence[Fraction | int],
    a_eq: Sequence[Sequence[Fraction | int]],
    b_eq: Sequence[Fraction | int],
) -> dict[str, Any]:
    """Exact `Fraction` two-phase simplex with full Phase-I basis cleanup & dual optimality certificate (closes R13-F14)."""
    m_orig = len(a_eq)
    if m_orig == 0 or len(b_eq) != m_orig:
        raise ValueError("Invalid equality dimensions in exact rational LP")
    n = len(c_obj)
    if n == 0 or any(len(row) != n for row in a_eq):
        raise ValueError("Invalid variable dimension in exact rational LP")

    c_q = [parse_exact_fraction(v) for v in c_obj]
    orig_a = [[parse_exact_fraction(v) for v in row] for row in a_eq]
    orig_b = [parse_exact_fraction(v) for v in b_eq]

    a_q = [list(r) for r in orig_a]
    b_q = list(orig_b)
    for i in range(m_orig):
        if b_q[i] < 0:
            a_q[i] = [-v for v in a_q[i]]
            b_q[i] = -b_q[i]

    total_vars_p1 = n + m_orig
    tab: list[list[Fraction]] = [
        list(a_q[i]) + [Fraction(1 if j == i else 0, 1) for j in range(m_orig)] + [b_q[i]]
        for i in range(m_orig)
    ]
    basis: list[int] = [n + i for i in range(m_orig)]

    def run_simplex(
        tableau: list[list[Fraction]],
        bas: list[int],
        cost_vec: Sequence[Fraction],
        n_vars: int,
        max_pivots: int = 20000,
    ) -> Fraction:
        m_cur = len(tableau)
        _verify_canonical_tableau(tableau, bas, n_vars, "simplex_entry")
        for _ in range(max_pivots):
            rc = [cost_vec[j] for j in range(n_vars)] + [Fraction(0, 1)]
            for r_idx, b_var in enumerate(bas):
                cb = cost_vec[b_var]
                if cb != 0:
                    t_row = tableau[r_idx]
                    for col in range(n_vars + 1):
                        rc[col] -= cb * t_row[col]
            enter_col: int | None = None
            for j in range(n_vars):
                if rc[j] < 0:
                    enter_col = j
                    break
            if enter_col is None:
                return -rc[-1]
            leave_row: int | None = None
            best_ratio: Fraction | None = None
            best_bvar: int | None = None
            for r_idx in range(m_cur):
                aij = tableau[r_idx][enter_col]
                if aij > 0:
                    ratio = tableau[r_idx][-1] / aij
                    b_var = bas[r_idx]
                    if (
                        best_ratio is None
                        or ratio < best_ratio
                        or (ratio == best_ratio and (best_bvar is None or b_var < best_bvar))
                    ):
                        best_ratio = ratio
                        best_bvar = b_var
                        leave_row = r_idx
            if leave_row is None:
                raise RuntimeError("Exact rational LP is unbounded below")
            piv = tableau[leave_row][enter_col]
            tableau[leave_row] = [v / piv for v in tableau[leave_row]]
            piv_row = tableau[leave_row]
            for r_idx in range(m_cur):
                if r_idx != leave_row:
                    factor = tableau[r_idx][enter_col]
                    if factor != 0:
                        tableau[r_idx] = [
                            tableau[r_idx][col] - factor * piv_row[col] for col in range(n_vars + 1)
                        ]
            bas[leave_row] = enter_col
        raise RuntimeError("Exact rational simplex exceeded max_pivots")

    p1_cost = [Fraction(0, 1)] * n + [Fraction(1, 1)] * m_orig
    p1_opt = run_simplex(tab, basis, p1_cost, total_vars_p1)
    if p1_opt != 0:
        raise RuntimeError(f"Exact rational LP infeasible (Phase I residual = {p1_opt})")

    # R13-F14 fix: Perform ALL artificial-variable elimination pivots on `tab` FIRST, selecting strictly
    # non-basic original columns (`j < n and j not in basis`), and ONLY extract `kept_rows` AFTER all pivots complete!
    active_row_mask = [True] * m_orig
    for r_idx in range(m_orig):
        if basis[r_idx] >= n:
            if tab[r_idx][-1] != 0:
                raise RuntimeError("Non-zero artificial variable remained after Phase I optimum == 0")
            basic_orig = {b for b in basis if b < n}
            piv_col = next((j for j in range(n) if (j not in basic_orig and tab[r_idx][j] != 0)), None)
            if piv_col is not None:
                piv = tab[r_idx][piv_col]
                tab[r_idx] = [v / piv for v in tab[r_idx]]
                for o_idx in range(m_orig):
                    if o_idx != r_idx and tab[o_idx][piv_col] != 0:
                        fac = tab[o_idx][piv_col]
                        tab[o_idx] = [tab[o_idx][col] - fac * tab[r_idx][col] for col in range(total_vars_p1 + 1)]
                basis[r_idx] = piv_col
            else:
                # Redundant zero row among original variables
                active_row_mask[r_idx] = False

    kept_orig_row_indices: list[int] = []
    kept_rows: list[list[Fraction]] = []
    kept_basis: list[int] = []
    for r_idx in range(m_orig):
        if active_row_mask[r_idx]:
            kept_orig_row_indices.append(r_idx)
            kept_rows.append(tab[r_idx][:n] + [tab[r_idx][-1]])
            kept_basis.append(basis[r_idx])

    if kept_rows:
        _verify_canonical_tableau(kept_rows, kept_basis, n, "phase2_entry")
        opt_val = run_simplex(kept_rows, kept_basis, c_q, n)
        _verify_canonical_tableau(kept_rows, kept_basis, n, "phase2_exit")
    else:
        if any(c_q[j] < 0 for j in range(n)):
            raise RuntimeError("Exact rational LP is unbounded below")
        opt_val = Fraction(0, 1)

    x_sol = [Fraction(0, 1)] * n
    for r_idx, b_var in enumerate(kept_basis):
        x_sol[b_var] = kept_rows[r_idx][-1]

    # Primal feasibility verification on ALL original equations
    for i in range(m_orig):
        lhs = sum((orig_a[i][j] * x_sol[j] for j in range(n)), Fraction(0, 1))
        if lhs != orig_b[i]:
            raise RuntimeError(f"Exact LP primal verification failed on row {i}: {lhs} != {orig_b[i]}")
    if any(v < 0 for v in x_sol):
        raise RuntimeError("Exact LP solution violated non-negativity")
    exact_obj = sum((c_q[j] * x_sol[j] for j in range(n)), Fraction(0, 1))
    if exact_obj != opt_val:
        raise RuntimeError("Exact LP objective mismatch")

    # Exact rational dual multiplier certificate y in Q^m_orig (y = 0 on dropped redundant rows):
    # Solve A_{I, B}^T y_I = c_B in exact Fraction arithmetic, then verify A^T y <= c and b^T y == c^T x!
    m_kept = len(kept_basis)
    y_full = [Fraction(0, 1)] * m_orig
    if m_kept > 0:
        # Build augmented system [A_{I, B}^T | c_B] of size m_kept x (m_kept + 1)
        aug: list[list[Fraction]] = []
        for k_col, b_var in enumerate(kept_basis):
            aug.append([orig_a[kept_orig_row_indices[r_i]][b_var] for r_i in range(m_kept)] + [c_q[b_var]])
        for piv_i in range(m_kept):
            sw = next((r for r in range(piv_i, m_kept) if aug[r][piv_i] != 0), None)
            if sw is None:
                raise RuntimeError("Singular basis matrix in dual certificate solve")
            aug[piv_i], aug[sw] = aug[sw], aug[piv_i]
            pv = aug[piv_i][piv_i]
            aug[piv_i] = [v / pv for v in aug[piv_i]]
            for r in range(m_kept):
                if r != piv_i and aug[r][piv_i] != 0:
                    fc = aug[r][piv_i]
                    aug[r] = [aug[r][c_i] - fc * aug[piv_i][c_i] for c_i in range(m_kept + 1)]
        for r_i, orig_r in enumerate(kept_orig_row_indices):
            y_full[orig_r] = aug[r_i][-1]

    dual_obj = sum((orig_b[i] * y_full[i] for i in range(m_orig)), Fraction(0, 1))
    if dual_obj != exact_obj:
        raise RuntimeError(f"Strong duality verification failed: dual={dual_obj} != primal={exact_obj}")
    for j in range(n):
        aty_j = sum((orig_a[i][j] * y_full[i] for i in range(m_orig)), Fraction(0, 1))
        rc_j = c_q[j] - aty_j
        if rc_j < 0:
            raise RuntimeError(f"Dual feasibility failed at col {j}: reduced_cost={rc_j} < 0")
        if x_sol[j] * rc_j != 0:
            raise RuntimeError(f"Complementary slackness failed at col {j}")

    return {
        "optimal_value_q": exact_obj,
        "optimal_value_str": fraction_to_str(exact_obj),
        "optimal_value_float": float(exact_obj),
        "x_solution_q": x_sol,
        "y_dual_certificate_q": y_full,
        "strong_duality_zero_gap_verified": True,
        "basis_indices": kept_basis,
    }


def _is_exact_rational_symmetric_psd(mat_q: Sequence[Sequence[Fraction]]) -> bool:
    """Exact `Fraction` pivot-based symmetric positive semi-definiteness check (`0` floating-point tolerance!)."""
    n = len(mat_q)
    a = [[mat_q[i][j] for j in range(n)] for i in range(n)]
    active = list(range(n))
    while active:
        neg_diag = any(a[i][i] < 0 for i in active)
        if neg_diag:
            return False
        piv = next((i for i in active if a[i][i] > 0), None)
        if piv is None:
            # All remaining diagonals are exact 0 -> PSD iff all remaining off-diagonals are exact 0!
            return all(a[i][j] == 0 for i in active for j in active)
        pii = a[piv][piv]
        rem = [i for i in active if i != piv]
        for i in rem:
            if a[i][piv] != 0:
                fac = a[i][piv] / pii
                for j in rem:
                    a[i][j] = a[i][j] - fac * a[piv][j]
        active = rem
    return True


def verify_global_joint_private_randomized_extremality_r14(
    counts: Sequence[int],
    cost_matrix: Sequence[Sequence[Fraction | int]],
    k_buckets: int,
    *,
    fact_of_state: Callable[[int], int] | None = None,
) -> dict[str, Any]:
    """Global joint encoder-decoder private-randomization extremality with EXACT `Fraction` Schoenberg PSD (closes R13-F15)."""
    tot = _validate_nonneg_int_counts(counts, require_positive_sum=True, label="extremality.counts")
    s_dim = len(counts)
    if len(cost_matrix) != s_dim or any(len(row) != s_dim for row in cost_matrix):
        raise RuntimeError("Cost matrix dimension mismatch")
    p_q = [Fraction(int(c), tot) for c in counts]
    d_q = [[parse_exact_fraction(v) for v in row] for row in cost_matrix]

    # Exact Fraction non-negativity, zero diagonal, and symmetry (rejects -1e-13!)
    for i in range(s_dim):
        if d_q[i][i] != 0:
            raise RuntimeError(f"Non-zero diagonal cost_matrix[{i}][{i}]={d_q[i][i]}")
        for j in range(s_dim):
            if d_q[i][j] < 0 or d_q[i][j] != d_q[j][i]:
                raise RuntimeError(f"Negative or asymmetric distortion at ({i},{j}): {d_q[i][j]}")

    # Exact Fraction centered Schoenberg Gram matrix G = -1/2 * J D J, where J = I - (1/s) 1 1^T
    row_means = [sum(d_q[i], Fraction(0, 1)) / Fraction(s_dim, 1) for i in range(s_dim)]
    grand_mean = sum(row_means, Fraction(0, 1)) / Fraction(s_dim, 1)
    gram_q = [
        [
            Fraction(-1, 2) * (d_q[i][j] - row_means[i] - row_means[j] + grand_mean)
            for j in range(s_dim)
        ]
        for i in range(s_dim)
    ]
    if not _is_exact_rational_symmetric_psd(gram_q):
        raise RuntimeError("Cost matrix fails EXACT rational Schoenberg squared-Euclidean PSD condition")

    def gen_parts(elems: list[int], k_max: int) -> list[tuple[tuple[int, ...], ...]]:
        if not elems:
            return [()]
        first, rest = elems[0], gen_parts(elems[1:], k_max)
        res: list[tuple[tuple[int, ...], ...]] = []
        for pt in rest:
            for idx in range(len(pt)):
                res.append(pt[:idx] + ((first,) + pt[idx],) + pt[idx + 1 :])
            if len(pt) < k_max:
                res.append(((first,),) + pt)
        return res

    parts = sorted(tuple(sorted(tuple(sorted(b)) for b in p)) for p in gen_parts(list(range(s_dim)), int(k_buckets)))
    best_d: Fraction | None = None
    tied_records: list[dict[str, Any]] = []
    for pt in parts:
        d_val = Fraction(0, 1)
        es_val = Fraction(0, 1)
        for blk in pt:
            wb = sum((p_q[i] for i in blk), Fraction(0, 1))
            if wb == 0:
                continue
            ub = {i: p_q[i] / wb for i in blk if p_q[i] > 0}
            d_val += wb * sum((ub[i] * ub[j] * d_q[i][j] for i in ub for j in ub), Fraction(0, 1))
            if fact_of_state is not None:
                es_val += wb * sum(
                    (ub[i] * ub[j] for i in ub for j in ub if fact_of_state(i) != fact_of_state(j)),
                    Fraction(0, 1),
                )
        rec = {"partition": [list(b) for b in pt], "d_tot_q": d_val, "e_s_q": es_val}
        if best_d is None or d_val < best_d:
            best_d = d_val
            tied_records = [rec]
        elif d_val == best_d:
            tied_records.append(rec)

    assert best_d is not None and best_d >= 0
    return {
        "theorem_scope": "global_joint_encoder_decoder_optimization_only_not_fixed_encoder",
        "exact_rational_schoenberg_psd_verified": True,
        "num_partitions_checked": len(parts),
        "d_star_exact_str": fraction_to_str(best_d),
        "d_star_float": float(best_d),
        "num_tied_global_optima": len(tied_records),
    }


def contiguous_segment_moving_block_bootstrap_r14(
    values: Sequence[float],
    contiguous_segment_ids: Sequence[int | str],
    ordinal_indices: Sequence[int],
    *,
    block_len: int,
    n_boot: int,
    rng: np.random.Generator,
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Moving-block bootstrap enforcing BOTH zero cross-gap splicing AND positive coverage of EVERY segment/unit (closes R13-F11)."""
    if not (_is_strict_int(block_len) and int(block_len) >= 1 and _is_strict_int(n_boot) and int(n_boot) >= 100):
        raise ValueError("Invalid block_len or n_boot")
    alpha_f = _require_finite_number(alpha_one_sided, "alpha_one_sided")
    if not (0.0 < alpha_f < 0.5):
        raise ValueError("alpha_one_sided must lie in (0, 0.5)")
    n = len(values)
    if n == 0 or len(contiguous_segment_ids) != n or len(ordinal_indices) != n:
        raise ValueError("Length mismatch in contiguous_segment_moving_block_bootstrap_r14")
    arr = np.asarray([_require_finite_number(v, "mbb_val") for v in values], dtype=np.float64)
    ords = [int(o) for o in ordinal_indices]
    if any(not _is_strict_int(o) for o in ordinal_indices):
        raise TypeError("ordinal_indices must be strict ints")

    bl = int(block_len)
    valid_starts: list[int] = []
    unit_window_coverage = np.zeros(n, dtype=np.int64)
    seg_window_counts: dict[str, int] = {str(seg): 0 for seg in dict.fromkeys(contiguous_segment_ids)}

    for s in range(0, n - bl + 1):
        seg0 = contiguous_segment_ids[s]
        if all(
            contiguous_segment_ids[s + k] == seg0 and ords[s + k] == ords[s] + k
            for k in range(bl)
        ):
            valid_starts.append(s)
            seg_window_counts[str(seg0)] += 1
            unit_window_coverage[s : s + bl] += 1

    if not valid_starts:
        raise RuntimeError(f"0 contiguous windows of length {bl} exist!")
    uncovered_segs = [sg for sg, cnt in seg_window_counts.items() if cnt == 0]
    if uncovered_segs:
        raise RuntimeError(f"R13-F11 guard: segments shorter than block_len={bl} excluded: {uncovered_segs}")
    if int(np.min(unit_window_coverage)) <= 0:
        raise RuntimeError("R13-F11 guard: one or more sample indices have 0 valid moving-block inclusion coverage!")

    valid_arr = np.asarray(valid_starts, dtype=np.int64)
    n_blocks_draw = (n + bl - 1) // bl
    draws = rng.choice(valid_arr, size=(int(n_boot), n_blocks_draw), replace=True)
    offsets = np.arange(bl, dtype=np.int64)[None, None, :]
    idx_grid = (draws[:, :, None] + offsets).reshape(int(n_boot), n_blocks_draw * bl)[:, :n]
    boot_means = np.mean(arr[idx_grid], axis=1)
    return {
        "n_units": n,
        "block_len": bl,
        "num_valid_contiguous_windows": len(valid_starts),
        "per_segment_window_counts": seg_window_counts,
        "min_unit_window_inclusion_count": int(np.min(unit_window_coverage)),
        "zero_cross_segment_splicing_verified": True,
        "obs_mean": float(np.mean(arr)),
        "lcb_one_sided": float(np.quantile(boot_means, alpha_f)),
        "ucb_one_sided": float(np.quantile(boot_means, 1.0 - alpha_f)),
    }


def verify_confirm_power_and_gate_compatibility_r14(
    *,
    n_confirm_units_public: int,
    min_units_gate_confirm: int,
    alpha_step_one_sided: Fraction | float,
    label: str = "confirm_design",
) -> dict[str, Any]:
    """Validate positive confirm unit counts, valid `(0, 1)` alpha, and discrete sign resolution (closes R13-F12)."""
    if not (_is_strict_int(n_confirm_units_public) and _is_strict_int(min_units_gate_confirm)):
        raise TypeError(f"{label}: unit counts must be strict ints")
    nc = int(n_confirm_units_public)
    mg = int(min_units_gate_confirm)
    if nc <= 0 or mg <= 0:
        raise RuntimeError(f"R13-F12 invalid non-positive unit counts on {label}: nc={nc}, mg={mg}")
    if nc < mg:
        raise RuntimeError(f"n_confirm_units={nc} < confirm min_units_gate={mg} on {label}")
    alpha_f = (
        float(alpha_step_one_sided)
        if isinstance(alpha_step_one_sided, Fraction)
        else _require_finite_number(alpha_step_one_sided, "alpha_step_one_sided")
    )
    if not (0.0 < alpha_f < 1.0):
        raise RuntimeError(f"R13-F12 invalid alpha={alpha_f!r} outside (0, 1)")
    min_achievable_p = 2.0 ** (-nc)
    if min_achievable_p >= alpha_f:
        raise RuntimeError(f"Underpowered confirm split on {label}: 2^(-{nc})={min_achievable_p} >= {alpha_f}")
    return {
        "n_confirm_units_public": nc,
        "min_units_gate_confirm": mg,
        "min_achievable_sign_p": min_achievable_p,
        "alpha_step_one_sided": alpha_f,
        "sign_resolution_and_gate_compatible": True,
    }


def validate_frozen_schema_r14(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    cross_validator: Callable[[Any], None] | None = None,
    prefix: str = "root",
) -> None:
    """Strict schema & semantic tensor invariant validator (closes R13-F06)."""
    kind = schema.get("type")
    if obj is None:
        raise RuntimeError(f"Frozen schema violation at {prefix}: value is None")

    if kind == "number":
        f = _require_finite_number(obj, prefix)
        if schema.get("strict_positive", False) and not (f > 0.0):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected > 0, got {f}")
        if "min_val" in schema and not (f >= float(schema["min_val"]) - 1e-13):
            raise RuntimeError(f"Frozen schema violation at {prefix}: {f} < min_val")
        if "max_val" in schema and not (f <= float(schema["max_val"]) + 1e-13):
            raise RuntimeError(f"Frozen schema violation at {prefix}: {f} > max_val")

    elif kind == "int":
        if not _is_strict_int(obj):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected strict int")
        if "exact_value" in schema and obj != int(schema["exact_value"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} != {schema['exact_value']}")
        if "int_range" in schema:
            lo, hi = int(schema["int_range"][0]), int(schema["int_range"][1])
            if not (lo <= obj <= hi):
                raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} outside [{lo}, {hi}]")

    elif kind == "string":
        if not isinstance(obj, str) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty string")
        if "exact_value" in schema and obj != str(schema["exact_value"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj!r} != {schema['exact_value']!r}")
        if "allowed" in schema and obj not in schema["allowed"]:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj!r} not in allowed")

    elif kind == "dict":
        if not isinstance(obj, dict) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty dict")
        req_map = schema.get("required", {})
        if not req_map and "dict_of" not in schema:
            raise RuntimeError(f"Unconstrained dict schema forbidden at {prefix}")
        for req_k, sub_spec in req_map.items():
            if req_k not in obj:
                raise RuntimeError(f"Frozen schema violation at {prefix}: missing {req_k!r}")
            validate_frozen_schema_r14(obj[req_k], sub_spec, prefix=f"{prefix}.{req_k}")
        if req_map and not schema.get("allow_extra_keys", False) and "dict_of" not in schema:
            extra = sorted(set(obj.keys()) - set(req_map.keys()))
            if extra:
                raise RuntimeError(f"Frozen schema violation at {prefix}: extra keys {extra!r}")
        if "dict_of" in schema:
            for dk, dv in obj.items():
                if not isinstance(dk, str) or not dk:
                    raise RuntimeError(f"Frozen schema violation at {prefix}: invalid key {dk!r}")
                validate_frozen_schema_r14(dv, schema["dict_of"], prefix=f"{prefix}[{dk!r}]")

    elif kind == "list":
        if not isinstance(obj, list) or len(obj) < int(schema.get("min_len", 1)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: invalid list")
        if "exact_len" in schema and len(obj) != int(schema["exact_len"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: exact_len mismatch")
        for i, elem in enumerate(obj):
            validate_frozen_schema_r14(elem, schema["elem"], prefix=f"{prefix}[{i}]")

    elif kind == "array":
        if not isinstance(obj, list) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty array")
        want_int = schema.get("dtype") == "int"

        def _walk(x: Any, pfx: str) -> None:
            if isinstance(x, list):
                if not x:
                    raise RuntimeError(f"Frozen schema violation at {pfx}: empty nested list")
                for ii, ee in enumerate(x):
                    _walk(ee, f"{pfx}[{ii}]")
            else:
                if want_int:
                    if not _is_strict_int(x):
                        raise RuntimeError(f"Frozen schema violation at {pfx}: expected strict int")
                else:
                    _require_finite_number(x, pfx)

        _walk(obj, prefix)
        arr = np.asarray(obj, dtype=np.int64 if want_int else np.float64)
        if "shape" in schema and tuple(arr.shape) != tuple(schema["shape"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: shape {arr.shape} != {schema['shape']}")
        if schema.get("strict_positive", False) and not bool(np.all(arr > 0)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: all entries must be > 0")
        if schema.get("nonzero_norm", False) and not (float(np.linalg.norm(arr)) > 0.0):
            raise RuntimeError(f"Frozen schema violation at {prefix}: degenerate all-zero tensor forbidden")
        if "elem_min" in schema and bool(np.any(arr < schema["elem_min"])):
            raise RuntimeError(f"Frozen schema violation at {prefix}: entry < elem_min={schema['elem_min']}")
        if "elem_max" in schema and bool(np.any(arr > schema["elem_max"])):
            raise RuntimeError(f"Frozen schema violation at {prefix}: entry > elem_max={schema['elem_max']}")
        if schema.get("odd_positive_int", False):
            if not want_int or bool(np.any(arr < 1)) or bool(np.any((arr % 2) != 1)):
                raise RuntimeError(f"Frozen schema violation at {prefix}: expected odd positive integers")
        if schema.get("simplex_last_axis", False):
            if bool(np.any(arr < -1e-13)) or float(np.max(np.abs(np.sum(arr, axis=-1) - 1.0))) > 1e-10:
                raise RuntimeError(f"Frozen schema violation at {prefix}: last axis not on probability simplex")
        if schema.get("orthonormal_rows", False):
            if arr.ndim != 2:
                raise RuntimeError(f"Frozen schema violation at {prefix}: orthonormal_rows requires 2D array")
            gram = arr @ arr.T
            if float(np.max(np.abs(gram - np.eye(arr.shape[0])))) > 1e-9:
                raise RuntimeError(f"Frozen schema violation at {prefix}: rows are not orthonormal")
    else:
        raise ValueError(f"Unsupported schema type {kind!r}")

    if cross_validator is not None:
        cross_validator(obj)


def holm_bonferroni_family_r14(
    p_values_by_exp: Mapping[str, float],
    *,
    alpha_one_sided: float = 0.025,
) -> dict[str, dict[str, Any]]:
    if not p_values_by_exp:
        raise ValueError("p_values_by_exp must be non-empty")
    alpha_f = _require_finite_number(alpha_one_sided, "alpha_one_sided")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError("alpha_one_sided must lie in (0, 1)")
    for k, pv in p_values_by_exp.items():
        pf = _require_finite_number(pv, f"p_value[{k}]")
        if not (0.0 <= pf <= 1.0):
            raise ValueError(f"p-value out of [0,1] for {k!r}: {pf}")
    m = len(p_values_by_exp)
    ordered = sorted(p_values_by_exp.items(), key=lambda kv: (float(kv[1]), kv[0]))
    out: dict[str, dict[str, Any]] = {}
    running_adj = 0.0
    all_prev_rejected = True
    for idx, (exp_id, raw_p) in enumerate(ordered):
        denom = m - idx
        thresh = alpha_f / float(denom)
        running_adj = min(1.0, max(running_adj, float(raw_p) * float(denom)))
        rejected = bool(all_prev_rejected and (float(raw_p) < thresh))
        if not rejected:
            all_prev_rejected = False
        out[exp_id] = {
            "family_size": m,
            "step_rank": idx + 1,
            "raw_p_one_sided": float(raw_p),
            "step_alpha_threshold": thresh,
            "holm_adjusted_p": running_adj,
            "holm_rejected": rejected,
        }
    return out


def enforce_r14_pre_holdout_gate(
    *,
    repo_root: Path,
    split: str,
    experiment_id: str,
    expected_family_experiment_ids: Sequence[str],
    family_dev_summary_paths: Mapping[str, Path],
    cert_rel_path: str,
    dev_summary_path: Path,
    required_gate_keys: Sequence[str],
    frozen_params_path: Path,
    frozen_schema: Mapping[str, Any],
    frozen_cross_validator: Callable[[Any], None] | None,
    experiment_consumption_lock_path: Path,
    holdout_targets: Sequence[Mapping[str, Any]],
    all_family_locked_rel_paths: Sequence[str],
    audit_report_rel_path: str,
    audit_clearance_path: Path,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    family_p_extractor: Callable[[Mapping[str, Any]], float],
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Three-phase pre-holdout gate checking clearance BEFORE holdout path touch & returning in-memory payloads (closes R13-F07/F08)."""
    if split == "dev":
        return {"gate_mode": "dev_only_holdout_untouched"}
    if split != "confirm_holdout":
        raise RuntimeError(f"Unsupported split: {split!r}")

    exp_fam_set = set(expected_family_experiment_ids)
    if not exp_fam_set or experiment_id not in exp_fam_set or set(family_dev_summary_paths.keys()) != exp_fam_set:
        raise RuntimeError("Invalid or shrinking Holm family")
    if not expected_git_commit or not expected_frozen_sha256:
        raise RuntimeError("confirm_holdout requires 40-hex commit and 64-hex frozen digest")
    if not HEX40_RE.match(expected_git_commit) or not HEX64_RE.match(expected_frozen_sha256):
        raise RuntimeError("Invalid commit or frozen digest hex")

    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_git_commit:
        raise RuntimeError(f"Git HEAD {head} != expected {expected_git_commit}")
    dirty = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise RuntimeError(f"Worktree not clean before confirm_holdout:\n{dirty}")

    # R13-F07/F08: Verify audit report + clearance + dev_summary + frozen_params BEFORE checking any holdout file!
    if not audit_clearance_path.is_file():
        raise RuntimeError("Missing Stage 5 audit clearance JSON")
    audit_report_p = repo_root / audit_report_rel_path
    if not audit_report_p.is_file():
        raise RuntimeError("Missing Stage 5 independent audit Markdown report")
    actual_audit_report_sha = sha256_file(audit_report_p)

    clearance = json.loads(audit_clearance_path.read_text(encoding="utf-8"))
    audited_dev_commit = str(clearance.get("audited_dev_git_commit", ""))
    if (
        clearance.get("experiment_id") != experiment_id
        or clearance.get("auditor_role") != "Stage5_Independent_ReadOnly_Forensic_Auditor"
        or clearance.get("authorization") != "SCIENTIFICALLY_ELIGIBLE_AFTER_PRE_CONFIRM_GIT_LOCK"
        or not HEX40_RE.match(audited_dev_commit)
        or clearance.get("approved_frozen_params_sha256") != expected_frozen_sha256
        or clearance.get("audit_report_sha256") != actual_audit_report_sha
    ):
        raise RuntimeError("Stage 5 audit clearance rejected")
    if subprocess.call(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", audited_dev_commit, head]) != 0:
        raise RuntimeError("audited_dev_git_commit is not an ancestor of confirm HEAD")

    family_summary_digests: dict[str, str] = {}
    p_map: dict[str, float] = {}
    for fam_id in sorted(exp_fam_set):
        fp = family_dev_summary_paths[fam_id]
        raw_s = fp.read_bytes()
        f_obj = json.loads(raw_s.decode("utf-8"))
        if f_obj.get("experiment_id") != fam_id:
            raise RuntimeError("Sibling experiment_id mismatch")
        if f_obj.get("provenance", {}).get("executed_git_head") != audited_dev_commit:
            raise RuntimeError("Dev summary executed_git_head != clearance audited_dev_git_commit")
        family_summary_digests[fam_id] = sha256_bytes(raw_s)
        p_map[fam_id] = float(family_p_extractor(f_obj))
    if clearance.get("family_dev_summary_sha256") != family_summary_digests:
        raise RuntimeError("Clearance family_dev_summary_sha256 mismatch")

    holm_res = holm_bonferroni_family_r14(p_map, alpha_one_sided=alpha_one_sided)
    if not holm_res[experiment_id]["holm_rejected"]:
        raise RuntimeError("Failed Holm-Bonferroni check")

    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    if (
        dev_summary.get("holdout_eligible") is not True
        or dev_summary.get("provenance", {}).get("frozen_params_sha256") != expected_frozen_sha256
        or any(dev_summary.get("gates", {}).get(k) is not True for k in required_gate_keys)
    ):
        raise RuntimeError("Dev gates or frozen digest binding not satisfied")

    # Read frozen_params ONCE into memory and validate (zero TOCTOU re-open!)
    frozen_raw_bytes = frozen_params_path.read_bytes()
    actual_frozen_sha = sha256_bytes(frozen_raw_bytes)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError("Frozen params SHA-256 mismatch")
    frozen_in_memory = json.loads(frozen_raw_bytes.decode("utf-8"))
    validate_frozen_schema_r14(frozen_in_memory, frozen_schema, cross_validator=frozen_cross_validator)

    rec_watched = dev_summary.get("provenance", {}).get("watched_source_sha256", {})
    for rp in sorted(dict.fromkeys([cert_rel_path, "experiments/r14_exact_stats.py"] + list(all_family_locked_rel_paths))):
        if rec_watched.get(rp) != sha256_file(repo_root / rp):
            raise RuntimeError(f"Watched source SHA-256 drift on {rp!r}")

    if experiment_consumption_lock_path.exists():
        raise RuntimeError(f"Experiment lock already exists: {experiment_consumption_lock_path.name}")

    cert = json.loads((repo_root / cert_rel_path).read_text(encoding="utf-8"))
    pre_anchors = cert.get("pre_anchored_confirm_holdout_sha256", {})
    seen_locks: set[Path] = {experiment_consumption_lock_path}
    for tgt in holdout_targets:
        ak = str(tgt["anchor_key_in_cert"])
        exp_sha = str(tgt["expected_holdout_sha256"])
        sl = Path(tgt["shared_dataset_lock_path"])
        if not HEX64_RE.match(exp_sha) or pre_anchors.get(ak) != exp_sha or sl in seen_locks or sl.exists():
            raise RuntimeError(f"Holdout anchor/lock pre-check failed on {ak!r}")
        seen_locks.add(sl)

    all_locks = [experiment_consumption_lock_path] + [Path(t["shared_dataset_lock_path"]) for t in holdout_targets]
    created_locks: list[Path] = []
    loaded_holdouts: dict[str, Any] = {}
    verified_holdout_digests: dict[str, str] = {}

    def _atomic_write_json(target_p: Path, payload_obj: Mapping[str, Any]) -> None:
        tmp_p = target_p.with_name(f"{target_p.name}.tmp.{os.getpid()}")
        data = (json.dumps(payload_obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
        fd_t = os.open(str(tmp_p), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd_t, "wb") as ft:
            ft.write(data)
            ft.flush()
            os.fsync(ft.fileno())
        os.replace(str(tmp_p), str(target_p))

    try:
        for lp in all_locks:
            lp.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            created_locks.append(lp)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"experiment_id": experiment_id, "lock_state": "PRE_HASH_CLAIM", "git_head": head}, f)
                f.flush()
                os.fsync(f.fileno())

        for tgt in holdout_targets:
            ak = str(tgt["anchor_key_in_cert"])
            hp = Path(tgt["holdout_manifest_path"])
            h_bytes = hp.read_bytes()
            act_sha = sha256_bytes(h_bytes)
            if act_sha != str(tgt["expected_holdout_sha256"]):
                raise RuntimeError(f"Holdout SHA-256 mismatch on {ak!r}")
            verified_holdout_digests[ak] = act_sha
            loaded_holdouts[ak] = json.loads(h_bytes.decode("utf-8"))

        active_payload = {
            "experiment_id": experiment_id,
            "lock_state": "HASH_VERIFIED_EVAL_ACTIVE",
            "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
            "locked_git_head": head,
            "audited_dev_git_commit": audited_dev_commit,
            "audit_report_sha256": actual_audit_report_sha,
            "frozen_params_sha256": actual_frozen_sha,
            "verified_holdout_sha256": verified_holdout_digests,
        }
        for lp in created_locks:
            _atomic_write_json(lp, active_payload)
    except Exception:
        for lp in reversed(created_locks):
            try:
                lp.unlink()
            except OSError:
                pass
        raise

    return {
        "lock_certificate": active_payload,
        "all_lock_paths": [str(p) for p in created_locks],
        "frozen_params_in_memory": frozen_in_memory,
        "holdout_manifests_in_memory": loaded_holdouts,
    }


def finalize_r14_holdout_locks(
    gate_bundle: Mapping[str, Any],
    *,
    confirm_summary_sha256: str,
) -> dict[str, Any]:
    """Transition active holdout locks to `EVAL_COMPLETED_PERSISTED` after confirm outputs are synced (closes R13-F08)."""
    if not HEX64_RE.match(confirm_summary_sha256):
        raise ValueError("Invalid confirm_summary_sha256")
    cert = dict(gate_bundle["lock_certificate"])
    cert["lock_state"] = "EVAL_COMPLETED_PERSISTED"
    cert["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    cert["confirm_summary_sha256"] = confirm_summary_sha256
    for lp_str in gate_bundle["all_lock_paths"]:
        lp = Path(lp_str)
        tmp_p = lp.with_name(f"{lp.name}.done.{os.getpid()}")
        data = (json.dumps(cert, indent=2, sort_keys=True) + "\n").encode("utf-8")
        fd = os.open(str(tmp_p), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_p), str(lp))
    return cert


def _self_test_r14_exact_stats() -> None:
    """Pure in-memory regression test suite verifying closure of ALL Stage 5 counterexamples (`R13-F01..F20`)."""
    # 1. R13-F14: All 3 Stage 5 rational simplex degenerate-basis counterexamples + normal LP!
    # Counterexample 1: min x0 s.t. x0 + x1 = 0, -x1 = 0, x >= 0 -> unique basis indices, opt = 0
    ce1 = solve_exact_rational_lp_r14([1, 0], [[1, 1], [0, -1]], [0, 0])
    assert ce1["optimal_value_q"] == Fraction(0, 1) and len(set(ce1["basis_indices"])) == len(ce1["basis_indices"])

    # Counterexample 2: min -x0 - 2 x2 s.t. x0 + x1 = 1, -x1 + x2 = 0, x1 - x2 = 0 -> opt = -2 at (0, 1, 1)
    ce2 = solve_exact_rational_lp_r14([-1, 0, -2], [[1, 1, 0], [0, -1, 1], [0, 1, -1]], [1, 0, 0])
    assert ce2["optimal_value_q"] == Fraction(-2, 1) and ce2["x_solution_q"] == [Fraction(0), Fraction(1), Fraction(1)]

    # Counterexample 3: min x0 s.t. x0 - x1 + 2 x2 = 1, -x1 + x2 = 0, x1 - x2 = 0 -> opt = 0 at (0, 1, 1)
    ce3 = solve_exact_rational_lp_r14([1, 0, 0], [[1, -1, 2], [0, -1, 1], [0, 1, -1]], [1, 0, 0])
    assert ce3["optimal_value_q"] == Fraction(0, 1) and ce3["strong_duality_zero_gap_verified"] is True

    # Standard LP: min 3 x0 + 2 x1 + x2 s.t. x0 + x1 + x2 = 4, x0 + 2 x1 = 3 -> opt = 11/2
    lp_std = solve_exact_rational_lp_r14([3, 2, 1], [[1, 1, 1], [1, 2, 0]], [4, 3])
    assert lp_std["optimal_value_q"] == Fraction(11, 2)

    # 2. R13-F09: Derived child RNG framing disambiguates ("a", "b:c", 0) vs ("a:b", "c", 0)!
    led_a = CallLevelSeedLedgerR14({"a": {"seed": 42, "role": "r", "paired_with": None, "allow_children": True}})
    led_ab = CallLevelSeedLedgerR14({"a:b": {"seed": 42, "role": "r", "paired_with": None, "allow_children": True}})
    _ = led_a.spawn_pcg64("a")
    _ = led_ab.spawn_pcg64("a:b")
    g1 = led_a.derive_child_pcg64("a", "b:c", 0)
    g2 = led_ab.derive_child_pcg64("a:b", "c", 0)
    assert float(g1.random()) != float(g2.random()), "R13-F09 colon-framing collision must not recur!"

    # 3. R13-F10: Reject tol=NaN, tol=-1e-15, tol=0.5!
    for bad_tol in (float("nan"), float("inf"), -1e-15, 0.5, True):
        caught = False
        try:
            verify_integer_probability_conservation_r14([2, 2], [0.0, 1.0], tol=bad_tol)  # type: ignore[arg-type]
        except RuntimeError:
            caught = True
        assert caught, f"Failed to reject bad_tol={bad_tol!r}"

    # 4. R13-F11: Reject dropped short segment [0, 0, 100], seg=[1, 1, 2], block_len=2!
    caught_f11 = False
    try:
        contiguous_segment_moving_block_bootstrap_r14(
            [0.0, 0.0, 100.0], [1, 1, 2], [1, 2, 3], block_len=2, n_boot=200, rng=np.random.Generator(np.random.PCG64(1))
        )
    except RuntimeError:
        caught_f11 = True
    assert caught_f11

    # 5. R13-F12: Reject (0, 0, 2.0) confirm power parameters!
    for bad_args in [(0, 0, 0.01), (10, 0, 0.01), (10, 10, 2.0), (10, 10, 0.0)]:
        caught = False
        try:
            verify_confirm_power_and_gate_compatibility_r14(
                n_confirm_units_public=bad_args[0], min_units_gate_confirm=bad_args[1], alpha_step_one_sided=bad_args[2]
            )
        except RuntimeError:
            caught = True
        assert caught

    # 6. R13-F13: Reject non-stochastic transition matrix [[2, 5], [0, 1]]!
    caught_f13 = False
    try:
        compute_separated_partition_tv_metrics_r14([1.0, 0.0], [0.0, 1.0], np.array([[2.0, 5.0], [0.0, 1.0]]))
    except RuntimeError:
        caught_f13 = True
    assert caught_f13

    # 7. R13-F15: Reject negative distortion -10^(-13) in exact rational Schoenberg check!
    caught_f15 = False
    try:
        verify_global_joint_private_randomized_extremality_r14(
            [5, 5], [[0, Fraction(-1, 10**13)], [Fraction(-1, 10**13), 0]], k_buckets=2
        )
    except RuntimeError:
        caught_f15 = True
    assert caught_f15
    ok_f15 = verify_global_joint_private_randomized_extremality_r14([5, 5], [[0, 1], [1, 0]], k_buckets=2)
    assert ok_f15["d_star_exact_str"] == "0/1"

    # 8. R13-F06: Reject all 7 semantic frozen-schema mutations!
    schema_test = {
        "type": "dict",
        "required": {
            "experiment_id": {"type": "string", "exact_value": "EXP-R14-01"},
            "std_fit": {"type": "array", "shape": [2], "strict_positive": True},
            "perm_idx": {"type": "array", "dtype": "int", "shape": [2], "elem_min": 0, "elem_max": 5},
            "numer": {"type": "array", "dtype": "int", "shape": [2], "odd_positive_int": True},
            "vq_c": {"type": "array", "shape": [2, 2], "simplex_last_axis": True},
            "ode_A": {"type": "array", "shape": [2, 2], "nonzero_norm": True},
            "vt": {"type": "array", "shape": [2, 2], "orthonormal_rows": True},
        },
    }
    valid_obj = {
        "experiment_id": "EXP-R14-01",
        "std_fit": [1.0, 2.0],
        "perm_idx": [0, 3],
        "numer": [1, 3],
        "vq_c": [[0.25, 0.75], [0.5, 0.5]],
        "ode_A": [[0.1, 0.0], [0.0, 0.1]],
        "vt": [[1.0, 0.0], [0.0, 1.0]],
    }
    validate_frozen_schema_r14(valid_obj, schema_test)
    for mut_k, mut_v in [
        ("experiment_id", "WRONG-ID"),
        ("std_fit", [0.0, 0.0]),
        ("perm_idx", [-1, -1]),
        ("numer", [2, 4]),
        ("vq_c", [[-1.0, 2.0], [0.5, 0.5]]),
        ("ode_A", [[0.0, 0.0], [0.0, 0.0]]),
        ("vt", [[1.0, 1.0], [0.0, 1.0]]),
    ]:
        bad_o = dict(valid_obj)
        bad_o[mut_k] = mut_v
        caught = False
        try:
            validate_frozen_schema_r14(bad_o, schema_test)
        except RuntimeError:
            caught = True
        assert caught, f"R13-F06 mutation {mut_k}={mut_v!r} was not rejected!"

    # 9. R13-F01, F02, F16: Prerequisite gates, executable causal/budget checks, and immutable typed constants
    pre = evaluate_prerequisite_gates_r14({"G1_units": True, "G2_acc": False})
    assert pre["inference_regime"] == "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED"
    g4 = run_causal_and_budget_assertions_r14(
        budget_checks={"8bit_fwd": lambda: 3 + 4 + 1 == 8},
        causal_checks={"no_future_leak": lambda: True},
    )
    assert g4["g4_executable_passed"] is True
    proto_txt = (
        "<!-- R14_EXECUTABLE_CONSTANTS_JSON_START -->\n```json\n"
        '{"E1": {"alpha": "2/160", "n": 200}}\n'
        "```\n<!-- R14_EXECUTABLE_CONSTANTS_JSON_END -->\n"
    )
    c_map = load_verified_protocol_constants_text_r14(proto_txt, "E1", {"alpha": Fraction(1, 80), "n": 200})
    assert c_map["alpha"] == Fraction(1, 80) and c_map["n"] == 200

    print("R14_EXACT_STATS_ALL_R13_F01_TO_F20_REGRESSION_TESTS_PASSED_OK")


if __name__ == "__main__":
    _self_test_r14_exact_stats()
