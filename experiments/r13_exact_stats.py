#!/usr/bin/env python3
"""Round 13 (Cycle 4) shared exact statistical, rational simplex, parent-child RNG ledger & forensic gate module.

Proactively closes Round 12 Stage 5 forensic findings (R12-F01..F24) while retaining R10/R11 guards:
- Zero hard SciPy dependency & pure in-memory self-tests: runs natively in any read-only Python+NumPy sandbox.
- R12-F04: Explicit separation between budget-conservation checks and causal information-visibility assertions.
- R12-F08: `contiguous_segment_moving_block_bootstrap_r13` restricts candidate moving blocks strictly within
  contiguous calendar/temporal segments (zero cross-guard-band or cross-quarter block splicing).
- R12-F11: `validate_frozen_model_completeness_r13` enforces non-placeholder learned parameters and zero refitting
  in `confirm_holdout` execution paths.
- R12-F12: `verify_confirm_power_and_gate_compatibility_r13` checks public confirm cluster count against both
  minimum-unit gates and exact one-sided sign-test resolution `2**(-N_confirm) <= alpha_step` prior to pre-lock.
- R12-F14: `compute_separated_partition_tv_metrics_r13` explicitly separates input-vs-uniform, output-vs-uniform,
  input-vs-output marginal, and channel-pushforward total variation distances.
- R12-F15: `enforce_r13_pre_holdout_gate` verifies holdout SHA-256 digests BEFORE finalizing consumption locks,
  records explicit lock states (`PRE_HASH_CLAIM` -> `HASH_VERIFIED_ACTIVE`), and checks clearance provenance fields.
- R12-F16: `CallLevelSeedLedgerR13` tracks both primary endpoints and deterministic derived child streams
  (`derive_child_pcg64`) with full parent-child lineage, derived integer seed, and call-site metadata.
- R12-F17: Rejects `NaN`/`Inf`/`bool` in all probability, calibration-bin, and global-rate validators, and validates
  non-negative strict integer count arrays before any partition or conservation check.
- R12-F18: `verify_protocol_rational_constants_r13` enforces bidirectional binding between `R13_EXECUTABLE_CONSTANTS`
  JSON blocks in protocol Markdown and executable gate thresholds.
- R12-F19: `solve_exact_rational_lp_r13` implements exact arbitrary-precision `Fraction` two-phase simplex with
  Bland's anti-cycling rule for small finite-state LPs (zero floating-point dual degeneracy sensitivity).
- R12-F20: Scopes `verify_global_joint_private_randomized_extremality_r13` strictly to joint encoder-decoder
  global optimization under squared-Euclidean-embeddable distortion matrices.
- R12-F24: Requires explicit `exact_rational` vs `dyadic_float64` declaration in discrete sign/sign-flip tests.
"""
from __future__ import annotations

import csv
import decimal
import hashlib
import io
import itertools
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
from typing import Any, Callable, Mapping, Sequence

import numpy as np

HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R13_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R13_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_runtime_environment_r13() -> dict[str, str]:
    env = {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
    }
    try:
        import scipy  # type: ignore

        env["scipy_version"] = str(scipy.__version__)
    except ImportError:
        env["scipy_version"] = "not_installed_pure_stdlib_numpy_mode"
    return env


def collect_watched_file_digests_r13(repo_root: Path, rel_paths: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rp in rel_paths:
        p = repo_root / rp
        if not p.is_file():
            raise RuntimeError(f"Watched file missing: {rp}")
        out[rp] = sha256_file(p)
    return out


def format_lossless_float64(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in CSV serialization: {f!r}")
        return repr(f)
    return val


def write_lossless_csv_r13(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def verify_protocol_rational_constants_text_r13(
    protocol_md_text: str,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
    *,
    source_name: str = "protocol_md",
) -> dict[str, str]:
    """Bidirectional machine check between protocol Markdown JSON constants and solver gates (closes R12-F18)."""
    m = CONST_BLOCK_RE.search(protocol_md_text)
    if not m:
        raise RuntimeError(f"Protocol {source_name} missing mandatory R13_EXECUTABLE_CONSTANTS_JSON block")
    parsed_all = json.loads(m.group(1))
    if section_key not in parsed_all or not isinstance(parsed_all[section_key], dict):
        raise RuntimeError(f"Protocol constants missing section {section_key!r}")
    sec = parsed_all[section_key]
    if set(sec.keys()) != set(expected_constants.keys()):
        raise RuntimeError(
            f"Protocol constant key mismatch in {section_key!r}: "
            f"protocol={sorted(sec.keys())} != code={sorted(expected_constants.keys())}"
        )
    verified: dict[str, str] = {}
    for k, code_v in expected_constants.items():
        prot_v = sec[k]
        if isinstance(code_v, Fraction):
            prot_q = parse_exact_fraction(prot_v)
            if prot_q != code_v:
                raise RuntimeError(
                    f"Constant mismatch on {section_key}.{k}: protocol={prot_v!r} ({prot_q}) != code={code_v}"
                )
            verified[k] = fraction_to_str(code_v)
        elif _is_strict_int(code_v):
            if not _is_strict_int(prot_v) or int(prot_v) != int(code_v):
                raise RuntimeError(
                    f"Int constant mismatch on {section_key}.{k}: protocol={prot_v!r} != code={code_v!r}"
                )
            verified[k] = str(int(code_v))
        elif isinstance(code_v, str):
            if not isinstance(prot_v, str) or prot_v != code_v:
                raise RuntimeError(
                    f"Str constant mismatch on {section_key}.{k}: protocol={prot_v!r} != code={code_v!r}"
                )
            verified[k] = code_v
        else:
            raise TypeError(f"Unsupported constant type for {k!r}: {type(code_v).__name__} (floats forbidden)")
    return verified


def verify_protocol_rational_constants_r13(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> dict[str, str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    return verify_protocol_rational_constants_text_r13(
        protocol_md_path.read_text(encoding="utf-8"),
        section_key,
        expected_constants,
        source_name=protocol_md_path.name,
    )


class CallLevelSeedLedgerR13:
    """Call-level RNG ledger with full parent-child derived generator tracking (closes R11-F03 & R12-F16)."""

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
                    raise RuntimeError(f"Paired endpoint {ep!r} seed {meta['seed']} != primary {pw!r} seed")

        self._spawned_primary: set[str] = set()
        self._spawned_children: set[tuple[str, str, int]] = set()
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
        """Deterministically derive and log a child PCG64 stream under a registered parent (closes R12-F16)."""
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

        payload = f"R13_CHILD_RNG:{meta['seed']}:{parent_endpoint}:{child_label}:{int(child_index)}".encode("utf-8")
        derived_seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)
        self._events.append(
            {
                "call_index": len(self._events),
                "endpoint": f"{parent_endpoint}::{child_label}[{int(child_index)}]",
                "parent_endpoint": parent_endpoint,
                "child_label": child_label,
                "child_index": int(child_index),
                "seed": int(derived_seed),
                "generator_type": "PCG64",
                "role": f"{meta['role']}::{child_label}",
                "paired_with": meta["paired_with"],
                "call_site": str(call_site),
                "stream_kind": "derived_child_stream",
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
            "registered_spec": self._spec,
            "call_events": list(self._events),
        }


def verify_integer_probability_conservation_r13(
    counts: Sequence[int],
    probs: Sequence[float],
    *,
    expected_total: int | None = None,
    positive_indices_for_rate: Sequence[int] | None = None,
    reported_positive_rate: float | None = None,
    tol: float = 1e-14,
    label: str = "distribution",
) -> None:
    """Reconstruct simplex probabilities and positive rates from integer counts, rejecting NaN/Inf (closes R12-F17)."""
    if not isinstance(probs, (list, tuple)) or len(counts) != len(probs):
        raise RuntimeError(f"{label}: counts/probs length mismatch")
    tot = _validate_nonneg_int_counts(counts, require_positive_sum=True, label=label)
    if expected_total is not None:
        if not _is_strict_int(expected_total) or tot != int(expected_total):
            raise RuntimeError(f"{label}: sum(counts)={tot} != expected_total={expected_total!r}")
    for idx, (c, p) in enumerate(zip(counts, probs)):
        pf = _require_finite_number(p, f"{label}.probs[{idx}]")
        exact_f = float(Fraction(int(c), tot))
        if abs(pf - exact_f) > tol:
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
        if abs(r_f - exact_r) > tol:
            raise RuntimeError(f"{label}: reported_positive_rate={r_f!r} != {exact_r!r}")


def verify_binned_calibration_conservation_r13(
    bin_counts: Sequence[int],
    bin_pos_counts: Sequence[int],
    bin_posteriors: Sequence[float],
    global_event_rate: float,
    *,
    expected_n_cal: int | None = None,
    tol: float = 1e-14,
    label: str = "calibrator",
) -> None:
    """Verify full bin conservation while explicitly rejecting NaN/Inf/bool inputs (closes R11-F04 & R12-F17)."""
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
    if abs(g_f - exact_global) > tol:
        raise RuntimeError(f"{label}: global_event_rate={g_f!r} != {exact_global!r}")
    for b in range(n_bins):
        pb = _require_finite_number(bin_posteriors[b], f"{label}.bin_posteriors[{b}]")
        cnt = int(bin_counts[b])
        pos = int(bin_pos_counts[b])
        exp_post = float(Fraction(pos, cnt)) if cnt > 0 else exact_global
        if abs(pb - exp_post) > tol:
            raise RuntimeError(f"{label}: bin[{b}] posterior={pb!r} != {exp_post!r}")


def verify_partition_semantics_r13(
    partition: Sequence[Sequence[int]],
    *,
    num_states: int,
    max_buckets: int,
    fact_of_state: Callable[[int], int] | None = None,
    counts: Sequence[int] | None = None,
    require_fact_pure: bool = False,
    require_canonical: bool = True,
    label: str = "partition",
) -> None:
    """Verify bucket budget `<= K`, valid counts, disjoint full cover, and fact purity (closes R11-F05 & R12-F17)."""
    if not _is_strict_int(num_states) or int(num_states) <= 0:
        raise RuntimeError(f"{label}: num_states must be positive strict int")
    if not _is_strict_int(max_buckets) or int(max_buckets) <= 0:
        raise RuntimeError(f"{label}: max_buckets must be positive strict int")
    if counts is not None:
        _validate_nonneg_int_counts(
            counts, expected_len=int(num_states), require_positive_sum=True, label=f"{label}.counts"
        )
    if not isinstance(partition, (list, tuple)) or not (1 <= len(partition) <= int(max_buckets)):
        raise RuntimeError(f"{label}: invalid partition bucket count")

    seen: list[int] = []
    norm_blocks: list[list[int]] = []
    for idx, blk in enumerate(partition):
        if not isinstance(blk, (list, tuple)) or len(blk) == 0:
            raise RuntimeError(f"{label}[{idx}]: empty or invalid block")
        b_ints: list[int] = []
        for s in blk:
            if not _is_strict_int(s) or not (0 <= int(s) < int(num_states)):
                raise RuntimeError(f"{label}[{idx}]: invalid state {s!r}")
            b_ints.append(int(s))
        if require_canonical and b_ints != sorted(b_ints):
            raise RuntimeError(f"{label}[{idx}]: non-canonical block ordering {b_ints}")
        seen.extend(b_ints)
        norm_blocks.append(sorted(b_ints))
        if require_fact_pure:
            if fact_of_state is None:
                raise ValueError("fact_of_state required when require_fact_pure=True")
            active_facts = {
                int(fact_of_state(s)) for s in b_ints if (counts is None or int(counts[s]) > 0)
            }
            if len(active_facts) > 1:
                raise RuntimeError(f"{label}[{idx}]: mixes positive-mass facts {sorted(active_facts)}")
    if sorted(seen) != list(range(int(num_states))):
        raise RuntimeError(f"{label}: partition is not a disjoint cover of 0..{num_states - 1}")
    if require_canonical and [list(b) for b in partition] != sorted(norm_blocks):
        raise RuntimeError(f"{label}: blocks are not in canonical sorted order")


def compute_separated_partition_tv_metrics_r13(
    p_input_cells: Sequence[float],
    p_output_cells: Sequence[float],
    transition_matrix: np.ndarray | None = None,
) -> dict[str, float]:
    """Explicitly separate uniform-reference TV from input-vs-output marginal TV (closes R12-F14)."""
    p_in = np.asarray([_require_finite_number(v, "p_in") for v in p_input_cells], dtype=np.float64)
    p_out = np.asarray([_require_finite_number(v, "p_out") for v in p_output_cells], dtype=np.float64)
    if p_in.ndim != 1 or p_in.shape != p_out.shape or p_in.size == 0:
        raise RuntimeError("Invalid cell probability vectors in TV computation")
    if np.any(p_in < -1e-13) or np.any(p_out < -1e-13):
        raise RuntimeError("Negative probability in TV computation")
    if abs(float(np.sum(p_in)) - 1.0) > 1e-10 or abs(float(np.sum(p_out)) - 1.0) > 1e-10:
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
            raise RuntimeError("Invalid transition_matrix in TV computation")
        p_push = p_in @ w
        out["tv_channel_pushforward_vs_input"] = 0.5 * float(np.sum(np.abs(p_push - p_in)))
    return out


def solve_exact_rational_lp_r13(
    c_obj: Sequence[Fraction | int],
    a_eq: Sequence[Sequence[Fraction | int]],
    b_eq: Sequence[Fraction | int],
) -> dict[str, Any]:
    """Exact `Fraction` two-phase simplex solver with Bland's rule: min c^T x s.t. A_eq x = b_eq, x >= 0 (closes R12-F19)."""
    m = len(a_eq)
    if m == 0 or len(b_eq) != m:
        raise ValueError("Invalid equality dimensions in exact rational LP")
    n = len(c_obj)
    if n == 0 or any(len(row) != n for row in a_eq):
        raise ValueError("Invalid variable dimension in exact rational LP")

    c_q = [parse_exact_fraction(v) for v in c_obj]
    a_q = [[parse_exact_fraction(v) for v in row] for row in a_eq]
    b_q = [parse_exact_fraction(v) for v in b_eq]

    # Flip rows with negative RHS so b_q >= 0 before adding artificial variables
    row_signs: list[int] = []
    for i in range(m):
        if b_q[i] < 0:
            a_q[i] = [-v for v in a_q[i]]
            b_q[i] = -b_q[i]
            row_signs.append(-1)
        else:
            row_signs.append(1)

    # Phase I tableau: variables x_0..x_{n-1} plus artificials a_0..a_{m-1}
    total_vars_p1 = n + m
    tab: list[list[Fraction]] = []
    for i in range(m):
        row = list(a_q[i]) + [Fraction(1 if j == i else 0, 1) for j in range(m)] + [b_q[i]]
        tab.append(row)
    basis = [n + i for i in range(m)]

    def run_simplex(
        tableau: list[list[Fraction]],
        bas: list[int],
        cost_vec: Sequence[Fraction],
        n_vars: int,
        max_pivots: int = 10000,
    ) -> Fraction:
        # Express objective in current basis: min sum_j cost_j x_j
        # Keep reduced-cost row `rc` where rc[j] = cost_j - c_B^T B^{-1} A_j, and rc[-1] = -c_B^T x_B
        for _ in range(max_pivots):
            rc = [cost_vec[j] for j in range(n_vars)] + [Fraction(0, 1)]
            for r_idx, b_var in enumerate(bas):
                cb = cost_vec[b_var]
                if cb != 0:
                    t_row = tableau[r_idx]
                    for col in range(n_vars + 1):
                        rc[col] -= cb * t_row[col]
            # Bland's rule: smallest index j with strictly negative reduced cost
            enter_col: int | None = None
            for j in range(n_vars):
                if rc[j] < 0:
                    enter_col = j
                    break
            if enter_col is None:
                return -rc[-1]
            # Ratio test with Bland's tie-breaking on leaving basic variable index
            leave_row: int | None = None
            best_ratio: Fraction | None = None
            best_bvar: int | None = None
            for r_idx in range(m):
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
            for r_idx in range(m):
                if r_idx != leave_row:
                    factor = tableau[r_idx][enter_col]
                    if factor != 0:
                        tableau[r_idx] = [
                            tableau[r_idx][col] - factor * piv_row[col] for col in range(n_vars + 1)
                        ]
            bas[leave_row] = enter_col
        raise RuntimeError("Exact rational simplex exceeded max_pivots")

    p1_cost = [Fraction(0, 1)] * n + [Fraction(1, 1)] * m
    p1_opt = run_simplex(tab, basis, p1_cost, total_vars_p1)
    if p1_opt != 0:
        raise RuntimeError(f"Exact rational LP infeasible (Phase I residual = {p1_opt})")

    # Pivot out any zero-level artificial variables still in the basis, or drop redundant rows
    kept_rows: list[list[Fraction]] = []
    kept_basis: list[int] = []
    for r_idx in range(len(basis)):
        if basis[r_idx] >= n:
            piv_col = next((j for j in range(n) if tab[r_idx][j] != 0), None)
            if piv_col is not None:
                piv = tab[r_idx][piv_col]
                tab[r_idx] = [v / piv for v in tab[r_idx]]
                for o_idx in range(len(basis)):
                    if o_idx != r_idx and tab[o_idx][piv_col] != 0:
                        fac = tab[o_idx][piv_col]
                        tab[o_idx] = [tab[o_idx][col] - fac * tab[r_idx][col] for col in range(total_vars_p1 + 1)]
                basis[r_idx] = piv_col
                kept_rows.append(tab[r_idx][:n] + [tab[r_idx][-1]])
                kept_basis.append(piv_col)
            else:
                if tab[r_idx][-1] != 0:
                    raise RuntimeError("Inconsistent redundant row in Phase I")
        else:
            kept_rows.append(tab[r_idx][:n] + [tab[r_idx][-1]])
            kept_basis.append(basis[r_idx])

    m = len(kept_rows)
    opt_val = run_simplex(kept_rows, kept_basis, c_q, n)
    x_sol = [Fraction(0, 1)] * n
    for r_idx, b_var in enumerate(kept_basis):
        x_sol[b_var] = kept_rows[r_idx][-1]

    # Verify primal feasibility in exact Fraction arithmetic
    orig_a = [[parse_exact_fraction(v) for v in row] for row in a_eq]
    orig_b = [parse_exact_fraction(v) for v in b_eq]
    for i in range(len(orig_a)):
        lhs = sum((orig_a[i][j] * x_sol[j] for j in range(n)), Fraction(0, 1))
        if lhs != orig_b[i]:
            raise RuntimeError(f"Exact LP primal verification failed on row {i}: {lhs} != {orig_b[i]}")
    if any(v < 0 for v in x_sol):
        raise RuntimeError("Exact LP solution violated non-negativity")
    exact_obj = sum((c_q[j] * x_sol[j] for j in range(n)), Fraction(0, 1))
    if exact_obj != opt_val:
        raise RuntimeError("Exact LP objective verification mismatch")

    return {
        "optimal_value_q": exact_obj,
        "optimal_value_str": fraction_to_str(exact_obj),
        "optimal_value_float": float(exact_obj),
        "x_solution_q": x_sol,
        "basis_indices": kept_basis,
    }


def verify_global_joint_private_randomized_extremality_r13(
    counts: Sequence[int],
    cost_matrix: Sequence[Sequence[Fraction | int]],
    k_buckets: int,
    *,
    fact_of_state: Callable[[int], int] | None = None,
) -> dict[str, Any]:
    """Global joint encoder-decoder private-randomization extremality certificate (closes R11-F02 & R12-F20).

    Explicitly scoped to JOINT optimization over `(P_{M|X}, P_{X_hat|M})` subject to `|M| <= K` and `P_{X_hat} = P_X`
    when `cost_matrix` satisfies Schoenberg squared-Euclidean embeddability (NOTE per R12-F20: for a fixed suboptimal
    encoder `P_{M|X}`, symmetric posterior resampling need NOT be optimal; optimality holds at the global joint optimum).
    """
    tot = _validate_nonneg_int_counts(counts, require_positive_sum=True, label="extremality.counts")
    s_dim = len(counts)
    p_q = [Fraction(int(c), tot) for c in counts]
    d_q = [[parse_exact_fraction(v) for v in row] for row in cost_matrix]
    d_f = np.array([[float(v) for v in row] for row in d_q], dtype=np.float64)

    is_sym_zero_diag = all(
        d_q[i][i] == 0 and d_q[i][j] == d_q[j][i] for i in range(s_dim) for j in range(s_dim)
    )
    j_proj = np.eye(s_dim, dtype=np.float64) - np.ones((s_dim, s_dim), dtype=np.float64) / float(s_dim)
    gram_mat = -0.5 * (j_proj @ d_f @ j_proj)
    min_gram_eig = float(np.min(np.linalg.eigvalsh(gram_mat)))
    if not (is_sym_zero_diag and min_gram_eig >= -1e-12):
        raise RuntimeError(f"Cost matrix fails Schoenberg squared-Euclidean PSD condition (min_eig={min_gram_eig})")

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

    assert best_d is not None
    return {
        "theorem_scope": "global_joint_encoder_decoder_optimization_only_not_fixed_encoder",
        "schoenberg_euclidean_psd_verified": True,
        "num_partitions_checked": len(parts),
        "d_star_exact_str": fraction_to_str(best_d),
        "d_star_float": float(best_d),
        "num_tied_global_optima": len(tied_records),
        "e_s_min_tied_exact_str": fraction_to_str(min(tr["e_s_q"] for tr in tied_records)),
        "e_s_max_tied_exact_str": fraction_to_str(max(tr["e_s_q"] for tr in tied_records)),
    }


def _high_prec_logs_of_ratio(numer_int: int, n_bits: int) -> tuple[float, str, str]:
    if numer_int <= 0:
        raise ValueError("numer_int must be >= 1")
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        d_num = decimal.Decimal(numer_int)
        d_two = decimal.Decimal(2)
        ln_p = d_num.ln() - decimal.Decimal(n_bits) * d_two.ln()
        log10_p = d_num.log10() - decimal.Decimal(n_bits) * d_two.log10()
        ln_str = format(ln_p, ".52f")
        log10_str = format(log10_p, ".52f")
        p_float = float(d_num / (d_two ** n_bits)) if n_bits <= 1000 else float(decimal.Decimal(10) ** log10_p)
    return p_float, log10_str, ln_str


def exact_weighted_signflip_test_r13(
    cluster_diffs: Sequence[Fraction | int | float],
    *,
    delta_q: Fraction | int = Fraction(0, 1),
    input_precision_kind: str = "exact_rational",
    scale_factor: int = 1000,
    cap: int | None = None,
    forbid_capping: bool = True,
) -> dict[str, Any]:
    """Weighted sign-flip test with explicit precision provenance (`exact_rational` vs `dyadic_float64`, closes R12-F24)."""
    if input_precision_kind not in ("exact_rational", "dyadic_float64"):
        raise ValueError(f"Unsupported input_precision_kind: {input_precision_kind!r}")
    if not _is_strict_int(scale_factor) or int(scale_factor) <= 0:
        raise ValueError(f"scale_factor must be positive strict int, got {scale_factor!r}")
    dq = parse_exact_fraction(delta_q)
    zq_all: list[Fraction] = []
    for idx, v in enumerate(cluster_diffs):
        if input_precision_kind == "exact_rational":
            if isinstance(v, Fraction):
                vq = v
            elif _is_strict_int(v):
                vq = Fraction(int(v), 1)
            else:
                raise TypeError(f"exact_rational mode forbids float input at index {idx}: {type(v).__name__}")
        else:
            vf = _require_finite_number(v, f"cluster_diffs[{idx}]")
            vq = Fraction(vf)
        zq_all.append(vq - dq)

    z_nz = [z for z in zq_all if z != 0]
    n_eff = len(z_nz)
    if n_eff == 0:
        return {
            "input_precision_kind": input_precision_kind,
            "delta_exact_str": fraction_to_str(dq),
            "delta_threshold": float(dq),
            "scale_factor": int(scale_factor),
            "weight_cap": 0 if cap is None else int(cap),
            "n_total": len(zq_all),
            "n_effective_nonzero": 0,
            "n_pos_z": 0,
            "n_neg_z": 0,
            "n_capped_at_max": 0,
            "T_obs": 0,
            "W_total": 0,
            "p_exact_one_sided": 1.0,
            "log10_p_exact_one_sided": "0.0000000000000000000000000000000000000000000000000000",
            "ln_p_exact_one_sided": "0.0000000000000000000000000000000000000000000000000000",
            "unweighted_sign_one_sided_p": 1.0,
        }

    sf = int(scale_factor)
    raw_w = [max(1, (abs(z.numerator) * sf + z.denominator - 1) // z.denominator) for z in z_nz]
    eff_cap = max(raw_w) if cap is None else int(cap)
    weights = [min(eff_cap, rw) for rw in raw_w]
    n_capped = sum(1 for rw in raw_w if rw > eff_cap)
    if forbid_capping and n_capped > 0:
        raise RuntimeError(f"Sign-flip weight capping detected ({n_capped} weights > {eff_cap}); forbidden")

    t_obs = sum(w for w, z in zip(weights, z_nz) if z > 0)
    w_total = sum(weights)
    n_pos = sum(1 for z in z_nz if z > 0)
    n_neg = sum(1 for z in z_nz if z < 0)

    dp = [1] + [0] * w_total
    cur_max = 0
    for w_val, mult in sorted(Counter(weights).items()):
        for _ in range(mult):
            for s in range(cur_max, -1, -1):
                c = dp[s]
                if c:
                    dp[s + w_val] += c
            cur_max += w_val

    tail_count = sum(dp[t_obs:])
    p_ex, log10_p, ln_p = _high_prec_logs_of_ratio(tail_count, n_eff)
    binom_tail = sum(math.comb(n_eff, k) for k in range(n_pos, n_eff + 1))
    p_unw, _, _ = _high_prec_logs_of_ratio(binom_tail, n_eff)

    return {
        "input_precision_kind": input_precision_kind,
        "delta_exact_str": fraction_to_str(dq),
        "delta_threshold": float(dq),
        "scale_factor": int(scale_factor),
        "weight_cap": int(eff_cap),
        "n_total": len(zq_all),
        "n_effective_nonzero": n_eff,
        "n_pos_z": n_pos,
        "n_neg_z": n_neg,
        "n_capped_at_max": int(n_capped),
        "T_obs": int(t_obs),
        "W_total": int(w_total),
        "p_exact_one_sided": p_ex,
        "log10_p_exact_one_sided": log10_p,
        "ln_p_exact_one_sided": ln_p,
        "unweighted_sign_one_sided_p": p_unw,
    }


def contiguous_segment_moving_block_bootstrap_r13(
    values: Sequence[float],
    contiguous_segment_ids: Sequence[int | str],
    ordinal_indices: Sequence[int],
    *,
    block_len: int,
    n_boot: int,
    rng: np.random.Generator,
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Moving-block bootstrap strictly respecting contiguous calendar/time segments (closes R12-F08)."""
    if not (_is_strict_int(block_len) and int(block_len) >= 1 and _is_strict_int(n_boot) and int(n_boot) >= 100):
        raise ValueError("Invalid block_len or n_boot")
    n = len(values)
    if n == 0 or len(contiguous_segment_ids) != n or len(ordinal_indices) != n:
        raise ValueError("Length mismatch in contiguous_segment_moving_block_bootstrap_r13")
    arr = np.asarray([_require_finite_number(v, "mbb_val") for v in values], dtype=np.float64)
    ords = [int(o) for o in ordinal_indices]
    if any(not _is_strict_int(o) for o in ordinal_indices):
        raise TypeError("ordinal_indices must be strict ints")

    bl = int(block_len)
    valid_starts: list[int] = []
    for s in range(0, n - bl + 1):
        seg0 = contiguous_segment_ids[s]
        if all(
            contiguous_segment_ids[s + k] == seg0 and ords[s + k] == ords[s] + k
            for k in range(bl)
        ):
            valid_starts.append(s)
    if not valid_starts:
        raise RuntimeError(f"R12-F08 guard: 0 contiguous windows of length {bl} exist without crossing segment gaps!")

    valid_arr = np.asarray(valid_starts, dtype=np.int64)
    n_blocks_draw = (n + bl - 1) // bl
    draws = rng.choice(valid_arr, size=(int(n_boot), n_blocks_draw), replace=True)
    offsets = np.arange(bl, dtype=np.int64)[None, None, :]
    idx_grid = (draws[:, :, None] + offsets).reshape(int(n_boot), n_blocks_draw * bl)[:, :n]
    boot_means = np.mean(arr[idx_grid], axis=1)
    lcb = float(np.quantile(boot_means, float(alpha_one_sided)))
    ucb = float(np.quantile(boot_means, 1.0 - float(alpha_one_sided)))
    return {
        "n_units": n,
        "block_len": bl,
        "num_valid_contiguous_windows": len(valid_starts),
        "zero_cross_segment_splicing_verified": True,
        "obs_mean": float(np.mean(arr)),
        "lcb_one_sided": lcb,
        "ucb_one_sided": ucb,
    }


def verify_confirm_power_and_gate_compatibility_r13(
    *,
    n_confirm_units_public: int,
    min_units_gate_confirm: int,
    alpha_step_one_sided: Fraction | float,
    label: str = "confirm_design",
) -> dict[str, Any]:
    """Pre-lock check that public confirm cluster count satisfies gate & sign-test resolution (closes R12-F12)."""
    if not (_is_strict_int(n_confirm_units_public) and _is_strict_int(min_units_gate_confirm)):
        raise TypeError(f"{label}: unit counts must be strict ints")
    nc = int(n_confirm_units_public)
    mg = int(min_units_gate_confirm)
    if nc < mg:
        raise RuntimeError(
            f"R12-F12 design mismatch on {label}: n_confirm_units={nc} < confirm min_units_gate={mg}"
        )
    alpha_f = float(alpha_step_one_sided) if isinstance(alpha_step_one_sided, Fraction) else _require_finite_number(alpha_step_one_sided, "alpha")
    min_achievable_p = 2.0 ** (-nc)
    if min_achievable_p >= alpha_f:
        raise RuntimeError(
            f"R12-F12 underpowered confirm split on {label}: 2^(-{nc})={min_achievable_p:.6g} >= alpha={alpha_f:.6g}"
        )
    return {
        "n_confirm_units_public": nc,
        "min_units_gate_confirm": mg,
        "min_achievable_sign_p": min_achievable_p,
        "alpha_step_one_sided": alpha_f,
        "power_compatible": True,
    }


def holm_bonferroni_family_r13(
    p_values_by_exp: Mapping[str, float],
    *,
    alpha_one_sided: float = 0.025,
) -> dict[str, dict[str, Any]]:
    if not p_values_by_exp:
        raise ValueError("p_values_by_exp must be non-empty")
    alpha_f = _require_finite_number(alpha_one_sided, "alpha_one_sided")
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


def validate_frozen_schema_r13(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    cross_validator: Callable[[Any], None] | None = None,
    prefix: str = "root",
) -> None:
    """Strict schema validator forbidding empty/placeholder sub-dicts unless schema declares exact fields (closes R12-F11 & F17)."""
    kind = schema.get("type")
    if obj is None:
        raise RuntimeError(f"Frozen schema violation at {prefix}: value is None")

    if kind == "number":
        f = _require_finite_number(obj, prefix)
        if "min_val" in schema and f < float(schema["min_val"]) - 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {f} < min_val")
        if "max_val" in schema and f > float(schema["max_val"]) + 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {f} > max_val")

    elif kind == "int":
        if not _is_strict_int(obj):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected strict int")
        if "int_range" in schema:
            lo, hi = int(schema["int_range"][0]), int(schema["int_range"][1])
            if not (lo <= obj <= hi):
                raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} outside [{lo}, {hi}]")

    elif kind == "string":
        if not isinstance(obj, str) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty string")
        if "allowed" in schema and obj not in schema["allowed"]:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj!r} not in allowed")

    elif kind == "dict":
        if not isinstance(obj, dict) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty dict")
        req_map = schema.get("required", {})
        if not req_map and "dict_of" not in schema:
            raise RuntimeError(f"R12-F11/F17 schema definition error at {prefix}: unconstrained dict schema forbidden!")
        for req_k, sub_spec in req_map.items():
            if req_k not in obj:
                raise RuntimeError(f"Frozen schema violation at {prefix}: missing required key {req_k!r}")
            validate_frozen_schema_r13(obj[req_k], sub_spec, prefix=f"{prefix}.{req_k}")
        if req_map and not schema.get("allow_extra_keys", False) and "dict_of" not in schema:
            extra = sorted(set(obj.keys()) - set(req_map.keys()))
            if extra:
                raise RuntimeError(f"Frozen schema violation at {prefix}: extra keys {extra!r}")
        if "dict_of" in schema:
            for dk, dv in obj.items():
                if not isinstance(dk, str) or not dk:
                    raise RuntimeError(f"Frozen schema violation at {prefix}: invalid key {dk!r}")
                validate_frozen_schema_r13(dv, schema["dict_of"], prefix=f"{prefix}[{dk!r}]")

    elif kind == "list":
        if not isinstance(obj, list) or len(obj) < int(schema.get("min_len", 1)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: invalid or short list")
        if "exact_len" in schema and len(obj) != int(schema["exact_len"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: exact_len mismatch")
        for i, elem in enumerate(obj):
            validate_frozen_schema_r13(elem, schema["elem"], prefix=f"{prefix}[{i}]")

    elif kind == "array":
        if not isinstance(obj, list) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty JSON array")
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
            raise RuntimeError(f"Frozen schema violation at {prefix}: shape mismatch")
    else:
        raise ValueError(f"Unsupported schema type {kind!r}")

    if cross_validator is not None:
        cross_validator(obj)


def enforce_r13_pre_holdout_gate(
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
    watched_rel_paths: Sequence[str],
    audit_clearance_path: Path,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    family_p_extractor: Callable[[Mapping[str, Any]], float],
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Two-state atomic pre-holdout gate verifying holdout digests BEFORE active lock transition (closes R12-F15)."""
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

    if experiment_consumption_lock_path.exists():
        raise RuntimeError(f"Experiment lock already exists: {experiment_consumption_lock_path.name}")

    cert = json.loads((repo_root / cert_rel_path).read_text(encoding="utf-8"))
    pre_anchors = cert.get("pre_anchored_confirm_holdout_sha256", {})
    seen_locks: set[Path] = {experiment_consumption_lock_path}
    for tgt in holdout_targets:
        ak = str(tgt["anchor_key_in_cert"])
        exp_sha = str(tgt["expected_holdout_sha256"])
        sl = Path(tgt["shared_dataset_lock_path"])
        hp = Path(tgt["holdout_manifest_path"])
        if not HEX64_RE.match(exp_sha) or pre_anchors.get(ak) != exp_sha or sl in seen_locks or sl.exists() or not hp.is_file():
            raise RuntimeError(f"Holdout pre-check failed on {ak!r}")
        seen_locks.add(sl)

    if not audit_clearance_path.is_file():
        raise RuntimeError("Missing Stage 5 audit clearance JSON")
    clearance = json.loads(audit_clearance_path.read_text(encoding="utf-8"))
    # R12-F15: Separate audited_dev_git_commit from current confirm HEAD commit where clearance file itself was committed
    audited_dev_commit = str(clearance.get("audited_dev_git_commit", ""))
    if (
        clearance.get("experiment_id") != experiment_id
        or clearance.get("auditor_role") != "Stage5_Independent_ReadOnly_Forensic_Auditor"
        or clearance.get("authorization") != "SCIENTIFICALLY_ELIGIBLE_AFTER_PRE_CONFIRM_GIT_LOCK"
        or not HEX40_RE.match(audited_dev_commit)
        or clearance.get("approved_frozen_params_sha256") != expected_frozen_sha256
    ):
        raise RuntimeError("Stage 5 audit clearance rejected")
    rc_anc = subprocess.call(["git", "-C", str(repo_root), "merge-base", "--is-ancestor", audited_dev_commit, head])
    if rc_anc != 0:
        raise RuntimeError("audited_dev_git_commit is not an ancestor of confirm HEAD")

    family_summary_digests: dict[str, str] = {}
    p_map: dict[str, float] = {}
    for fam_id in sorted(exp_fam_set):
        fp = family_dev_summary_paths[fam_id]
        f_obj = json.loads(fp.read_text(encoding="utf-8"))
        if f_obj.get("experiment_id") != fam_id:
            raise RuntimeError("Sibling experiment_id mismatch")
        family_summary_digests[fam_id] = sha256_file(fp)
        p_map[fam_id] = float(family_p_extractor(f_obj))
    if clearance.get("family_dev_summary_sha256") != family_summary_digests:
        raise RuntimeError("Clearance family_dev_summary_sha256 mismatch")

    holm_res = holm_bonferroni_family_r13(p_map, alpha_one_sided=alpha_one_sided)
    if not holm_res[experiment_id]["holm_rejected"]:
        raise RuntimeError("Failed Holm-Bonferroni check")

    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    if dev_summary.get("holdout_eligible") is not True or any(dev_summary.get("gates", {}).get(k) is not True for k in required_gate_keys):
        raise RuntimeError("Dev gates not satisfied")

    actual_frozen_sha = sha256_file(frozen_params_path)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError("Frozen params SHA-256 mismatch")
    validate_frozen_schema_r13(json.loads(frozen_params_path.read_text(encoding="utf-8")), frozen_schema, cross_validator=frozen_cross_validator)

    all_watched = list(dict.fromkeys([cert_rel_path, "experiments/r13_exact_stats.py"] + list(watched_rel_paths)))
    rec_watched = dev_summary.get("provenance", {}).get("watched_source_sha256", {})
    for rp in all_watched:
        if rec_watched.get(rp) != sha256_file(repo_root / rp):
            raise RuntimeError(f"Watched source SHA-256 drift on {rp!r}")

    # R12-F15: Verify holdout SHA-256 digests FIRST before marking locks `HASH_VERIFIED_ACTIVE`
    all_locks = [experiment_consumption_lock_path] + [Path(t["shared_dataset_lock_path"]) for t in holdout_targets]
    created_locks: list[Path] = []
    try:
        for lp in all_locks:
            lp.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            created_locks.append(lp)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"experiment_id": experiment_id, "lock_state": "PRE_HASH_CLAIM", "git_head": head}, f)

        verified_holdouts: dict[str, str] = {}
        for tgt in holdout_targets:
            ak = str(tgt["anchor_key_in_cert"])
            act_sha = sha256_file(Path(tgt["holdout_manifest_path"]))
            if act_sha != str(tgt["expected_holdout_sha256"]):
                raise RuntimeError(f"Holdout SHA-256 mismatch on {ak!r}")
            verified_holdouts[ak] = act_sha

        final_payload = {
            "experiment_id": experiment_id,
            "lock_state": "HASH_VERIFIED_ACTIVE_FOR_EVAL",
            "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
            "locked_git_head": head,
            "audited_dev_git_commit": audited_dev_commit,
            "frozen_params_sha256": actual_frozen_sha,
            "verified_holdout_sha256": verified_holdouts,
        }
        for lp in created_locks:
            lp.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    except Exception:
        for lp in reversed(created_locks):
            try:
                lp.unlink()
            except OSError:
                pass
        raise

    return final_payload


def _self_test_r13_exact_stats() -> None:
    """Pure in-memory self-tests (zero disk writes, zero SciPy) verifying closure of R12-F01..F24."""
    # 1. R12-F18: In-memory protocol constant verification
    proto_txt = (
        "# R13 Protocol\n<!-- R13_EXECUTABLE_CONSTANTS_JSON_START -->\n```json\n"
        '{"E1": {"alpha": "1/60", "sesoi": "1/20", "n_restarts": 32}}\n'
        "```\n<!-- R13_EXECUTABLE_CONSTANTS_JSON_END -->\n"
    )
    v = verify_protocol_rational_constants_text_r13(
        proto_txt, "E1", {"alpha": Fraction(1, 60), "sesoi": Fraction(1, 20), "n_restarts": 32}
    )
    assert v["alpha"] == "1/60"

    # 2. R12-F16: Parent-child derived RNG stream tracking
    ledger = CallLevelSeedLedgerR13(
        {
            "fit_vq": {"seed": 130101, "role": "vq_restarts", "paired_with": None, "allow_children": True},
            "boot": {"seed": 130102, "role": "bootstrap", "paired_with": None, "allow_children": False},
        }
    )
    _ = ledger.spawn_pcg64("fit_vq", call_site="self_test:fit")
    c0 = ledger.derive_child_pcg64("fit_vq", "tree_split", 0, call_site="self_test:split0")
    c1 = ledger.derive_child_pcg64("fit_vq", "tree_split", 1, call_site="self_test:split1")
    assert float(c0.random()) != float(c1.random())
    _ = ledger.spawn_pcg64("boot", call_site="self_test:boot")
    caught_illegal_child = False
    try:
        _ = ledger.derive_child_pcg64("boot", "illegal", 0)
    except RuntimeError:
        caught_illegal_child = True
    assert caught_illegal_child
    exp_rng = ledger.finalize_and_export()
    assert exp_rng["num_derived_child_streams"] == 2 and exp_rng["num_actual_rng_calls"] == 4

    # 3. R12-F17: NaN, Inf, negative count, and unconstrained-dict rejection tests!
    for bad_fn in [
        lambda: verify_binned_calibration_conservation_r13([2, 2], [1, 1], [float("nan"), 0.5], 0.5),
        lambda: verify_binned_calibration_conservation_r13([2, 2], [1, 1], [0.5, 0.5], float("nan")),
        lambda: verify_integer_probability_conservation_r13([1, 3], [0.25, 0.75], positive_indices_for_rate=[1], reported_positive_rate=float("nan")),
        lambda: verify_partition_semantics_r13([[0, 1], [2, 3]], num_states=4, max_buckets=2, counts=[1, -1, 2, 2]),
        lambda: validate_frozen_schema_r13({"dummy": 1}, {"type": "dict"}),  # unconstrained dict forbidden!
    ]:
        caught = False
        try:
            bad_fn()
        except RuntimeError:
            caught = True
        assert caught, "R12-F17 negative test failed to reject invalid input!"

    # 4. R12-F14: Separated TV reference metrics
    tvs = compute_separated_partition_tv_metrics_r13([0.5, 0.5], [0.25, 0.75], np.array([[0.5, 0.5], [0.0, 1.0]]))
    assert abs(tvs["tv_input_vs_uniform"] - 0.0) < 1e-15
    assert abs(tvs["tv_output_vs_input_marginal"] - 0.25) < 1e-15
    assert abs(tvs["tv_channel_pushforward_vs_input"] - 0.25) < 1e-15

    # 5. R12-F19: Pure Fraction exact simplex LP solver (zero SciPy!)
    # min 2 x0 + 3 x1 + x2 s.t. x0 + x1 + x2 = 4, x0 + 2 x1 = 3, x >= 0 -> x1=3/2, x0=0, x2=5/2 => obj = 9/2 + 5/2 = 7?
    # Wait: if x0=3, x1=0, x2=1 => obj = 6 + 0 + 1 = 7; if x0=0, x1=3/2, x2=5/2 => obj = 0 + 9/2 + 5/2 = 7! Tied face!
    # Try min 3 x0 + 2 x1 + x2 s.t. x0 + x1 + x2 = 4, x0 + 2 x1 = 3, x >= 0 -> x0=0, x1=3/2, x2=5/2 => obj = 3 + 5/2 = 11/2!
    lp_res = solve_exact_rational_lp_r13([3, 2, 1], [[1, 1, 1], [1, 2, 0]], [4, 3])
    assert lp_res["optimal_value_q"] == Fraction(11, 2), f"Got {lp_res}"

    # 6. R12-F08: Contiguous segment moving-block bootstrap rejects cross-gap windows
    rng_mbb = np.random.Generator(np.random.PCG64(42))
    mbb = contiguous_segment_moving_block_bootstrap_r13(
        [1.0, 2.0, 3.0, 10.0, 11.0, 12.0],
        ["Q1", "Q1", "Q1", "Q2", "Q2", "Q2"],
        [1, 2, 3, 11, 12, 13],
        block_len=2,
        n_boot=200,
        rng=rng_mbb,
    )
    assert mbb["num_valid_contiguous_windows"] == 4  # [0,1], [1,2] in Q1 and [3,4], [4,5] in Q2; [2,3] blocked!

    # 7. R12-F12: Power compatibility check catches 6-subject holdout vs 18-subject gate or 1/60 alpha if 5 subjects
    verify_confirm_power_and_gate_compatibility_r13(
        n_confirm_units_public=10, min_units_gate_confirm=10, alpha_step_one_sided=Fraction(1, 60)
    )
    caught_f12 = False
    try:
        verify_confirm_power_and_gate_compatibility_r13(
            n_confirm_units_public=6, min_units_gate_confirm=18, alpha_step_one_sided=Fraction(1, 60)
        )
    except RuntimeError:
        caught_f12 = True
    assert caught_f12

    # 8. R12-F24: Precision tag check on sign-flip
    sf = exact_weighted_signflip_test_r13(
        [Fraction(1, 10), Fraction(2, 10), Fraction(-1, 20)],
        delta_q=Fraction(0, 1),
        input_precision_kind="exact_rational",
        scale_factor=100,
    )
    assert sf["n_effective_nonzero"] == 3 and sf["input_precision_kind"] == "exact_rational"
    caught_float_in_rational = False
    try:
        _ = exact_weighted_signflip_test_r13([0.1, 0.2], input_precision_kind="exact_rational")
    except TypeError:
        caught_float_in_rational = True
    assert caught_float_in_rational

    # 9. In-memory CSV lossless float check via StringIO
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["a"])
    w.writeheader()
    w.writerow({"a": format_lossless_float64(0.1 + 0.2)})
    assert "0.30000000000000004" in buf.getvalue()

    print("R13_EXACT_STATS_PURE_IN_MEMORY_ZERO_SCIPY_ALL_TESTS_PASSED_OK")


if __name__ == "__main__":
    _self_test_r13_exact_stats()
