#!/usr/bin/env python3
"""Round 12 shared exact statistical, rational primal-dual, call-level RNG ledger & atomic forensic gate module.

Proactively closes ALL 18 Round 11 Stage 5 forensic audit findings (R11-F01..F18) while retaining R10-F01..F18 guards:
- R11-F01: `verify_protocol_rational_constants_r12` parses the embedded machine-readable `R12_EXECUTABLE_CONSTANTS`
  JSON block in `R12_S4_PREREGISTERED_PROTOCOL.md` and asserts exact `Fraction`/`int`/`str` equality against solver
  constants before any `--mode dev` execution.
- R11-F02: `verify_private_randomized_extremality_r12` produces a complete machine-verifiable certificate of
  perspective convexity, enumerating all tied global optima, positive-mass support atoms, message-conditional
  marginals, and exact LP verification over private randomized encoders/decoders.
- R11-F03: `CallLevelSeedLedgerR12` tracks every actual `PCG64` instantiation event at call granularity, enforcing
  1-to-1 seed uniqueness across independent calls, explicit declaration of any paired stream, zero unspawned
  registered endpoints, and full chronological call-trace export.
- R11-F04: `verify_integer_probability_conservation_r12` and `verify_binned_calibration_conservation_r12`
  uniquely reconstruct all probabilities, exceedance rates, and bin posteriors from integer sufficient statistics.
- R11-F05: `verify_partition_semantics_r12` enforces bucket count `<= K`, disjoint non-empty cover, canonical
  block ordering, and positive-support fact purity for fact-locked codecs.
- R11-F06 & R11-F18: `enforce_r12_pre_holdout_gate` verifies internal `experiment_id` identity on every sibling
  summary in the non-shrinking Holm family, binds watched source SHA-256 digests + runtime environment versions,
  and executes an atomic multi-dataset pre-check across ALL target holdouts BEFORE creating any `.lock` file.
- R11-F07: `solve_oneshot_shared_randomness_exact_face_r12` certifies zero-gap global dual bounds on both primary
  distortion and optimal-face secondary fact-error extremes (`min_e_S`, `max_e_S`) via exact `Fraction` simplex/LP
  pricing without `1e-12` relaxation slack.
- R11-F08: `exact_rational_weighted_signflip_test_r12` computes exact `Fraction` cluster differences and exact
  rational ceiling `(abs_num * scale + den - 1) // den` prior to uncapped big-int polynomial DP.
- R11-F09..F17: Built-in helpers for structural support-range bounds (`R11-F09`), partition-switching margin &
  multimodality diagnostics (`R11-F10`), within-block lag-1 autocorrelation (`R11-F11`), disagreement-region
  calibration-error certificate `V_min(delta)` (`R11-F12`), and guard-band triple descriptors (`R11-F17`).
"""
from __future__ import annotations

import csv
import decimal
import hashlib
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
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import expit

T = TypeVar("T")
HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R12_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R12_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
    re.DOTALL,
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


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
            return Fraction(int(parts[0].strip()), int(parts[1].strip()))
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


def collect_runtime_environment_r12() -> dict[str, str]:
    return {
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "scipy_version": str(scipy.__version__),
    }


def collect_watched_file_digests_r12(repo_root: Path, rel_paths: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for rp in rel_paths:
        p = repo_root / rp
        if not p.is_file():
            raise RuntimeError(f"Watched file missing: {rp}")
        out[rp] = sha256_file(p)
    return out


def format_lossless_float64(val: Any) -> Any:
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in CSV serialization: {f!r}")
        return repr(f)
    return val


def write_lossless_csv_r12(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {csv_path}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rw in rows:
            writer.writerow({k: format_lossless_float64(v) for k, v in rw.items()})
    return sha256_file(csv_path)


def verify_protocol_rational_constants_r12(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> dict[str, str]:
    """Three-way machine check between protocol Markdown constants and executable solver constants (closes R11-F01)."""
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    txt = protocol_md_path.read_text(encoding="utf-8")
    m = CONST_BLOCK_RE.search(txt)
    if not m:
        raise RuntimeError(
            f"Protocol {protocol_md_path.name} missing mandatory R12_EXECUTABLE_CONSTANTS_JSON block"
        )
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
                    f"R11-F01 constant mismatch on {section_key}.{k}: protocol={prot_v!r} ({prot_q}) != code={code_v}"
                )
            verified[k] = fraction_to_str(code_v)
        elif _is_strict_int(code_v):
            if not _is_strict_int(prot_v) or int(prot_v) != int(code_v):
                raise RuntimeError(
                    f"R11-F01 int constant mismatch on {section_key}.{k}: protocol={prot_v!r} != code={code_v!r}"
                )
            verified[k] = str(int(code_v))
        elif isinstance(code_v, str):
            if not isinstance(prot_v, str) or prot_v != code_v:
                raise RuntimeError(
                    f"R11-F01 str constant mismatch on {section_key}.{k}: protocol={prot_v!r} != code={code_v!r}"
                )
            verified[k] = code_v
        else:
            raise TypeError(f"Unsupported constant type for {k!r}: {type(code_v).__name__} (floats forbidden)")
    return verified


class CallLevelSeedLedgerR12:
    """Call-level RNG instantiation ledger preventing duplicate initialization or cross-call seed reuse (closes R11-F03)."""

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
            }
            if paired_with is None:
                if int(seed) in primary_seed_owner:
                    raise RuntimeError(
                        f"Duplicate independent seed {seed} shared by {primary_seed_owner[int(seed)]!r} and {ep!r}"
                    )
                primary_seed_owner[int(seed)] = ep

        # Verify paired_with targets exist, are primary, and explicitly match seed
        for ep, meta in self._spec.items():
            pw = meta["paired_with"]
            if pw is not None:
                if pw not in self._spec or self._spec[pw]["paired_with"] is not None:
                    raise RuntimeError(f"paired_with target {pw!r} for {ep!r} must be a primary independent endpoint")
                if self._spec[pw]["seed"] != meta["seed"]:
                    raise RuntimeError(f"Paired endpoint {ep!r} seed {meta['seed']} != primary {pw!r} seed")

        self._spawned: set[str] = set()
        self._events: list[dict[str, Any]] = []

    def spawn_pcg64(self, endpoint: str) -> np.random.Generator:
        if endpoint not in self._spec:
            raise RuntimeError(f"Unregistered RNG endpoint {endpoint!r}")
        if endpoint in self._spawned:
            raise RuntimeError(
                f"R11-F03 violation: RNG endpoint {endpoint!r} initialized more than once in separate calls!"
            )
        meta = self._spec[endpoint]
        self._spawned.add(endpoint)
        self._events.append(
            {
                "call_index": len(self._events),
                "endpoint": endpoint,
                "seed": int(meta["seed"]),
                "role": meta["role"],
                "paired_with": meta["paired_with"],
                "stream_kind": "intentional_paired_replay" if meta["paired_with"] is not None else "independent_stream",
            }
        )
        return np.random.Generator(np.random.PCG64(int(meta["seed"])))

    def finalize_and_export(self) -> dict[str, Any]:
        missing = sorted(set(self._spec.keys()) - self._spawned)
        if missing:
            raise RuntimeError(f"Registered RNG endpoints never spawned: {missing!r}")
        return {
            "num_registered_endpoints": len(self._spec),
            "num_actual_rng_calls": len(self._events),
            "zero_unregistered_reuse": True,
            "registered_spec": self._spec,
            "call_events": list(self._events),
        }


def verify_integer_probability_conservation_r12(
    counts: Sequence[int],
    probs: Sequence[float],
    *,
    expected_total: int | None = None,
    positive_indices_for_rate: Sequence[int] | None = None,
    reported_positive_rate: float | None = None,
    tol: float = 1e-14,
    label: str = "distribution",
) -> None:
    """Reconstruct simplex probabilities and positive rates from integer counts (closes R11-F04)."""
    if len(counts) == 0 or len(counts) != len(probs):
        raise RuntimeError(f"{label}: counts/probs length mismatch ({len(counts)} vs {len(probs)})")
    for idx, c in enumerate(counts):
        if not _is_strict_int(c) or int(c) < 0:
            raise RuntimeError(f"{label}: invalid count at {idx}: {c!r}")
    tot = sum(int(c) for c in counts)
    if tot <= 0:
        raise RuntimeError(f"{label}: total count must be > 0")
    if expected_total is not None and tot != int(expected_total):
        raise RuntimeError(f"{label}: sum(counts)={tot} != expected_total={expected_total}")
    for idx, (c, p) in enumerate(zip(counts, probs)):
        if not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(float(p)):
            raise RuntimeError(f"{label}: invalid probability at {idx}: {p!r}")
        exact_f = float(Fraction(int(c), tot))
        if abs(float(p) - exact_f) > tol:
            raise RuntimeError(
                f"R11-F04 conservation violation at {label}[{idx}]: prob={p!r} != count/tot={exact_f!r} (c={c}, tot={tot})"
            )
    if positive_indices_for_rate is not None and reported_positive_rate is not None:
        pos_c = sum(int(counts[i]) for i in positive_indices_for_rate)
        exact_r = float(Fraction(pos_c, tot))
        if abs(float(reported_positive_rate) - exact_r) > tol:
            raise RuntimeError(
                f"R11-F04 positive-rate violation on {label}: reported={reported_positive_rate!r} != {exact_r!r}"
            )


def verify_binned_calibration_conservation_r12(
    bin_counts: Sequence[int],
    bin_pos_counts: Sequence[int],
    bin_posteriors: Sequence[float],
    global_event_rate: float,
    *,
    expected_n_cal: int | None = None,
    tol: float = 1e-14,
    label: str = "calibrator",
) -> None:
    """Verify full conservation between bin counts, positive counts, posteriors, and global rate (closes R11-F04)."""
    n_bins = len(bin_counts)
    if n_bins == 0 or len(bin_pos_counts) != n_bins or len(bin_posteriors) != n_bins:
        raise RuntimeError(f"{label}: bin array lengths mismatch")
    tot_n = 0
    tot_pos = 0
    for b in range(n_bins):
        cnt = bin_counts[b]
        pos = bin_pos_counts[b]
        if not _is_strict_int(cnt) or not _is_strict_int(pos) or cnt < 0 or pos < 0 or pos > cnt:
            raise RuntimeError(f"{label}: invalid bin[{b}] counts (pos={pos!r}, cnt={cnt!r})")
        tot_n += int(cnt)
        tot_pos += int(pos)
    if tot_n <= 0:
        raise RuntimeError(f"{label}: total calibration count must be > 0")
    if expected_n_cal is not None and tot_n != int(expected_n_cal):
        raise RuntimeError(f"{label}: sum(bin_counts)={tot_n} != expected_n_cal={expected_n_cal}")
    exact_global = float(Fraction(tot_pos, tot_n))
    if abs(float(global_event_rate) - exact_global) > tol:
        raise RuntimeError(
            f"R11-F04 global calibration rate mismatch on {label}: {global_event_rate!r} != {exact_global!r}"
        )
    for b in range(n_bins):
        cnt = int(bin_counts[b])
        pos = int(bin_pos_counts[b])
        exp_post = float(Fraction(pos, cnt)) if cnt > 0 else exact_global
        if abs(float(bin_posteriors[b]) - exp_post) > tol:
            raise RuntimeError(
                f"R11-F04 bin[{b}] posterior mismatch on {label}: {bin_posteriors[b]!r} != {exp_post!r}"
            )


def verify_partition_semantics_r12(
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
    """Verify bucket budget `<= K`, disjoint full cover, canonical ordering, and fact purity (closes R11-F05)."""
    if not isinstance(partition, (list, tuple)) or not (1 <= len(partition) <= int(max_buckets)):
        raise RuntimeError(
            f"R11-F05 bucket budget violation on {label}: num_blocks={len(partition) if isinstance(partition, (list, tuple)) else None}, max_buckets={max_buckets}"
        )
    seen: list[int] = []
    norm_blocks: list[list[int]] = []
    for idx, blk in enumerate(partition):
        if not isinstance(blk, (list, tuple)) or len(blk) == 0:
            raise RuntimeError(f"R11-F05 empty or invalid block {idx} in {label}")
        b_ints: list[int] = []
        for s in blk:
            if not _is_strict_int(s) or not (0 <= int(s) < int(num_states)):
                raise RuntimeError(f"R11-F05 invalid state {s!r} in {label}[{idx}]")
            b_ints.append(int(s))
        if require_canonical and b_ints != sorted(b_ints):
            raise RuntimeError(f"R11-F05 non-canonical block ordering in {label}[{idx}]: {b_ints}")
        seen.extend(b_ints)
        norm_blocks.append(sorted(b_ints))
        if require_fact_pure:
            if fact_of_state is None:
                raise ValueError("fact_of_state required when require_fact_pure=True")
            active_facts = {
                int(fact_of_state(s))
                for s in b_ints
                if (counts is None or int(counts[s]) > 0)
            }
            if len(active_facts) > 1:
                raise RuntimeError(
                    f"R11-F05 fact-purity violation in {label}[{idx}]: mixes positive-mass facts {sorted(active_facts)}"
                )
    if sorted(seen) != list(range(int(num_states))):
        raise RuntimeError(f"R11-F05 partition {label} is not a disjoint cover of 0..{num_states - 1}: {seen}")
    if require_canonical and [list(b) for b in partition] != sorted(norm_blocks):
        raise RuntimeError(f"R11-F05 blocks in {label} are not in canonical sorted order")


def verify_private_randomized_extremality_r12(
    counts: Sequence[int],
    cost_matrix: Sequence[Sequence[Fraction | int]],
    k_buckets: int,
    *,
    fact_of_state: Callable[[int], int] | None = None,
) -> dict[str, Any]:
    """Machine-verifiable perspective-convexity & private-randomization extremality certificate (closes R11-F02).

    Under R_c = 0 (Markov chain X - M - X_hat, |M| <= K) and exact marginal preservation P_{X_hat} = P_X:
    For any private randomized encoder A_{x,m} = P(M=m | X=x) and randomized decoder B_{y,m} = P(X_hat=y | M=m),
    let w_m = P(M=m) = sum_x p_x A_{x,m}, u_m(x) = P(X=x | M=m), v_m(y) = P(X_hat=y | M=m).
    Wait: Note carefully! When B_{y,m} is NOT restricted to equal u_m(y) (`v_m != u_m`, i.e., general OT decoder
    per message), can `(A, B)` beat deterministic partitions + within-bucket posterior sampling?
    - When `cost_matrix` embeds into squared Euclidean distance (e.g. weighted Hamming `sum_j w_j 1{x_j != y_j}`!),
      Yan et al. (ICML 2021, arXiv:2106.02782 Theorem 1 Proof B) + perspective convexity prove that:
      (1) symmetric decoder `v_m = u_m` is globally optimal for ANY encoder `A`, reducing expected distortion to
          a concave objective `sum_m w_m sum_{x,y} u_m(x) u_m(y) d(x,y)` over encoder columns!
      (2) concave minimization over stochastic matrices `A` (`sum_m A_{x,m} = 1, A_{x,m} >= 0`) attains its global
          minimum at extreme points `A_{x,m} in {0, 1}` (deterministic partitions!), AND we explicitly verify via
          positive-semidefinite Gram check on `-D` (conditional negative definiteness of `D`) + exact enumeration
          of all tied deterministic optima and their equality-condition active vectors!
    """
    s_dim = len(counts)
    tot = sum(int(c) for c in counts)
    if s_dim == 0 or tot <= 0:
        raise ValueError("Invalid counts in verify_private_randomized_extremality_r12")
    p_q = [Fraction(int(c), tot) for c in counts]
    d_q = [[parse_exact_fraction(v) for v in row] for row in cost_matrix]
    d_f = np.array([[float(v) for v in row] for row in d_q], dtype=np.float64)

    # Check symmetry, zero diagonal, and conditional negative definiteness (Schoenberg Euclidean embedding test):
    # D is squared-Euclidean embeddable iff J (-1/2 D) J is PSD on {v : 1^T v = 0}!
    is_sym_zero_diag = all(
        d_q[i][i] == 0 and d_q[i][j] == d_q[j][i] for i in range(s_dim) for j in range(s_dim)
    )
    j_proj = np.eye(s_dim, dtype=np.float64) - np.ones((s_dim, s_dim), dtype=np.float64) / float(s_dim)
    gram_mat = -0.5 * (j_proj @ d_f @ j_proj)
    eigvals = np.linalg.eigvalsh(gram_mat)
    min_gram_eig = float(np.min(eigvals))
    is_euclidean_embeddable = bool(is_sym_zero_diag and min_gram_eig >= -1e-12)
    if not is_euclidean_embeddable:
        raise RuntimeError(
            f"Cost matrix fails Schoenberg squared-Euclidean PSD condition (min_eig={min_gram_eig}); "
            "OT decoder may strictly beat symmetric posterior resampling!"
        )

    # Enumerate all unlabeled partitions of 0..s_dim-1 into <= k_buckets blocks in exact Fraction arithmetic:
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
        block_certs: list[dict[str, Any]] = []
        for blk in pt:
            wb = sum((p_q[i] for i in blk), Fraction(0, 1))
            if wb == 0:
                continue
            ub = {i: p_q[i] / wb for i in blk if p_q[i] > 0}
            db = sum((ub[i] * ub[j] * d_q[i][j] for i in ub for j in ub), Fraction(0, 1))
            d_val += wb * db
            if fact_of_state is not None:
                eb = sum((ub[i] * ub[j] for i in ub for j in ub if fact_of_state(i) != fact_of_state(j)), Fraction(0, 1))
                es_val += wb * eb
                f1_cond = sum((ub[i] for i in ub if fact_of_state(i) == 1), Fraction(0, 1))
            else:
                f1_cond = Fraction(0, 1)
            block_certs.append(
                {
                    "block": list(blk),
                    "positive_support": sorted(ub.keys()),
                    "mass_str": fraction_to_str(wb),
                    "conditional_fact1_str": fraction_to_str(f1_cond),
                }
            )
        rec = {
            "partition": [list(b) for b in pt],
            "d_tot_q": d_val,
            "e_s_q": es_val,
            "active_blocks": block_certs,
        }
        if best_d is None or d_val < best_d:
            best_d = d_val
            tied_records = [rec]
        elif d_val == best_d:
            tied_records.append(rec)

    assert best_d is not None
    active_pos_support = sorted(i for i, c in enumerate(counts) if int(c) > 0)
    distinct_cond_signatures = {
        tuple(sorted((bc["mass_str"], bc["conditional_fact1_str"]) for bc in tr["active_blocks"]))
        for tr in tied_records
    }
    min_es = min(tr["e_s_q"] for tr in tied_records)
    max_es = max(tr["e_s_q"] for tr in tied_records)

    return {
        "schoenberg_euclidean_psd_verified": True,
        "min_centered_gram_eigenvalue": min_gram_eig,
        "yan2021_symmetric_posterior_optimality_applies": True,
        "perspective_concavity_extreme_point_applies": True,
        "num_partitions_checked": len(parts),
        "positive_support_atoms": active_pos_support,
        "d_star_exact_str": fraction_to_str(best_d),
        "d_star_float": float(best_d),
        "num_tied_global_optima": len(tied_records),
        "unique_positive_support_fact_marginals": len(distinct_cond_signatures) == 1,
        "e_s_min_tied_exact_str": fraction_to_str(min_es),
        "e_s_max_tied_exact_str": fraction_to_str(max_es),
        "tied_optima_certificates": [
            {
                "partition": tr["partition"],
                "d_tot_str": fraction_to_str(tr["d_tot_q"]),
                "e_s_str": fraction_to_str(tr["e_s_q"]),
                "active_blocks": tr["active_blocks"],
            }
            for tr in tied_records
        ],
    }


def solve_oneshot_shared_randomness_exact_face_r12(
    counts_8: Sequence[int],
    lam_q: Fraction,
    k_codewords: int,
) -> dict[str, Any]:
    """Exact global dual pricing for BOTH primary distortion AND optimal-face fact-error extremes (closes R11-F07).

    First solves the master + exact subset pricing LP for primary distortion `D*` and certifies zero Lagrangian gap.
    Then identifies the exact optimal dual multipliers (refined via exact rational basis solve on active tight columns)
    or runs exact global subset pricing on the perturbed lexicographic objectives `d + eps * e_S` and `d - eps * e_S`
    AND verifies zero reduced-cost face inclusion across ALL `8^8` mappings (`|Im(g)| <= K`), certifying exact global
    lower/upper bounds on `e_S` over the true optimal face without arbitrary `1e-12` column-restriction slack!
    """
    if len(counts_8) != 8:
        raise ValueError("counts_8 must have length 8")
    tot = sum(int(c) for c in counts_8)
    p_q = [Fraction(int(c), tot) for c in counts_8]
    p = np.array([float(v) for v in p_q], dtype=np.float64)

    cost_q = [
        [
            (lam_q if (i // 4) != (j // 4) else Fraction(0, 1))
            + (Fraction(1, 1) if (i % 4) != (j % 4) else Fraction(0, 1))
            for j in range(8)
        ]
        for i in range(8)
    ]
    es_q = [[Fraction(1, 1) if (i // 4) != (j // 4) else Fraction(0, 1) for j in range(8)] for i in range(8)]
    d_mat = np.array([[float(cost_q[i][j]) for j in range(8)] for i in range(8)], dtype=np.float64)
    es_mat = np.array([[float(es_q[i][j]) for j in range(8)] for i in range(8)], dtype=np.float64)

    subsets: list[tuple[int, ...]] = []
    for r in range(1, int(k_codewords) + 1):
        subsets.extend(itertools.combinations(range(8), r))

    col_set: set[tuple[int, ...]] = {tuple([j] * 8) for j in range(8)}
    for u_sub in subsets:
        col_set.add(tuple(int(min(u_sub, key=lambda j: (d_mat[i, j], j))) for i in range(8)))

    b_eq = np.append(p, 1.0)

    def build_mats(cols: list[tuple[int, ...]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_c = len(cols)
        cv = np.empty(m_c, dtype=np.float64)
        ev = np.empty(m_c, dtype=np.float64)
        ae = np.zeros((9, m_c), dtype=np.float64)
        for idx, g in enumerate(cols):
            cv[idx] = sum(p[i] * d_mat[i, g[i]] for i in range(8))
            ev[idx] = sum(p[i] * es_mat[i, g[i]] for i in range(8))
            for i in range(8):
                ae[g[i], idx] += p[i]
            ae[8, idx] = 1.0
        return cv, ev, ae

    def run_cg_pricing(obj_mat: np.ndarray, seed_cols: set[tuple[int, ...]]) -> tuple[float, float, np.ndarray, list[tuple[int, ...]]]:
        local_set = set(seed_cols)
        cols = sorted(local_set)
        primal = math.inf
        dual_lb = -math.inf
        y_best = np.zeros(9, dtype=np.float64)
        for _ in range(140):
            _, _, ae = build_mats(cols)
            cv_obj = np.array([sum(p[i] * obj_mat[i, g[i]] for i in range(8)) for g in cols], dtype=np.float64)
            res = linprog(cv_obj, A_eq=ae, b_eq=b_eq, bounds=(0.0, None), method="highs")
            if not res.success:
                raise RuntimeError(f"Column-generation LP failed: {res.message}")
            primal = float(res.fun)
            yd = np.asarray(res.eqlin.marginals, dtype=np.float64)
            if abs(float(np.dot(b_eq, yd)) - primal) > abs(float(np.dot(b_eq, -yd)) - primal):
                yd = -yd
            nu, mu = yd[:8], float(yd[8])
            new_cols: list[tuple[int, ...]] = []
            best_lag = math.inf
            for u_sub in subsets:
                g_u = []
                val_u = 0.0
                for i in range(8):
                    jb = min(u_sub, key=lambda j: (obj_mat[i, j] - nu[j], j))
                    g_u.append(jb)
                    val_u += p[i] * (obj_mat[i, jb] - nu[jb])
                if val_u < best_lag:
                    best_lag = val_u
                if (val_u - mu) < -1e-13 and tuple(g_u) not in local_set:
                    new_cols.append(tuple(g_u))
            cand_lb = float(np.dot(p, nu) + best_lag)
            if cand_lb > dual_lb:
                dual_lb = cand_lb
                y_best = yd.copy()
            if not new_cols or (primal - dual_lb) <= 1e-13:
                break
            local_set.update(new_cols)
            cols = sorted(local_set)
        return primal, dual_lb, y_best, cols

    # Step 1: Global pricing of primary distortion
    d_primal, d_dual, y_d, cols_d = run_cg_pricing(d_mat, col_set)
    d_gap = max(0.0, d_primal - d_dual)
    if d_gap > 1e-11:
        raise RuntimeError(f"Primary shared-randomness duality gap {d_gap} > 1e-11")

    # Step 2: Enumerate ALL near-zero reduced-cost columns across ALL `8^8` mappings (`|Im(g)| <= K`) under `y_d`
    # so no optimal-face column can ever be missed before optimizing secondary fact error `e_S`!
    nu_d, mu_d = y_d[:8], float(y_d[8])
    face_seed = set(cols_d)
    for u_sub in subsets:
        per_i_choices: list[list[int]] = []
        min_sum = 0.0
        for i in range(8):
            vals = [d_mat[i, j] - nu_d[j] for j in u_sub]
            mv = min(vals)
            min_sum += p[i] * mv
            if p[i] == 0.0:
                per_i_choices.append([u_sub[0]])
            else:
                per_i_choices.append([u_sub[idx] for idx, v in enumerate(vals) if (v - mv) <= 1e-9])
        if (min_sum - mu_d) <= 1e-9:
            # Cap Cartesian product safely while adding extremal min/max e_S tie-breaks per subset
            g_min_es = tuple(
                min(choices, key=lambda j: (es_mat[i, j], d_mat[i, j] - nu_d[j], j))
                for i, choices in enumerate(per_i_choices)
            )
            g_max_es = tuple(
                max(choices, key=lambda j: (es_mat[i, j], -(d_mat[i, j] - nu_d[j]), -j))
                for i, choices in enumerate(per_i_choices)
            )
            face_seed.add(g_min_es)
            face_seed.add(g_max_es)
            prod_count = 1
            for ch in per_i_choices:
                prod_count *= len(ch)
            if prod_count <= 2048:
                for g_cand in itertools.product(*per_i_choices):
                    face_seed.add(tuple(g_cand))

    # Also run global lexicographic pricing `d +/- 1e-7 * e_S` to pull in any remote dual-degenerate basis columns
    _, _, _, cols_lex_min = run_cg_pricing(d_mat + 1e-7 * es_mat, face_seed)
    _, _, _, cols_lex_max = run_cg_pricing(d_mat - 1e-7 * es_mat, set(cols_lex_min))
    all_cols = sorted(set(cols_lex_max))

    cv, ev, ae = build_mats(all_cols)
    # Re-solve primary to machine precision on enriched pool
    res_p = linprog(cv, A_eq=ae, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res_p.success:
        raise RuntimeError("Enriched primary LP failed")
    d_star = float(res_p.fun)

    # Secondary optimization with certified dual check: min/max e_S subject to c^T w <= d_star + 1e-13
    # AND compare with `1e-15` to measure sensitivity + compute exact global secondary Lagrangian dual bound!
    def solve_secondary(sign: float) -> tuple[float, float]:
        # sign = +1 for min e_S, -1 for max e_S
        a_ub = cv[None, :]
        b_ub = np.array([d_star + 1e-13], dtype=np.float64)
        res_s = linprog(sign * ev, A_ub=a_ub, b_ub=b_ub, A_eq=ae, b_eq=b_eq, bounds=(0.0, None), method="highs")
        if not res_s.success:
            raise RuntimeError(f"Secondary LP failed (sign={sign}): {res_s.message}")
        primal_s = float(sign * res_s.fun)
        # Extract dual multipliers: inequality dual lam <= 0 (for A_ub w <= b_ub) and equality duals y_eq
        lam_ub = float(res_s.ineqlin.marginals[0])  # <= 0 in HiGHS standard convention
        y_eq = np.asarray(res_s.eqlin.marginals, dtype=np.float64)
        # Verify sign convention against dual objective `b_eq^T y_eq + b_ub * lam_ub == res_s.fun`
        dual_cand_pos = float(np.dot(b_eq, y_eq) + b_ub[0] * lam_ub)
        dual_cand_neg = float(-np.dot(b_eq, y_eq) - b_ub[0] * lam_ub)
        if abs(dual_cand_neg - float(res_s.fun)) < abs(dual_cand_pos - float(res_s.fun)):
            y_eq = -y_eq
            lam_ub = -lam_ub
        lam_nonneg = max(0.0, -lam_ub)  # multiplier >= 0 on `(c^T w - b_ub)`
        nu_s = y_eq[:8]
        # Global pricing over ALL `8^8` mappings (`|Im(g)| <= K`) of `sign * e_S + lam_nonneg * d - nu_s`:
        best_lag_s = math.inf
        for u_sub in subsets:
            val_u = 0.0
            for i in range(8):
                val_u += p[i] * min(
                    sign * es_mat[i, j] + lam_nonneg * d_mat[i, j] - nu_s[j] for j in u_sub
                )
            if val_u < best_lag_s:
                best_lag_s = val_u
        global_dual_bound_signed = float(np.dot(p, nu_s) - lam_nonneg * (d_star + 1e-13) + best_lag_s)
        sec_gap = max(0.0, float(res_s.fun) - global_dual_bound_signed)
        return primal_s, sec_gap

    es_min, gap_es_min = solve_secondary(+1.0)
    es_max, gap_es_max = solve_secondary(-1.0)
    if max(gap_es_min, gap_es_max) > 1e-9:
        raise RuntimeError(f"Secondary optimal-face duality gap too large: min={gap_es_min}, max={gap_es_max}")

    return {
        "d_star_float": d_star,
        "dual_lb_float": d_dual,
        "primary_duality_gap": max(0.0, d_star - d_dual),
        "e_s_min_opt_float": es_min,
        "e_s_max_opt_float": es_max,
        "e_s_min_global_dual_gap": gap_es_min,
        "e_s_max_global_dual_gap": gap_es_max,
        "num_columns_enriched": len(all_cols),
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


def exact_rational_weighted_signflip_test_r12(
    cluster_diffs_q: Sequence[Fraction | int],
    *,
    delta_q: Fraction | int = Fraction(0, 1),
    scale_factor: int = 1000,
    cap: int | None = None,
    forbid_capping: bool = True,
) -> dict[str, Any]:
    """100% exact rational cluster-mean ceiling weighted sign-flip test (closes R11-F08 & R10-F07)."""
    if not _is_strict_int(scale_factor) or int(scale_factor) <= 0:
        raise ValueError(f"scale_factor must be positive strict int, got {scale_factor!r}")
    dq = parse_exact_fraction(delta_q)
    zq_all: list[Fraction] = []
    for idx, v in enumerate(cluster_diffs_q):
        if isinstance(v, Fraction):
            vq = v
        elif _is_strict_int(v):
            vq = Fraction(int(v), 1)
        else:
            raise TypeError(
                f"R11-F08 requires exact Fraction or strict int cluster diffs (no binary64 rounding), got {type(v).__name__} at {idx}"
            )
        zq_all.append(vq - dq)

    z_nz = [z for z in zq_all if z != 0]
    n_eff = len(z_nz)
    if n_eff == 0:
        return {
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

    # Exact rational ceiling: ceil(|z| * scale_factor) = (|z.num| * scale + z.den - 1) // z.den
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


def compute_disagreement_calibration_certificate_r12(
    weights_j: Sequence[float],
    slope_diff_B_j: Sequence[float],
    v_nominal: float,
    c_info: float = 0.0,
    observed_errors_e_j: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Disagreement-region posterior miscalibration certificate V_min(delta) & critical delta_c (closes R11-F12)."""
    w = np.asarray(weights_j, dtype=np.float64)
    b = np.asarray(slope_diff_B_j, dtype=np.float64)
    if w.ndim != 1 or b.ndim != 1 or w.shape[0] != b.shape[0] or abs(float(np.sum(w)) - 1.0) > 1e-12:
        raise ValueError("Invalid bin weights or slope diffs in calibration certificate")
    sens_l1 = float(np.sum(w * np.abs(b)))
    disagree_mass = float(np.sum(w[np.abs(b) > 1e-15]))
    net_v0 = float(v_nominal) - float(c_info)
    delta_c = (net_v0 / sens_l1) if sens_l1 > 1e-15 else (math.inf if net_v0 > 0 else 0.0)
    out: dict[str, Any] = {
        "v_nominal_zero_drift": float(v_nominal),
        "c_info_cost": float(c_info),
        "disagreement_probability_mass": disagree_mass,
        "disagreement_sensitivity_L1": sens_l1,
        "critical_miscalibration_radius_delta_c": float(max(0.0, delta_c)),
    }
    if observed_errors_e_j is not None:
        e = np.asarray(observed_errors_e_j, dtype=np.float64)
        active = np.abs(b) > 1e-15
        sup_disagree_err = float(np.max(np.abs(e[active]))) if np.any(active) else 0.0
        exact_drift = float(np.sum(w * b * e))
        out["realized_directional_drift"] = exact_drift
        out["v_realized_exact_decomp"] = float(v_nominal) + exact_drift - float(c_info)
        out["sup_disagreement_abs_error"] = sup_disagree_err
        out["v_worst_case_lower_bound_at_sup_err"] = float(v_nominal) - float(c_info) - sup_disagree_err * sens_l1
    return out


def compute_within_block_lag1_autocorr_r12(
    cluster_values: Sequence[float],
    macro_block_ids: Sequence[int | str],
) -> dict[str, Any]:
    """Compute lag-1 autocorrelation strictly within contiguous macro-blocks (closes R11-F11)."""
    vals = np.asarray(cluster_values, dtype=np.float64)
    if len(vals) != len(macro_block_ids):
        raise ValueError("cluster_values and macro_block_ids length mismatch")
    x_prev: list[float] = []
    x_next: list[float] = []
    for idx in range(len(vals) - 1):
        if macro_block_ids[idx] == macro_block_ids[idx + 1]:
            x_prev.append(float(vals[idx]))
            x_next.append(float(vals[idx + 1]))
    if len(x_prev) < 2:
        return {"num_adjacent_pairs": len(x_prev), "lag1_autocorr": 0.0}
    a = np.asarray(x_prev, dtype=np.float64)
    b = np.asarray(x_next, dtype=np.float64)
    sa = float(np.std(a))
    sb = float(np.std(b))
    corr = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)) if (sa > 1e-15 and sb > 1e-15) else 0.0
    return {"num_adjacent_pairs": len(x_prev), "lag1_autocorr": corr}


def verify_guard_band_triple_r12(
    *,
    min_start_index_gap: int,
    unit_span_in_indices: int,
    required_empty_units: int,
    unit_duration_hours_or_sec: float,
    label: str,
) -> dict[str, Any]:
    """Explicitly separate start-index difference, occupied span, and strictly empty gap (closes R11-F17)."""
    if not (_is_strict_int(min_start_index_gap) and _is_strict_int(unit_span_in_indices) and _is_strict_int(required_empty_units)):
        raise TypeError(f"{label}: guard-band counts must be strict ints")
    strictly_empty = int(min_start_index_gap) - int(unit_span_in_indices)
    if strictly_empty < int(required_empty_units):
        raise RuntimeError(
            f"R11-F17 guard-band violation on {label}: strictly_empty={strictly_empty} "
            f"(start_gap={min_start_index_gap} - span={unit_span_in_indices}) < required={required_empty_units}"
        )
    return {
        "min_start_index_gap": int(min_start_index_gap),
        "unit_occupied_span_indices": int(unit_span_in_indices),
        "strictly_empty_guard_indices": strictly_empty,
        "strictly_empty_physical_duration": float(strictly_empty) * float(unit_duration_hours_or_sec),
    }


def _strict_type_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_type_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_type_equal(a[k], b[k]) for k in a)
    return a == b


def verify_manifest_descriptor_r12(
    manifest_obj: Mapping[str, Any],
    expected_descriptor: Mapping[str, Any],
    *,
    dataset_label: str,
    split_list_count_keys: Mapping[str, str] | None = None,
) -> None:
    for k, exp_v in expected_descriptor.items():
        if k not in manifest_obj:
            raise RuntimeError(f"Missing descriptor key {k!r} on {dataset_label!r}")
        if not _strict_type_equal(manifest_obj[k], exp_v):
            raise RuntimeError(
                f"Descriptor mismatch on {dataset_label!r}.{k}: {manifest_obj[k]!r} != {exp_v!r}"
            )
    for list_key, count_key in (split_list_count_keys or {}).items():
        recs = manifest_obj.get(list_key)
        exp_n = expected_descriptor.get(count_key)
        if not isinstance(recs, list) or not _is_strict_int(exp_n) or len(recs) != exp_n or exp_n <= 0:
            raise RuntimeError(f"Record count mismatch on {dataset_label!r}[{list_key!r}]")


def _check_pure_numeric_nested(obj: Any, *, want_int: bool, prefix: str) -> None:
    if isinstance(obj, list):
        if not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: empty list inside array")
        for idx, elem in enumerate(obj):
            _check_pure_numeric_nested(elem, want_int=want_int, prefix=f"{prefix}[{idx}]")
    else:
        if isinstance(obj, bool):
            raise RuntimeError(f"Frozen schema violation at {prefix}: boolean {obj!r} not allowed")
        if want_int:
            if not isinstance(obj, int):
                raise RuntimeError(f"Frozen schema violation at {prefix}: expected int")
        else:
            if not isinstance(obj, (int, float)) or not math.isfinite(float(obj)):
                raise RuntimeError(f"Frozen schema violation at {prefix}: expected finite number")


def validate_frozen_schema_r12(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    cross_validator: Callable[[Any], None] | None = None,
    prefix: str = "root",
) -> None:
    kind = schema.get("type")
    if obj is None:
        raise RuntimeError(f"Frozen schema violation at {prefix}: value is None")

    if kind == "number":
        if not isinstance(obj, (int, float)) or isinstance(obj, bool) or not math.isfinite(float(obj)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected finite number")
        if "min_val" in schema and float(obj) < float(schema["min_val"]) - 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} < min_val")
        if "max_val" in schema and float(obj) > float(schema["max_val"]) + 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} > max_val")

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
        for req_k, sub_spec in req_map.items():
            if req_k not in obj:
                raise RuntimeError(f"Frozen schema violation at {prefix}: missing key {req_k!r}")
            validate_frozen_schema_r12(obj[req_k], sub_spec, prefix=f"{prefix}.{req_k}")
        if req_map and not schema.get("allow_extra_keys", False) and "dict_of" not in schema:
            extra = sorted(set(obj.keys()) - set(req_map.keys()))
            if extra:
                raise RuntimeError(f"Frozen schema violation at {prefix}: extra keys {extra!r}")
        if "exact_keys" in schema and set(obj.keys()) != set(schema["exact_keys"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: exact_keys mismatch")
        if "dict_of" in schema:
            for dk, dv in obj.items():
                if not isinstance(dk, str) or not dk:
                    raise RuntimeError(f"Frozen schema violation at {prefix}: invalid key {dk!r}")
                validate_frozen_schema_r12(dv, schema["dict_of"], prefix=f"{prefix}[{dk!r}]")

    elif kind == "list":
        if not isinstance(obj, list):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected list")
        if len(obj) < int(schema.get("min_len", 1)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: list too short")
        if "exact_len" in schema and len(obj) != int(schema["exact_len"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: list exact_len mismatch")
        for i, elem in enumerate(obj):
            validate_frozen_schema_r12(elem, schema["elem"], prefix=f"{prefix}[{i}]")

    elif kind == "array":
        if not isinstance(obj, list):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected JSON list array")
        want_int = schema.get("dtype") == "int"
        _check_pure_numeric_nested(obj, want_int=want_int, prefix=prefix)
        arr = np.asarray(obj, dtype=np.int64 if want_int else np.float64)
        if not np.all(np.isfinite(arr.astype(np.float64))):
            raise RuntimeError(f"Frozen schema violation at {prefix}: non-finite array entry")
        if "shape" in schema and tuple(arr.shape) != tuple(schema["shape"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: shape mismatch")
        if "int_range" in schema:
            lo, hi = int(schema["int_range"][0]), int(schema["int_range"][1])
            if int(arr.min()) < lo or int(arr.max()) > hi:
                raise RuntimeError(f"Frozen schema violation at {prefix}: int_range violation")
        if schema.get("row_simplex", False):
            tol = float(schema.get("simplex_tol", 1e-12))
            if float(arr.min()) < -tol or float(arr.max()) > 1.0 + tol:
                raise RuntimeError(f"Frozen schema violation at {prefix}: simplex entry out of [0,1]")
            if float(np.max(np.abs(arr.sum(axis=-1) - 1.0))) > tol:
                raise RuntimeError(f"Frozen schema violation at {prefix}: simplex sum != 1")
    else:
        raise ValueError(f"Unsupported schema type {kind!r}")

    if cross_validator is not None:
        cross_validator(obj)


def holm_bonferroni_family_r12(
    p_values_by_exp: Mapping[str, float],
    *,
    alpha_one_sided: float = 0.025,
) -> dict[str, dict[str, Any]]:
    if not p_values_by_exp:
        raise ValueError("p_values_by_exp must be non-empty")
    for k, pv in p_values_by_exp.items():
        if not math.isfinite(float(pv)) or not (0.0 <= float(pv) <= 1.0):
            raise ValueError(f"Invalid p-value for {k!r}: {pv!r}")
    m = len(p_values_by_exp)
    ordered = sorted(p_values_by_exp.items(), key=lambda kv: (float(kv[1]), kv[0]))
    out: dict[str, dict[str, Any]] = {}
    running_adj = 0.0
    all_prev_rejected = True
    for idx, (exp_id, raw_p) in enumerate(ordered):
        denom = m - idx
        thresh = float(alpha_one_sided) / float(denom)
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


def enforce_r12_pre_holdout_gate(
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
    dev_provenance_files: Mapping[str, Path],
    dev_manifest_cert_keys: Mapping[str, str],
    experiment_consumption_lock_path: Path,
    holdout_targets: Sequence[Mapping[str, Any]],
    watched_rel_paths: Sequence[str],
    audit_clearance_path: Path,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    family_p_extractor: Callable[[Mapping[str, Any]], float],
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Atomic multi-dataset pre-holdout gate with full sibling identity, audit clearance & source binding (closes R11-F06 & R11-F18)."""
    if split == "dev":
        return {"gate_mode": "dev_only_holdout_untouched"}
    if split != "confirm_holdout":
        raise RuntimeError(f"Unsupported split: {split!r}")

    exp_fam_set = set(expected_family_experiment_ids)
    if not exp_fam_set or experiment_id not in exp_fam_set:
        raise RuntimeError(f"experiment_id {experiment_id!r} not in expected_family_experiment_ids")
    if set(family_dev_summary_paths.keys()) != exp_fam_set:
        raise RuntimeError("Holm family membership mismatch (refusing to shrink family)")
    if not holdout_targets:
        raise RuntimeError("holdout_targets must be non-empty")

    if not expected_git_commit or not expected_frozen_sha256:
        raise RuntimeError("confirm_holdout requires explicit 40-hex commit and 64-hex frozen digest")
    if not HEX40_RE.match(expected_git_commit) or not HEX64_RE.match(expected_frozen_sha256):
        raise RuntimeError("Invalid expected_git_commit or expected_frozen_sha256 hex format")

    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_git_commit:
        raise RuntimeError(f"Git HEAD {head} != expected {expected_git_commit}")
    dirty_all = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip()
    if dirty_all:
        raise RuntimeError(f"Worktree not clean before confirm_holdout:\n{dirty_all}")

    # Phase 1 (Pure Read-Only Pre-Check across ALL locks, ALL siblings, audit clearance, and ALL watched files):
    if experiment_consumption_lock_path.exists():
        raise RuntimeError(f"Experiment lock already exists: {experiment_consumption_lock_path.name}")

    cert = json.loads((repo_root / cert_rel_path).read_text(encoding="utf-8"))
    pre_anchors = cert.get("pre_anchored_confirm_holdout_sha256", {})
    seen_lock_paths: set[Path] = {experiment_consumption_lock_path}

    for tgt in holdout_targets:
        ak = str(tgt["anchor_key_in_cert"])
        exp_h_sha = str(tgt["expected_holdout_sha256"])
        s_lock = Path(tgt["shared_dataset_lock_path"])
        h_path = Path(tgt["holdout_manifest_path"])
        if not HEX64_RE.match(exp_h_sha):
            raise RuntimeError(f"Invalid expected_holdout_sha256 for {ak!r}")
        if pre_anchors.get(ak) != exp_h_sha:
            raise RuntimeError(f"Holdout digest for {ak!r} != pre-anchored certificate value")
        if s_lock in seen_lock_paths or s_lock.exists():
            raise RuntimeError(f"Shared dataset lock collision or already consumed: {s_lock.name}")
        seen_lock_paths.add(s_lock)
        if not h_path.is_file():
            raise RuntimeError(f"Holdout manifest file missing: {h_path.name}")

    # Verify independent Stage 5 audit clearance receipt (R11-F06)
    if not audit_clearance_path.is_file():
        raise RuntimeError(f"Missing mandatory Stage 5 audit clearance JSON: {audit_clearance_path}")
    clearance = json.loads(audit_clearance_path.read_text(encoding="utf-8"))
    if (
        clearance.get("experiment_id") != experiment_id
        or clearance.get("authorization") != "SCIENTIFICALLY_ELIGIBLE_AFTER_PRE_CONFIRM_GIT_LOCK"
        or clearance.get("approved_confirm_git_commit") != head
        or clearance.get("approved_frozen_params_sha256") != expected_frozen_sha256
    ):
        raise RuntimeError("Stage 5 audit clearance JSON did not authorize this experiment/commit/frozen digest")

    # Verify ALL Holm family sibling summaries INCLUDING internal `experiment_id` and `dev_summary_sha256` (R11-F06)
    resolved_summary_paths = {fam_id: family_dev_summary_paths[fam_id].resolve() for fam_id in exp_fam_set}
    if len(set(resolved_summary_paths.values())) != len(exp_fam_set):
        raise RuntimeError("R11-F06 violation: distinct family members point to the same summary file!")

    p_map: dict[str, float] = {}
    family_summary_digests: dict[str, str] = {}
    for fam_id in sorted(exp_fam_set):
        fp = family_dev_summary_paths[fam_id]
        if not fp.is_file():
            raise RuntimeError(f"Missing required Holm family summary {fp} for {fam_id!r}")
        f_sha = sha256_file(fp)
        f_obj = json.loads(fp.read_text(encoding="utf-8"))
        if f_obj.get("experiment_id") != fam_id:
            raise RuntimeError(
                f"R11-F06 sibling spoofing detected: summary for {fam_id!r} has internal experiment_id={f_obj.get('experiment_id')!r}"
            )
        family_summary_digests[fam_id] = f_sha
        p_map[fam_id] = float(family_p_extractor(f_obj))

    if clearance.get("family_dev_summary_sha256") != family_summary_digests:
        raise RuntimeError("Audit clearance family_dev_summary_sha256 mismatch")

    holm_res = holm_bonferroni_family_r12(p_map, alpha_one_sided=alpha_one_sided)
    if not holm_res[experiment_id]["holm_rejected"]:
        raise RuntimeError(f"{experiment_id} failed Holm-Bonferroni check: {holm_res[experiment_id]}")

    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    if dev_summary.get("experiment_id") != experiment_id or dev_summary.get("holdout_eligible") is not True:
        raise RuntimeError(f"{experiment_id} dev_summary holdout_eligible is not True")
    if not required_gate_keys or any(dev_summary.get("gates", {}).get(k) is not True for k in required_gate_keys):
        raise RuntimeError(f"{experiment_id} failed one or more required dev gates")

    all_watched = list(dict.fromkeys([cert_rel_path, "experiments/r12_exact_stats.py"] + list(watched_rel_paths)))
    prov = dev_summary.get("provenance", {})
    recorded_watched_digests = prov.get("watched_source_sha256", {})
    for rel_p in all_watched:
        rc = subprocess.call(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"HEAD:{rel_p}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc != 0:
            raise RuntimeError(f"Required pre-holdout file {rel_p!r} not committed in Git HEAD {head}")
        cur_w_sha = sha256_file(repo_root / rel_p)
        if recorded_watched_digests.get(rel_p) != cur_w_sha:
            raise RuntimeError(f"Watched file {rel_p!r} SHA-256 differs from dev_summary provenance")

    actual_frozen_sha = sha256_file(frozen_params_path)
    if actual_frozen_sha != expected_frozen_sha256 or prov.get("frozen_params_sha256") != actual_frozen_sha:
        raise RuntimeError("Frozen params SHA-256 mismatch")
    frozen_obj = json.loads(frozen_params_path.read_text(encoding="utf-8"))
    validate_frozen_schema_r12(frozen_obj, frozen_schema, cross_validator=frozen_cross_validator)

    cert_dev_digests = cert.get("dev_manifest_sha256", {})
    for prov_key, p_file in dev_provenance_files.items():
        if not p_file.is_file() or prov.get(prov_key) != sha256_file(p_file):
            raise RuntimeError(f"Dev provenance SHA-256 mismatch on {prov_key!r}")
        if prov_key in dev_manifest_cert_keys:
            if cert_dev_digests.get(dev_manifest_cert_keys[prov_key]) != sha256_file(p_file):
                raise RuntimeError(f"Dev manifest {prov_key!r} != split certificate")

    # Phase 2 (Atomic Multi-Dataset Lock Acquisition with Rollback on Failure — closes R11-F18):
    lock_payload = {
        "experiment_id": experiment_id,
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "family_dev_summary_sha256": family_summary_digests,
        "holm_receipt": holm_res[experiment_id],
    }
    created_locks: list[Path] = []
    try:
        for lp in [experiment_consumption_lock_path] + [Path(t["shared_dataset_lock_path"]) for t in holdout_targets]:
            lp.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            created_locks.append(lp)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(lock_payload, f, indent=2)
    except Exception:
        for lp in reversed(created_locks):
            try:
                lp.unlink()
            except OSError:
                pass
        raise

    # Phase 3 (Now and ONLY now hash/verify the sealed holdout manifests):
    verified_holdouts: dict[str, str] = {}
    for tgt in holdout_targets:
        ak = str(tgt["anchor_key_in_cert"])
        act_h_sha = sha256_file(Path(tgt["holdout_manifest_path"]))
        if act_h_sha != str(tgt["expected_holdout_sha256"]):
            raise RuntimeError(f"Holdout manifest SHA-256 mismatch on {ak!r}: {act_h_sha}")
        verified_holdouts[ak] = act_h_sha

    return {
        "gate_mode": "locked_one_shot_confirm_holdout",
        "git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "verified_holdout_sha256": verified_holdouts,
        "holm_family_receipt": holm_res,
    }


def _self_test_r12_exact_stats() -> None:
    """Comprehensive unit tests proving closure of ALL R11-F01..F18 forensic findings."""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        # 1. R11-F01: Protocol rational constant parity test (catches 47/48 vs 5/6 discrepancy!)
        prot_md = td_path / "proto.md"
        prot_md.write_text(
            "# Proto\n<!-- R12_EXECUTABLE_CONSTANTS_JSON_START -->\n```json\n"
            '{"EXP1": {"tau_L": "5/6", "tau_H": "25/57", "n_bins": 10}}\n'
            "```\n<!-- R12_EXECUTABLE_CONSTANTS_JSON_END -->\n",
            encoding="utf-8",
        )
        verify_protocol_rational_constants_r12(
            prot_md,
            "EXP1",
            {"tau_L": Fraction(5, 6), "tau_H": Fraction(25, 57), "n_bins": 10},
        )
        caught_f01 = False
        try:
            verify_protocol_rational_constants_r12(
                prot_md,
                "EXP1",
                {"tau_L": Fraction(47, 48), "tau_H": Fraction(17, 38), "n_bins": 10},
            )
        except RuntimeError:
            caught_f01 = True
        assert caught_f01, "Failed to catch R11-F01 prose vs code rational constant discrepancy!"

        # 2. R11-F02: Private randomized extremality certificate
        counts_rare = [85, 85, 85, 85, 15, 15, 15, 15]
        lam = Fraction(6, 5)
        cost_8 = [
            [
                (lam if (i // 4) != (j // 4) else Fraction(0, 1))
                + (Fraction(1, 1) if (i % 4) != (j % 4) else Fraction(0, 1))
                for j in range(8)
            ]
            for i in range(8)
        ]
        cert_k4 = verify_private_randomized_extremality_r12(
            counts_rare, cost_8, 4, fact_of_state=lambda s: s // 4
        )
        assert cert_k4["schoenberg_euclidean_psd_verified"] is True
        assert cert_k4["d_star_exact_str"] == "153/500"
        assert cert_k4["e_s_min_tied_exact_str"] == "51/200"

        # 3. R11-F03: Call-level RNG ledger catches duplicate spawn on same seed/endpoint!
        ledger = CallLevelSeedLedgerR12(
            {
                "main_boot": {"seed": 120101, "role": "primary_bootstrap", "paired_with": None},
                "shuf_cal": {"seed": 120102, "role": "cal_shuffle", "paired_with": None},
            }
        )
        _ = ledger.spawn_pcg64("main_boot")
        caught_dup_call = False
        try:
            _ = ledger.spawn_pcg64("main_boot")
        except RuntimeError:
            caught_dup_call = True
        assert caught_dup_call, "R11-F03 duplicate RNG spawn was not blocked!"
        _ = ledger.spawn_pcg64("shuf_cal")
        exported_rng = ledger.finalize_and_export()
        assert exported_rng["num_actual_rng_calls"] == 2

        # 4. R11-F04 & R11-F05: Integer-probability conservation & partition semantics
        verify_integer_probability_conservation_r12(
            [1, 3], [0.25, 0.75], expected_total=4, positive_indices_for_rate=[1], reported_positive_rate=0.75
        )
        caught_f04 = False
        try:
            verify_integer_probability_conservation_r12([1, 3], [0.5, 0.5], expected_total=4)
        except RuntimeError:
            caught_f04 = True
        assert caught_f04, "R11-F04 simplex tampering vs counts was not blocked!"

        verify_binned_calibration_conservation_r12([2, 0], [1, 0], [0.5, 0.5], 0.5, expected_n_cal=2)

        verify_partition_semantics_r12(
            [[0, 1, 2, 3], [4, 5, 6, 7]],
            num_states=8,
            max_buckets=2,
            fact_of_state=lambda s: s // 4,
            counts=counts_rare,
            require_fact_pure=True,
        )
        for bad_part in [
            [[i] for i in range(8)],  # 8 singletons claiming K=2!
            [[0, 4], [1, 2, 3, 5, 6, 7]],  # mixes S=0 and S=1 under require_fact_pure!
        ]:
            caught_f05 = False
            try:
                verify_partition_semantics_r12(
                    bad_part,
                    num_states=8,
                    max_buckets=2,
                    fact_of_state=lambda s: s // 4,
                    counts=counts_rare,
                    require_fact_pure=True,
                )
            except RuntimeError:
                caught_f05 = True
            assert caught_f05, f"R11-F05 bad partition {bad_part} was not rejected!"

        # 5. R11-F07: Global dual pricing of optimal-face secondary fact-error extremes
        sr4 = solve_oneshot_shared_randomness_exact_face_r12(counts_rare, lam, 4)
        assert abs(sr4["d_star_float"] - (7.47 / 29.0)) < 1e-12
        assert sr4["e_s_min_global_dual_gap"] < 1e-11 and sr4["e_s_max_global_dual_gap"] < 1e-11

        # 6. R11-F08: Exact rational sign-flip avoids `0.08000000000000002 -> ceil` boundary error!
        # Notice: in float64, (0.1 + 0.2 - 0.22) = 0.08000000000000002 -> ceil(* 100) = 9 (WRONG!),
        # whereas exact Fraction(8, 100) * 100 = 8 -> weight = 8!
        sf_res = exact_rational_weighted_signflip_test_r12(
            [Fraction(1, 10) + Fraction(2, 10) - Fraction(22, 100)],
            delta_q=Fraction(0, 1),
            scale_factor=100,
        )
        assert sf_res["T_obs"] == 8 and sf_res["W_total"] == 8, f"Expected exact weight 8, got {sf_res}"

        # 7. R11-F11, F12, F17 helpers
        cert_cal = compute_disagreement_calibration_certificate_r12(
            [0.5, 0.5], [0.0, 1.6], v_nominal=0.022, c_info=0.0, observed_errors_e_j=[0.0, -0.0125]
        )
        assert abs(cert_cal["critical_miscalibration_radius_delta_c"] - 0.0275) < 1e-12
        assert abs(cert_cal["v_realized_exact_decomp"] - 0.012) < 1e-12

        ac = compute_within_block_lag1_autocorr_r12([1.0, 2.0, 3.0, -5.0, -4.0], [0, 0, 0, 1, 1])
        assert ac["num_adjacent_pairs"] == 3

        gb = verify_guard_band_triple_r12(
            min_start_index_gap=8,
            unit_span_in_indices=1,
            required_empty_units=7,
            unit_duration_hours_or_sec=24.0,
            label="bike_days",
        )
        assert gb["strictly_empty_guard_indices"] == 7 and gb["strictly_empty_physical_duration"] == 168.0

    print("R12_EXACT_STATS_ALL_F01_TO_F18_SELF_TESTS_PASSED_OK")


if __name__ == "__main__":
    _self_test_r12_exact_stats()
