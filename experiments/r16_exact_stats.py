#!/usr/bin/env python3
"""Round 16 (First Open Scientific Exploration Round) exact statistical, RNG & provenance module.

Carries forward all Round 1–15 forensic safeguards and explicitly closes Round 15 Stage 5 audit findings:
- Zero hard SciPy dependency & pure in-memory self-tests (`0` file/dir writes in self-test).
- R15-F01/F02: `verify_non_collapse_against_baserate_r16` enforces global non-collapse checks against
  zero-input base-rate negative controls so degenerate predictors cannot pass subset gates.
- R15-F03: `verify_full_sample_repeatability_r16` requires 100% full-sample coverage (`n_checked == n_total`).
- R15-F04: `verify_minimum_discordant_power_r16` enforces minimum non-zero discordant source-unit count
  (`n_nonzero >= min_discordant_units`) before confirmatory inference is eligible.
- R15-F12: `write_lossless_csv_r16` forbids `NaN`/`Inf` while preserving `None` as empty string `""`
  rather than `0.0` numeric placeholders for inapplicable columns.
- R15-F18: `paired_sign_flip_test_r16` reports both fixed-direction one-sided AND exact two-sided p-values.
- Zero private paths: dynamically resolves relative paths without hardcoding user/container mount prefixes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np

HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
CONST_BLOCK_RE = re.compile(
    r"<!--\s*R16_EXECUTABLE_CONSTANTS_JSON_START\s*-->\s*```json\s*(\{.*?\})\s*```\s*<!--\s*R16_EXECUTABLE_CONSTANTS_JSON_END\s*-->",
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


def collect_runtime_environment_r16() -> dict[str, Any]:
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


def collect_family_locked_provenance_r16(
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


def write_lossless_csv_r16(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def load_verified_protocol_constants_text_r16(
    protocol_md_text: str,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
    *,
    source_name: str = "protocol_md",
) -> Mapping[str, Fraction | int | str]:
    m = CONST_BLOCK_RE.search(protocol_md_text)
    if not m:
        raise RuntimeError(f"Protocol {source_name} missing mandatory R16_EXECUTABLE_CONSTANTS_JSON block")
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


def load_verified_protocol_constants_r16(
    protocol_md_path: Path,
    section_key: str,
    expected_constants: Mapping[str, Fraction | int | str],
) -> Mapping[str, Fraction | int | str]:
    if not protocol_md_path.is_file():
        raise RuntimeError(f"Protocol Markdown missing: {protocol_md_path}")
    return load_verified_protocol_constants_text_r16(
        protocol_md_path.read_text(encoding="utf-8"),
        section_key,
        expected_constants,
        source_name=protocol_md_path.name,
    )


def verify_non_collapse_against_baserate_r16(
    branch_accuracy: float,
    baserate_accuracy: float,
    *,
    min_excess_over_baserate: float = 0.02,
) -> dict[str, Any]:
    """Ensure evaluated branch has not collapsed near or below a zero-input base-rate predictor (closes R15-F01/F02)."""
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


def verify_full_sample_repeatability_r16(
    first_pass: Sequence[float | int],
    second_pass: Sequence[float | int],
    *,
    expected_n_total: int,
    max_allowed_disagreement_rate: float = 0.0,
) -> dict[str, Any]:
    """Enforce 100% full-sample repeatability without partial-prefix shortcuts (closes R15-F03)."""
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


def verify_minimum_discordant_power_r16(
    n_nonzero_units: int,
    *,
    min_discordant_units: int = 15,
) -> dict[str, Any]:
    """Ensure paired sign/McNemar tests have adequate non-zero discordant units for alpha=0.025 power (closes R15-F04)."""
    if not _is_strict_int(n_nonzero_units) or n_nonzero_units < 0:
        raise ValueError(f"Invalid n_nonzero_units: {n_nonzero_units!r}")
    if not _is_strict_int(min_discordant_units) or min_discordant_units < 6:
        raise ValueError(f"Invalid min_discordant_units: {min_discordant_units!r}")
    min_achievable_p_one_sided = float(Fraction(1, 1 << n_nonzero_units)) if n_nonzero_units <= 60 else 0.0
    return {
        "n_nonzero_units": int(n_nonzero_units),
        "min_discordant_units_required": int(min_discordant_units),
        "min_achievable_one_sided_sign_p": min_achievable_p_one_sided,
        "power_prerequisite_passed": bool(n_nonzero_units >= min_discordant_units),
    }


def evaluate_prerequisite_gates_r16(prereq_gates: Mapping[str, bool]) -> dict[str, Any]:
    """Evaluate prerequisite gates (`G1` independence, `G2` non-collapse & repeatability, `G3` power) BEFORE confirmatory tests."""
    if not prereq_gates:
        raise RuntimeError("prereq_gates must be non-empty")
    clean_map: dict[str, bool] = {}
    for idx, (k, v) in enumerate(prereq_gates.items()):
        if not isinstance(v, bool):
            raise RuntimeError(f"Prerequisite gate {k!r} at index {idx} must be strict bool, got {v!r}")
        clean_map[str(k)] = v
    passed = all(clean_map.values())
    failed = [k for k, v in clean_map.items() if not v]
    return {
        "evaluation_order": list(clean_map.keys()),
        "evaluated_prior_to_confirmatory_tests": True,
        "prerequisite_gates": clean_map,
        "prerequisite_all_passed": passed,
        "failed_prerequisite_gates": failed,
        "inference_regime": (
            "CONFIRMATORY_ELIGIBLE" if passed else "EXPLORATORY_DIAGNOSTIC_ONLY_PREREQ_FAILED"
        ),
    }


def run_causal_and_budget_assertions_r16(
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


class CallLevelSeedLedgerR16:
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
            if pw is not None:
                if pw not in self._spec or self._spec[pw]["paired_with"] is not None:
                    raise RuntimeError(f"paired_with target {pw!r} invalid")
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
            ["R16_CHILD_RNG_V2", int(meta["seed"]), str(root_ep), str(child_label), int(child_index)],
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
            "framing_version": "R16_JSON_ARRAY_V2",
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


def exact_mcnemar_and_transition_ledger_r16(
    old_correct: Sequence[int | bool],
    new_correct: Sequence[int | bool],
) -> dict[str, Any]:
    """Compute full-set N transition ledger and exact Fraction McNemar p-values."""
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


def paired_cluster_bootstrap_r16(
    unit_values: Sequence[float],
    *,
    n_boot: int,
    alpha_one_sided: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Cluster-level paired bootstrap over independent source units with strict finiteness guard."""
    if not _is_strict_int(n_boot) or int(n_boot) < 200:
        raise ValueError(f"n_boot must be strict int >= 200, got {n_boot!r}")
    alpha_f = _require_finite_number(alpha_one_sided, "alpha_one_sided")
    if not (0.0 < alpha_f < 0.5):
        raise ValueError(f"alpha_one_sided must lie in (0, 0.5), got {alpha_f}")
    if len(unit_values) == 0:
        raise ValueError("unit_values must be non-empty")
    arr = np.asarray(
        [_require_finite_number(v, f"unit_values[{i}]") for i, v in enumerate(unit_values)],
        dtype=np.float64,
    )
    n = int(arr.size)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = np.mean(arr[idx], axis=1)
    return {
        "n_independent_units": n,
        "n_boot": int(n_boot),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std_across_units": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "p10_tail": float(np.quantile(arr, 0.10)),
        "p90_tail": float(np.quantile(arr, 0.90)),
        "lcb_one_sided": float(np.quantile(means, alpha_f)),
        "ucb_one_sided": float(np.quantile(means, 1.0 - alpha_f)),
        "ci95_two_sided": [
            float(np.quantile(means, alpha_f)),
            float(np.quantile(means, 1.0 - alpha_f)),
        ],
        "positive_resample_fraction": float(np.mean(means > 0.0)),
    }


def paired_sign_flip_test_r16(
    unit_diffs: Sequence[float],
    *,
    threshold: float = 0.0,
    rng: np.random.Generator | None = None,
    n_perm_large_n: int = 20000,
) -> dict[str, Any]:
    """Paired sign-flip test reporting BOTH fixed-direction one-sided (> threshold) and two-sided p-values (closes R15-F18)."""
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
        raise RuntimeError("paired_sign_flip_test_r16 requires registered `rng` when N > 20")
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


def _self_test_r16_exact_stats() -> None:
    """In-memory regression suite verifying R15-F01..F04, R15-F12, R15-F18 and exact statistics."""
    rng = np.random.Generator(np.random.PCG64(160001))
    for bad in ([0.1, float("nan")], [0.1, float("inf")], [0.1, float("-inf")], [0.1, True]):
        for fn in (
            lambda b=bad: paired_sign_flip_test_r16(b),  # type: ignore[arg-type]
            lambda b=bad: paired_cluster_bootstrap_r16(b, n_boot=500, alpha_one_sided=0.025, rng=rng),  # type: ignore[arg-type]
        ):
            caught = False
            try:
                fn()
            except RuntimeError:
                caught = True
            assert caught, f"Finiteness guard failed to reject {bad!r}"

    sf = paired_sign_flip_test_r16([0.2] * 8)
    assert sf["p_sign_flip_one_sided"] == 1.0 / 256.0
    assert sf["p_sign_flip_two_sided"] == 2.0 / 256.0

    nc_bad = verify_non_collapse_against_baserate_r16(0.3125, 0.3542, min_excess_over_baserate=0.02)
    assert nc_bad["non_collapse_passed"] is False
    nc_ok = verify_non_collapse_against_baserate_r16(0.75, 0.50, min_excess_over_baserate=0.05)
    assert nc_ok["non_collapse_passed"] is True

    rep = verify_full_sample_repeatability_r16([1, 0, 1, 1], [1, 0, 1, 1], expected_n_total=4)
    assert rep["repeatability_passed"] is True and rep["coverage_fraction"] == 1.0

    pwr_low = verify_minimum_discordant_power_r16(3, min_discordant_units=15)
    assert pwr_low["power_prerequisite_passed"] is False
    pwr_ok = verify_minimum_discordant_power_r16(24, min_discordant_units=15)
    assert pwr_ok["power_prerequisite_passed"] is True

    assert format_lossless_float64(None) == ""
    print("R16_EXACT_STATS_SELF_TEST_PASSED_OK")


if __name__ == "__main__":
    _self_test_r16_exact_stats()
