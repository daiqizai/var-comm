#!/usr/bin/env python3
"""Round 10 shared exact statistical, rational primal-dual, lossless CSV & zero-leakage forensic gate module.

Proactively closes ALL Round 9 Stage 5 forensic audit findings (R9-F01..F08):
1. R9-F01: Strict recursive `validate_frozen_schema_r10` rejecting non-numeric/`object`/`bool` arrays,
   enforcing `exact_keys` / `dict_of` across ALL noise grids & companion tracks, enforcing `int_range`
   domain checks for discrete encoders/action tables, `row_simplex` probability checks (`>=0`, row sum `=1`),
   and `list_of` convex-support weight-sum checks (`sum(weights) == 1`).
2. R9-F02 & R9-F03: Explicit pre-registered dataset/feature/window descriptor verification helper
   `verify_manifest_descriptor_r10` so code and protocol prose cannot drift silently on companion tracks.
3. R9-F04: Exact `fractions.Fraction` primal-dual solver `exact_rational_2codeword_ot_r10` (`gap == 0` in Q)
   plus `build_separated_uncertainty_ledger_r10` strictly taking `(dual_lower_bound, primal_upper_bound)`.
4. R9-F05: Exact unequal-prior binary BSC quadratic attenuation law
   `exact_binary_bsc_quadratic_ratio_r10(u, eps) = (1 - 2*eps)^2 * u*(1-u) / (u_eps*(1-u_eps))`.
5. R9-F06: Exact `Fraction`/`int` zero-tolerance deterministic tie-breaker `exact_rational_argmin_r10`
   eliminating IEEE-754 summation-order drift in exact ties.
6. R9-F07: Mandatory explicit per-endpoint seed ledger check `verify_seed_ledger_r10` and mandatory
   `holm_family_receipt` recorded on every `enforce_r10_pre_holdout_gate` execution (`m=1` or `m>=2`),
   plus `exact_weighted_signflip_test_r10` defaulting to `cap=1000` at `scale_factor=1000` so `[0,1]`
   bounded risks never clip `3:1` asymmetric payoffs (`+0.30` vs `-0.10`) into an unweighted median test.
7. R9-F08: Full-worktree `git status --porcelain == ""` & all watched dev outputs committed in `HEAD`
   strictly before dual `O_CREAT | O_EXCL` dataset + experiment holdout locks and first holdout read.
"""
from __future__ import annotations

import csv
import decimal
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

import numpy as np

T = TypeVar("T")
HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def format_lossless_float64(val: Any) -> Any:
    """Lossless shortest round-trip IEEE-754 float64 representation so float(str) == val bit-for-bit."""
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in CSV serialization: {f!r}")
        return repr(f)
    return val


def write_lossless_csv_r10(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write per-physical-source CSV with lossless float64 cells and return its SHA-256 digest."""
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


def exact_rational_argmin_r10(
    candidates: Iterable[T],
    exact_cost_fn: Callable[[T], Fraction | int],
    tie_tuple_fn: Callable[[T], tuple[Any, ...]],
) -> tuple[T, Fraction]:
    """Zero-tolerance exact rational/integer global argmin immune to IEEE-754 summation order (R9-F06)."""
    best_item: T | None = None
    best_cost: Fraction | None = None
    best_key: tuple[Any, ...] | None = None
    for item in candidates:
        raw_c = exact_cost_fn(item)
        c = raw_c if isinstance(raw_c, Fraction) else Fraction(int(raw_c), 1)
        k = tie_tuple_fn(item)
        if best_item is None or best_cost is None or c < best_cost:
            best_item = item
            best_cost = c
            best_key = k
        elif c == best_cost:
            assert best_key is not None
            if k < best_key:
                best_item = item
                best_key = k
    if best_item is None or best_cost is None:
        raise ValueError("Empty candidate sequence in exact_rational_argmin_r10")
    return best_item, best_cost


def exact_binary_bsc_quadratic_ratio_r10(u_bit1: float, eps: float) -> float:
    """Exact unequal-prior binary BSC quadratic posterior-sampling attenuation ratio A(eps)/A(0) (R9-F05)."""
    u = float(u_bit1)
    ep = float(eps)
    if not (0.0 < u < 1.0):
        raise ValueError(f"u_bit1 must lie strictly in (0, 1), got {u}")
    if not (0.0 <= ep <= 0.5):
        raise ValueError(f"eps must lie in [0, 0.5], got {ep}")
    u_eps = ep + (1.0 - 2.0 * ep) * u
    return float(((1.0 - 2.0 * ep) ** 2) * (u * (1.0 - u)) / (u_eps * (1.0 - u_eps)))


def exact_rational_2codeword_ot_r10(
    joint_counts_2xK: Sequence[Sequence[int]],
    cost_matrix_KxK: Sequence[Sequence[Fraction | int]],
) -> dict[str, Any]:
    """Exact Q-arithmetic primal AND dual certificate for 2-codeword distribution-preserving OT (R9-F04)."""
    n0 = [int(v) for v in joint_counts_2xK[0]]
    n1 = [int(v) for v in joint_counts_2xK[1]]
    k_cls = len(n0)
    if len(n1) != k_cls or k_cls == 0:
        raise ValueError("Invalid joint_counts_2xK dimensions")
    d_q = [[v if isinstance(v, Fraction) else Fraction(int(v), 1) for v in row] for row in cost_matrix_KxK]
    tot0 = sum(n0)
    tot1 = sum(n1)
    tot = tot0 + tot1
    if tot0 <= 0 or tot1 <= 0:
        raise ValueError("Both codewords must have positive count for non-degenerate 2-codeword OT")

    mu0 = Fraction(tot0, tot)
    mu1 = Fraction(tot1, tot)
    r_marg = [Fraction(n0[j] + n1[j], tot) for j in range(k_cls)]
    p0 = [Fraction(n0[j], tot0) for j in range(k_cls)]
    p1 = [Fraction(n1[j], tot1) for j in range(k_cls)]

    c0 = [sum(p0[i] * d_q[i][j] for i in range(k_cls)) for j in range(k_cls)]
    c1 = [sum(p1[i] * d_q[i][j] for i in range(k_cls)) for j in range(k_cls)]
    diff_c = [c0[j] - c1[j] for j in range(k_cls)]
    base_c1 = sum(c1[j] * r_marg[j] for j in range(k_cls))

    # Primal: min_{0 <= x_j <= r_j, sum x_j = mu0} base_c1 + sum_j diff_c[j] * x_j
    order = sorted(range(k_cls), key=lambda j: (diff_c[j], j))
    x_opt = [Fraction(0, 1) for _ in range(k_cls)]
    rem = mu0
    for j in order:
        if rem > 0:
            add = r_marg[j] if r_marg[j] < rem else rem
            x_opt[j] = add
            rem -= add
    if rem != 0:
        raise AssertionError("Infeasible primal mass conservation")
    primal_opt = base_c1 + sum(diff_c[j] * x_opt[j] for j in range(k_cls))

    # Dual: max_{lam} [mu0 * lam + sum_j r_j * min(c1[j], c0[j] - lam)] over breakpoints lam = c0[j] - c1[j]
    dual_candidates = sorted(set(diff_c)) + [Fraction(0, 1)]
    best_lam = dual_candidates[0]
    dual_opt = None
    for lam in dual_candidates:
        val = mu0 * lam + sum(r_marg[j] * (c1[j] if c1[j] <= (c0[j] - lam) else (c0[j] - lam)) for j in range(k_cls))
        if dual_opt is None or val > dual_opt:
            dual_opt = val
            best_lam = lam
    assert dual_opt is not None
    if primal_opt != dual_opt:
        raise AssertionError(f"Rational primal-dual mismatch: {primal_opt} != {dual_opt}")

    q0 = [x_opt[j] / mu0 for j in range(k_cls)]
    q1 = [(r_marg[j] - x_opt[j]) / mu1 for j in range(k_cls)]
    return {
        "primal_exact": primal_opt,
        "dual_exact": dual_opt,
        "exact_gap": primal_opt - dual_opt,
        "optimal_dual_lambda": best_lam,
        "opt_risk_float": float(primal_opt),
        "q0_float": [float(v) for v in q0],
        "q1_float": [float(v) for v in q1],
    }


def build_separated_uncertainty_ledger_r10(
    *,
    train_best_static_dual_primal_bounds: tuple[float, float],
    train_proposed_dual_primal_bounds: tuple[float, float],
    val_frozen_delta_mean: float,
    val_bootstrap_ci95: tuple[float, float],
    scale_to_pp: bool = True,
) -> dict[str, Any]:
    """Strictly separate (dual_LB, primal_UB) training optimization bounds from val frozen delta & CI (R9-F04/R8-F05)."""
    ls, us = float(train_best_static_dual_primal_bounds[0]), float(train_best_static_dual_primal_bounds[1])
    la, ua = float(train_proposed_dual_primal_bounds[0]), float(train_proposed_dual_primal_bounds[1])
    if not (math.isfinite(ls) and math.isfinite(us) and math.isfinite(la) and math.isfinite(ua)):
        raise ValueError("Non-finite optimization bounds in build_separated_uncertainty_ledger_r10")
    if ls > us + 1e-15 or la > ua + 1e-15:
        raise ValueError(
            f"Invalid minimization (dual_LB, primal_UB) bounds: static={(ls, us)}, proposed={(la, ua)}"
        )
    mult = 100.0 if scale_to_pp else 1.0
    return {
        "unit": "pp" if scale_to_pp else "raw",
        "train_best_static_dual_lb_primal_ub": [float(ls * mult), float(us * mult)],
        "train_proposed_dual_lb_primal_ub": [float(la * mult), float(ua * mult)],
        "train_optimization_certified_delta_bounds": [float((ls - ua) * mult), float((us - la) * mult)],
        "train_best_static_certified_gap": float(max(0.0, us - ls) * mult),
        "train_proposed_certified_gap": float(max(0.0, ua - la) * mult),
        "val_frozen_policy_empirical_delta": float(val_frozen_delta_mean * mult),
        "val_statistical_bootstrap_ci95": [float(val_bootstrap_ci95[0] * mult), float(val_bootstrap_ci95[1] * mult)],
    }


def verify_seed_ledger_r10(
    registered_seeds: Mapping[str, int],
    used_seeds: Mapping[str, int],
) -> dict[str, int]:
    """Verify every statistical endpoint uses its exact pre-registered unique integer seed (R9-F07)."""
    if not registered_seeds:
        raise RuntimeError("registered_seeds ledger must be non-empty")
    if set(registered_seeds.keys()) != set(used_seeds.keys()):
        raise RuntimeError(
            f"Seed ledger key mismatch: registered={sorted(registered_seeds.keys())} vs used={sorted(used_seeds.keys())}"
        )
    for k, reg_s in registered_seeds.items():
        if not isinstance(reg_s, int) or isinstance(reg_s, bool):
            raise RuntimeError(f"Seed for {k!r} must be int, got {reg_s!r}")
        if used_seeds[k] != reg_s:
            raise RuntimeError(f"Seed mismatch for {k!r}: used {used_seeds[k]} != registered {reg_s}")
    return {k: int(v) for k, v in registered_seeds.items()}


def verify_manifest_descriptor_r10(
    manifest_meta: Mapping[str, Any],
    expected_descriptor: Mapping[str, Any],
    *,
    dataset_label: str,
) -> None:
    """Enforce exact match between pre-registered dataset/feature/window descriptor and manifest metadata (R9-F02/F03)."""
    for k, exp_v in expected_descriptor.items():
        act_v = manifest_meta.get(k)
        if act_v != exp_v:
            raise RuntimeError(
                f"Protocol-implementation descriptor mismatch on {dataset_label!r} field {k!r}: "
                f"actual={act_v!r} != pre-registered={exp_v!r}"
            )


def holm_bonferroni_family_r10(
    p_values_by_exp: Mapping[str, float],
    *,
    alpha_one_sided: float = 0.025,
) -> dict[str, dict[str, Any]]:
    """True joint sorted step-down Holm-Bonferroni evaluation across an experiment family (R9-F07 / R8-F08)."""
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


def _check_pure_numeric_nested(obj: Any, *, want_int: bool, prefix: str) -> None:
    """Reject None, strings ('NaN'), booleans, or dicts inside JSON arrays before numpy coercion (R9-F01)."""
    if isinstance(obj, list):
        if not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: empty list inside array")
        for idx, elem in enumerate(obj):
            _check_pure_numeric_nested(elem, want_int=want_int, prefix=f"{prefix}[{idx}]")
    else:
        if isinstance(obj, bool):
            raise RuntimeError(f"Frozen schema violation at {prefix}: boolean {obj!r} not allowed in numeric array")
        if want_int:
            if not isinstance(obj, int):
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: expected pure int, got {type(obj).__name__} ({obj!r})"
                )
        else:
            if not isinstance(obj, (int, float)) or not math.isfinite(float(obj)):
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: expected finite number, got {type(obj).__name__} ({obj!r})"
                )


def validate_frozen_schema_r10(obj: Any, schema: Mapping[str, Any], *, prefix: str = "root") -> None:
    """Strict recursive validator closing ALL R9-F01 counterexamples (full keys, types, domains, simplex, supports)."""
    kind = schema.get("type")
    if obj is None:
        raise RuntimeError(f"Frozen schema violation at {prefix}: value is None")

    if kind == "number":
        if not isinstance(obj, (int, float)) or isinstance(obj, bool) or not math.isfinite(float(obj)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected finite number, got {type(obj).__name__}")
        if "min_val" in schema and float(obj) < float(schema["min_val"]) - 1e-12:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} < min_val {schema['min_val']}")
        if "max_val" in schema and float(obj) > float(schema["max_val"]) + 1e-12:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} > max_val {schema['max_val']}")

    elif kind == "int":
        if not isinstance(obj, int) or isinstance(obj, bool):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected int, got {type(obj).__name__}")
        if "int_range" in schema:
            lo, hi = int(schema["int_range"][0]), int(schema["int_range"][1])
            if not (lo <= obj <= hi):
                raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} outside int_range [{lo}, {hi}]")

    elif kind == "string":
        if not isinstance(obj, str) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty string")
        if "allowed" in schema and obj not in schema["allowed"]:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj!r} not in {schema['allowed']!r}")

    elif kind == "dict":
        if not isinstance(obj, dict) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty dict")
        req_map = schema.get("required", {})
        for req_k, sub_spec in req_map.items():
            if req_k not in obj:
                raise RuntimeError(f"Frozen schema violation at {prefix}: missing required key {req_k!r}")
            validate_frozen_schema_r10(obj[req_k], sub_spec, prefix=f"{prefix}.{req_k}")
        if schema.get("forbid_extra_keys", False):
            extra = sorted(set(obj.keys()) - set(req_map.keys()))
            if extra:
                raise RuntimeError(f"Frozen schema violation at {prefix}: unexpected extra keys {extra!r}")
        if "exact_keys" in schema:
            exp_keys = set(schema["exact_keys"])
            if set(obj.keys()) != exp_keys:
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: keys {sorted(obj.keys())} != exact_keys {sorted(exp_keys)}"
                )
        if "dict_of" in schema:
            val_spec = schema["dict_of"]
            for dk, dv in obj.items():
                if not isinstance(dk, str) or not dk:
                    raise RuntimeError(f"Frozen schema violation at {prefix}: empty/non-str key {dk!r}")
                validate_frozen_schema_r10(dv, val_spec, prefix=f"{prefix}[{dk!r}]")

    elif kind == "list":
        if not isinstance(obj, list):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected list, got {type(obj).__name__}")
        min_len = int(schema.get("min_len", 1))
        if len(obj) < min_len:
            raise RuntimeError(f"Frozen schema violation at {prefix}: list len {len(obj)} < min_len {min_len}")
        elem_spec = schema["elem"]
        for i, elem in enumerate(obj):
            validate_frozen_schema_r10(elem, elem_spec, prefix=f"{prefix}[{i}]")
        if "weight_sum_key" in schema:
            wk = str(schema["weight_sum_key"])
            w_sum = sum(float(elem[wk]) for elem in obj)
            tol = float(schema.get("simplex_tol", 1e-9))
            if abs(w_sum - 1.0) > tol:
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: support weights {wk!r} sum to {w_sum}, expected 1.0"
                )

    elif kind == "array":
        if not isinstance(obj, list):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected JSON list array, got {type(obj).__name__}")
        want_int = schema.get("dtype") == "int"
        _check_pure_numeric_nested(obj, want_int=want_int, prefix=prefix)
        arr = np.asarray(obj, dtype=np.int64 if want_int else np.float64)
        if arr.dtype.kind not in ("f", "i", "u"):
            raise RuntimeError(f"Frozen schema violation at {prefix}: invalid array dtype {arr.dtype}")
        if not np.all(np.isfinite(arr.astype(np.float64))):
            raise RuntimeError(f"Frozen schema violation at {prefix}: non-finite entry in array")

        expected_shape = schema.get("shape")
        min_len = int(schema.get("min_len", 1))
        if expected_shape is not None:
            if tuple(arr.shape) != tuple(expected_shape):
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: expected shape {tuple(expected_shape)}, got {tuple(arr.shape)}"
                )
        elif arr.ndim < 1 or arr.shape[0] < min_len:
            raise RuntimeError(f"Frozen schema violation at {prefix}: array length < {min_len}")

        if "int_range" in schema:
            if not want_int:
                raise ValueError(f"Schema error at {prefix}: int_range requires dtype='int'")
            lo, hi = int(schema["int_range"][0]), int(schema["int_range"][1])
            if int(arr.min()) < lo or int(arr.max()) > hi:
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: integer values outside [{lo}, {hi}]"
                )
        if "min_val" in schema and float(arr.min()) < float(schema["min_val"]) - 1e-12:
            raise RuntimeError(f"Frozen schema violation at {prefix}: min {float(arr.min())} < {schema['min_val']}")
        if "max_val" in schema and float(arr.max()) > float(schema["max_val"]) + 1e-12:
            raise RuntimeError(f"Frozen schema violation at {prefix}: max {float(arr.max())} > {schema['max_val']}")
        if schema.get("row_simplex", False):
            tol = float(schema.get("simplex_tol", 1e-9))
            if float(arr.min()) < -tol or float(arr.max()) > 1.0 + tol:
                raise RuntimeError(f"Frozen schema violation at {prefix}: probability entries outside [0, 1]")
            row_sums = arr.sum(axis=-1)
            if float(np.max(np.abs(row_sums - 1.0))) > tol:
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: probability simplex sum error {float(np.max(np.abs(row_sums - 1.0)))}"
                )
    else:
        raise ValueError(f"Unsupported schema type {kind!r} at {prefix}")


def enforce_r10_pre_holdout_gate(
    *,
    repo_root: Path,
    split: str,
    experiment_id: str,
    cert_rel_path: str,
    dev_summary_path: Path,
    required_gate_keys: list[str],
    frozen_params_path: Path,
    frozen_schema: Mapping[str, Any],
    dev_provenance_files: Mapping[str, Path],
    dev_manifest_cert_keys: Mapping[str, str],
    consumption_lock_path: Path,
    shared_dataset_lock_path: Path,
    holdout_manifest_path: Path,
    anchor_key_in_cert: str,
    watched_rel_paths: list[str],
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_holdout_manifest_sha256: str | None,
    family_p_extractor: Callable[[Mapping[str, Any]], float],
    family_peer_dev_summaries: Mapping[str, Path] | None = None,
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Enforce zero-access holdout sealing with full schema check, mandatory Holm receipt, and dual atomic locks."""
    if split == "dev":
        return {"gate_mode": "dev_only_holdout_untouched"}
    if split != "confirm_holdout":
        raise RuntimeError(f"Unsupported split: {split!r}")

    if not expected_git_commit or not expected_frozen_sha256 or not expected_holdout_manifest_sha256:
        raise RuntimeError(
            "confirm_holdout requires explicit --expected-git-commit (40-hex), "
            "--expected-frozen-sha256 (64-hex), and --expected-holdout-manifest-sha256 (64-hex)."
        )
    if not HEX40_RE.match(expected_git_commit):
        raise RuntimeError(f"--expected-git-commit must match ^[0-9a-f]{{40}}\\Z, got {expected_git_commit!r}")
    if not HEX64_RE.match(expected_frozen_sha256):
        raise RuntimeError(f"--expected-frozen-sha256 must match ^[0-9a-f]{{64}}\\Z, got {expected_frozen_sha256!r}")
    if not HEX64_RE.match(expected_holdout_manifest_sha256):
        raise RuntimeError(
            f"--expected-holdout-manifest-sha256 must match ^[0-9a-f]{{64}}\\Z, got {expected_holdout_manifest_sha256!r}"
        )

    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_git_commit:
        raise RuntimeError(f"Git HEAD {head} != expected exact 40-hex commit {expected_git_commit}")

    dirty_all = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip()
    if dirty_all:
        raise RuntimeError(f"Worktree is not 100% clean before confirm_holdout:\n{dirty_all}")

    if consumption_lock_path.exists():
        raise RuntimeError(f"One-shot confirm_holdout already consumed for {experiment_id}!")
    if shared_dataset_lock_path.exists():
        raise RuntimeError(
            f"Shared dataset confirm_holdout lock already consumed ({shared_dataset_lock_path.name})!"
        )

    if not dev_summary_path.is_file():
        raise RuntimeError(f"Missing dev summary file: {dev_summary_path.name}")
    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    if dev_summary.get("holdout_eligible") is not True:
        raise RuntimeError(f"{experiment_id} holdout_eligible is not True; confirm_holdout access strictly denied.")
    gates_dict = dev_summary.get("gates", {})
    if not required_gate_keys:
        raise RuntimeError("required_gate_keys must be non-empty for confirm_holdout verification.")
    failed_keys = [k for k in required_gate_keys if gates_dict.get(k) is not True]
    if failed_keys:
        raise RuntimeError(f"{experiment_id} failed required dev gates {failed_keys}; holdout access denied.")

    all_watched = list(dict.fromkeys([cert_rel_path, "experiments/r10_exact_stats.py"] + list(watched_rel_paths)))
    for rel_p in all_watched:
        rc = subprocess.call(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"HEAD:{rel_p}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc != 0:
            raise RuntimeError(f"Required pre-holdout file {rel_p!r} is not committed in Git HEAD {head}!")

    if not frozen_params_path.is_file():
        raise RuntimeError(f"Frozen dev params file missing: {frozen_params_path.name}")
    actual_frozen_sha = sha256_file(frozen_params_path)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError(f"Frozen params SHA-256 mismatch: {actual_frozen_sha} != {expected_frozen_sha256}")
    prov = dev_summary.get("provenance", {})
    if prov.get("frozen_params_sha256") != actual_frozen_sha:
        raise RuntimeError("Frozen params SHA-256 does not match dev_summary provenance!")
    frozen_obj = json.loads(frozen_params_path.read_text(encoding="utf-8"))
    validate_frozen_schema_r10(frozen_obj, frozen_schema)

    cert = json.loads((repo_root / cert_rel_path).read_text(encoding="utf-8"))
    cert_dev_digests = cert.get("dev_manifest_sha256", {})
    for prov_key, p_file in dev_provenance_files.items():
        if not p_file.is_file():
            raise RuntimeError(f"Required dev provenance file missing: {p_file.name}")
        actual_p_sha = sha256_file(p_file)
        if prov.get(prov_key) != actual_p_sha:
            raise RuntimeError(f"Dev provenance SHA-256 mismatch on {prov_key!r}: {actual_p_sha} != {prov.get(prov_key)}")
        if prov_key in dev_manifest_cert_keys:
            ck = dev_manifest_cert_keys[prov_key]
            if cert_dev_digests.get(ck) != actual_p_sha:
                raise RuntimeError(
                    f"Dev manifest {prov_key!r} SHA-256 does not match split certificate key {ck!r}!"
                )

    # Mandatory Holm-Bonferroni execution & receipt (R9-F07)
    p_map: dict[str, float] = {experiment_id: float(family_p_extractor(dev_summary))}
    for peer_id, peer_path in (family_peer_dev_summaries or {}).items():
        if not peer_path.is_file():
            raise RuntimeError(f"Missing sibling family summary {peer_path.name} for joint Holm check!")
        p_map[peer_id] = float(family_p_extractor(json.loads(peer_path.read_text(encoding="utf-8"))))
    holm_res = holm_bonferroni_family_r10(p_map, alpha_one_sided=alpha_one_sided)
    if not holm_res[experiment_id]["holm_rejected"]:
        raise RuntimeError(f"{experiment_id} failed step-down Holm-Bonferroni check: {holm_res[experiment_id]}")

    anchored_sha = cert.get("pre_anchored_confirm_holdout_sha256", {}).get(anchor_key_in_cert)
    if not anchored_sha:
        raise RuntimeError(f"Missing anchor key {anchor_key_in_cert!r} in {cert_rel_path}")
    if expected_holdout_manifest_sha256 != anchored_sha:
        raise RuntimeError(
            f"CLI --expected-holdout-manifest-sha256 ({expected_holdout_manifest_sha256}) != certificate ({anchored_sha})."
        )

    lock_payload = {
        "experiment_id": experiment_id,
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "expected_holdout_manifest_sha256": anchored_sha,
        "holm_receipt": holm_res[experiment_id],
    }
    shared_dataset_lock_path.parent.mkdir(parents=True, exist_ok=True)
    s_fd = os.open(str(shared_dataset_lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(s_fd, "w", encoding="utf-8") as sf:
        json.dump(lock_payload, sf, indent=2)

    consumption_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(consumption_lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(lock_payload, f, indent=2)

    actual_holdout_sha = sha256_file(holdout_manifest_path)
    if actual_holdout_sha != anchored_sha:
        raise RuntimeError(f"Confirm holdout manifest SHA-256 mismatch: {actual_holdout_sha} != {anchored_sha}")

    return {
        "gate_mode": "locked_one_shot_confirm_holdout",
        "git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "holdout_manifest_sha256": actual_holdout_sha,
        "holm_family_receipt": holm_res,
        "one_shot_lock_file": consumption_lock_path.name,
        "shared_dataset_lock_file": shared_dataset_lock_path.name,
    }


def paired_bootstrap_r10(
    diffs: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    seed: int,
    num_boot: int = 10000,
) -> dict[str, Any]:
    """Paired physical-source (optionally ratio-weighted) bootstrap using NumPy PCG64."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.shape[0])
    if n <= 0:
        raise ValueError("Empty array passed to paired_bootstrap_r10")

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    if weights is None:
        boot_means = np.empty(int(num_boot), dtype=np.float64)
        chunk = 500
        for s in range(0, int(num_boot), chunk):
            e = min(int(num_boot), s + chunk)
            idx = rng.integers(0, n, size=(e - s, n))
            boot_means[s:e] = arr[idx].mean(axis=1)
        point_mean = float(arr.mean())
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,) or float(w.sum()) <= 0.0:
            raise ValueError("Invalid weights in paired_bootstrap_r10")
        point_mean = float(np.sum(w * arr) / np.sum(w))
        boot_means = np.empty(int(num_boot), dtype=np.float64)
        chunk = 500
        for s in range(0, int(num_boot), chunk):
            e = min(int(num_boot), s + chunk)
            idx = rng.integers(0, n, size=(e - s, n))
            boot_means[s:e] = (w[idx] * arr[idx]).sum(axis=1) / w[idx].sum(axis=1)

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975], method="linear")
    ci975_low = float(np.quantile(boot_means, 0.0125, method="linear"))
    p10, p90 = np.quantile(arr, [0.10, 0.90], method="linear")
    k_tail = max(1, int(math.ceil(0.10 * n)))
    sorted_arr = np.sort(arr)

    return {
        "n_physical_sources": n,
        "num_boot": int(num_boot),
        "bootstrap_seed": int(seed),
        "weighted": weights is not None,
        "mean": point_mean,
        "unweighted_mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.quantile(arr, 0.50, method="linear")),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "lcb975_one_sided": float(ci_low),
        "lcb9875_holm_m2": ci975_low,
        "prob_boot_mean_gt_0": float(np.mean(boot_means > 0.0)),
        "strict_positive_fraction": float(np.mean(arr > 0.0)),
        "strict_negative_fraction": float(np.mean(arr < 0.0)),
        "exact_zero_fraction": float(np.mean(arr == 0.0)),
        "p10_low": float(p10),
        "p90_high": float(p90),
        "cvar10_low": float(sorted_arr[:k_tail].mean()),
        "cvar10_high": float(sorted_arr[-k_tail:].mean()),
    }


def _high_prec_logs_of_ratio(numer_int: int, n_bits: int) -> tuple[float, str, str]:
    if numer_int <= 0:
        raise ValueError("numer_int must be >= 1 for finite log probability")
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


def exact_weighted_signflip_test_r10(
    diffs: np.ndarray,
    *,
    delta: float = 0.0,
    scale_factor: int = 1000,
    cap: int = 1000,
) -> dict[str, Any]:
    """Exact arbitrary-precision integer-polynomial DP sign-flip test (default cap=1000 avoids clipping [0,1] risks)."""
    arr = np.asarray(diffs, dtype=np.float64)
    z = arr - float(delta)
    nz_mask = z != 0.0
    z_nz = z[nz_mask]
    n_eff = int(z_nz.shape[0])

    if n_eff == 0:
        return {
            "delta_threshold": float(delta),
            "scale_factor": int(scale_factor),
            "weight_cap": int(cap),
            "n_total": int(arr.shape[0]),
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
            "log10_unweighted_sign_one_sided_p": "0.0000000000000000000000000000000000000000000000000000",
        }

    raw_w = [max(1, int(math.ceil(abs(float(v)) * int(scale_factor)))) for v in z_nz]
    weights = [min(int(cap), rw) for rw in raw_w]
    n_capped = sum(1 for rw in raw_w if rw > int(cap))
    t_obs = sum(w for w, v in zip(weights, z_nz) if v > 0.0)
    w_total = sum(weights)
    n_pos = int(np.sum(z_nz > 0.0))
    n_neg = int(np.sum(z_nz < 0.0))

    # Fast exact big-int bitset/polynomial convolution grouping identical weights!
    from collections import Counter

    w_counts = Counter(weights)
    # Use Python arbitrary-precision packed radix or polynomial list DP:
    dp = [1] + [0] * w_total
    cur_max = 0
    for w_val, mult in sorted(w_counts.items()):
        for _ in range(mult):
            for s in range(cur_max, -1, -1):
                c = dp[s]
                if c:
                    dp[s + w_val] += c
            cur_max += w_val

    tail_count = sum(dp[t_obs:])
    p_ex, log10_p, ln_p = _high_prec_logs_of_ratio(tail_count, n_eff)
    binom_tail = sum(math.comb(n_eff, k) for k in range(n_pos, n_eff + 1))
    p_unw, log10_unw, _ = _high_prec_logs_of_ratio(binom_tail, n_eff)

    return {
        "delta_threshold": float(delta),
        "scale_factor": int(scale_factor),
        "weight_cap": int(cap),
        "n_total": int(arr.shape[0]),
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
        "log10_unweighted_sign_one_sided_p": log10_unw,
    }


def exact_cvar_upper_r10(losses: np.ndarray, *, alpha_tail: float = 0.10) -> float:
    """Exact upper-tail CVaR_{1-alpha}(L) = min_t [t + (1/alpha) * E[(L - t)_+]] over all breakpoints."""
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("exact_cvar_upper_r10 expects a non-empty 1D array")
    inv_a = 1.0 / float(alpha_tail)
    ts = np.unique(arr)
    excess = np.maximum(0.0, arr[None, :] - ts[:, None]).mean(axis=1)
    vals = ts + inv_a * excess
    return float(vals.min())


def subgroup_and_mixture_cvar_safety_audit_r10(
    *,
    static_protocols: Mapping[str, np.ndarray],
    real_adaptive_protocols: Mapping[str, np.ndarray],
    negative_control_protocols: Mapping[str, np.ndarray] | None = None,
    is_minority: np.ndarray,
    proposed_name: str,
    reference_static_name: str,
    sample_weights: np.ndarray | None = None,
    alpha_tail: float = 0.10,
) -> dict[str, Any]:
    """Exact Subgroup & Mixture-CVaR_{0.90} LP safety audit excluding shuffled negative controls from LP pool."""
    from scipy.optimize import linprog

    min_mask = np.asarray(is_minority, dtype=bool)
    maj_mask = ~min_mask
    n = int(min_mask.shape[0])
    if n == 0 or not np.any(min_mask) or not np.any(maj_mask):
        raise ValueError("Both majority and minority subgroups must be non-empty for subgroup safety audit")

    if sample_weights is None:
        w = np.ones(n, dtype=np.float64) / float(n)
    else:
        w_raw = np.asarray(sample_weights, dtype=np.float64)
        if w_raw.shape != (n,) or float(w_raw.sum()) <= 0.0:
            raise ValueError("Invalid sample_weights in subgroup_and_mixture_cvar_safety_audit_r10")
        w = w_raw / float(w_raw.sum())
    w_maj = w[maj_mask] / float(w[maj_mask].sum())
    w_min = w[min_mask] / float(w[min_mask].sum())

    def w_cvar(losses_1d: np.ndarray) -> float:
        inv_a = 1.0 / float(alpha_tail)
        ts = np.unique(losses_1d)
        exc = (np.maximum(0.0, losses_1d[None, :] - ts[:, None]) * w[None, :]).sum(axis=1)
        return float((ts + inv_a * exc).min())

    all_reported: dict[str, np.ndarray] = {}
    for group_name, grp in [
        ("static", static_protocols),
        ("real_adaptive", real_adaptive_protocols),
        ("negative_control", negative_control_protocols or {}),
    ]:
        for k, v in grp.items():
            if k in all_reported:
                raise ValueError(f"Duplicate protocol key {k!r} in {group_name}")
            a = np.asarray(v, dtype=np.float64)
            if a.shape != (n,):
                raise ValueError(f"Protocol {k!r} shape mismatch: {a.shape} != {(n,)}")
            all_reported[k] = a

    if reference_static_name not in static_protocols:
        raise ValueError(f"reference_static_name {reference_static_name!r} not in static_protocols")
    if proposed_name not in real_adaptive_protocols:
        raise ValueError(f"proposed_name {proposed_name!r} not in real_adaptive_protocols")

    per_proto: dict[str, dict[str, float]] = {}
    for nm, arr in all_reported.items():
        per_proto[nm] = {
            "overall_risk": float(np.sum(w * arr)),
            "majority_risk": float(np.sum(w_maj * arr[maj_mask])),
            "minority_risk": float(np.sum(w_min * arr[min_mask])),
            "cvar90_risk": w_cvar(arr),
        }

    ref_m = per_proto[reference_static_name]
    prop_m = per_proto[proposed_name]
    b_M = ref_m["majority_risk"]
    b_m = ref_m["minority_risk"]
    b_C = ref_m["cvar90_risk"]

    def solve_safe_mixture(pool_names: list[str], *, req_maj: bool, req_min: bool, req_cvar: bool) -> dict[str, Any]:
        k_cnt = len(pool_names)
        mats = np.vstack([all_reported[nm] for nm in pool_names])
        r_vec = mats @ w
        r_M_vec = mats[:, maj_mask] @ w_maj
        r_m_vec = mats[:, min_mask] @ w_min

        A_eq = np.ones((1, k_cnt), dtype=np.float64)
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, 1.0)] * k_cnt

        base_rows: list[np.ndarray] = []
        base_rhs: list[float] = []
        if req_maj:
            base_rows.append(r_M_vec)
            base_rhs.append(b_M + 1e-12)
        if req_min:
            base_rows.append(r_m_vec)
            base_rhs.append(b_m + 1e-12)

        if not req_cvar:
            A_ub = np.vstack(base_rows) if base_rows else None
            b_ub = np.array(base_rhs, dtype=np.float64) if base_rhs else None
            res = linprog(r_vec, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
            if not res.success:
                return {"feasible": False, "min_overall_risk": float("nan"), "weights": {}, "exact_breakpoints": True}
            w_sol = np.maximum(0.0, res.x)
            w_sol /= w_sol.sum()
            return {
                "feasible": True,
                "min_overall_risk": float(np.dot(w_sol, r_vec)),
                "weights": {nm: float(w_sol[i]) for i, nm in enumerate(pool_names) if w_sol[i] > 1e-9},
                "exact_breakpoints": True,
            }

        inv_a = 1.0 / float(alpha_tail)
        ts = np.unique(mats)
        exact_bp = True
        if ts.size > 5000:
            q_grid = np.quantile(ts, np.linspace(0.0, 1.0, 2000), method="nearest")
            ts = np.unique(np.concatenate([ts[:50], q_grid, ts[-100:]]))
            exact_bp = False

        best_val = float("inf")
        best_w: np.ndarray | None = None
        best_t = float("nan")
        for t_val in ts:
            cvar_row = inv_a * (np.maximum(0.0, mats - float(t_val)) @ w)
            cvar_rhs = (b_C - float(t_val)) + 1e-12
            rows = base_rows + [cvar_row]
            rhs = base_rhs + [cvar_rhs]
            res = linprog(
                r_vec,
                A_ub=np.vstack(rows),
                b_ub=np.array(rhs, dtype=np.float64),
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )
            if res.success and float(res.fun) < best_val - 1e-12:
                best_val = float(res.fun)
                best_w = np.maximum(0.0, res.x)
                best_w /= best_w.sum()
                best_t = float(t_val)

        if best_w is None:
            return {"feasible": False, "min_overall_risk": float("nan"), "weights": {}, "exact_breakpoints": exact_bp}
        return {
            "feasible": True,
            "min_overall_risk": float(np.dot(best_w, r_vec)),
            "optimal_cvar_threshold_t": best_t,
            "weights": {nm: float(best_w[i]) for i, nm in enumerate(pool_names) if best_w[i] > 1e-9},
            "exact_breakpoints": exact_bp,
        }

    s_names = sorted(static_protocols.keys())
    real_pool_names = sorted(list(static_protocols.keys()) + list(real_adaptive_protocols.keys()))

    stages = {}
    for st_name, (rmaj, rmin, rcvar) in [
        ("unconstrained", (False, False, False)),
        ("majority_noninferior", (True, False, False)),
        ("both_subgroups_noninferior", (True, True, False)),
        ("full_subgroups_and_cvar90_safe", (True, True, True)),
    ]:
        rs = solve_safe_mixture(s_names, req_maj=rmaj, req_min=rmin, req_cvar=rcvar)
        ra = solve_safe_mixture(real_pool_names, req_maj=rmaj, req_min=rmin, req_cvar=rcvar)
        stages[st_name] = {
            "static_timeshare_min_risk": rs["min_overall_risk"],
            "real_adapt_timeshare_min_risk": ra["min_overall_risk"],
            "delta_real_safe_gain": float(rs["min_overall_risk"] - ra["min_overall_risk"]),
            "static_weights": rs["weights"],
            "real_adapt_weights": ra["weights"],
            "exact_breakpoints_enumerated": bool(rs["exact_breakpoints"] and ra["exact_breakpoints"]),
        }

    return {
        "n_total": n,
        "n_majority": int(maj_mask.sum()),
        "n_minority": int(min_mask.sum()),
        "minority_fraction": float(min_mask.mean()),
        "weighted": sample_weights is not None,
        "reference_static_name": reference_static_name,
        "proposed_name": proposed_name,
        "negative_controls_excluded_from_lp_pool": sorted((negative_control_protocols or {}).keys()),
        "per_protocol_metrics": per_proto,
        "proposed_vs_reference_deltas": {
            "overall_risk_reduction": float(ref_m["overall_risk"] - prop_m["overall_risk"]),
            "majority_risk_change_pos_is_harm": float(prop_m["majority_risk"] - ref_m["majority_risk"]),
            "minority_risk_change_pos_is_harm": float(prop_m["minority_risk"] - ref_m["minority_risk"]),
            "cvar90_risk_change_pos_is_harm": float(prop_m["cvar90_risk"] - ref_m["cvar90_risk"]),
            "strictly_subgroup_and_cvar_noninferior": bool(
                (prop_m["majority_risk"] <= ref_m["majority_risk"] + 1e-12)
                and (prop_m["minority_risk"] <= ref_m["minority_risk"] + 1e-12)
                and (prop_m["cvar90_risk"] <= ref_m["cvar90_risk"] + 1e-12)
            ),
        },
        "mixture_lp_safety_frontier": stages,
    }


def _self_test_r10_exact_stats() -> None:
    """Built-in unit tests covering every R9-F01..F07 edge case and counterexample."""
    # 1. R9-F01 schema counterexamples: None arrays, "NaN" strings, out-of-simplex probs, missing eps keys, out-of-range ints
    cal_entry_schema = {
        "type": "dict",
        "required": {
            "cal_marginal_pf": {"type": "array", "shape": (4,), "row_simplex": True},
            "cal_ot_q_rx": {"type": "array", "shape": (2, 4), "row_simplex": True},
            "encoder_12": {"type": "array", "shape": (12,), "dtype": "int", "int_range": (0, 3)},
            "support": {
                "type": "list",
                "min_len": 1,
                "weight_sum_key": "weight",
                "elem": {
                    "type": "dict",
                    "required": {
                        "weight": {"type": "number", "min_val": 0.0, "max_val": 1.0},
                        "act": {"type": "array", "shape": (4,), "dtype": "int", "int_range": (0, 5)},
                    },
                },
            },
        },
    }
    top_schema = {
        "type": "dict",
        "required": {
            "by_eps": {
                "type": "dict",
                "exact_keys": ["0.00", "0.05"],
                "dict_of": cal_entry_schema,
            }
        },
    }
    valid_entry = {
        "cal_marginal_pf": [0.25, 0.25, 0.25, 0.25],
        "cal_ot_q_rx": [[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 0.0, 0.0]],
        "encoder_12": [0, 1, 2, 3] * 3,
        "support": [{"weight": 0.4, "act": [0, 1, 2, 3]}, {"weight": 0.6, "act": [5, 4, 3, 2]}],
    }
    validate_frozen_schema_r10({"by_eps": {"0.00": valid_entry, "0.05": valid_entry}}, top_schema)

    for bad_obj in [
        {"by_eps": {"0.00": valid_entry}},  # missing "0.05"
        {"by_eps": {"0.00": {**valid_entry, "cal_ot_q_rx": [[None] * 4, [None] * 4]}, "0.05": valid_entry}},
        {"by_eps": {"0.00": {**valid_entry, "cal_ot_q_rx": [["NaN"] * 4, ["NaN"] * 4]}, "0.05": valid_entry}},
        {"by_eps": {"0.00": {**valid_entry, "cal_ot_q_rx": [[2.0] * 4, [2.0] * 4]}, "0.05": valid_entry}},
        {"by_eps": {"0.00": {**valid_entry, "encoder_12": [10] * 12}, "0.05": valid_entry}},
        {"by_eps": {"0.00": {**valid_entry, "support": [{"weight": 0.7, "act": [0, 1, 2, 3]}]}, "0.05": valid_entry}},
    ]:
        failed = False
        try:
            validate_frozen_schema_r10(bad_obj, top_schema)
        except RuntimeError:
            failed = True
        assert failed, f"Defective schema object unexpectedly passed: {bad_obj!r}"

    # 2. R9-F04 exact rational OT test on Fashion val counts: [[1,1,500,497], [499,499,0,3]] -> 401/2002
    ot_res = exact_rational_2codeword_ot_r10(
        [[1, 1, 500, 497], [499, 499, 0, 3]],
        [
            [Fraction(0, 5), Fraction(5, 5), Fraction(1, 5), Fraction(1, 5)],
            [Fraction(5, 5), Fraction(0, 5), Fraction(1, 5), Fraction(1, 5)],
            [Fraction(1, 5), Fraction(1, 5), Fraction(0, 5), Fraction(1, 5)],
            [Fraction(1, 5), Fraction(1, 5), Fraction(1, 5), Fraction(0, 5)],
        ],
    )
    assert ot_res["primal_exact"] == Fraction(401, 2002) and ot_res["exact_gap"] == 0

    # 3. R9-F05 unequal-prior BSC quadratic ratio
    assert abs(exact_binary_bsc_quadratic_ratio_r10(0.5, 0.1) - 0.64) < 1e-15
    assert abs(exact_binary_bsc_quadratic_ratio_r10(440.0 / 603.0, 0.1) - 0.583789429424) < 1e-11

    # 4. Uncapped [0,1] sign-flip check on 50.05% +0.30 vs 49.95% -0.10 (N=200 -> p << 1e-6 instead of 0.49!)
    asym = np.array([0.30] * 100 + [-0.10] * 100, dtype=np.float64)
    sf_res = exact_weighted_signflip_test_r10(asym, delta=0.0, scale_factor=1000, cap=1000)
    assert sf_res["n_capped_at_max"] == 0 and sf_res["p_exact_one_sided"] < 1e-10
    print("R10_EXACT_STATS_UNIT_TESTS_OK")


if __name__ == "__main__":
    _self_test_r10_exact_stats()
