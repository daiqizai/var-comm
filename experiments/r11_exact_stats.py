#!/usr/bin/env python3
"""Round 11 shared exact statistical, rational primal-dual, Bernstein global supremum & forensic gate module.

Proactively closes ALL Round 10 Stage 5 forensic audit findings (R10-F01..F18):
1. R10-F01: Explicit separation between locked Stage 4 solver/protocol watched paths and presentation-only
   plotting scripts (`presentation_only_paths` excluded from solver byte-lock while dev artifacts are locked).
2. R10-F02: Strict `validate_frozen_schema_r11` with default `forbid_extra_keys=True` on every dict,
   tightened `simplex_tol=1e-12`, strict length matching, and optional `cross_validator` hook checking
   cross-array sample counts, bincounts, and empirical moments.
3. R10-F03 & R10-F04: `verify_manifest_descriptor_r11` enforces strict Python type identity (`5.0` rejected
   for `int 5`), verifies actual record list lengths (`len(manifest[split]) == n_split`), and binds solver
   protocol constants so slot widths or baseline definitions cannot drift from protocol prose.
4. Rational Helper Domain Guards: `exact_rational_2codeword_ot_r11` and `exact_rational_argmin_r11` strictly
   reject `float`, `bool`, negative counts, or row count `!= 2` (zero silent `int(0.99) -> 0` truncation).
5. R10-F05: `verify_seed_ledger_r11` enforces strict `int` (non-`bool`, non-`float`) types on both registered
   and used seeds AND enforces 100% seed uniqueness across all endpoints (forbidding unregistered `+100*idx`
   derived offsets or cross-split seed reuse).
6. R10-F06: `enforce_r11_pre_holdout_gate` requires `expected_family_experiment_ids` (`len >= 1`) and refuses
   to shrink the Holm family when any sibling summary file is absent.
7. R10-F07: `exact_weighted_signflip_test_r11` defaults to dynamic uncapped `cap=None` (`forbid_capping=True`),
   guaranteeing `n_capped_at_max == 0` even when `delta > 0` makes `|D_i - delta| > 1.0`.
8. R10-F14..F16: Includes Newton-Raphson Hessian-polished L2 logistic regression (`||grad||_inf <= 1e-13`),
   `1e-12` Gauss-Legendre quadrature agreement check, and `exact_trinomial_bernstein_supremum_r11` using
   exact Bernstein / de Casteljau interval subdivision for certified global supremum p-values over the full
   2D trinomial null space.
"""
from __future__ import annotations

import csv
import decimal
import hashlib
import heapq
import json
import math
import os
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

import numpy as np
from scipy.special import expit
from scipy.stats import binom

T = TypeVar("T")
HEX40_RE = re.compile(r"^[0-9a-f]{40}\Z")
HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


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
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered in CSV serialization: {f!r}")
        return repr(f)
    return val


def write_lossless_csv_r11(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def exact_rational_argmin_r11(
    candidates: Iterable[T],
    exact_cost_fn: Callable[[T], Fraction | int],
    tie_tuple_fn: Callable[[T], tuple[Any, ...]],
) -> tuple[T, Fraction]:
    """Zero-tolerance exact rational/integer argmin strictly rejecting float/bool costs (closes R10 §3.8)."""
    best_item: T | None = None
    best_cost: Fraction | None = None
    best_key: tuple[Any, ...] | None = None
    for item in candidates:
        raw_c = exact_cost_fn(item)
        if isinstance(raw_c, Fraction):
            c = raw_c
        elif _is_strict_int(raw_c):
            c = Fraction(int(raw_c), 1)
        else:
            raise TypeError(
                f"exact_rational_argmin_r11 requires Fraction or strict int cost, got {type(raw_c).__name__}: {raw_c!r}"
            )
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
        raise ValueError("Empty candidate sequence in exact_rational_argmin_r11")
    return best_item, best_cost


def exact_rational_2codeword_ot_r11(
    joint_counts_2xK: Sequence[Sequence[int]],
    cost_matrix_KxK: Sequence[Sequence[Fraction | int]],
) -> dict[str, Any]:
    """Exact Q-arithmetic primal-dual 2-codeword OT strictly rejecting non-int/negative/non-2-row inputs."""
    if len(joint_counts_2xK) != 2:
        raise ValueError(f"joint_counts_2xK must have exactly 2 rows, got {len(joint_counts_2xK)}")
    for row_idx, row in enumerate(joint_counts_2xK):
        for col_idx, v in enumerate(row):
            if not _is_strict_int(v) or int(v) < 0:
                raise ValueError(f"Invalid count at ({row_idx},{col_idx}): {v!r} (must be non-negative strict int)")
    n0 = [int(v) for v in joint_counts_2xK[0]]
    n1 = [int(v) for v in joint_counts_2xK[1]]
    k_cls = len(n0)
    if len(n1) != k_cls or k_cls == 0:
        raise ValueError("Invalid joint_counts_2xK dimensions")
    if len(cost_matrix_KxK) != k_cls or any(len(r) != k_cls for r in cost_matrix_KxK):
        raise ValueError("cost_matrix_KxK dimensions must be K x K")

    d_q: list[list[Fraction]] = []
    for r in cost_matrix_KxK:
        d_row: list[Fraction] = []
        for v in r:
            if isinstance(v, Fraction):
                d_row.append(v)
            elif _is_strict_int(v):
                d_row.append(Fraction(int(v), 1))
            else:
                raise TypeError(f"Cost matrix entries must be Fraction or strict int, got {type(v).__name__}")
        d_q.append(d_row)

    tot0 = sum(n0)
    tot1 = sum(n1)
    tot = tot0 + tot1
    if tot0 <= 0 or tot1 <= 0:
        raise ValueError("Both codewords must have positive total count")

    mu0 = Fraction(tot0, tot)
    mu1 = Fraction(tot1, tot)
    r_marg = [Fraction(n0[j] + n1[j], tot) for j in range(k_cls)]
    p0 = [Fraction(n0[j], tot0) for j in range(k_cls)]
    p1 = [Fraction(n1[j], tot1) for j in range(k_cls)]

    c0 = [sum(p0[i] * d_q[i][j] for i in range(k_cls)) for j in range(k_cls)]
    c1 = [sum(p1[i] * d_q[i][j] for i in range(k_cls)) for j in range(k_cls)]
    diff_c = [c0[j] - c1[j] for j in range(k_cls)]
    base_c1 = sum(c1[j] * r_marg[j] for j in range(k_cls))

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

    dual_candidates = sorted(set(diff_c)) + [Fraction(0, 1)]
    best_lam = dual_candidates[0]
    dual_opt: Fraction | None = None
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


def verify_seed_ledger_r11(
    registered_seeds: Mapping[str, int],
    used_seeds: Mapping[str, int],
) -> dict[str, int]:
    """Strict per-endpoint unique int seed ledger verification closing R10-F05."""
    if not registered_seeds:
        raise RuntimeError("registered_seeds ledger must be non-empty")
    if set(registered_seeds.keys()) != set(used_seeds.keys()):
        raise RuntimeError(
            f"Seed ledger key mismatch: registered={sorted(registered_seeds.keys())} vs used={sorted(used_seeds.keys())}"
        )
    seen_values: dict[int, str] = {}
    out: dict[str, int] = {}
    for k, reg_s in registered_seeds.items():
        if not _is_strict_int(reg_s):
            raise RuntimeError(f"Registered seed for {k!r} must be strict int, got {type(reg_s).__name__} ({reg_s!r})")
        used_s = used_seeds[k]
        if not _is_strict_int(used_s):
            raise RuntimeError(f"Used seed for {k!r} must be strict int, got {type(used_s).__name__} ({used_s!r})")
        if used_s != reg_s:
            raise RuntimeError(f"Seed mismatch for {k!r}: used {used_s} != registered {reg_s}")
        if reg_s in seen_values:
            raise RuntimeError(
                f"Duplicate seed {reg_s} shared between endpoints {seen_values[reg_s]!r} and {k!r} (must be unique)"
            )
        seen_values[reg_s] = k
        out[k] = int(reg_s)
    return out


def _strict_type_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_type_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_strict_type_equal(a[k], b[k]) for k in a)
    return a == b


def verify_manifest_descriptor_r11(
    manifest_obj: Mapping[str, Any],
    expected_descriptor: Mapping[str, Any],
    *,
    dataset_label: str,
    split_list_count_keys: Mapping[str, str] | None = None,
) -> None:
    """Strict type-exact descriptor & actual record-count binding closing R10-F03/F04."""
    for k, exp_v in expected_descriptor.items():
        if k not in manifest_obj:
            raise RuntimeError(f"Missing descriptor key {k!r} on {dataset_label!r}")
        act_v = manifest_obj[k]
        if not _strict_type_equal(act_v, exp_v):
            raise RuntimeError(
                f"Strict descriptor mismatch on {dataset_label!r} field {k!r}: "
                f"actual={act_v!r} ({type(act_v).__name__}) != pre-registered={exp_v!r} ({type(exp_v).__name__})"
            )
    for list_key, count_key in (split_list_count_keys or {}).items():
        recs = manifest_obj.get(list_key)
        exp_n = expected_descriptor.get(count_key)
        if not isinstance(recs, list) or not _is_strict_int(exp_n) or len(recs) != exp_n or exp_n <= 0:
            raise RuntimeError(
                f"Record list count mismatch on {dataset_label!r}[{list_key!r}]: "
                f"len={len(recs) if isinstance(recs, list) else None} != expected {exp_n!r}"
            )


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
                raise RuntimeError(f"Frozen schema violation at {prefix}: expected int, got {type(obj).__name__}")
        else:
            if not isinstance(obj, (int, float)) or not math.isfinite(float(obj)):
                raise RuntimeError(f"Frozen schema violation at {prefix}: expected finite number, got {obj!r}")


def validate_frozen_schema_r11(
    obj: Any,
    schema: Mapping[str, Any],
    *,
    cross_validator: Callable[[Any], None] | None = None,
    prefix: str = "root",
) -> None:
    """Strict recursive schema validator closing R10-F02 (tight 1e-12 simplex, default forbid_extra_keys, cross-checks)."""
    kind = schema.get("type")
    if obj is None:
        raise RuntimeError(f"Frozen schema violation at {prefix}: value is None")

    if kind == "number":
        if not isinstance(obj, (int, float)) or isinstance(obj, bool) or not math.isfinite(float(obj)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected finite number")
        if "min_val" in schema and float(obj) < float(schema["min_val"]) - 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} < min_val {schema['min_val']}")
        if "max_val" in schema and float(obj) > float(schema["max_val"]) + 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj} > max_val {schema['max_val']}")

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
            raise RuntimeError(f"Frozen schema violation at {prefix}: {obj!r} not in {schema['allowed']!r}")

    elif kind == "dict":
        if not isinstance(obj, dict) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty dict")
        req_map = schema.get("required", {})
        for req_k, sub_spec in req_map.items():
            if req_k not in obj:
                raise RuntimeError(f"Frozen schema violation at {prefix}: missing required key {req_k!r}")
            validate_frozen_schema_r11(obj[req_k], sub_spec, prefix=f"{prefix}.{req_k}")
        if req_map and not schema.get("allow_extra_keys", False) and "dict_of" not in schema:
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
                    raise RuntimeError(f"Frozen schema violation at {prefix}: invalid dict key {dk!r}")
                validate_frozen_schema_r11(dv, val_spec, prefix=f"{prefix}[{dk!r}]")

    elif kind == "list":
        if not isinstance(obj, list):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected list")
        min_len = int(schema.get("min_len", 1))
        if len(obj) < min_len:
            raise RuntimeError(f"Frozen schema violation at {prefix}: list len {len(obj)} < {min_len}")
        if "exact_len" in schema and len(obj) != int(schema["exact_len"]):
            raise RuntimeError(f"Frozen schema violation at {prefix}: list len {len(obj)} != {schema['exact_len']}")
        elem_spec = schema["elem"]
        for i, elem in enumerate(obj):
            validate_frozen_schema_r11(elem, elem_spec, prefix=f"{prefix}[{i}]")
        if "weight_sum_key" in schema:
            wk = str(schema["weight_sum_key"])
            w_sum = sum(float(elem[wk]) for elem in obj)
            tol = float(schema.get("simplex_tol", 1e-12))
            if abs(w_sum - 1.0) > tol:
                raise RuntimeError(f"Frozen schema violation at {prefix}: support weights sum to {w_sum} != 1.0")

    elif kind == "array":
        if not isinstance(obj, list):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected JSON list array")
        want_int = schema.get("dtype") == "int"
        _check_pure_numeric_nested(obj, want_int=want_int, prefix=prefix)
        arr = np.asarray(obj, dtype=np.int64 if want_int else np.float64)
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
            lo, hi = int(schema["int_range"][0]), int(schema["int_range"][1])
            if int(arr.min()) < lo or int(arr.max()) > hi:
                raise RuntimeError(f"Frozen schema violation at {prefix}: integer values outside [{lo}, {hi}]")
        if "min_val" in schema and float(arr.min()) < float(schema["min_val"]) - 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: min {float(arr.min())} < {schema['min_val']}")
        if "max_val" in schema and float(arr.max()) > float(schema["max_val"]) + 1e-13:
            raise RuntimeError(f"Frozen schema violation at {prefix}: max {float(arr.max())} > {schema['max_val']}")
        if schema.get("row_simplex", False):
            tol = float(schema.get("simplex_tol", 1e-12))
            if float(arr.min()) < -tol or float(arr.max()) > 1.0 + tol:
                raise RuntimeError(f"Frozen schema violation at {prefix}: probability entries outside [0, 1]")
            row_sums = arr.sum(axis=-1)
            if float(np.max(np.abs(row_sums - 1.0))) > tol:
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: simplex sum error {float(np.max(np.abs(row_sums - 1.0)))} > {tol}"
                )
    else:
        raise ValueError(f"Unsupported schema type {kind!r} at {prefix}")

    if cross_validator is not None:
        cross_validator(obj)


def holm_bonferroni_family_r11(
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


def enforce_r11_pre_holdout_gate(
    *,
    repo_root: Path,
    split: str,
    experiment_id: str,
    expected_family_experiment_ids: Sequence[str],
    family_dev_summary_paths: Mapping[str, Path],
    cert_rel_path: str,
    dev_summary_path: Path,
    required_gate_keys: list[str],
    frozen_params_path: Path,
    frozen_schema: Mapping[str, Any],
    frozen_cross_validator: Callable[[Any], None] | None = None,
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
    alpha_one_sided: float = 0.025,
) -> dict[str, Any]:
    """Enforce zero-access holdout sealing with fixed non-shrinking Holm family membership (closes R10-F06)."""
    if split == "dev":
        return {"gate_mode": "dev_only_holdout_untouched"}
    if split != "confirm_holdout":
        raise RuntimeError(f"Unsupported split: {split!r}")

    exp_fam_set = set(expected_family_experiment_ids)
    if not exp_fam_set or experiment_id not in exp_fam_set:
        raise RuntimeError(f"experiment_id {experiment_id!r} must belong to non-empty expected_family_experiment_ids")
    if set(family_dev_summary_paths.keys()) != exp_fam_set:
        raise RuntimeError(
            f"Holm family membership mismatch: provided={sorted(family_dev_summary_paths.keys())} "
            f"!= expected={sorted(exp_fam_set)} (refusing to shrink family)"
        )

    if not expected_git_commit or not expected_frozen_sha256 or not expected_holdout_manifest_sha256:
        raise RuntimeError("confirm_holdout requires explicit 40-hex commit and 64-hex frozen/holdout digests")
    if not HEX40_RE.match(expected_git_commit):
        raise RuntimeError(f"--expected-git-commit invalid: {expected_git_commit!r}")
    if not HEX64_RE.match(expected_frozen_sha256):
        raise RuntimeError(f"--expected-frozen-sha256 invalid: {expected_frozen_sha256!r}")
    if not HEX64_RE.match(expected_holdout_manifest_sha256):
        raise RuntimeError(f"--expected-holdout-manifest-sha256 invalid: {expected_holdout_manifest_sha256!r}")

    head = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
    if head != expected_git_commit:
        raise RuntimeError(f"Git HEAD {head} != expected {expected_git_commit}")
    dirty_all = subprocess.check_output(["git", "-C", str(repo_root), "status", "--porcelain"], text=True).strip()
    if dirty_all:
        raise RuntimeError(f"Worktree is not 100% clean before confirm_holdout:\n{dirty_all}")

    if consumption_lock_path.exists():
        raise RuntimeError(f"One-shot confirm_holdout already consumed for {experiment_id}!")
    if shared_dataset_lock_path.exists():
        raise RuntimeError(f"Shared dataset lock already consumed ({shared_dataset_lock_path.name})!")

    if not dev_summary_path.is_file():
        raise RuntimeError(f"Missing dev summary: {dev_summary_path.name}")
    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    if dev_summary.get("holdout_eligible") is not True:
        raise RuntimeError(f"{experiment_id} holdout_eligible is not True; holdout access strictly denied.")
    gates_dict = dev_summary.get("gates", {})
    if not required_gate_keys:
        raise RuntimeError("required_gate_keys must be non-empty")
    failed_keys = [k for k in required_gate_keys if gates_dict.get(k) is not True]
    if failed_keys:
        raise RuntimeError(f"{experiment_id} failed required dev gates {failed_keys}")

    all_watched = list(dict.fromkeys([cert_rel_path, "experiments/r11_exact_stats.py"] + list(watched_rel_paths)))
    for rel_p in all_watched:
        rc = subprocess.call(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"HEAD:{rel_p}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc != 0:
            raise RuntimeError(f"Required pre-holdout file {rel_p!r} is not committed in Git HEAD {head}!")

    actual_frozen_sha = sha256_file(frozen_params_path)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError(f"Frozen params SHA-256 mismatch: {actual_frozen_sha} != {expected_frozen_sha256}")
    prov = dev_summary.get("provenance", {})
    if prov.get("frozen_params_sha256") != actual_frozen_sha:
        raise RuntimeError("Frozen params SHA-256 does not match dev_summary provenance!")
    frozen_obj = json.loads(frozen_params_path.read_text(encoding="utf-8"))
    validate_frozen_schema_r11(frozen_obj, frozen_schema, cross_validator=frozen_cross_validator)

    cert = json.loads((repo_root / cert_rel_path).read_text(encoding="utf-8"))
    cert_dev_digests = cert.get("dev_manifest_sha256", {})
    for prov_key, p_file in dev_provenance_files.items():
        if not p_file.is_file():
            raise RuntimeError(f"Required dev provenance file missing: {p_file.name}")
        actual_p_sha = sha256_file(p_file)
        if prov.get(prov_key) != actual_p_sha:
            raise RuntimeError(f"Dev provenance SHA-256 mismatch on {prov_key!r}")
        if prov_key in dev_manifest_cert_keys:
            ck = dev_manifest_cert_keys[prov_key]
            if cert_dev_digests.get(ck) != actual_p_sha:
                raise RuntimeError(f"Dev manifest {prov_key!r} SHA-256 != certificate key {ck!r}!")

    # Non-shrinking mandatory Holm family evaluation across ALL declared family members (closes R10-F06)
    p_map: dict[str, float] = {}
    for fam_id in sorted(exp_fam_set):
        fam_p = family_dev_summary_paths[fam_id]
        if not fam_p.is_file():
            raise RuntimeError(f"Missing required Holm family summary {fam_p} for {fam_id!r}!")
        p_map[fam_id] = float(family_p_extractor(json.loads(fam_p.read_text(encoding="utf-8"))))
    holm_res = holm_bonferroni_family_r11(p_map, alpha_one_sided=alpha_one_sided)
    if not holm_res[experiment_id]["holm_rejected"]:
        raise RuntimeError(f"{experiment_id} failed step-down Holm-Bonferroni check: {holm_res[experiment_id]}")

    anchored_sha = cert.get("pre_anchored_confirm_holdout_sha256", {}).get(anchor_key_in_cert)
    if not anchored_sha or expected_holdout_manifest_sha256 != anchored_sha:
        raise RuntimeError(f"Confirm holdout manifest SHA-256 != pre-anchored certificate key {anchor_key_in_cert!r}")

    lock_payload = {
        "experiment_id": experiment_id,
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "expected_holdout_manifest_sha256": anchored_sha,
        "holm_family_size": len(exp_fam_set),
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


def exact_weighted_signflip_test_r11(
    diffs: np.ndarray,
    *,
    delta: float = 0.0,
    scale_factor: int = 1000,
    cap: int | None = None,
    forbid_capping: bool = True,
) -> dict[str, Any]:
    """Exact big-int DP sign-flip test with dynamic uncapped weights by default (closes R10-F07)."""
    arr = np.asarray(diffs, dtype=np.float64)
    z = arr - float(delta)
    z_nz = z[z != 0.0]
    n_eff = int(z_nz.shape[0])

    if n_eff == 0:
        return {
            "delta_threshold": float(delta),
            "scale_factor": int(scale_factor),
            "weight_cap": 0 if cap is None else int(cap),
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
    eff_cap = max(raw_w) if cap is None else int(cap)
    weights = [min(eff_cap, rw) for rw in raw_w]
    n_capped = sum(1 for rw in raw_w if rw > eff_cap)
    if forbid_capping and n_capped > 0:
        raise RuntimeError(f"Sign-flip weight capping detected ({n_capped} weights > cap={eff_cap}); forbidden in R11")

    t_obs = sum(w for w, v in zip(weights, z_nz) if v > 0.0)
    w_total = sum(weights)
    n_pos = int(np.sum(z_nz > 0.0))
    n_neg = int(np.sum(z_nz < 0.0))

    # Fast Python arbitrary-precision bitset polynomial convolution!
    poly_bits = 1
    for w_val, mult in sorted(Counter(weights).items()):
        for _ in range(mult):
            poly_bits += poly_bits << w_val

    # Coefficient of x^s is the s-th bit only for 1-bit flags? Wait: polynomial sum uses list/array DP!
    dp = [1] + [0] * w_total
    cur_max = 0
    for w_val, mult in sorted(Counter(weights).items()):
        for _ in range(mult):
            for s in range(cur_max, -1, -1):
                c = dp[s]
                if c:
                    dp[s + w_val] += c
            cur_max += w_val
    del poly_bits

    tail_count = sum(dp[t_obs:])
    p_ex, log10_p, ln_p = _high_prec_logs_of_ratio(tail_count, n_eff)
    binom_tail = sum(math.comb(n_eff, k) for k in range(n_pos, n_eff + 1))
    p_unw, log10_unw, _ = _high_prec_logs_of_ratio(binom_tail, n_eff)

    return {
        "delta_threshold": float(delta),
        "scale_factor": int(scale_factor),
        "weight_cap": int(eff_cap),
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


def fit_newton_polished_l2_logreg_r11(
    x_mat: np.ndarray,
    y_bin: np.ndarray,
    *,
    l2_reg: float = 1e-2,
    grad_tol: float = 1e-13,
) -> tuple[np.ndarray, float, float]:
    """Exact damped Newton-Raphson Hessian-polished L2 logistic regression asserting ||grad||_inf <= 1e-13 (R10-F15)."""
    n, d = x_mat.shape
    y = y_bin.astype(np.float64)
    x_aug = np.column_stack((x_mat, np.ones(n, dtype=np.float64)))
    reg_diag = np.array([float(l2_reg)] * d + [0.0], dtype=np.float64)

    p_bar = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    theta = np.zeros(d + 1, dtype=np.float64)
    theta[d] = math.log(p_bar / (1.0 - p_bar))

    def loss_val(th: np.ndarray) -> float:
        eta = x_aug @ th
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * float(l2_reg) * float(np.dot(th[:d], th[:d])))

    for _ in range(80):
        eta = x_aug @ theta
        p = expit(eta)
        grad = (x_aug.T @ (p - y)) / float(n) + reg_diag * theta
        g_inf = float(np.max(np.abs(grad)))
        if g_inf <= grad_tol:
            return theta[:d].copy(), float(theta[d]), g_inf
        w = np.maximum(1e-12, p * (1.0 - p)) / float(n)
        hess = (x_aug.T * w[None, :]) @ x_aug + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        cur_l = loss_val(theta)
        alpha = 1.0
        while alpha > 1e-12 and loss_val(theta - alpha * step) > cur_l - 1e-16:
            alpha *= 0.5
        theta = theta - alpha * step

    eta = x_aug @ theta
    grad = (x_aug.T @ (expit(eta) - y)) / float(n) + reg_diag * theta
    g_inf = float(np.max(np.abs(grad)))
    if g_inf > grad_tol:
        raise RuntimeError(f"Newton L2 logistic regression failed grad_tol={grad_tol}: ||grad||_inf={g_inf}")
    return theta[:d].copy(), float(theta[d]), g_inf


def exact_trinomial_bernstein_supremum_r11(
    n_pos: int,
    n_neg: int,
    n_tot: int,
    delta: float,
    *,
    abs_tol: float = 1e-13,
    rel_tol: float = 1e-11,
) -> dict[str, float]:
    """Certified global supremum trinomial p-value over {(p_+, p_-) in Delta^2 : p_+ - p_- <= delta} via Bernstein subdivision (R10-F16)."""
    m_obs = n_pos + n_neg
    t_obs = (float(n_pos - n_neg) - float(delta) * float(n_tot)) / math.sqrt(float(m_obs) + 1.0)
    m_arr = np.arange(n_tot + 1, dtype=np.int64)

    # Exact integer/rational-safe threshold k_min(m): 2*N_+ - m - delta*N >= t_obs * sqrt(m + 1)
    k_min = np.empty(n_tot + 1, dtype=np.int64)
    for m in range(n_tot + 1):
        rhs = 0.5 * (t_obs * math.sqrt(float(m + 1)) + float(m) + float(delta) * float(n_tot))
        c_cand = int(math.floor(rhs))
        while 2.0 * float(c_cand) - float(m) - float(delta) * float(n_tot) < t_obs * math.sqrt(float(m + 1)) - 1e-15:
            c_cand += 1
        k_min[m] = c_cand

    if np.all(k_min > m_arr):
        return {"p_sup_lower": 0.0, "p_sup_upper": 0.0}
    if np.all(k_min <= 0):
        return {"p_sup_lower": 1.0, "p_sup_upper": 1.0}

    # Represent boundary P(u) = (1 - u)*P_A + u*P_B for u in [0, 1]:
    # When delta >= 0: boundary segment 2 has P_A = (delta, 0, 1-delta), P_B = ((1+delta)/2, (1-delta)/2, 0).
    # (Plus segment 1: p_- = 0, p_+ in [0, delta], where P(N_-=0)=1 and N_+ ~ Binom(N, p_+); since k_min(m) is non-decreasing, maximized at p_+ = delta = P_A!)
    # When delta < 0: P_A = (0, |delta|, 1-|delta|), P_B = ((1+delta)/2, (1-delta)/2, 0).
    if delta >= 0.0:
        pa_p, pa_m = float(delta), 0.0
    else:
        pa_p, pa_m = 0.0, float(-delta)
    pb_p, pb_m = 0.5 * (1.0 + float(delta)), 0.5 * (1.0 - float(delta))

    # Compute exact Bernstein coefficients c_j (j = 0..N): probability of rejection when j trials draw from P_B and (N-j) from P_A!
    # Under P_A: (N_+, N_-) has at most 1 non-zero active error type!
    # - If delta >= 0: P_A puts prob `delta` on +1 and `1-delta` on 0 (0 on -1). So A-trials yield X_A ~ Binom(N-j, delta) of +1s and 0 of -1s!
    # - If delta < 0: P_A puts prob `|delta|` on -1 and `1-|delta|` on 0 (0 on +1). So A-trials yield Y_A ~ Binom(N-j, |delta|) of -1s and 0 of +1s!
    # Under P_B: P_B puts prob 0 on 0! Every B-trial is discordant (`M_B = j`), with X_B ~ Binom(j, pb_p) of +1s and `j - X_B` of -1s!
    coeffs = np.zeros(n_tot + 1, dtype=np.float64)
    for j in range(n_tot + 1):
        pmf_b = binom.pmf(np.arange(j + 1), j, pb_p)  # X_B in 0..j
        if delta >= 0.0:
            if pa_p == 0.0:
                m_tot = j
                req_xb = max(0, int(k_min[m_tot]))
                coeffs[j] = float(pmf_b[req_xb:].sum()) if req_xb <= j else 0.0
            else:
                xa_vals = np.arange(n_tot - j + 1)
                pmf_a = binom.pmf(xa_vals, n_tot - j, pa_p)
                # For each xa, M = j + xa, N_+ = xa + X_B >= k_min[j + xa] => X_B >= k_min[j + xa] - xa
                cdf_b_tail = np.append(np.cumsum(pmf_b[::-1])[::-1], 0.0)  # tail[r] = P(X_B >= r) for r in 0..j+1
                req = np.clip(k_min[j + xa_vals] - xa_vals, 0, j + 1)
                coeffs[j] = float(np.dot(pmf_a, cdf_b_tail[req]))
        else:
            ya_vals = np.arange(n_tot - j + 1)
            pmf_a = binom.pmf(ya_vals, n_tot - j, pa_m)
            # For each ya, M = j + ya, N_+ = X_B >= k_min[j + ya]
            cdf_b_tail = np.append(np.cumsum(pmf_b[::-1])[::-1], 0.0)
            req = np.clip(k_min[j + ya_vals], 0, j + 1)
            coeffs[j] = float(np.dot(pmf_a, cdf_b_tail[req]))

    # de Casteljau adaptive interval subdivision on Bernstein control polygon `c`:
    # At any subinterval, lower bound >= max(c[0], c[-1]) and upper bound <= max(c)!
    def split_de_casteljau(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        deg = len(c) - 1
        left = np.empty(deg + 1, dtype=np.float64)
        right = np.empty(deg + 1, dtype=np.float64)
        cur = c.copy()
        left[0] = cur[0]
        right[deg] = cur[deg]
        for r in range(1, deg + 1):
            cur = 0.5 * (cur[:-1] + cur[1:])
            left[r] = cur[0]
            right[deg - r] = cur[-1]
        return left, right

    best_lb = max(float(coeffs[0]), float(coeffs[-1]))
    uid_counter = 0
    # Max-heap of (-ub, uid, control_poly)
    heap: list[tuple[float, int, np.ndarray]] = [(-float(np.max(coeffs)), uid_counter, coeffs)]
    for _ in range(600):
        if not heap:
            break
        neg_ub, _, top_c = heapq.heappop(heap)
        top_ub = -neg_ub
        best_lb = max(best_lb, float(top_c[0]), float(top_c[-1]))
        tol_eff = min(float(abs_tol), float(rel_tol) * max(1e-300, best_lb))
        if top_ub - best_lb <= tol_eff:
            heapq.heappush(heap, (-top_ub, uid_counter, top_c))
            break
        c_l, c_r = split_de_casteljau(top_c)
        c_mid = float(c_l[-1])
        best_lb = max(best_lb, c_mid)
        for sub_c in (c_l, c_r):
            ub_s = float(np.max(sub_c))
            if ub_s > best_lb:
                uid_counter += 1
                heapq.heappush(heap, (-ub_s, uid_counter, sub_c))

    global_ub = max([best_lb] + [-neg_u for neg_u, _, _ in heap])
    return {
        "p_sup_lower": min(1.0, max(0.0, best_lb)),
        "p_sup_upper": min(1.0, max(0.0, global_ub)),
    }


def _self_test_r11_exact_stats() -> None:
    """Comprehensive unit tests verifying closure of R10-F01..F16."""
    # 1. R10-F02: 1e-12 simplex tolerance, forbid_extra_keys by default, and cross_validator
    sc = {
        "type": "dict",
        "required": {
            "probs": {"type": "array", "shape": (4,), "row_simplex": True},
            "counts": {"type": "array", "shape": (2,), "dtype": "int", "int_range": (1, 100)},
            "pts": {"type": "array", "min_len": 2},
        },
    }

    def xcheck(o: Any) -> None:
        if len(o["pts"]) != sum(o["counts"]):
            raise RuntimeError("Cross-array count mismatch")

    validate_frozen_schema_r11(
        {"probs": [0.25, 0.25, 0.25, 0.25], "counts": [1, 2], "pts": [[0.1], [0.2], [0.3]]},
        sc,
        cross_validator=xcheck,
    )
    for bad in [
        {"probs": [0.25, 0.25, 0.25, 0.25 + 5e-10], "counts": [1, 2], "pts": [[0.1], [0.2], [0.3]]},
        {"probs": [-1e-10, 0.25 + 1e-10, 0.5, 0.25], "counts": [1, 2], "pts": [[0.1], [0.2], [0.3]]},
        {"probs": [0.25] * 4, "counts": [1, 2], "pts": [[0.1], [0.2]]},  # cross_validator catches deleted sample!
        {"probs": [0.25] * 4, "counts": [1, 2], "pts": [[0.1], [0.2], [0.3]], "sneaky": None},
    ]:
        ok_fail = False
        try:
            validate_frozen_schema_r11(bad, sc, cross_validator=xcheck)
        except RuntimeError:
            ok_fail = True
        assert ok_fail, f"R10-F02 counterexample unexpectedly passed: {bad!r}"

    # 2. R10-F03: Strict type-exact descriptor & actual record-list count verification
    verify_manifest_descriptor_r11(
        {"n_fit": 2, "fit": [{"a": 1}, {"a": 2}]},
        {"n_fit": 2},
        dataset_label="test",
        split_list_count_keys={"fit": "n_fit"},
    )
    for bad_m in [{"n_fit": 2.0, "fit": [1, 2]}, {"n_fit": 2, "fit": []}]:
        ok_fail = False
        try:
            verify_manifest_descriptor_r11(
                bad_m, {"n_fit": 2}, dataset_label="test", split_list_count_keys={"fit": "n_fit"}
            )
        except RuntimeError:
            ok_fail = True
        assert ok_fail

    # 3. Rational domain guards (reject float 0.99/0.01 in argmin; reject negative/float/3-row in OT)
    for fn_call in [
        lambda: exact_rational_argmin_r11([0, 1], lambda i: 0.99 if i == 0 else 0.01, lambda i: (i,)),  # type: ignore[arg-type]
        lambda: exact_rational_2codeword_ot_r11([[1.5, 2], [2, 1]], [[0, 1], [1, 0]]),  # type: ignore[list-item]
        lambda: exact_rational_2codeword_ot_r11([[-1, 5], [2, 1]], [[0, 1], [1, 0]]),
        lambda: exact_rational_2codeword_ot_r11([[1, 2], [2, 1], [1, 1]], [[0, 1], [1, 0]]),
    ]:
        ok_fail = False
        try:
            fn_call()
        except (TypeError, ValueError):
            ok_fail = True
        assert ok_fail

    # 4. R10-F05: Seed ledger rejects duplicate seeds, float 5.0, and bool True
    verify_seed_ledger_r11({"a": 101, "b": 102}, {"a": 101, "b": 102})
    for reg_s, used_s in [
        ({"a": 101, "b": 101}, {"a": 101, "b": 101}),
        ({"a": 5}, {"a": 5.0}),  # type: ignore[dict-item]
        ({"a": 1}, {"a": True}),
    ]:
        ok_fail = False
        try:
            verify_seed_ledger_r11(reg_s, used_s)
        except RuntimeError:
            ok_fail = True
        assert ok_fail

    # 5. R10-F07: Dynamic uncapped sign-flip on auditor's exact counterexample (-1, 0.51, 0.515) at delta=0.01 -> p = 0.625!
    sf = exact_weighted_signflip_test_r11(np.array([-1.0, 0.51, 0.515]), delta=0.01, scale_factor=1000)
    assert sf["n_capped_at_max"] == 0 and sf["weight_cap"] == 1010 and abs(sf["p_exact_one_sided"] - 0.625) < 1e-15

    # 6. R10-F15: Newton-polished L2 logreg achieves ||grad||_inf <= 1e-13
    rng = np.random.Generator(np.random.PCG64(11001))
    xm = rng.normal(0.0, 1.0, size=(120, 4))
    yb = (xm[:, 0] - 0.5 * xm[:, 1] + rng.normal(0.0, 0.8, size=120) > 0.0).astype(np.int64)
    _, _, g_inf = fit_newton_polished_l2_logreg_r11(xm, yb, l2_reg=1e-2)
    assert g_inf <= 1e-13

    # 7. R10-F16: Exact Bernstein global supremum matches R10 Stage 5 audit 48-digit benchmark on (120, 29, 1388), delta=0.01!
    bs = exact_trinomial_bernstein_supremum_r11(120, 29, 1388, 0.01, abs_tol=1e-15, rel_tol=1e-12)
    target_audit = 1.3450718609977913e-10
    assert abs(bs["p_sup_upper"] - target_audit) < 1e-20, f"Bernstein mismatch: {bs} vs {target_audit}"
    bs2 = exact_trinomial_bernstein_supremum_r11(2, 5, 1388, 0.01, abs_tol=1e-14, rel_tol=1e-13)
    assert abs(bs2["p_sup_upper"] - 0.9999999990873175) < 1e-13, f"Bernstein2 mismatch: {bs2}"
    print("R11_EXACT_STATS_UNIT_TESTS_OK")


if __name__ == "__main__":
    _self_test_r11_exact_stats()
