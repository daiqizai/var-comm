#!/usr/bin/env python3
"""Round 9 shared exact statistical, lossless CSV & zero-leakage forensic gate module.

Proactively closes ALL Round 8 Stage 5 forensic audit findings (R8-F01..F08 and §3.1-3.6):
1. Strict 40-hex Git SHA (`HEX40_RE`, `\\Z` end-anchor) and strict 64-hex SHA-256 (`HEX64_RE`, `\\Z`).
2. Full-worktree `git status --porcelain` cleanliness check (zero untracked or modified files anywhere).
3. Deep recursive schema & shape validation (`validate_frozen_schema_r9`) of `frozen_dev_params.json`
   plus dual cross-verification of `dev_manifests` against BOTH `summary_dev.json["provenance"]` AND
   `R9_split_verification_report.json["dev_manifest_sha256"]` BEFORE any holdout lock or read (closes R8-F04 & §3.4).
4. Dual atomic `O_CREAT | O_EXCL` locks: dataset-level shared holdout lock AND experiment-level lock claimed
   STRICTLY BEFORE `holdout_manifest_path` is ever opened or hashed, plus optional joint Holm-Bonferroni
   family gate verification across sibling experiments sharing a dataset (closes §3.2 & R8-F08).
5. Lossless IEEE-754 float64 CSV serialization (`repr(float(v))`) guaranteeing `0 ULP` round-trip identity.
6. Unified protocol-level paired comparison helper `protocol_level_paired_diffs_r9` shared identically by
   `dev` and `confirm_holdout`.
7. Explicit separation of training optimization certificate bounds vs validation frozen empirical delta vs
   validation statistical bootstrap CI (`build_separated_uncertainty_ledger_r9`, closes R8-F05).
8. Exact Subgroup & Mixture-CVaR_{0.90} LP safety audit (`subgroup_and_mixture_cvar_safety_audit_r9`) that
   evaluates shuffled/negative controls in `per_protocol_metrics` while STRICTLY EXCLUDING negative controls
   from the real-mechanism adaptive mixture pool (closes R8-F06).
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


def write_lossless_csv_r9(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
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


def canonical_argmin_with_tol(
    candidates: Iterable[T],
    risk_fn: Callable[[T], float],
    tie_tuple_fn: Callable[[T], tuple[Any, ...]],
    *,
    tol: float = 1e-12,
) -> tuple[T, float]:
    """Select global minimum risk with explicit tolerance and canonical lexicographic tie-breaking."""
    best_item: T | None = None
    best_risk = float("inf")
    best_key: tuple[Any, ...] | None = None
    for item in candidates:
        r = float(risk_fn(item))
        k = tie_tuple_fn(item)
        if best_item is None or (r < best_risk - tol):
            best_item = item
            best_risk = r
            best_key = k
        elif abs(r - best_risk) <= tol:
            assert best_key is not None
            if k < best_key:
                best_item = item
                best_risk = min(best_risk, r)
                best_key = k
    if best_item is None:
        raise ValueError("Empty candidate sequence in canonical_argmin_with_tol")
    return best_item, best_risk


def protocol_level_paired_diffs_r9(
    competitor_risks_by_name: Mapping[str, np.ndarray],
    proposed_risk: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Unified protocol-level estimator min_{m}(Mean(R_m)) - Mean(R_prop) for both dev and confirm_holdout."""
    if not competitor_risks_by_name:
        raise ValueError("competitor_risks_by_name must be non-empty")
    prop = np.asarray(proposed_risk, dtype=np.float64)
    n = int(prop.shape[0])
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (n,) or float(w.sum()) <= 0.0:
            raise ValueError("Invalid weights passed to protocol_level_paired_diffs_r9")
    w_norm = w / float(w.sum())

    means_by_comp: dict[str, float] = {}
    for name, arr in competitor_risks_by_name.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != (n,):
            raise ValueError(f"Competitor {name!r} shape {a.shape} != {(n,)}")
        means_by_comp[name] = float(np.sum(w_norm * a))

    best_comp_name, best_comp_mean = canonical_argmin_with_tol(
        sorted(means_by_comp.keys()),
        lambda nm: means_by_comp[nm],
        lambda nm: (nm,),
        tol=tol,
    )
    prop_mean = float(np.sum(w_norm * prop))
    paired_diffs = np.asarray(competitor_risks_by_name[best_comp_name], dtype=np.float64) - prop
    paired_mean = float(np.sum(w_norm * paired_diffs))
    return {
        "best_competitor_name": best_comp_name,
        "competitor_means": means_by_comp,
        "best_competitor_mean": best_comp_mean,
        "proposed_mean": prop_mean,
        "protocol_delta_mean": paired_mean,
        "paired_diffs": paired_diffs,
    }


def build_separated_uncertainty_ledger_r9(
    *,
    train_best_static_risk_bounds: tuple[float, float],
    train_proposed_risk_bounds: tuple[float, float],
    val_frozen_delta_mean: float,
    val_bootstrap_ci95: tuple[float, float],
    scale_to_pp: bool = True,
) -> dict[str, Any]:
    """Strictly separate training optimization certificate bounds from frozen validation delta & statistical CI (R8-F05)."""
    ls, us = float(train_best_static_risk_bounds[0]), float(train_best_static_risk_bounds[1])
    la, ua = float(train_proposed_risk_bounds[0]), float(train_proposed_risk_bounds[1])
    if ls > us + 1e-12 or la > ua + 1e-12:
        raise ValueError(f"Invalid risk bounds: static={(ls, us)}, proposed={(la, ua)}")
    mult = 100.0 if scale_to_pp else 1.0
    return {
        "unit": "pp" if scale_to_pp else "raw",
        "train_optimization_certified_delta_bounds": [float((ls - ua) * mult), float((us - la) * mult)],
        "train_best_static_certified_gap": float((us - ls) * mult),
        "train_proposed_certified_gap": float((ua - la) * mult),
        "val_frozen_policy_empirical_delta": float(val_frozen_delta_mean * mult),
        "val_statistical_bootstrap_ci95": [float(val_bootstrap_ci95[0] * mult), float(val_bootstrap_ci95[1] * mult)],
    }


def holm_bonferroni_family_r9(
    p_values_by_exp: Mapping[str, float],
    *,
    alpha_one_sided: float = 0.025,
) -> dict[str, dict[str, Any]]:
    """True joint sorted step-down Holm-Bonferroni evaluation across a shared-dataset experiment family (R8-F08)."""
    if not p_values_by_exp:
        raise ValueError("p_values_by_exp must be non-empty")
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


def validate_frozen_schema_r9(obj: Any, schema: Mapping[str, Any], *, prefix: str = "root") -> None:
    """Recursively validate non-null types, required nested keys, non-empty lists/dicts, and array shapes (R8-F04)."""
    kind = schema.get("type")
    if obj is None:
        raise RuntimeError(f"Frozen schema violation at {prefix}: value is None")
    if kind == "number":
        if not isinstance(obj, (int, float)) or isinstance(obj, bool) or not math.isfinite(float(obj)):
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected finite number, got {type(obj).__name__}")
    elif kind == "string":
        if not isinstance(obj, str) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty string")
    elif kind == "dict":
        if not isinstance(obj, dict) or not obj:
            raise RuntimeError(f"Frozen schema violation at {prefix}: expected non-empty dict")
        for req_k, sub_spec in schema.get("required", {}).items():
            if req_k not in obj:
                raise RuntimeError(f"Frozen schema violation at {prefix}: missing required key {req_k!r}")
            validate_frozen_schema_r9(obj[req_k], sub_spec, prefix=f"{prefix}.{req_k}")
    elif kind == "array":
        arr = np.asarray(obj)
        expected_shape = schema.get("shape")
        min_len = schema.get("min_len", 1)
        if expected_shape is not None:
            if tuple(arr.shape) != tuple(expected_shape):
                raise RuntimeError(
                    f"Frozen schema violation at {prefix}: expected shape {tuple(expected_shape)}, got {tuple(arr.shape)}"
                )
        elif arr.ndim < 1 or arr.shape[0] < int(min_len):
            raise RuntimeError(f"Frozen schema violation at {prefix}: array length < {min_len}")
        if arr.dtype.kind in ("f", "i", "u") and not np.all(np.isfinite(arr.astype(np.float64))):
            raise RuntimeError(f"Frozen schema violation at {prefix}: non-finite numeric entry in array")
    else:
        raise ValueError(f"Unsupported schema type {kind!r} at {prefix}")


def enforce_r9_pre_holdout_gate(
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
    shared_dataset_lock_path: Path | None,
    holdout_manifest_path: Path,
    anchor_key_in_cert: str,
    watched_rel_paths: list[str],
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_holdout_manifest_sha256: str | None,
    family_peer_dev_summaries: Mapping[str, Path] | None = None,
    family_p_extractor: Callable[[Mapping[str, Any]], float] | None = None,
) -> dict[str, Any]:
    """Enforce zero-access holdout sealing with deep schema check, dual locks, and joint Holm verification."""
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
    if shared_dataset_lock_path is not None and shared_dataset_lock_path.exists():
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

    all_watched = list(dict.fromkeys([cert_rel_path, "experiments/r9_exact_stats.py"] + list(watched_rel_paths)))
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
    validate_frozen_schema_r9(frozen_obj, frozen_schema)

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

    if family_peer_dev_summaries and family_p_extractor is not None:
        p_map: dict[str, float] = {experiment_id: float(family_p_extractor(dev_summary))}
        for peer_id, peer_path in family_peer_dev_summaries.items():
            if not peer_path.is_file():
                raise RuntimeError(f"Missing sibling family summary {peer_path.name} for joint Holm check!")
            p_map[peer_id] = float(family_p_extractor(json.loads(peer_path.read_text(encoding="utf-8"))))
        holm_res = holm_bonferroni_family_r9(p_map)
        if not holm_res[experiment_id]["holm_rejected"]:
            raise RuntimeError(f"{experiment_id} failed joint step-down Holm-Bonferroni check: {holm_res[experiment_id]}")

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
    }
    if shared_dataset_lock_path is not None:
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
        "one_shot_lock_file": consumption_lock_path.name,
        "shared_dataset_lock_file": shared_dataset_lock_path.name if shared_dataset_lock_path else None,
    }


def paired_bootstrap_r9(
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
        raise ValueError("Empty array passed to paired_bootstrap_r9")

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
            raise ValueError("Invalid weights in paired_bootstrap_r9")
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


def _packed_radix_tail_sum(weights: list[int], t_obs: int, n_eff: int) -> int:
    shift = n_eff + 1
    mask = (1 << shift) - 1
    packed = 1
    for w in weights:
        packed += packed << (w * shift)
    w_total = sum(weights)
    tail = 0
    for j in range(t_obs, w_total + 1):
        tail += (packed >> (j * shift)) & mask
    return tail


def exact_weighted_signflip_test_r9(
    diffs: np.ndarray,
    *,
    delta: float = 0.0,
    scale_factor: int = 1000,
    cap: int = 100,
) -> dict[str, Any]:
    """Exact arbitrary-precision integer-polynomial DP sign-flip test on z_i = d_i - delta."""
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
            "T_obs": 0,
            "W_total": 0,
            "p_exact_one_sided": 1.0,
            "log10_p_exact_one_sided": "0.0000000000000000000000000000000000000000000000000000",
            "ln_p_exact_one_sided": "0.0000000000000000000000000000000000000000000000000000",
            "unweighted_sign_one_sided_p": 1.0,
            "log10_unweighted_sign_one_sided_p": "0.0000000000000000000000000000000000000000000000000000",
            "packed_radix_crosscheck_passed": True,
        }

    weights = [min(int(cap), max(1, int(math.ceil(abs(float(v)) * int(scale_factor))))) for v in z_nz]
    t_obs = sum(w for w, v in zip(weights, z_nz) if v > 0.0)
    w_total = sum(weights)
    n_pos = int(np.sum(z_nz > 0.0))
    n_neg = int(np.sum(z_nz < 0.0))

    dp = [1] + [0] * w_total
    cur_max = 0
    for w in weights:
        for s in range(cur_max, -1, -1):
            c = dp[s]
            if c:
                dp[s + w] += c
        cur_max += w

    tail_count = sum(dp[t_obs:])
    crosscheck_ok = False
    if w_total <= 100000:
        tail_packed = _packed_radix_tail_sum(weights, t_obs, n_eff)
        if tail_packed != tail_count:
            raise AssertionError(f"Sign-flip DP mismatch vs packed radix: {tail_count} != {tail_packed}")
        crosscheck_ok = True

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
        "T_obs": int(t_obs),
        "W_total": int(w_total),
        "p_exact_one_sided": p_ex,
        "log10_p_exact_one_sided": log10_p,
        "ln_p_exact_one_sided": ln_p,
        "unweighted_sign_one_sided_p": p_unw,
        "log10_unweighted_sign_one_sided_p": log10_unw,
        "packed_radix_crosscheck_passed": crosscheck_ok,
    }


def exact_cvar_upper_r9(losses: np.ndarray, *, alpha_tail: float = 0.10) -> float:
    """Exact upper-tail CVaR_{1-alpha}(L) = min_t [t + (1/alpha) * E[(L - t)_+]] over all breakpoints."""
    arr = np.asarray(losses, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("exact_cvar_upper_r9 expects a non-empty 1D array")
    inv_a = 1.0 / float(alpha_tail)
    ts = np.unique(arr)
    excess = np.maximum(0.0, arr[None, :] - ts[:, None]).mean(axis=1)
    vals = ts + inv_a * excess
    return float(vals.min())


def subgroup_and_mixture_cvar_safety_audit_r9(
    *,
    static_protocols: Mapping[str, np.ndarray],
    real_adaptive_protocols: Mapping[str, np.ndarray],
    negative_control_protocols: Mapping[str, np.ndarray] | None = None,
    is_minority: np.ndarray,
    proposed_name: str,
    reference_static_name: str,
    alpha_tail: float = 0.10,
) -> dict[str, Any]:
    """Exact Subgroup & Mixture-CVaR_{0.90} LP safety audit excluding shuffled negative controls from LP pool (R8-F06)."""
    from scipy.optimize import linprog

    min_mask = np.asarray(is_minority, dtype=bool)
    maj_mask = ~min_mask
    n = int(min_mask.shape[0])
    if n == 0 or not np.any(min_mask) or not np.any(maj_mask):
        raise ValueError("Both majority and minority subgroups must be non-empty for subgroup safety audit")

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
            "overall_risk": float(arr.mean()),
            "majority_risk": float(arr[maj_mask].mean()),
            "minority_risk": float(arr[min_mask].mean()),
            "cvar90_risk": exact_cvar_upper_r9(arr, alpha_tail=alpha_tail),
        }

    ref_m = per_proto[reference_static_name]
    prop_m = per_proto[proposed_name]
    b_M = ref_m["majority_risk"]
    b_m = ref_m["minority_risk"]
    b_C = ref_m["cvar90_risk"]

    def solve_safe_mixture(pool_names: list[str], *, req_maj: bool, req_min: bool, req_cvar: bool) -> dict[str, Any]:
        k_cnt = len(pool_names)
        mats = np.vstack([all_reported[nm] for nm in pool_names])
        r_vec = mats.mean(axis=1)
        r_M_vec = mats[:, maj_mask].mean(axis=1)
        r_m_vec = mats[:, min_mask].mean(axis=1)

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
            cvar_row = inv_a * np.maximum(0.0, mats - float(t_val)).mean(axis=1)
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
            "weights": {nm: float(best_w[i]) for i, nm in enumerate(pool_names) if w_sol_ok(best_w, i)},
            "exact_breakpoints": exact_bp,
        }

    def w_sol_ok(arr_w: np.ndarray, idx: int) -> bool:
        return bool(arr_w[idx] > 1e-9)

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
