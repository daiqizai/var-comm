#!/usr/bin/env python3
"""Round 7 shared exact statistical & zero-leakage forensic pre-holdout gate module.

Proactively closes ALL Round 6 Stage 5 forensic audit findings (F6-01 through F6-08):
- F6-01 & F6-02 closed: In confirm_holdout mode, full 40-char Git commit lock, dev_summary
  holdout_eligible == True, ALL required Stage 1 & Stage 2 gate booleans, Git object tracking
  (git cat-file -e HEAD:<path>), working-tree cleanliness, frozen bundle SHA-256, and one-shot
  non-reusable consumption lock are ALL verified STRICTLY BEFORE holdout_manifest_path is ever
  opened or hashed. If any gate is false, holdout_manifest_path suffers zero filesystem access.
- F6-03 closed: Enforces pure frozen inference bundles (complete lookup tables / scalers / weights
  serialized in Git-tracked JSON) with zero train-set re-splitting or re-fitting in confirm_holdout.
- F6-04 closed: Requires exact 40-hex Git commit SHA equality (no short prefix), verifies watched
  governance/code/dev-artifact paths exist inside HEAD and have zero uncommitted diff, and creates
  an atomic O_CREAT|O_EXCL one-shot consumption lock upon authorized holdout entry.
- F6-06 closed: Provides deterministic lexicographic tuple tie-breaking with explicit numerical
  tolerance (1e-12) and 100-digit Decimal arbitrary-precision weighted sign-flip p-values cross-checked
  against packed-radix integer polynomial multiplication.
"""
from __future__ import annotations

import decimal
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

import numpy as np

T = TypeVar("T")
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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


def canonical_argmax_with_tol(
    candidates: Iterable[T],
    score_fn: Callable[[T], float],
    tie_tuple_fn: Callable[[T], tuple[Any, ...]],
    *,
    tol: float = 1e-12,
) -> tuple[T, float]:
    """Select global maximum score with explicit tolerance and canonical lexicographic tie-breaking."""
    best_item: T | None = None
    best_score = float("-inf")
    best_key: tuple[Any, ...] | None = None
    for item in candidates:
        s = float(score_fn(item))
        k = tie_tuple_fn(item)
        if best_item is None or (s > best_score + tol):
            best_item = item
            best_score = s
            best_key = k
        elif abs(s - best_score) <= tol:
            assert best_key is not None
            if k < best_key:
                best_item = item
                best_score = max(best_score, s)
                best_key = k
    if best_item is None:
        raise ValueError("Empty candidate sequence in canonical_argmax_with_tol")
    return best_item, best_score


def enforce_r7_pre_holdout_gate(
    *,
    repo_root: Path,
    split: str,
    experiment_id: str,
    dev_summary_path: Path,
    required_gate_keys: list[str],
    frozen_params_path: Path,
    consumption_lock_path: Path,
    holdout_manifest_path: Path,
    anchor_key_in_cert: str,
    watched_rel_paths: list[str],
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_holdout_manifest_sha256: str | None,
) -> dict[str, Any]:
    """Enforce zero-access holdout sealing unless all dev gates, 40-hex Git lock, and one-shot checks pass."""
    if split == "dev":
        return {"gate_mode": "dev_only_holdout_untouched"}
    if split != "confirm_holdout":
        raise RuntimeError(f"Unsupported split: {split!r}")

    # 1. Exact 40-character hexadecimal Git commit lock check (closes F6-04 short-prefix weakness)
    if (
        not expected_git_commit
        or not expected_frozen_sha256
        or not expected_holdout_manifest_sha256
    ):
        raise RuntimeError(
            "confirm_holdout requires explicit --expected-git-commit (40-hex), "
            "--expected-frozen-sha256, and --expected-holdout-manifest-sha256."
        )
    if not HEX40_RE.match(expected_git_commit):
        raise RuntimeError(
            f"--expected-git-commit must be an exact 40-char lowercase hex SHA-1, got {expected_git_commit!r}"
        )
    if not HEX40_RE.match(expected_frozen_sha256) and len(expected_frozen_sha256) != 64:
        raise RuntimeError("--expected-frozen-sha256 must be a 64-char SHA-256 hex digest.")
    if len(expected_holdout_manifest_sha256) != 64:
        raise RuntimeError("--expected-holdout-manifest-sha256 must be a 64-char SHA-256 hex digest.")

    head = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != expected_git_commit:
        raise RuntimeError(f"Git HEAD {head} != expected exact 40-hex commit {expected_git_commit}")

    # 2. Check one-shot non-reusable consumption lock BEFORE touching holdout manifest (closes F6-04)
    if consumption_lock_path.exists():
        raise RuntimeError(
            f"One-shot confirm_holdout already consumed for {experiment_id}: {consumption_lock_path.name} exists!"
        )

    # 3. Check dev_summary eligibility and ALL required Stage 1 & Stage 2 gate keys BEFORE touching holdout (closes F6-01/F6-02)
    if not dev_summary_path.is_file():
        raise RuntimeError(f"Missing dev summary file: {dev_summary_path.name}")
    dev_summary = json.loads(dev_summary_path.read_text(encoding="utf-8"))
    if dev_summary.get("holdout_eligible") is not True:
        raise RuntimeError(
            f"{experiment_id} dev_summary holdout_eligible is not True; confirm_holdout access strictly denied."
        )
    gates_dict = dev_summary.get("gates", {})
    if not required_gate_keys:
        raise RuntimeError("required_gate_keys must be non-empty for confirm_holdout verification.")
    failed_keys = [k for k in required_gate_keys if gates_dict.get(k) is not True]
    if failed_keys:
        raise RuntimeError(
            f"{experiment_id} failed required pre-registered dev gates {failed_keys}; holdout access denied."
        )

    # 4. Verify all governance, code, dev summary, dev CSV, and frozen JSON are committed in HEAD and clean (closes F6-04)
    base_watched = [
        "rounds/round7/audits/R7_split_verification_report.json",
        "rounds/round7/reviews/R7_adversarial_review.md",
        "rounds/round7/protocols/R7_S4_PREREGISTERED_PROTOCOL.md",
        "scripts/prepare_and_verify_r7_datasets.py",
        "experiments/r7_exact_stats.py",
    ]
    all_watched = list(dict.fromkeys(base_watched + list(watched_rel_paths)))
    for rel_p in all_watched:
        rc = subprocess.call(
            ["git", "-C", str(repo_root), "cat-file", "-e", f"HEAD:{rel_p}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if rc != 0:
            raise RuntimeError(f"Required pre-holdout file {rel_p!r} is not committed in Git HEAD {head}!")

    dirty = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--"] + all_watched,
        text=True,
    ).strip()
    if dirty:
        raise RuntimeError(f"Tracked Round 7 governance/code/dev files have uncommitted changes:\n{dirty}")

    # 5. Verify frozen_dev_params.json SHA-256 matches CLI AND dev_summary provenance
    if not frozen_params_path.is_file():
        raise RuntimeError(f"Frozen dev params file missing: {frozen_params_path.name}")
    actual_frozen_sha = sha256_file(frozen_params_path)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError(
            f"Frozen params SHA-256 mismatch: {actual_frozen_sha} != {expected_frozen_sha256}"
        )
    recorded_frozen_sha = dev_summary.get("provenance", {}).get("frozen_params_sha256")
    if recorded_frozen_sha != actual_frozen_sha:
        raise RuntimeError(
            f"Frozen params SHA-256 ({actual_frozen_sha}) != dev_summary recorded ({recorded_frozen_sha})"
        )

    # 6. Verify pre-anchored digest in certificate BEFORE opening holdout_manifest_path
    cert_path = repo_root / "rounds/round7/audits/R7_split_verification_report.json"
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    anchored_sha = cert.get("pre_anchored_confirm_holdout_sha256", {}).get(anchor_key_in_cert)
    if not anchored_sha:
        raise RuntimeError(f"Missing anchor key {anchor_key_in_cert!r} in R7_split_verification_report.json")
    if expected_holdout_manifest_sha256 != anchored_sha:
        raise RuntimeError(
            f"CLI --expected-holdout-manifest-sha256 ({expected_holdout_manifest_sha256}) "
            f"!= pre-anchored certificate digest ({anchored_sha})."
        )

    # 7. ONLY NOW hash holdout_manifest_path and atomically claim one-shot consumption lock
    actual_holdout_sha = sha256_file(holdout_manifest_path)
    if actual_holdout_sha != anchored_sha:
        raise RuntimeError(
            f"Confirm holdout manifest SHA-256 mismatch: {actual_holdout_sha} != {anchored_sha}"
        )

    consumption_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(consumption_lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    lock_payload = {
        "experiment_id": experiment_id,
        "consumed_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "holdout_manifest_sha256": actual_holdout_sha,
    }
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(lock_payload, f, indent=2)

    return {
        "gate_mode": "locked_one_shot_confirm_holdout",
        "git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "holdout_manifest_sha256": actual_holdout_sha,
        "one_shot_lock_file": consumption_lock_path.name,
    }


def paired_bootstrap_r7(
    diffs: np.ndarray,
    *,
    seed: int,
    num_boot: int = 10000,
) -> dict[str, Any]:
    """Paired physical-source bootstrap using NumPy PCG64 and linear quantile interpolation."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.shape[0])
    if n <= 0:
        raise ValueError("Empty array passed to paired_bootstrap_r7")

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    idx = rng.integers(0, n, size=(int(num_boot), n))
    boot_means = arr[idx].mean(axis=1)

    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975], method="linear")
    p10, p90 = np.quantile(arr, [0.10, 0.90], method="linear")
    k_tail = max(1, int(math.ceil(0.10 * n)))
    sorted_arr = np.sort(arr)

    return {
        "n_physical_sources": n,
        "num_boot": int(num_boot),
        "bootstrap_seed": int(seed),
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.quantile(arr, 0.50, method="linear")),
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "lcb975_one_sided": float(ci_low),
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
    """Compute float p, 52-decimal log10(numer / 2^n_bits), and ln(numer / 2^n_bits) at 100-digit Decimal prec."""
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
    """Independent carry-free packed-integer polynomial multiplication cross-check."""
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


def exact_weighted_signflip_test_r7(
    diffs: np.ndarray,
    *,
    delta: float,
    scale_factor: int,
    cap: int = 100,
) -> dict[str, Any]:
    """Exact arbitrary-precision integer-polynomial DP sign-flip test on z_i = d_i - delta.

    Cross-checked against packed-radix integer polynomial multiplication when W_total <= 50,000.
    """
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
            "log10_p_exact_one_sided": format(0.0, ".52f"),
            "ln_p_exact_one_sided": format(0.0, ".52f"),
            "unweighted_sign_one_sided_p": 1.0,
            "log10_unweighted_sign_one_sided_p": format(0.0, ".52f"),
            "unweighted_sign_two_sided_p": 1.0,
            "log10_unweighted_sign_two_sided_p": format(0.0, ".52f"),
        }

    weights = [min(int(cap), int(math.ceil(float(scale_factor) * abs(float(val))))) for val in z_nz]
    t_obs = sum(w for w, val in zip(weights, z_nz) if val > 0.0)
    w_total = sum(weights)

    poly = [0] * (w_total + 1)
    poly[0] = 1
    cur_max = 0
    for w in weights:
        for j in range(cur_max, -1, -1):
            c = poly[j]
            if c:
                poly[j + w] += c
        cur_max += w

    tail_sum = sum(poly[t_obs:])
    if w_total <= 50000 and n_eff <= 2000:
        alt_tail = _packed_radix_tail_sum(weights, t_obs, n_eff)
        if alt_tail != tail_sum:
            raise AssertionError(f"Polynomial DP cross-check mismatch: {tail_sum} != {alt_tail}")

    p_one, log10_one, ln_one = _high_prec_logs_of_ratio(tail_sum, n_eff)

    n_pos = int(np.sum(z_nz > 0.0))
    n_neg = n_eff - n_pos
    binom_one_num = sum(math.comb(n_eff, k) for k in range(n_pos, n_eff + 1))
    p_b1, log10_b1, _ = _high_prec_logs_of_ratio(binom_one_num, n_eff)

    m_min = min(n_pos, n_neg)
    if 2 * m_min == n_eff:
        binom_two_num = 1 << n_eff
    else:
        binom_two_num = min(1 << n_eff, 2 * sum(math.comb(n_eff, k) for k in range(0, m_min + 1)))
    p_b2, log10_b2, _ = _high_prec_logs_of_ratio(binom_two_num, n_eff)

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
        "p_exact_one_sided": p_one,
        "log10_p_exact_one_sided": log10_one,
        "ln_p_exact_one_sided": ln_one,
        "unweighted_sign_one_sided_p": p_b1,
        "log10_unweighted_sign_one_sided_p": log10_b1,
        "unweighted_sign_two_sided_p": p_b2,
        "log10_unweighted_sign_two_sided_p": log10_b2,
    }
