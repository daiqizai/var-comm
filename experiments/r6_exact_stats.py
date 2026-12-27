#!/usr/bin/env python3
"""Round 6 shared exact statistical & forensic pre-holdout gate module.

Implements Section III of rounds/round6/reviews/R6_adversarial_review.md with 100% zero deviation:
1. Non-strippable RuntimeError pre-holdout gate verifying git cleanliness across protocol, split
   certificate, data preparation script, experiment script, dev summary, and git-tracked frozen JSON,
   plus mandatory equality between --expected-holdout-manifest-sha256 and the pre-anchored digest in
   rounds/round6/audits/R6_split_verification_report.json (closing Round 5 Stage 5 findings 2.2-2.3).
2. PCG64 paired/cluster bootstrap (B = 10,000) with linear quantile interpolation.
3. Exact arbitrary-precision integer polynomial dynamic-programming weighted sign-flip test on
   z_i = d_i - delta with 60-digit Decimal log10_p and ln_p (never underflowing to 0.0), paired
   with exact unweighted binomial sign test.
"""
from __future__ import annotations

import decimal
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def enforce_r6_pre_holdout_gate(
    *,
    repo_root: Path,
    split: str,
    holdout_manifest_path: Path,
    anchor_key_in_cert: str,
    watched_rel_paths: list[str],
    frozen_params_path: Path,
    expected_git_commit: str | None,
    expected_frozen_sha256: str | None,
    expected_holdout_manifest_sha256: str | None,
) -> dict[str, Any]:
    """Enforce zero-leakage dev isolation and strict pre-locked one-shot holdout authorization."""
    if split == "dev":
        return {"gate_mode": "dev_only_holdout_untouched"}
    if split != "confirm_holdout":
        raise RuntimeError(f"Unsupported split: {split!r}")

    if not expected_git_commit or not expected_frozen_sha256 or not expected_holdout_manifest_sha256:
        raise RuntimeError(
            "confirm_holdout requires explicit --expected-git-commit, "
            "--expected-frozen-sha256, and --expected-holdout-manifest-sha256."
        )

    cert_path = repo_root / "rounds/round6/audits/R6_split_verification_report.json"
    if not cert_path.is_file():
        raise RuntimeError("Missing rounds/round6/audits/R6_split_verification_report.json")
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    anchored_sha = cert.get("pre_anchored_confirm_holdout_sha256", {}).get(anchor_key_in_cert)
    if not anchored_sha:
        raise RuntimeError(f"Missing anchor key {anchor_key_in_cert!r} in R6_split_verification_report.json")
    if expected_holdout_manifest_sha256 != anchored_sha:
        raise RuntimeError(
            f"CLI --expected-holdout-manifest-sha256 ({expected_holdout_manifest_sha256}) "
            f"does not match pre-anchored certificate digest ({anchored_sha})."
        )

    head = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if not head.startswith(expected_git_commit):
        raise RuntimeError(f"Git HEAD {head} does not match expected lock {expected_git_commit}")

    base_watched = [
        "rounds/round6/audits/R6_split_verification_report.json",
        "rounds/round6/experiments/R6_S4_PREREGISTERED_PROTOCOL.md",
        "scripts/prepare_and_verify_r6_datasets.py",
        "experiments/r6_exact_stats.py",
    ] + list(watched_rel_paths)
    dirty = subprocess.check_output(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--"] + base_watched,
        text=True,
    ).strip()
    if dirty:
        raise RuntimeError(f"Tracked Round 6 governance/code files have uncommitted changes:\n{dirty}")

    if not frozen_params_path.is_file():
        raise RuntimeError(f"Frozen dev params file missing: {frozen_params_path.name}")
    actual_frozen_sha = sha256_file(frozen_params_path)
    if actual_frozen_sha != expected_frozen_sha256:
        raise RuntimeError(
            f"Frozen params SHA-256 mismatch: {actual_frozen_sha} != {expected_frozen_sha256}"
        )

    actual_holdout_sha = sha256_file(holdout_manifest_path)
    if actual_holdout_sha != anchored_sha:
        raise RuntimeError(
            f"Confirm holdout manifest SHA-256 mismatch: {actual_holdout_sha} != {anchored_sha}"
        )

    return {
        "gate_mode": "locked_one_shot_confirm_holdout",
        "git_head": head,
        "frozen_params_sha256": actual_frozen_sha,
        "holdout_manifest_sha256": actual_holdout_sha,
    }


def paired_bootstrap_r6(
    diffs: np.ndarray,
    *,
    seed: int,
    num_boot: int = 10000,
) -> dict[str, Any]:
    """Paired physical-source bootstrap using NumPy PCG64 and linear quantile interpolation."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.shape[0])
    if n <= 0:
        raise ValueError("Empty array passed to paired_bootstrap_r6")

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
    """Compute float p, 60-digit log10(numer / 2^n_bits), and ln(numer / 2^n_bits) with zero underflow."""
    if numer_int <= 0:
        raise ValueError("numer_int must be >= 1 for finite log probability")
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        d_num = decimal.Decimal(numer_int)
        d_two = decimal.Decimal(2)
        ln_p = d_num.ln() - decimal.Decimal(n_bits) * d_two.ln()
        log10_p = d_num.log10() - decimal.Decimal(n_bits) * d_two.log10()
        ln_str = format(ln_p, ".52f")
        log10_str = format(log10_p, ".52f")
        p_float = float(d_num / (d_two ** n_bits)) if n_bits <= 1000 else float(decimal.Decimal(10) ** log10_p)
    return p_float, log10_str, ln_str


def exact_weighted_signflip_test_r6(
    diffs: np.ndarray,
    *,
    delta: float,
    scale_factor: int,
    cap: int = 100,
) -> dict[str, Any]:
    """Exact arbitrary-precision integer-polynomial DP sign-flip test on z_i = d_i - delta.

    Per Section III.5 of R6_adversarial_review.md:
      z_i = d_i - delta; drop z_i == 0.0
      w_i = min(cap, ceil(scale_factor * |z_i|))
      T_obs = sum_{z_i > 0} w_i
      P(t) = prod_{i=1}^{n'} (1 + t^{w_i})
      p_exact_one_sided = (sum_{j >= T_obs} [t^j] P(t)) / 2^{n'}
    Also computes exact one-sided and two-sided unweighted binomial sign tests on z_i.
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

    # Exact integer polynomial DP: poly[j] = coefficient of t^j in prod (1 + t^{w_i})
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
    p_one, log10_one, ln_one = _high_prec_logs_of_ratio(tail_sum, n_eff)

    # Exact unweighted binomial sign test on z_nz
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
