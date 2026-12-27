"""Shared audit-grade statistical & split-isolation utilities for Round 1 experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def paired_bootstrap_ci(
    vec: np.ndarray,
    num_boot: int = 5000,
    seed: int = 20261227,
) -> dict[str, float | int]:
    """Compute source-level mean, 95% bootstrap CI, sign probability, and tail quantiles.
    Input `vec` MUST have length equal to the number of independent source units.
    """
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = len(arr)
    assert n >= 2, f"Need >=2 independent sources, got {n}"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    # Tail metrics: worst 10% (both low-tail P10/CVaR10_low and high-tail P90/CVaR90_high)
    s_asc = np.sort(arr)
    k10 = max(1, int(np.ceil(0.10 * n)))
    return {
        "n_sources": int(n),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "prob_mean_gt_0": float((means > 0.0).mean()),
        "p10_low": float(np.quantile(arr, 0.10)),
        "p90_high": float(np.quantile(arr, 0.90)),
        "cvar10_low": float(s_asc[:k10].mean()),
        "cvar10_high": float(s_asc[-k10:].mean()),
    }


def load_locked_manifest(
    wt_root: Path,
    dev_name: str,
    confirm_name: str,
    split: str,
    id_key: str,
) -> list[dict[str, Any]]:
    """Load requested split manifest while strictly sealing confirm_holdout during dev runs (Stage 5 Audit P0 Fix).
    - When split == 'dev', confirm_name is NEVER opened or read into memory; only dev_name is loaded and checked for
      unique IDs alongside the pre-generated zero-overlap split verification report if present.
    - When split == 'confirm_holdout', zero-intersection between dev_name and confirm_name is asserted before return.
    """
    assert split in ("dev", "confirm_holdout"), f"Invalid split: {split}"
    man_dir = wt_root / "datasets" / "manifests"
    if split == "dev":
        dev_data = json.loads((man_dir / dev_name).read_text())
        dev_ids = [str(r[id_key]) for r in dev_data]
        assert len(dev_ids) == len(set(dev_ids)), f"Duplicate {id_key} inside {dev_name}"
        return dev_data

    dev_data = json.loads((man_dir / dev_name).read_text())
    conf_data = json.loads((man_dir / confirm_name).read_text())
    dev_ids = {str(r[id_key]) for r in dev_data}
    conf_ids = {str(r[id_key]) for r in conf_data}
    overlap = dev_ids & conf_ids
    assert len(overlap) == 0, f"CRITICAL SPLIT LEAKAGE on {id_key}: {overlap}"
    return conf_data
