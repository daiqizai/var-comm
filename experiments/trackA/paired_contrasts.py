"""Post-hoc paired interactions and cross-condition contrasts for the manuscript."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from verify_trackA import BASES, FILES, grid, verify, verify_cell

ROOT = Path(__file__).resolve().parents[2] / "results"
METRICS = ("psnr", "ms_ssim", "lpips_alex", "dinov2_cos")


@lru_cache(None)
def _audit_study_once(study):
    verify(study)
    return json.loads((ROOT / FILES[study]).read_text())


def _validate_complete_table(result, study, table):
    prefix = table.removesuffix("cells")
    macro_key = prefix + "macro"
    if macro_key not in result or not result[macro_key]:
        raise ValueError(f"Incomplete checkpoint for {study}/{table}: missing {macro_key}")
    table_name = prefix.rstrip("_")
    expected = grid(study, table_name)
    observed = {
        (
            r["dataset"],
            r["channel"],
            r["snr"],
            r["receiver"],
            r["m_ant"],
            r["csi_nmse_db"],
            r.get("seed", 0),
        )
        for r in result[table]
    }
    if len(result[table]) != len(expected) or observed != expected:
        raise ValueError(
            f"Incomplete grid for {study}/{table}: observed {len(observed)} of {len(expected)}"
        )


def paired(study, table, field, coefficients, where=None):
    """Average within each image, apply the signed contrast, then bootstrap images."""
    result = _audit_study_once(study)
    _validate_complete_table(result, study, table)
    expected_filtered = {
        k for k in grid(study, table.removesuffix("cells").rstrip("_"))
    }
    groups = {}
    seen_rows = 0
    for row in result[table]:
        level = row[field]
        if level not in coefficients or (where and not where(row)):
            continue
        seen_rows += 1
        table_name = table.removesuffix("cells").rstrip("_")
        expected_methods, expected_targets = BASES[table_name]
        full_x, full_keys = verify_cell(row, expected_methods, expected_targets[0])
        if "values_sha256" in row:
            digest = hashlib.sha256(np.ascontiguousarray(full_x).tobytes()).hexdigest()
            if digest != row["values_sha256"]:
                raise ValueError(f"Cache digest mismatch in {row['tag']}")
        if full_keys[:4] != list(METRICS):
            raise ValueError(f"Unexpected metrics in {row['tag']}")
        x = full_x[:, :, :4]
        methods = expected_methods
        contrast = sum(w * x[:, methods.index(m)] for m, w in coefficients[level].items())
        keep = ("channel", "snr", "receiver", "m_ant", "seed", "csi_nmse_db")
        key = tuple(row.get(k) for k in keep if k != field)
        cells = groups.setdefault(row["dataset"], {}).setdefault(level, {})
        if key in cells:
            raise ValueError(f"Duplicate condition key {key} in {row['tag']}")
        cells[key] = contrast
    expected_datasets = {k[0] for k in expected_filtered}
    if set(groups) != expected_datasets or seen_rows == 0:
        raise ValueError(f"Filtered contrast missing datasets: {set(groups)} vs {expected_datasets}")
    draws, means = [], []
    for j, dataset in enumerate(sorted(groups)):
        levels = groups[dataset]
        if levels.keys() != coefficients.keys():
            raise ValueError(f"Missing contrast levels for {dataset}")
        keys = next(iter(levels.values())).keys()
        if not all(level.keys() == keys for level in levels.values()):
            raise ValueError(f"Unpaired condition keys across levels for {dataset}")
        y = np.mean([sum(level[k] for level in levels.values()) for k in keys], axis=0)
        ids = np.random.default_rng(180+j).integers(len(y), size=(2000, len(y)))
        draws.append(y[ids].mean(1))
        means.append(y.mean(0))
    ci = np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0)
    return np.vstack([np.mean(means, axis=0), ci]).T


def interaction(eq, nat, unshrunk, shrunk):
    return {unshrunk: {eq: 1, nat: -1}, shrunk: {eq: -1, nat: 1}}


if __name__ == "__main__":
    print(METRICS, "rows and [mean, lower, upper] columns")
    sd = interaction("Beta_0.00_EqCal", "Beta_1.00_Nat", "DDIM_S4", "Wiener")
    vq = interaction("JointKLT128_Beta0.00_EqCal", "JointKLT128_Nat",
                     "MSVQ_Unshrunk", "MSVQ_Wiener")
    print("A1 receiver interaction", paired("a1", "sweep_4step_cells", "receiver", sd))
    print("A3 shrinkage interaction", paired("a3", "cells", "receiver", vq))
    csi = {-10: {"OrthoRoute_EqCal": 1}, "perfect": {"OrthoRoute_EqCal": -1}}
    print("A2 CSI contrast", paired("a2", "csi_cells", "csi_nmse_db", csi,
                                    lambda r: r["receiver"] == "DDIM_S4"))
    steps = {"DDIM_S2": {"Beta_0.00_EqCal": 1}, "DDIM_S12": {"MMSE_Waterfill_Cal": -1}}
    print("A1 joint policy and depth contrast",
          paired("a1", "sweep_steps_cells", "receiver", steps))
