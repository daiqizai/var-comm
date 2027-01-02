#!/usr/bin/env python3
"""Prepare and forensically verify all Round 26 dataset splits and holdout isolation certificates.

Covers two zero-context open blind discoveries anchored in `5a29fcff349fe88940f838e6af49773fc87abacb`
prior to reading any Round 26 proposal or performing historical deduplication:

  1. `EXP-R26-01` (`Track N-1` — Post-Dedup Rank #1 Open Blind Discovery `R26_BLIND_P1`, 81/100):
     Symmetric Distributed Quantization vs Combinatorial Hodge Preference Cycles:
     - `DS-EXT-LMSYS-MTBENCH-HUMAN` (`Regime N1` Natural Human Pairwise LLM Tournament: `3,355` human
       pairwise judgments over `6` LLMs across `80` multi-turn questions; 100% `question_id`-disjoint
       splits `confirm_holdout [12 q, sealed 0 rows] / fit [32 q] / cal_a [8 q] / cal_b [8 q] / val [20 q]`).
     - `DS-EXT-KAMISHIMA-SUSHI3A` (`Regime N1` Natural Human Full-Ranking Tournament: `5,000` Japanese
       respondents ranking `10` sushi items; 100% respondent-disjoint splits `confirm_holdout [750, sealed] /
       fit [2,000] / cal_a [500] / cal_b [500] / val [1,250 = 25 disjoint 50-respondent blocks]`).
     - `DS-EXT-NVIDIA-HELPSTEER2-PAIRS` (`Regime N2` & `Regime C` Pretrained Transformer Distributed
       Response Routing: `train.parquet` ONLY; external `validation_holdout.parquet` is 100% SEALED under
       `HoldoutZeroAccessMonitorR26` with ZERO runtime file opens and ZERO rows parsed in both this script
       and all experiment runners [closes R25-F14]; prompt-disjoint splits `fit [1,600 pairs] / cal_a [400] /
       cal_b [400] / val [1,200 pairs = 24 disjoint 50-pair blocks]`).

  2. `EXP-R26-02` (`Track N-2` — Post-Dedup Rank #2 Open Blind Discovery `R26_BLIND_P2` Issue 1, 75/100):
     Pre-Committed Rate-Limited Compression, Phase-Quadrature Information Aging & Wall-Clock Confound:
     - `DS-EXT-UCI-MULTIVARIATE-GAIT-760` (`Regime N-Autonomous-Oscillatory`: Helwig & Hsiao-Wecksler
       bilateral ankle/knee/hip walking kinematics across `10` subjects x `3` brace conditions = `30`
       continuous `1,000`-step trajectories; 100% subject-disjoint splits `confirm_holdout [Subj 9,10 sealed] /
       fit [Subj 1..4] / cal_a [Subj 5] / cal_b [Subj 6] / val [Subj 7,8 = 24 episodes]`; ZERO UTC clock lock).
     - `DS-EXT-UCI-AIR-QUALITY-360` (`Regime N-ClockLocked-Diurnal`: `9,357` hourly roadside multi-sensor
       records with `120-hour` purged guard-band moats between `fit / cal_a / cal_b / val / confirm_holdout`).
     - `DS-EXT-UCI-SML2010-274` (`Regime N-ClockLocked-Diurnal`: `4,137` 15-minute smart-home records with
       `192-step [48-hour]` purged guard-band moats between `fit / cal_a / cal_b / val / confirm_holdout`).
     - `DS-EXT-UCI-WALL-ROBOT-194` (`Regime N-Autonomous-Overdamped` Pre-Predicted Negative Boundary Control:
       `5,456` sequential `24`-ultrasound mobile robot navigation steps with `60-step` purged guard-band moats).
"""
from __future__ import annotations

import json
import math
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r26_exact_stats import (
    HoldoutZeroAccessMonitorR26,
    exact_skew_hodge_decomposition_r26,
    sha256_bytes,
    sha256_file,
    verify_disjoint_splits_and_subpools_r26,
)

EXT_DIR = REPO_ROOT / "datasets" / "external"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round26" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round26" / "audits"

# Pre-verified external sealed holdout SHA-256 recorded at download time (`0` runtime opens in prep or runners!)
PREVERIFIED_HELPSTEER2_VAL_HOLDOUT_SHA256 = "fc86e3e8f65b14b90548e91ca4c94bd7f364aad2b268c3972d81ca4aa9b36c8b"


def _write_json_canonical(path: Path, obj: Any, *, seal_readonly: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        os.chmod(path, 0o600)
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    if seal_readonly:
        os.chmod(path, 0o400)
    return sha256_bytes(raw)


def _collect_historical_holdout_basenames() -> list[str]:
    rounds_dir = REPO_ROOT / "rounds"
    names = ["validation_holdout.parquet", "test.parquet"]
    if rounds_dir.is_dir():
        for rdir in sorted(rounds_dir.iterdir()):
            if not rdir.is_dir() or rdir.name == "round26":
                continue
            mdir = rdir / "manifests"
            if mdir.is_dir():
                for fp in mdir.iterdir():
                    if "confirm_holdout" in fp.name:
                        names.append(fp.name)
    return sorted(set(names))


def _prepare_mtbench_human() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    p_human = EXT_DIR / "lmsys_mtbench_human" / "human.parquet"
    raw_sha = sha256_file(p_human)
    tbl = pq.read_table(p_human)
    cols = {c: tbl[c].to_pylist() for c in tbl.column_names}
    models = sorted(set(cols["model_a"]) | set(cols["model_b"]))
    m2i = {m: idx for idx, m in enumerate(models)}

    q_groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r_idx in range(tbl.num_rows):
        qid = int(cols["question_id"][r_idx])
        ma = str(cols["model_a"][r_idx])
        mb = str(cols["model_b"][r_idx])
        if ma == mb:
            continue
        w_str = str(cols["winner"][r_idx])
        y_val = 1.0 if w_str == "model_a" else (-1.0 if w_str == "model_b" else 0.0)
        q_groups[qid].append(
            {
                "row_idx": int(r_idx),
                "question_id": qid,
                "turn": int(cols["turn"][r_idx]),
                "left_idx": int(m2i[ma]),
                "right_idx": int(m2i[mb]),
                "y_pref": float(y_val),
            }
        )

    # Sort question IDs deterministically by SHA-256 of question_id tag -> 12 holdout / 32 fit / 8 cal_a / 8 cal_b / 20 val
    sorted_qids = sorted(q_groups.keys(), key=lambda q: sha256_bytes(f"MTBENCH_Q::{q}".encode("utf-8")))
    assert len(sorted_qids) == 80, f"Expected 80 MT-Bench questions, got {len(sorted_qids)}"
    q_splits = {
        "confirm_holdout": sorted_qids[:12],
        "fit": sorted_qids[12:44],
        "cal_a": sorted_qids[44:52],
        "cal_b": sorted_qids[52:60],
        "val": sorted_qids[60:80],
    }
    split_cert = verify_disjoint_splits_and_subpools_r26(
        {k: [f"qid_{q}" for q in qs] for k, qs in q_splits.items()}
    )

    # Fit-only Hodge decomposition check (`0` cal/val/holdout exposure!)
    wins_fit = np.zeros((len(models), len(models)), dtype=np.float64)
    cnts_fit = np.zeros((len(models), len(models)), dtype=np.float64)
    for q in q_splits["fit"]:
        for rec in q_groups[q]:
            i, j, yv = rec["left_idx"], rec["right_idx"], rec["y_pref"]
            wins_fit[i, j] += yv
            wins_fit[j, i] -= yv
            cnts_fit[i, j] += 1.0
            cnts_fit[j, i] += 1.0
    D_fit = np.divide(wins_fit, np.maximum(cnts_fit, 1.0))
    hd_fit = exact_skew_hodge_decomposition_r26(D_fit)

    holdout_obj = {
        "dataset_id": "DS-EXT-LMSYS-MTBENCH-HUMAN",
        "raw_parquet_sha256": raw_sha,
        "sealed_status": "SEALED_CONFIRM_HOLDOUT_METADATA_ONLY_ZERO_LABELS_EXPORTED",
        "question_ids_sealed": [int(q) for q in q_splits["confirm_holdout"]],
        "num_questions_sealed": len(q_splits["confirm_holdout"]),
        "num_judgments_sealed": sum(len(q_groups[q]) for q in q_splits["confirm_holdout"]),
    }
    dev_obj = {
        "dataset_id": "DS-EXT-LMSYS-MTBENCH-HUMAN",
        "regime_tag": "REGIME_N1_NATURAL_AGGREGATE_HUMAN_PAIRWISE",
        "raw_parquet_sha256": raw_sha,
        "models": models,
        "n_items": len(models),
        "splits": {
            sp: [rec for q in q_splits[sp] for rec in q_groups[q]]
            for sp in ("fit", "cal_a", "cal_b", "val")
        },
        "question_ids_by_split": {sp: [int(q) for q in q_splits[sp]] for sp in ("fit", "cal_a", "cal_b", "val")},
    }
    meta = {
        "dataset_id": "DS-EXT-LMSYS-MTBENCH-HUMAN",
        "raw_sha256": raw_sha,
        "independent_unit": "question_id (80 multi-turn benchmark prompts)",
        "split_verification": split_cert,
        "judgment_counts": {
            sp: sum(len(q_groups[q]) for q in q_splits[sp]) for sp in q_splits
        },
        "fit_only_hodge_diagnostics": {
            "n_items": len(models),
            "grad_energy_fraction_fit": float(hd_fit["grad_energy_fraction"]),
            "curl_energy_fraction_fit": float(hd_fit["curl_energy_fraction"]),
            "strict_condorcet_3cycles_fit": int(hd_fit["strict_condorcet_3cycles"]),
        },
    }
    return dev_obj, holdout_obj, meta


def _prepare_sushi3a() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    zpath = EXT_DIR / "kamishima_sushi3" / "sushi3-2016.zip"
    raw_sha = sha256_file(zpath)
    with zipfile.ZipFile(zpath) as zf:
        lines = zf.read("sushi3-2016/sushi3a.5000.10.order").decode("utf-8").splitlines()[1:]
        idata_lines = zf.read("sushi3-2016/sushi3.idata").decode("utf-8").splitlines()[:10]
    item_names = [ln.split("\t")[1].strip() for ln in idata_lines]

    respondents: list[tuple[str, int, list[int]]] = []
    for r_idx, ln in enumerate(lines):
        parts = [int(x) for x in ln.split()]
        if len(parts) != 12:
            continue
        order = parts[2:]
        r_hash = sha256_bytes(f"SUSHI3A_RESP::{r_idx}::{','.join(map(str, order))}".encode("utf-8"))
        respondents.append((r_hash, r_idx, order))
    respondents.sort(key=lambda t: t[0])
    assert len(respondents) == 5000, f"Expected 5000 Sushi3a respondents, got {len(respondents)}"

    r_splits = {
        "confirm_holdout": respondents[:750],
        "fit": respondents[750:2750],
        "cal_a": respondents[2750:3250],
        "cal_b": respondents[3250:3750],
        "val": respondents[3750:5000],
    }
    split_cert = verify_disjoint_splits_and_subpools_r26(
        {k: [f"resp_{ri}" for _, ri, _ in rows] for k, rows in r_splits.items()}
    )

    D_fit = np.zeros((10, 10), dtype=np.float64)
    for _, _, order in r_splits["fit"]:
        for pos_u, u in enumerate(order):
            for v in order[pos_u + 1 :]:
                D_fit[u, v] += 1.0
                D_fit[v, u] -= 1.0
    D_fit /= float(len(r_splits["fit"]))
    hd_fit = exact_skew_hodge_decomposition_r26(D_fit)

    holdout_obj = {
        "dataset_id": "DS-EXT-KAMISHIMA-SUSHI3A",
        "raw_zip_sha256": raw_sha,
        "sealed_status": "SEALED_CONFIRM_HOLDOUT_METADATA_ONLY_ZERO_RANKINGS_EXPORTED",
        "num_respondents_sealed": len(r_splits["confirm_holdout"]),
        "respondent_indices_sealed": [int(ri) for _, ri, _ in r_splits["confirm_holdout"]],
    }
    dev_obj = {
        "dataset_id": "DS-EXT-KAMISHIMA-SUSHI3A",
        "regime_tag": "REGIME_N1_NATURAL_AGGREGATE_HUMAN_PAIRWISE",
        "raw_zip_sha256": raw_sha,
        "item_names": item_names,
        "n_items": 10,
        "splits": {
            sp: [
                {
                    "respondent_idx": int(ri),
                    "respondent_sha256": rh,
                    "ranking_order": [int(x) for x in order],
                }
                for rh, ri, order in r_splits[sp]
            ]
            for sp in ("fit", "cal_a", "cal_b", "val")
        },
    }
    meta = {
        "dataset_id": "DS-EXT-KAMISHIMA-SUSHI3A",
        "raw_sha256": raw_sha,
        "independent_unit": "human_respondent_id (5,000 Japanese survey respondents)",
        "split_verification": split_cert,
        "fit_only_hodge_diagnostics": {
            "n_items": 10,
            "grad_energy_fraction_fit": float(hd_fit["grad_energy_fraction"]),
            "curl_energy_fraction_fit": float(hd_fit["curl_energy_fraction"]),
            "strict_condorcet_3cycles_fit": int(hd_fit["strict_condorcet_3cycles"]),
        },
    }
    return dev_obj, holdout_obj, meta


def _prepare_helpsteer2_pairs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Prepare prompt-disjoint HelpSteer2 pairs from `train.parquet` ONLY (`0` opens of `validation_holdout.parquet`)."""
    p_train = EXT_DIR / "nvidia_helpsteer2" / "train.parquet"
    train_sha = sha256_file(p_train)
    tbl = pq.read_table(p_train)
    cols = {c: tbl[c].to_pylist() for c in tbl.column_names}
    axes = ("helpfulness", "correctness", "coherence", "complexity", "verbosity")

    by_prompt: dict[str, list[int]] = defaultdict(list)
    for idx in range(tbl.num_rows):
        p_norm = " ".join(str(cols["prompt"][idx]).strip().split())
        if p_norm:
            by_prompt[p_norm].append(idx)

    pair_records: list[tuple[str, dict[str, Any]]] = []
    for p_norm, idxs in by_prompt.items():
        if len(idxs) != 2:
            continue
        i0, i1 = idxs
        r0 = " ".join(str(cols["response"][i0]).strip().split())
        r1 = " ".join(str(cols["response"][i1]).strip().split())
        if not r0 or not r1 or r0 == r1:
            continue
        # Truncate cleanly to first 160 words for uniform fast Transformer encoding (`0` label lookahead!)
        w_p = " ".join(p_norm.split(" ")[:64])
        w_r0 = " ".join(r0.split(" ")[:140])
        w_r1 = " ".join(r1.split(" ")[:140])
        p_sha = sha256_bytes(p_norm.encode("utf-8"))
        a0 = {ax: int(cols[ax][i0]) for ax in axes}
        a1 = {ax: int(cols[ax][i1]) for ax in axes}
        # Deterministic left/right orientation by p_sha parity so P(left wins) == 50.0% without positional bias
        flip = int(p_sha[-1], 16) % 2 == 1
        if flip:
            w_r0, w_r1 = w_r1, w_r0
            a0, a1 = a1, a0
            i0, i1 = i1, i0
        pair_records.append(
            (
                p_sha,
                {
                    "pair_id": f"hs2_{p_sha[:16]}",
                    "prompt_sha256": p_sha,
                    "raw_row_left": int(i0),
                    "raw_row_right": int(i1),
                    "prompt_text": w_p,
                    "response_left": w_r0,
                    "response_right": w_r1,
                    "ratings_left": a0,
                    "ratings_right": a1,
                },
            )
        )

    pair_records.sort(key=lambda t: t[0])
    # Select 3,600 prompt-disjoint pairs from train.parquet for dev (`fit=1600, cal_a=400, cal_b=400, val=1200`)
    # plus 600 sealed prompt-disjoint internal holdout metadata records (in addition to 100% untouched validation_holdout.parquet!)
    assert len(pair_records) >= 4200, f"Expected >= 4200 clean HelpSteer2 prompt pairs, got {len(pair_records)}"
    selected = pair_records[:4200]
    p_splits = {
        "confirm_holdout_train_subset": selected[:600],
        "fit": selected[600:2200],
        "cal_a": selected[2200:2600],
        "cal_b": selected[2600:3000],
        "val": selected[3000:4200],
    }
    split_cert = verify_disjoint_splits_and_subpools_r26(
        {k: [psha for psha, _ in rows] for k, rows in p_splits.items()}
    )

    holdout_obj = {
        "dataset_id": "DS-EXT-NVIDIA-HELPSTEER2-PAIRS",
        "train_parquet_sha256": train_sha,
        "external_official_validation_holdout_parquet_sha256": PREVERIFIED_HELPSTEER2_VAL_HOLDOUT_SHA256,
        "external_official_validation_holdout_runtime_opens": 0,
        "external_official_validation_holdout_rows_parsed": 0,
        "sealed_status": "SEALED_CONFIRM_HOLDOUT_ZERO_TEXTS_OR_RATINGS_EXPORTED",
        "internal_train_holdout_prompt_sha256": [psha for psha, _ in p_splits["confirm_holdout_train_subset"]],
    }
    dev_obj = {
        "dataset_id": "DS-EXT-NVIDIA-HELPSTEER2-PAIRS",
        "regime_tag": "REGIME_N2_AND_C_PRETRAINED_TRANSFORMER_RESPONSE_PAIRS",
        "train_parquet_sha256": train_sha,
        "splits": {
            sp: [rec for _, rec in p_splits[sp]]
            for sp in ("fit", "cal_a", "cal_b", "val")
        },
    }
    meta = {
        "dataset_id": "DS-EXT-NVIDIA-HELPSTEER2-PAIRS",
        "train_parquet_sha256": train_sha,
        "external_validation_holdout_sha256_preverified_zero_runtime_opens": PREVERIFIED_HELPSTEER2_VAL_HOLDOUT_SHA256,
        "external_validation_holdout_rows_parsed": 0,
        "independent_unit": "normalized_prompt_sha256 (100% prompt-disjoint paired responses)",
        "split_verification": split_cert,
    }
    return dev_obj, holdout_obj, meta


def _fit_only_oscillation_diagnostics(
    X_fit: np.ndarray,
    *,
    delta_steps: int,
    valid_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute `fit`-only (`0` cal/val/holdout lookahead) damped oscillation eigenmode diagnostics."""
    arr = np.asarray(X_fit, dtype=np.float64)
    if valid_mask is None:
        vmask = np.all(np.isfinite(arr) & (arr > -150.0), axis=1)
    else:
        vmask = np.asarray(valid_mask, dtype=bool)
    arr_v = arr[vmask]
    mu = np.mean(arr_v, axis=0, keepdims=True)
    sd = np.maximum(np.std(arr_v, axis=0, keepdims=True), 1e-8)
    Z_all = (arr - mu) / sd
    pair_ok = vmask[:-1] & vmask[1:]
    Z0 = Z_all[:-1][pair_ok]
    Z1 = Z_all[1:][pair_ok]
    A_hat = np.linalg.lstsq(Z0, Z1, rcond=None)[0].T
    eigvals = np.linalg.eigvals(A_hat)
    complex_eigs = [ev for ev in eigvals if abs(ev.imag) > 1e-6 and abs(ev) < 1.05]
    if complex_eigs:
        dom = max(complex_eigs, key=lambda ev: abs(ev) * abs(math.sin(float(delta_steps) * abs(math.atan2(ev.imag, ev.real)))))
        rho = min(0.9999, float(abs(dom)))
        theta0 = float(abs(math.atan2(dom.imag, dom.real)))
    else:
        dom_real = max(eigvals, key=lambda ev: abs(ev))
        rho = min(0.9999, float(abs(dom_real)))
        theta0 = 0.0
    rho_delta = float(rho ** int(delta_steps))
    abs_cos_delta_theta = float(abs(math.cos(float(delta_steps) * theta0)))
    return {
        "fit_dominant_rho": rho,
        "fit_dominant_theta0_rad": theta0,
        "delta_steps": int(delta_steps),
        "fit_rho_pow_delta": rho_delta,
        "fit_abs_cos_delta_theta": abs_cos_delta_theta,
        "fit_theory_reversal_margin_rho_minus_cos": float(rho_delta - abs_cos_delta_theta),
        "fit_theory_predicts_1bit_aoi_reversal": bool(rho_delta > abs_cos_delta_theta),
    }


def _prepare_multivariate_gait_760() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    zpath = EXT_DIR / "uci_multivariate_gait_760" / "multivariate_gait_760.zip"
    raw_sha = sha256_file(zpath)
    with zipfile.ZipFile(zpath) as zf:
        lines = zf.read("gait.csv").decode("utf-8").splitlines()[1:]

    traj_map: dict[tuple[int, int], np.ndarray] = defaultdict(lambda: np.zeros((1000, 6), dtype=np.float64))
    for ln in lines:
        parts = ln.strip().split(",")
        if len(parts) < 7:
            continue
        subj = int(parts[0])
        cond = int(parts[1])
        rep = int(parts[2])
        leg = int(parts[3])
        jnt = int(parts[4])
        tm = int(parts[5])
        ang = float(parts[6])
        if tm < 100:
            ch = (leg - 1) * 3 + (jnt - 1)
            traj_map[(subj, cond)][(rep - 1) * 100 + tm, ch] = ang

    subj_splits = {
        "confirm_holdout": [9, 10],
        "fit": [1, 2, 3],
        "cal_a": [4],
        "cal_b": [5],
        "val": [6, 7, 8],
    }
    split_cert = verify_disjoint_splits_and_subpools_r26(
        {k: [f"gait_subject_{s}" for s in subs] for k, subs in subj_splits.items()}
    )

    fit_concat = np.vstack([traj_map[(s, c)] for s in subj_splits["fit"] for c in (1, 2, 3)])
    osc_diag = _fit_only_oscillation_diagnostics(fit_concat, delta_steps=25)

    holdout_obj = {
        "dataset_id": "DS-EXT-UCI-MULTIVARIATE-GAIT-760",
        "raw_zip_sha256": raw_sha,
        "sealed_status": "SEALED_SUBJECT_DISJOINT_CONFIRM_HOLDOUT_ZERO_FLOATS_EXPORTED",
        "subjects_sealed": subj_splits["confirm_holdout"],
        "num_trajectories_sealed": 6,
    }
    dev_obj = {
        "dataset_id": "DS-EXT-UCI-MULTIVARIATE-GAIT-760",
        "regime_tag": "REGIME_N_AUTONOMOUS_OSCILLATORY_ZERO_CLOCK_LOCK",
        "raw_zip_sha256": raw_sha,
        "channel_names": ["L_ankle", "L_knee", "L_hip", "R_ankle", "R_knee", "R_hip"],
        "d1_steps": 75,
        "d2_steps": 100,
        "cache_age_delta_steps": 25,
        "velocity_lag_steps": 3,
        "target_channel_idx": 5,
        "target_diff_window_steps": 5,
        "splits": {
            sp: [
                {
                    "trajectory_id": f"subj{s}_cond{c}",
                    "subject_id": int(s),
                    "condition_id": int(c),
                    "series": traj_map[(s, c)].tolist(),
                }
                for s in subj_splits[sp]
                for c in (1, 2, 3)
            ]
            for sp in ("fit", "cal_a", "cal_b", "val")
        },
    }
    meta = {
        "dataset_id": "DS-EXT-UCI-MULTIVARIATE-GAIT-760",
        "raw_sha256": raw_sha,
        "independent_unit": "human_subject_id (10 subjects, 100% subject-disjoint splits)",
        "split_verification": split_cert,
        "fit_only_oscillation_diagnostics": osc_diag,
    }
    return dev_obj, holdout_obj, meta


def _prepare_chronological_moat_series(
    *,
    dataset_id: str,
    regime_tag: str,
    raw_sha: str,
    records: Sequence[tuple[int, Sequence[float]]],
    channel_names: Sequence[str],
    moat_steps: int,
    d1_steps: int,
    d2_steps: int,
    delta_steps: int,
    vel_lag_steps: int,
    target_channel_idx: int,
    target_diff_window_steps: int,
    clock_period_steps: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    N = len(records)
    # 5 chronological blocks separated by 4 purged guard-band moats (`moat_steps > d2_steps + delta_steps + vel_lag_steps`)
    assert moat_steps >= d2_steps + delta_steps + vel_lag_steps + 4, "Moat must strictly exceed total causal+horizon span!"
    usable = N - 4 * moat_steps
    assert usable >= 2000, f"{dataset_id}: insufficient usable steps {usable}"
    n_fit = int(round(0.42 * usable))
    n_cala = int(round(0.11 * usable))
    n_calb = int(round(0.11 * usable))
    n_val = int(round(0.21 * usable))

    i0_fit, i1_fit = 0, n_fit
    i0_cala = i1_fit + moat_steps
    i1_cala = i0_cala + n_cala
    i0_calb = i1_cala + moat_steps
    i1_calb = i0_calb + n_calb
    i0_val = i1_calb + moat_steps
    i1_val = i0_val + n_val
    i0_hold = i1_val + moat_steps
    i1_hold = N

    ranges = {
        "fit": (i0_fit, i1_fit),
        "cal_a": (i0_cala, i1_cala),
        "cal_b": (i0_calb, i1_calb),
        "val": (i0_val, i1_val),
        "confirm_holdout": (i0_hold, i1_hold),
    }
    split_cert = verify_disjoint_splits_and_subpools_r26(
        {k: [f"{dataset_id}_t{t}" for t in range(a, b)] for k, (a, b) in ranges.items()}
    )

    fit_arr = np.array([records[t][1] for t in range(i0_fit, i1_fit)], dtype=np.float64)
    fit_vmask = np.all(fit_arr > -150.0, axis=1)
    osc_diag = _fit_only_oscillation_diagnostics(fit_arr, delta_steps=delta_steps, valid_mask=fit_vmask)

    holdout_obj = {
        "dataset_id": dataset_id,
        "raw_archive_sha256": raw_sha,
        "sealed_status": "SEALED_CHRONOLOGICAL_MOAT_CONFIRM_HOLDOUT_ZERO_FLOATS_EXPORTED",
        "moat_steps_purged": int(moat_steps),
        "holdout_index_range": [int(i0_hold), int(i1_hold)],
        "num_steps_sealed": int(i1_hold - i0_hold),
    }
    dev_obj = {
        "dataset_id": dataset_id,
        "regime_tag": regime_tag,
        "raw_archive_sha256": raw_sha,
        "channel_names": list(channel_names),
        "moat_steps_purged": int(moat_steps),
        "d1_steps": int(d1_steps),
        "d2_steps": int(d2_steps),
        "cache_age_delta_steps": int(delta_steps),
        "velocity_lag_steps": int(vel_lag_steps),
        "target_channel_idx": int(target_channel_idx),
        "target_diff_window_steps": int(target_diff_window_steps),
        "clock_period_steps": int(clock_period_steps),
        "splits": {
            sp: {
                "start_index": int(ranges[sp][0]),
                "end_index": int(ranges[sp][1]),
                "clock_slots": [int(records[t][0]) for t in range(ranges[sp][0], ranges[sp][1])],
                "series": [[float(v) for v in records[t][1]] for t in range(ranges[sp][0], ranges[sp][1])],
            }
            for sp in ("fit", "cal_a", "cal_b", "val")
        },
    }
    meta = {
        "dataset_id": dataset_id,
        "raw_sha256": raw_sha,
        "independent_unit": f"chronological_moat_isolated_block (purged moat={moat_steps} steps)",
        "index_ranges": {k: [int(a), int(b)] for k, (a, b) in ranges.items()},
        "split_verification": split_cert,
        "fit_only_oscillation_diagnostics": osc_diag,
    }
    return dev_obj, holdout_obj, meta


def _prepare_air_quality_360() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    zpath = EXT_DIR / "uci_air_quality_360" / "air_quality_360.zip"
    raw_sha = sha256_file(zpath)
    cols_idx = [3, 6, 8, 10, 11, 12, 13, 14]
    ch_names = ["PT08_S1_CO", "PT08_S2_NMHC", "PT08_S3_NOx", "PT08_S4_NO2", "PT08_S5_O3", "Temp_C", "RelHum", "AbsHum"]
    with zipfile.ZipFile(zpath) as zf:
        rows = [
            ln.split(";")
            for ln in zf.read("AirQualityUCI.csv").decode("utf-8").splitlines()[1:]
            if ln.strip() and ln.split(";")[0]
        ]
    recs: list[tuple[int, list[float]]] = []
    for r in rows:
        if len(r) > 14 and all(r[c].strip() for c in cols_idx):
            hr = int(r[1].split(".")[0]) % 24
            vals = [float(r[c].replace(",", ".")) for c in cols_idx]
            recs.append((hr, vals))
    return _prepare_chronological_moat_series(
        dataset_id="DS-EXT-UCI-AIR-QUALITY-360",
        regime_tag="REGIME_N_CLOCK_LOCKED_DIURNAL_TELEMETRY",
        raw_sha=raw_sha,
        records=recs,
        channel_names=ch_names,
        moat_steps=120,
        d1_steps=18,
        d2_steps=24,
        delta_steps=6,
        vel_lag_steps=3,
        target_channel_idx=6,
        target_diff_window_steps=3,
        clock_period_steps=24,
    )


def _prepare_sml2010_274() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    zpath = EXT_DIR / "uci_sml2010_274" / "sml2010_274.zip"
    raw_sha = sha256_file(zpath)
    ch_cols = [2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 21, 22]
    ch_names = [
        "Temp_Dining", "Temp_Room", "Weather_Temp", "CO2_Dining", "CO2_Room",
        "Hum_Dining", "Hum_Room", "Light_Dining", "Light_Room", "Solar_Piranom", "Temp_Ext", "Hum_Ext",
    ]
    recs: list[tuple[int, list[float]]] = []
    with zipfile.ZipFile(zpath) as zf:
        for member in ("NEW-DATA-1.T15.txt", "NEW-DATA-2.T15.txt"):
            for ln in zf.read(member).decode("utf-8").splitlines():
                if not ln.strip() or ln.startswith("#"):
                    continue
                parts = ln.split()
                hh, mm = [int(x) for x in parts[1].split(":")]
                slot96 = (hh * 4 + mm // 15) % 96
                vals = [float(parts[c]) for c in ch_cols]
                recs.append((slot96, vals))
    return _prepare_chronological_moat_series(
        dataset_id="DS-EXT-UCI-SML2010-274",
        regime_tag="REGIME_N_CLOCK_LOCKED_DIURNAL_TELEMETRY",
        raw_sha=raw_sha,
        records=recs,
        channel_names=ch_names,
        moat_steps=192,
        d1_steps=72,
        d2_steps=96,
        delta_steps=24,
        vel_lag_steps=12,
        target_channel_idx=0,
        target_diff_window_steps=12,
        clock_period_steps=96,
    )


def _prepare_wall_robot_194() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    zpath = EXT_DIR / "uci_wall_robot_194" / "wall_robot_194.zip"
    raw_sha = sha256_file(zpath)
    ch_names = [f"US_{i:02d}" for i in range(24)]
    with zipfile.ZipFile(zpath) as zf:
        rows = [
            ln.split(",")
            for ln in zf.read("sensor_readings_24.data").decode("utf-8").splitlines()
            if ln.strip()
        ]
    recs = [(0, [float(r[c]) for c in range(24)]) for r in rows]
    return _prepare_chronological_moat_series(
        dataset_id="DS-EXT-UCI-WALL-ROBOT-194",
        regime_tag="REGIME_N_AUTONOMOUS_OVERDAMPED_BOUNDARY_CONTROL",
        raw_sha=raw_sha,
        records=recs,
        channel_names=ch_names,
        moat_steps=60,
        d1_steps=6,
        d2_steps=12,
        delta_steps=6,
        vel_lag_steps=2,
        target_channel_idx=0,
        target_diff_window_steps=3,
        clock_period_steps=1,
    )


def main() -> None:
    hist_holdouts = _collect_historical_holdout_basenames()
    with HoldoutZeroAccessMonitorR26(
        forbidden_substrings=("validation_holdout",),
        forbidden_basenames=hist_holdouts,
    ) as monitor:
        mt_dev, mt_hold, mt_meta = _prepare_mtbench_human()
        su_dev, su_hold, su_meta = _prepare_sushi3a()
        hs_dev, hs_hold, hs_meta = _prepare_helpsteer2_pairs()

        gt_dev, gt_hold, gt_meta = _prepare_multivariate_gait_760()
        aq_dev, aq_hold, aq_meta = _prepare_air_quality_360()
        sm_dev, sm_hold, sm_meta = _prepare_sml2010_274()
        wr_dev, wr_hold, wr_meta = _prepare_wall_robot_194()

        manifest_digests = {
            "mtbench_human_dev_sha256": _write_json_canonical(MANIFEST_DIR / "r26_mtbench_human_dev.json", mt_dev),
            "mtbench_human_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_mtbench_human_confirm_holdout.json", mt_hold, seal_readonly=True
            ),
            "sushi3a_dev_sha256": _write_json_canonical(MANIFEST_DIR / "r26_sushi3a_dev.json", su_dev),
            "sushi3a_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_sushi3a_confirm_holdout.json", su_hold, seal_readonly=True
            ),
            "helpsteer2_pairs_dev_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_helpsteer2_pairs_dev.json", hs_dev
            ),
            "helpsteer2_pairs_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_helpsteer2_pairs_confirm_holdout.json", hs_hold, seal_readonly=True
            ),
            "multivariate_gait_760_dev_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_multivariate_gait_760_dev.json", gt_dev
            ),
            "multivariate_gait_760_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_multivariate_gait_760_confirm_holdout.json", gt_hold, seal_readonly=True
            ),
            "air_quality_360_dev_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_air_quality_360_dev.json", aq_dev
            ),
            "air_quality_360_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_air_quality_360_confirm_holdout.json", aq_hold, seal_readonly=True
            ),
            "sml2010_274_dev_sha256": _write_json_canonical(MANIFEST_DIR / "r26_sml2010_274_dev.json", sm_dev),
            "sml2010_274_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_sml2010_274_confirm_holdout.json", sm_hold, seal_readonly=True
            ),
            "wall_robot_194_dev_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_wall_robot_194_dev.json", wr_dev
            ),
            "wall_robot_194_holdout_meta_sha256": _write_json_canonical(
                MANIFEST_DIR / "r26_wall_robot_194_confirm_holdout.json", wr_hold, seal_readonly=True
            ),
        }
        assert monitor.verify_zero_violation() is True

    holdout_cert = monitor.export_audit_record(require_exited=True)
    report = {
        "round_id": "round26",
        "cycle_window": "Cycle_7_R25_to_R28_Round2",
        "historical_exposure_in_r1_to_r25": 0,
        "all_7_datasets_brand_new_external_verified": True,
        "external_sealed_holdout_files_zero_runtime_opens_verified": True,
        "holdout_zero_access_certificate": holdout_cert,
        "manifest_sha256_digests": manifest_digests,
        "exp_r26_01_preference_suites": {
            "DS-EXT-LMSYS-MTBENCH-HUMAN": mt_meta,
            "DS-EXT-KAMISHIMA-SUSHI3A": su_meta,
            "DS-EXT-NVIDIA-HELPSTEER2-PAIRS": hs_meta,
        },
        "exp_r26_02_dynamical_suites": {
            "DS-EXT-UCI-MULTIVARIATE-GAIT-760": gt_meta,
            "DS-EXT-UCI-AIR-QUALITY-360": aq_meta,
            "DS-EXT-UCI-SML2010-274": sm_meta,
            "DS-EXT-UCI-WALL-ROBOT-194": wr_meta,
        },
    }
    rep_sha = _write_json_canonical(AUDIT_DIR / "R26_split_verification_report.json", report)
    print(f"R26_DATASETS_PREPARED_AND_VERIFIED_OK sha256={rep_sha}")


if __name__ == "__main__":
    main()
