#!/usr/bin/env python3
r"""R020-EXP1 (Step 1 Mandatory Read-Only Forensic Re-Audit):
Recomputes and machine-certifies all published `R001-EXP1` and `R004-EXP1` ledgers
STRICTLY from already-published Git repository artifacts (`rounds/R001/...` and `rounds/R004/...`),
WITHOUT opening any retired, raw, or sealed dataset (`.mat`, `.npz`, `.jsonl`, or `$LOCAL`).

Certifies five core forensic items requested for Instance B Round 1 (`R020`):
  1. Three-regime structural & informational separation:
     (a) Experimenter-constructed 2-candidate matched-posterior grid (`Lambda(Y) = L* + S`);
     (b) Fixed-observation orthogonal prior intervention (`Fixed Y`, varying `S: 0 -> 3.6` on identical `Y`);
     (c) Natural forward-link 16-slot frame deployment (`256` uses, `256` energy, `10-class Top-1` vs `2-choice Binary`).
  2. `B1` source image counts, disjoint matched pair counts, unused manifest images, and repeated
     synthetic observations per pair and per image across `R001-EXP1` (`train/cal/dev_eval/holdout`)
     and `R004-EXP1` (`cal/dev_eval/holdout_svhn_confirm/mnist_ood`).
  3. `B4` semantic audit of `"rare"` (`X = +1`, meaning assigned to the context-disfavored slot `plus`
     with weight `sigmoid(-S) <= 0.5`, including `S = 0` neutral `0.50` and class-balanced `0..9` digit bins!)
     vs genuine natural low-frequency digit classes.
  4. Exact integer & floating-point verification of the fading + burst-erasure (`C1`) and AWGN (`C0`)
     deployment slot ledgers across BOTH `holdout_svhn_confirm` (`+67` conflict positions, `-342` normal
     positions, net `-275` positions!) and `dev_eval` (`+72` conflict positions, `-339` normal positions,
     net `-267` positions), with `E_max < 1e-15` exact integer denominator consistency.
  5. Exact two-factor root-cause decomposition of why `2-choice` (`Binary %`) and `10-class` (`Top-1 %`)
     rankings reversed (`Digital 64` beats `gamma=2` by `+7.31 pp` on `C1` 2-choice while losing by
     `-15.35 pp` on `C1` 10-class):
     (i) Asymmetric candidate-set information (`gamma=2` uses oracle-containing 2-candidate `ctx` during
         10-way decoding, where `context_favored_only` with `0` channel symbols already scores `79.91%`
         10-way Top-1 on `C1`, whereas `Digital 64` decodes blindly over all 10 Hamming codewords without
         `ctx` in 10-way yet restricts to `{minus, plus}` in 2-choice);
     (ii) Imperfect source readout ceiling (`92.17%` 10-way vs `98.11%` 2-way) + displaced visual latent
          budget (`8` of `16` analog symbols replaced by hard 4-bit BPSK, worsening feature distance `F`
          from `0.4681 -> 0.6067` on `C1` and `0.4089 -> 0.5618` on `C0`) + 4-symbol burst erasures on
          `3/8 = 37.5%` of `C1` slots collapsing surviving `(8,4)` Hamming minimum distance `d_min: 4 -> 1`
          (even though 0 of 45 digit pairs collide identically without noise).
"""

from __future__ import annotations

import csv
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Dict, List, Tuple

sys.dont_write_bytecode = True
import numpy as np
from scipy.special import expit

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parent.parent


def assert_published_only(path: Path) -> Path:
    resolved = path.resolve()
    wt = WORKTREE.resolve()
    if not str(resolved).startswith(str(wt) + "/"):
        raise PermissionError(f"Refusing to read non-repository path: {resolved}")
    if any(tok in resolved.name for tok in (".mat", ".npz", "holdout_locked")):
        raise PermissionError(f"Refusing to open raw/sealed data file: {resolved}")
    return resolved


def exact_count(rate: float, denom: int, tol: float = 1e-12) -> int:
    val = rate * denom
    k = int(round(val))
    err = abs(val - k)
    if err > tol:
        raise AssertionError(f"Non-integer count: rate={rate} * denom={denom} = {val} (err={err})")
    return k


def recover_rare_denominator_from_rng_and_rates(
    methods_block: Dict[str, Dict[str, object]],
    total_blocks: int,
    rng_mode: str,
    seed: int,
) -> Tuple[int, int, int, float]:
    """Recover exact N_rare (and its decomposition into S==0 neutral vs S>0 strictly disfavored!)
    directly from the published deterministic RNG seed (zero `.mat` access!)
    and cross-check against rational denominators of all 10 published `rare_top1` estimates.
    """
    s_grid = [0.0, 1.2, 2.4, 3.6]
    sig_grid = [0.65, 1.05, 1.55]
    rng = np.random.default_rng(seed)
    _perm = rng.permutation(1800)[:total_blocks]
    if rng_mode == "deployment_py":
        _other = rng.integers(1, 10, total_blocks)
        s = rng.choice(s_grid, total_blocks)
        rare = rng.random(total_blocks) < expit(-s)
    elif rng_mode == "confirm_svhn_only_py":
        s = np.array(s_grid)[rng.integers(len(s_grid), size=total_blocks)]
        _sigma = np.array(sig_grid)[rng.integers(len(sig_grid), size=total_blocks)]
        _alt = rng.integers(1, 10, size=total_blocks)
        rare = rng.random(total_blocks) < expit(-s)
    else:
        raise ValueError(rng_mode)
    n_rare = int(np.sum(rare))
    n_rare_s0_neutral = int(np.sum(rare & (s == 0.0)))
    n_rare_s_pos_strict = int(np.sum(rare & (s > 0.0)))
    assert n_rare_s0_neutral + n_rare_s_pos_strict == n_rare

    max_err = 0.0
    for arm_name, rec in methods_block.items():
        r_est = float(rec["rare_top1"]["estimate"])  # type: ignore[index]
        k_r = int(round(r_est * n_rare))
        err = abs(r_est - (k_r / float(n_rare)))
        max_err = max(max_err, err)
        if err > 1e-14:
            raise AssertionError(f"{arm_name}: rare_top1={r_est} incompatible with N_rare={n_rare} (err={err})")
    return n_rare, n_rare_s0_neutral, n_rare_s_pos_strict, max_err


def build_channel_slot_ledger(
    split_label: str,
    channel_label: str,
    dep_block: Dict[str, object],
    rng_mode: str,
    seed: int,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    n_total = int(dep_block["blocks"])
    assert n_total == 1792
    methods = dep_block["methods"]  # type: ignore[assignment]
    n_rare, n_rare_s0, n_rare_s_pos, max_rare_err = recover_rare_denominator_from_rng_and_rates(
        methods, n_total, rng_mode, seed
    )
    n_normal = n_total - n_rare

    arm_rows: List[Dict[str, object]] = []
    by_arm: Dict[str, Dict[str, object]] = {}
    max_rate_err = max_rare_err

    for arm_name, rec in methods.items():
        top1_rate = float(rec["top1"]["estimate"])
        rare_rate = float(rec["rare_top1"]["estimate"])
        bin_rate = float(rec["binary"]["estimate"])
        f_dist = float(rec["feature_distance"]["estimate"])

        k_total_10way = exact_count(top1_rate, n_total)
        k_rare_10way = exact_count(rare_rate, n_rare)
        k_normal_10way = k_total_10way - k_rare_10way
        k_total_2way = exact_count(bin_rate, n_total)

        max_rate_err = max(
            max_rate_err,
            abs(top1_rate - k_total_10way / n_total),
            abs(rare_rate - k_rare_10way / n_rare),
            abs(bin_rate - k_total_2way / n_total),
        )
        normal_rate = k_normal_10way / float(n_normal)
        gap_2way_minus_10way_pp = 100.0 * (bin_rate - top1_rate)

        entry = {
            "split": split_label,
            "channel": channel_label,
            "arm": arm_name,
            "n_total": n_total,
            "n_conflict_rare": n_rare,
            "n_normal_common": n_normal,
            "correct_10way_total": k_total_10way,
            "correct_10way_conflict": k_rare_10way,
            "correct_10way_normal": k_normal_10way,
            "correct_2way_total": k_total_2way,
            "acc_10way_total_pct": 100.0 * top1_rate,
            "acc_10way_conflict_pct": 100.0 * rare_rate,
            "acc_10way_normal_pct": 100.0 * normal_rate,
            "acc_2way_total_pct": 100.0 * bin_rate,
            "gap_2way_minus_10way_pp": gap_2way_minus_10way_pp,
            "feature_distance_F": f_dist,
            "info_bits": int(rec["info_bits"]),
            "steps_per_block": float(rec["steps_per_block"]),
        }
        arm_rows.append(entry)
        by_arm[arm_name] = entry

    g2 = by_arm["Deploy_OrigGen_gamma2_256"]
    d64 = by_arm["Digital_64bit_All16_256"]
    d32 = by_arm["Killer_Digital_32bit_SideChannel_256"]
    dr = by_arm["Deploy_Direct_256"]

    diff_d64_vs_g2 = {
        "delta_conflict_slots": int(d64["correct_10way_conflict"]) - int(g2["correct_10way_conflict"]),
        "delta_normal_slots": int(d64["correct_10way_normal"]) - int(g2["correct_10way_normal"]),
        "delta_total_10way_slots": int(d64["correct_10way_total"]) - int(g2["correct_10way_total"]),
        "delta_total_2way_slots": int(d64["correct_2way_total"]) - int(g2["correct_2way_total"]),
        "delta_conflict_10way_pp": float(d64["acc_10way_conflict_pct"]) - float(g2["acc_10way_conflict_pct"]),
        "delta_normal_10way_pp": float(d64["acc_10way_normal_pct"]) - float(g2["acc_10way_normal_pct"]),
        "delta_total_10way_pp": float(d64["acc_10way_total_pct"]) - float(g2["acc_10way_total_pct"]),
        "delta_total_2way_pp": float(d64["acc_2way_total_pct"]) - float(g2["acc_2way_total_pct"]),
        "delta_feature_distance_F": float(d64["feature_distance_F"]) - float(g2["feature_distance_F"]),
        "ranking_reversed_2way_vs_10way": bool(
            (int(d64["correct_2way_total"]) > int(g2["correct_2way_total"]))
            and (int(d64["correct_10way_total"]) < int(g2["correct_10way_total"]))
        ),
    }
    ctx_only_rate = (
        float(dep_block["context_favored_only_top1"]["estimate"])  # type: ignore[index]
        if "context_favored_only_top1" in dep_block
        else (n_normal / float(n_total))
    )
    summary = {
        "n_total": n_total,
        "n_conflict_rare": n_rare,
        "n_rare_S0_neutral_prior": n_rare_s0,
        "n_rare_S_gt_0_strict_disfavored": n_rare_s_pos,
        "rare_S0_neutral_share_pct": 100.0 * n_rare_s0 / float(n_rare),
        "strict_disfavored_share_of_total_pct": 100.0 * n_rare_s_pos / float(n_total),
        "n_normal_common": n_normal,
        "context_favored_zero_channel_top1_pct": 100.0 * ctx_only_rate,
        "max_rational_reconstruction_error": max_rate_err,
        "outside_2candidate_hijack_slots_J": {
            "OrigGen_gamma2": int(g2["correct_2way_total"]) - int(g2["correct_10way_total"]),
            "Digital_64bit": int(d64["correct_2way_total"]) - int(d64["correct_10way_total"]),
            "Digital_32bit": int(d32["correct_2way_total"]) - int(d32["correct_10way_total"]),
            "Direct_Y": int(dr["correct_2way_total"]) - int(dr["correct_10way_total"]),
        },
        "Direct_Y": dr,
        "OrigGen_gamma2": g2,
        "Digital_32bit": d32,
        "Digital_64bit": d64,
        "Digital_64bit_minus_OrigGen_gamma2": diff_d64_vs_g2,
    }
    return summary, arm_rows


def main() -> None:
    r001_dev = json.loads(
        assert_published_only(WORKTREE / "rounds/R001/exp1_matched_posterior_surprisal/dev_summary.json").read_text()
    )
    r001_hold = json.loads(
        assert_published_only(
            WORKTREE / "rounds/R001/exp1_matched_posterior_surprisal/holdout_confirm_summary.json"
        ).read_text()
    )
    r004_dev = json.loads(
        assert_published_only(
            WORKTREE / "rounds/R004/exp1_survivor1_cfg_hull_sidechannel/dev_summary.json"
        ).read_text()
    )
    r004_hold = json.loads(
        assert_published_only(
            WORKTREE / "rounds/R004/exp1_survivor1_cfg_hull_sidechannel/holdout_svhn_confirm_summary.json"
        ).read_text()
    )
    r004_s5_extra = json.loads(
        assert_published_only(WORKTREE / "rounds/R004/stage5_attempt2_audit/EXP1_extra.json").read_text()
    )

    # 1. B1 Multiplicity Ledger
    b1_ledger = {
        "R001_EXP1": {
            "backbone_train": {"manifest_images": int(r001_dev["backbone_train"]), "paired_images": 0, "pairs": 0, "observations": 0},
            "dev_cal": {
                "manifest_images": 3500,
                "paired_images": int(r001_dev["cal_pairs"]) * 2,
                "unused_manifest_images_due_to_17_pair_cap": 3500 - int(r001_dev["cal_pairs"]) * 2,
                "disjoint_pairs": int(r001_dev["cal_pairs"]),
                "synthetic_observations": int(r001_dev["cal_pairs"]) * 96,
                "observations_per_paired_image": 48,
            },
            "dev_eval": {
                "manifest_images": int(r001_dev["eval_sources"]),
                "paired_images": int(r001_dev["paired_sources"]),
                "unused_manifest_images_due_to_17_pair_cap": int(r001_dev["eval_sources"]) - int(r001_dev["paired_sources"]),
                "disjoint_pairs": int(r001_dev["eval_pairs"]),
                "synthetic_observations": int(r001_dev["rows"]),
                "observations_per_paired_image": int(r001_dev["rows"]) // int(r001_dev["paired_sources"]),
                "clean_reader_evaluated_on_all_manifest_images": True,
            },
            "holdout_confirm_test32x32": {
                "manifest_images": int(r001_hold["eval_sources"]),
                "paired_images": int(r001_hold["paired_sources"]),
                "unused_manifest_images_due_to_17_pair_cap": int(r001_hold["eval_sources"]) - int(r001_hold["paired_sources"]),
                "disjoint_pairs": int(r001_hold["eval_pairs"]),
                "synthetic_observations": int(r001_hold["rows"]),
                "observations_per_paired_image": int(r001_hold["rows"]) // int(r001_hold["paired_sources"]),
                "cap_explanation": "receiver.py:make_pairs enforced repetitions = min(17, min_bin // 9) = 17 -> 45*17 = 765 pairs = 1,530 images out of 9,032!",
            },
        },
        "R004_EXP1": {
            "dev_cal_SVHN_New": {
                "manifest_images": int(r004_dev["health"]["cal"]["D0"]["images"]),
                "paired_images": 900,
                "disjoint_pairs": 450,
                "matched_observations_per_channel": 450 * 96,
                "deployment_frame_slots_per_channel": (900 // 16) * 16,
                "unframed_remainder_images": 900 - (900 // 16) * 16,
            },
            "dev_eval_SVHN_New": {
                "manifest_images": int(r004_dev["health"]["eval"]["D0"]["images"]),
                "paired_images": int(r004_dev["matched"]["D0_C0"]["pairs"]) * 2,
                "disjoint_pairs": int(r004_dev["matched"]["D0_C0"]["pairs"]),
                "matched_observations_per_channel": int(r004_dev["matched"]["D0_C0"]["rows"]),
                "observations_per_paired_image_per_channel": 48,
                "deployment_frame_slots_per_channel": int(r004_dev["deployment"]["D0_C0"]["blocks"]),
                "unframed_remainder_images": 1800 - int(r004_dev["deployment"]["D0_C0"]["blocks"]),
            },
            "holdout_confirm_SVHN_New": {
                "manifest_images": int(r004_hold["health_D0"]["images"]),
                "paired_images": int(r004_hold["matched"]["D0_C0"]["pairs"]) * 2,
                "disjoint_pairs": int(r004_hold["matched"]["D0_C0"]["pairs"]),
                "matched_observations_per_channel": int(r004_hold["matched"]["D0_C0"]["rows"]),
                "observations_per_paired_image_per_channel": 48,
                "deployment_frame_slots_per_channel": int(r004_hold["deployment"]["D0_C0"]["blocks"]),
                "unframed_remainder_images": 1800 - int(r004_hold["deployment"]["D0_C0"]["blocks"]),
            },
            "MNIST_OOD_diagnostic": {
                "dev_cal_images": int(r004_dev["health"]["cal"]["D1"]["images"]),
                "dev_eval_images": int(r004_dev["health"]["eval"]["D1"]["images"]),
                "holdout_touched": bool(r004_hold["mnist_holdout_touched"]),
                "status": str(r004_dev["mnist_status"]),
            },
        },
    }

    # 2. Exact Deployment Slot Ledgers (verifying +67 / -342 on Holdout C1 and all 4 cells!)
    SEED_R004 = 41704
    all_csv_rows: List[Dict[str, object]] = []
    hold_c0, r_hc0 = build_channel_slot_ledger(
        "holdout_svhn_confirm",
        "C0_AWGN",
        r004_hold["deployment"]["D0_C0"],
        "confirm_svhn_only_py",
        SEED_R004 + 300 + 0 + 500,
    )
    hold_c1, r_hc1 = build_channel_slot_ledger(
        "holdout_svhn_confirm",
        "C1_Fading_BurstErasure",
        r004_hold["deployment"]["D0_C1"],
        "confirm_svhn_only_py",
        SEED_R004 + 300 + 1 + 500,
    )
    dev_c0, r_dc0 = build_channel_slot_ledger(
        "dev_eval",
        "C0_AWGN",
        r004_dev["deployment"]["D0_C0"],
        "deployment_py",
        SEED_R004 + 200 + 0 + 500,
    )
    dev_c1, r_dc1 = build_channel_slot_ledger(
        "dev_eval",
        "C1_Fading_BurstErasure",
        r004_dev["deployment"]["D0_C1"],
        "deployment_py",
        SEED_R004 + 200 + 1 + 500,
    )
    all_csv_rows.extend(r_hc0 + r_hc1 + r_dc0 + r_dc1)

    # Cross-check against R004 Stage-5 independent audit JSON (`EXP1_extra.json`)
    assert hold_c0["n_conflict_rare"] == int(r004_s5_extra["D0_C0"]["frame"]["rare"]) == 385
    assert hold_c1["n_conflict_rare"] == int(r004_s5_extra["D0_C1"]["frame"]["rare"]) == 360
    assert hold_c1["Digital_64bit_minus_OrigGen_gamma2"]["delta_conflict_slots"] == 67
    assert hold_c1["Digital_64bit_minus_OrigGen_gamma2"]["delta_normal_slots"] == -342
    assert hold_c1["Digital_64bit_minus_OrigGen_gamma2"]["delta_total_10way_slots"] == -275
    assert hold_c1["Digital_64bit_minus_OrigGen_gamma2"]["delta_total_2way_slots"] == 131
    assert hold_c1["Digital_64bit_minus_OrigGen_gamma2"]["ranking_reversed_2way_vs_10way"] is True
    assert hold_c0["Digital_64bit_minus_OrigGen_gamma2"]["ranking_reversed_2way_vs_10way"] is True

    # 3. Analytical Hamming (8,4) 10-way vs 2-way burst-erasure vulnerability calculation
    # Extended (8,4) Hamming codebook on digits 0..9 used in deployment.py
    words = np.zeros((16, 8), dtype=int)
    words[:, [2, 4, 5, 6]] = [[int(b) for b in f"{k:04b}"[::-1]] for k in range(16)]
    for j in (1, 2, 4):
        words[:, j - 1] = words[:, (np.arange(1, 9) & j) != 0].sum(1) % 2
    words[:, 7] = words.sum(1) % 2
    code10 = words[:10]
    # Under C1: 2 adjacent blocks out of 8 blocks (each block = 2 symbols) are zeroed!
    # The 8 Hamming symbols occupy coordinates 0..7 (blocks 0, 1, 2, 3), while PCA occupies 8..15 (blocks 4..7).
    # Circular 2-block burst starts `start in 0..7`:
    # - starts {0, 1, 2}: erase 4 of the 8 Hamming symbols!
    # - starts {3, 7}: erase 2 of the 8 Hamming symbols!
    # - starts {4, 5, 6}: erase 0 of the 8 Hamming symbols!
    burst_collision_stats = []
    for start in range(8):
        erased_blocks = {start, (start + 1) % 8}
        surv_cols = [col for col in range(8) if (col // 2) not in erased_blocks]
        proj = code10[:, surv_cols]
        # Count for each true digit d in 0..9 how many of 0..9 share identical surviving projection,
        # and compute minimum surviving Hamming distance + number of distance-1 pairs!
        ties_10way = []
        pair_ties_2way = 0
        total_pairs = 0
        min_surv_d = 8
        dist1_unordered_pairs = 0
        for d in range(10):
            eq = int(np.sum(np.all(proj == proj[d], axis=1)))
            ties_10way.append(eq)
            for alt in range(10):
                if alt != d:
                    total_pairs += 1
                    hd = int(np.sum(proj[alt] != proj[d]))
                    min_surv_d = min(min_surv_d, hd)
                    if alt > d and hd == 1:
                        dist1_unordered_pairs += 1
                    if hd == 0:
                        pair_ties_2way += 1
        burst_collision_stats.append({
            "burst_start_block": start,
            "erased_hamming_symbols": 8 - len(surv_cols),
            "surviving_min_hamming_distance": int(min_surv_d),
            "unordered_digit_pairs_at_hamming_distance_1": int(dist1_unordered_pairs),
            "noiseless_10way_exact_recovery_ceiling": float(np.mean([1.0 / t for t in ties_10way])),
            "noiseless_2way_random_pair_recovery_ceiling": float(
                1.0 - 0.5 * (pair_ties_2way / float(total_pairs))
            ),
        })
    noiseless_c1_10way_hamming_ceiling = float(
        np.mean([b["noiseless_10way_exact_recovery_ceiling"] for b in burst_collision_stats])
    )
    noiseless_c1_2way_hamming_ceiling = float(
        np.mean([b["noiseless_2way_random_pair_recovery_ceiling"] for b in burst_collision_stats])
    )

    out_dir = ROUND_DIR / "exp1_legacy_svhn_forensic_reaudit" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "deployment_slot_ledger.csv"
    fieldnames = list(all_csv_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_csv_rows:
            fmt_row = {
                k: (f"{v:.16e}" if isinstance(v, float) else v)
                for k, v in row.items()
            }
            writer.writerow(fmt_row)

    summary_json = {
        "round": "R020",
        "experiment_id": "R020-EXP1-LEGACY-FORENSIC-REAUDIT",
        "retired_or_sealed_datasets_opened": False,
        "published_files_audited_only": True,
        "three_regime_separation": {
            "regime_1_matched_2candidate_posterior": {
                "observation_law": "Synthesized Y = (H z_a + H z_b)/2 + sigma * (perp_noise + ((L* + S)/||d||) * u) so exact binary channel LLR Lambda(Y) == L* + S",
                "context_law": "Experimenter-constructed 2-hot vector ctx placing 1-sigmoid(-S) on minus and sigmoid(-S) on plus (100% oracle guarantee that true label is in {minus, plus}!)",
                "true_bayes_posterior_on_rare_plus": "sigmoid(L*) independent of S",
                "measured_metric": "2-choice logit gap g = logit(plus) - logit(minus) and OLS slope beta_S on centered S",
            },
            "regime_2_fixed_observation_intervention": {
                "observation_law": "Identical noisy tensor Y held fixed on high-conflict subset (L*=2, S=3.6, X=+1), intervening ONLY on receiver context strength S: 0.0 -> 3.6",
                "holdout_C0_gamma1_drop_pp": 100.0 * float(r004_hold["matched"]["D0_C0"]["fixed_Y_causal"]["CFG_gamma1"]["fixedY_rare_acc_drop_S0_to_S36"]["estimate"]),
                "holdout_C0_gamma2_drop_pp": 100.0 * float(r004_hold["matched"]["D0_C0"]["fixed_Y_causal"]["CFG_gamma2"]["fixedY_rare_acc_drop_S0_to_S36"]["estimate"]),
                "holdout_C1_gamma1_drop_pp": 100.0 * float(r004_hold["matched"]["D0_C1"]["fixed_Y_causal"]["CFG_gamma1"]["fixedY_rare_acc_drop_S0_to_S36"]["estimate"]),
                "holdout_C1_gamma2_drop_pp": 100.0 * float(r004_hold["matched"]["D0_C1"]["fixed_Y_causal"]["CFG_gamma2"]["fixedY_rare_acc_drop_S0_to_S36"]["estimate"]),
            },
            "regime_3_natural_forward_frame_deployment": {
                "observation_law": "Natural forward channel Y = H * tx + noise across 112 frames x 16 slots = 1,792 slots (256 real uses, 256 energy units per frame)",
                "context_law": "Still feeds experimenter-constructed oracle 2-candidate prior ctx = {minus: 1-p, plus: p} containing true digit + 1 uniform distractor (p = sigmoid(-S), mean favored rate = 78.97%)",
                "primary_metric": "10-class Top-1 accuracy (argmax over all 10 digits) vs diagnostic 2-choice Binary accuracy (sign of score[plus] - score[minus])",
            },
        },
        "B1_multiplicity_ledger": b1_ledger,
        "B4_rare_definition_audit": {
            "legacy_rare_meaning": "X == +1: ground-truth image assigned to context slot `plus` with weight sigmoid(-S) <= 0.5 (even at S=0 where sigmoid(0)=0.5 has zero prior conflict!)",
            "digit_class_distribution_in_R001_R004_manifests": "Artificially balanced across all 10 digit classes (153 per digit in R001 pairs; 90/180 per digit in R004 cal/eval/holdout)",
            "expected_prior_favored_fraction_across_S_grid": float(np.mean(1.0 - expit(-np.array([0.0, 1.2, 2.4, 3.6])))),
            "required_R020_separation": [
                "Metric A (Prior-Conflict Stratum): Natural context prior disfavors true digit (deployable calibration-frozen conflict detector vs post-hoc true conflict P_ctx(y_true) < tau)",
                "Metric B (Natural Low-Frequency Class Stratum): Naturally rare digit classes / leading-or-trailing rare digits in real house-number distribution, tracked separately from context conflict",
            ],
        },
        "exact_fading_erasure_and_awgn_slot_ledgers": {
            "holdout_svhn_confirm_C1_fading_erasure": hold_c1,
            "holdout_svhn_confirm_C0_awgn": hold_c0,
            "dev_eval_C1_fading_erasure": dev_c1,
            "dev_eval_C0_awgn": dev_c0,
        },
        "why_2choice_and_10class_rankings_reversed": {
            "verified_clue_holdout_C1_Digital64_minus_gamma2": {
                "conflict_positions_delta": 67,
                "normal_positions_delta": -342,
                "net_10class_positions_delta": -275,
                "net_10class_pp": -15.34598214285714,
                "net_2choice_positions_delta": 131,
                "net_2choice_pp": 7.310267857142861,
            },
            "cause_1_asymmetric_oracle_shortlist_access": {
                "explanation": "In 10-class Top-1, gamma=2 receives the oracle-containing 2-candidate prior `ctx` (eliminating 8 of 9 wrong digits via diffusion prior pull: `context_favored_only` with ZERO channel symbols already achieves 79.91% 10-way Top-1 on C1!), whereas `Digital 64` (`scores.argmax(1)`) completely ignores `ctx` and competes over all 10 Hamming codewords! In 2-choice (`scores[plus] - scores[minus] >= 0`), `Digital 64` suddenly uses `{minus, plus}` (eliminating the other 8 codewords) while avoiding `gamma=2`'s prior bias `-S`, flipping `-15.35 pp` into `+7.31 pp`.",
                "holdout_C1_zero_channel_context_only_10way_pct": 100.0 * float(r004_hold["deployment"]["D0_C1"]["context_favored_only_top1"]["estimate"]),
                "holdout_C0_zero_channel_context_only_10way_pct": 100.0 * float(r004_hold["deployment"]["D0_C0"]["context_favored_only_top1"]["estimate"]),
            },
            "cause_2_hamming_burst_erasure_and_source_readout_ceiling": {
                "clean_reader_10way_ceiling_pct": 100.0 * float(r004_hold["health_D0"]["A_x"]),
                "clean_reader_2way_ceiling_pct": 100.0 * float(r004_hold["health_D0"]["A_x_binary"]),
                "noiseless_C1_2block_burst_hamming84_10way_ceiling_pct": 100.0 * noiseless_c1_10way_hamming_ceiling,
                "noiseless_C1_2block_burst_hamming84_2way_ceiling_pct": 100.0 * noiseless_c1_2way_hamming_ceiling,
                "burst_position_breakdown": burst_collision_stats,
                "displaced_visual_budget_feature_distance_penalty_C1": float(
                    hold_c1["Digital_64bit_minus_OrigGen_gamma2"]["delta_feature_distance_F"]  # type: ignore[index]
                ),
                "displaced_visual_budget_feature_distance_penalty_C0": float(
                    hold_c0["Digital_64bit_minus_OrigGen_gamma2"]["delta_feature_distance_F"]  # type: ignore[index]
                ),
            },
        },
    }

    out_json = out_dir / "reaudit_summary.json"
    out_json.write_text(json.dumps(summary_json, indent=2) + "\n", encoding="utf-8")
    print(
        f"[R020-EXP1-REAUDIT PASS] Holdout C1 Digital64 - gamma2: "
        f"conflict={hold_c1['Digital_64bit_minus_OrigGen_gamma2']['delta_conflict_slots']:+d}, "
        f"normal={hold_c1['Digital_64bit_minus_OrigGen_gamma2']['delta_normal_slots']:+d}, "
        f"net_10way={hold_c1['Digital_64bit_minus_OrigGen_gamma2']['delta_total_10way_slots']:+d} "
        f"({hold_c1['Digital_64bit_minus_OrigGen_gamma2']['delta_total_10way_pp']:+.2f} pp) vs "
        f"net_2way={hold_c1['Digital_64bit_minus_OrigGen_gamma2']['delta_total_2way_slots']:+d} "
        f"({hold_c1['Digital_64bit_minus_OrigGen_gamma2']['delta_total_2way_pp']:+.2f} pp)"
    )


if __name__ == "__main__":
    main()
