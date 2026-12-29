#!/usr/bin/env python3
r"""Stage-5 Forensic Addendum for `R020` (`rounds/R020/results/r020_stage5_forensic_addendum.json`):
Addresses and machine-certifies every methodological & diagnostic check raised by the independent
`--read-only --ephemeral --effort xhigh` Stage-5 Codex Forensic Audit WITHOUT opening `holdout_locked.npz`:

  1. Exact Ground-Truth Decomposition of Deployable `cal_conf` (`529` C0 slots, `532` C1 slots):
     Quantifies how many flagged high-`D_conflict` slots are:
       (a) Pure noisy-channel false alarms where true digit `y == argmax P_ctx^rx` (prior top-1 was RIGHT!),
       (b) Prior-compatible slots where `P_ctx^rx(y) >= 0.10` (above uniform), vs
       (c) Genuine prior-disfavored slots where `P_ctx^rx(y) < 0.10`.
  2. Strict Same-Length (`(L, pos)`-matched) Shuffled Context Control vs Global Cross-Plate Shuffled Context.
  3. Calibration-Only (`dev_cal`-quantile) Selective Abstention Thresholds vs Matched-Coverage Quantiles.
  4. High-Noise Stress Point (`sigma = 1.85`) Diagnostic Check (`TX0 RX4` vs `TX3-C 1b MaxCut` vs `TX4-C 2b MaxCut` vs `TX1 FairMAP`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Dict

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy.special import softmax
import torch

torch.set_num_threads(32)

ROUND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROUND_DIR / "exp2_natural_multidigit_conflict_and_bipartition"))
import run_exp2 as rx  # noqa: E402


def main() -> None:
    fw = rx.verify_holdout_firewall()
    ckpt = torch.load(rx.R001_CKPT, map_location="cpu", weights_only=True)
    nets = (
        rx.r001_backbone.Reader().eval().requires_grad_(False),
        rx.r001_backbone.Encoder().eval().requires_grad_(False),
        rx.r001_backbone.Decoder().eval().requires_grad_(False),
        rx.r001_backbone.Score().eval().requires_grad_(False),
    )
    for m, w in zip(nets, ckpt["models"], strict=True):
        m.load_state_dict(w)

    train_pool = rx.load_dev_pool("dev_train")
    cal_pool = rx.load_dev_pool("dev_cal")
    eval_pool = rx.load_dev_pool("dev_eval")

    reader_blind = rx.train_blind_reader(train_pool["slot_rgb_std"], train_pool["slot_digit"])
    src_train = rx.extract_source_features(nets, reader_blind, train_pool)
    src_cal = rx.extract_source_features(nets, reader_blind, cal_pool)
    src_eval = rx.extract_source_features(nets, reader_blind, eval_pool)

    grammar = rx.HousePlateSequenceGrammar(train_pool)
    nat_tr = grammar.extrinsic_priors(train_pool, np.eye(10)[train_pool["slot_digit"]])
    score_nat10 = rx.train_score_nat10(src_train["z"], train_pool["slot_digit"], nat_tr)
    lat_prior = rx.fit_latent_gaussian_prior(src_train["z"])

    y_ca = cal_pool["slot_digit"]
    y_ev = eval_pool["slot_digit"]
    L_ev = eval_pool["slot_plate_len"]
    pos_ev = eval_pool["slot_pos"]

    addendum_by_ch: Dict[str, object] = {}
    saved_summary = json.loads(
        (ROUND_DIR / "exp2_natural_multidigit_conflict_and_bipartition" / "results" / "dev_summary.json").read_text(encoding="utf-8")
    )

    for ch_name, is_fb, off in [("C0_AWGN", False, 100), ("C1_Fading_BurstErasure", True, 200)]:
        ch_ca = rx.simulate_channel(len(y_ca), is_fb, rx.SEED_MAIN + off + 2)
        ch_ev = rx.simulate_channel(len(y_ev), is_fb, rx.SEED_MAIN + off + 3)

        Y_ca = ch_ca["H"] * src_cal["z"] + ch_ca["noise"]
        ev_mmse_ca = rx.evaluate_latents_on_readers(rx.wiener_mmse_equalize(Y_ca, ch_ca["H"], ch_ca["sigma"], lat_prior), src_cal, nets, reader_blind)
        ev_unc0_ca = rx.evaluate_latents_on_readers(rx.sample_diffusion_10class(score_nat10, Y_ca, ch_ca["H"], ch_ca["sigma"], np.zeros((len(Y_ca), 10)), 0.0), src_cal, nets, reader_blind)
        q_init_ca = softmax(0.25 * (ev_mmse_ca["logits_r001"] + ev_unc0_ca["logits_r001"]), axis=1)
        cpar0 = rx.fit_visual_and_csimap_calibrators(ev_mmse_ca["logits_r001"], ev_unc0_ca["logits_r001"], np.log(np.clip(grammar.extrinsic_priors(cal_pool, q_init_ca), 1e-8, 1.0)), ch_ca["snr_eff"], y_ca)
        q_rx3_ca = rx.apply_rx3(ev_mmse_ca["logits_r001"], ev_unc0_ca["logits_r001"], ch_ca["snr_eff"], cpar0["snr_quantiles"], cpar0["w_rx3_mmse_unc0"])
        ctx_ca = grammar.extrinsic_priors(cal_pool, q_rx3_ca)
        cpar = rx.fit_visual_and_csimap_calibrators(ev_mmse_ca["logits_r001"], ev_unc0_ca["logits_r001"], np.log(np.clip(ctx_ca, 1e-8, 1.0)), ch_ca["snr_eff"], y_ca)
        p_rx4_ca = rx.apply_rx4(ev_mmse_ca["logits_r001"], ev_unc0_ca["logits_r001"], ctx_ca, ch_ca["snr_eff"], cpar["snr_quantiles"], cpar["w_rx4_mmse_unc0_ctx"])

        Y_ev = ch_ev["H"] * src_eval["z"] + ch_ev["noise"]
        ev_mmse_ev = rx.evaluate_latents_on_readers(rx.wiener_mmse_equalize(Y_ev, ch_ev["H"], ch_ev["sigma"], lat_prior), src_eval, nets, reader_blind)
        ev_unc0_ev = rx.evaluate_latents_on_readers(rx.sample_diffusion_10class(score_nat10, Y_ev, ch_ev["H"], ch_ev["sigma"], np.zeros((len(Y_ev), 10)), 0.0), src_eval, nets, reader_blind)
        q_rx3_ev = rx.apply_rx3(ev_mmse_ev["logits_r001"], ev_unc0_ev["logits_r001"], ch_ev["snr_eff"], cpar["snr_quantiles"], cpar["w_rx3_mmse_unc0"])
        ctx_ev = grammar.extrinsic_priors(eval_pool, q_rx3_ev)
        p_rx4_ev = rx.apply_rx4(ev_mmse_ev["logits_r001"], ev_unc0_ev["logits_r001"], ctx_ev, ch_ev["snr_eff"], cpar["snr_quantiles"], cpar["w_rx4_mmse_unc0_ctx"])

        # Assert exact match to saved dev_summary.json!
        assert int(np.sum(p_rx4_ev.argmax(1) == y_ev)) == int(saved_summary["channels"][ch_name]["arms"]["RX4_CSICal_MAP_Fusion_TX0"]["correct_overall"])

        # 1. Exact decomposition of deployable `cal_conf` slots!
        d_conf_ev = rx.compute_deployable_conflict_score(q_rx3_ev, ctx_ev)
        cal_conf = d_conf_ev >= float(cpar["tau_conflict_80pct"])
        n_cc = int(np.sum(cal_conf))
        p_true_in_ctx = ctx_ev[np.arange(len(y_ev)), y_ev]
        prior_mode = ctx_ev.argmax(axis=1)

        n_cc_truth_is_prior_top1 = int(np.sum(cal_conf & (y_ev == prior_mode)))
        n_cc_truth_prior_ge_uniform10 = int(np.sum(cal_conf & (p_true_in_ctx >= 0.10)))
        n_cc_truth_prior_lt_uniform10 = int(np.sum(cal_conf & (p_true_in_ctx < 0.10)))
        n_cc_pos0_leading = int(np.sum(cal_conf & (pos_ev == 0)))
        n_cc_pos0_leading_1or2 = int(np.sum(cal_conf & (pos_ev == 0) & np.isin(y_ev, [1, 2])))

        # 2. Strict Same-(L, pos)-Matched Shuffled Context Control!
        rng_s = np.random.default_rng(rx.SEED_MAIN + off + 555)
        ctx_same_len_pos = ctx_ev.copy()
        for lv in np.unique(L_ev):
            for pv in range(int(lv)):
                idx = np.flatnonzero((L_ev == lv) & (pos_ev == pv))
                if len(idx) > 1:
                    ctx_same_len_pos[idx] = ctx_ev[rng_s.permutation(idx)]
        z_shuf_lp = rx.sample_diffusion_10class(score_nat10, Y_ev, ch_ev["H"], ch_ev["sigma"], ctx_same_len_pos, gamma=2.0)
        ev_shuf_lp = rx.evaluate_latents_on_readers(z_shuf_lp, src_eval, nets, reader_blind)
        corr_shuf_lp = ev_shuf_lp["logits_r001"].argmax(1) == y_ev

        # 3. Calibration-only (`dev_cal` quantile) abstention check on RX4!
        conf_ca_rx4 = p_rx4_ca.max(axis=1)
        conf_ev_rx4 = p_rx4_ev.max(axis=1)
        corr_rx4 = (p_rx4_ev.argmax(1) == y_ev).astype(np.float64)
        cal_abstention = {}
        for target_cov in (95, 90, 80):
            thr_cal = float(np.quantile(conf_ca_rx4, 1.0 - target_cov / 100.0))
            keep_ev = conf_ev_rx4 >= thr_cal
            cal_abstention[f"target_{target_cov}pct_from_dev_cal"] = {
                "dev_cal_frozen_threshold": thr_cal,
                "realized_dev_eval_coverage_pct": 100.0 * float(np.mean(keep_ev)),
                "selective_top1_pct": 100.0 * float(np.mean(corr_rx4[keep_ev])),
            }

        addendum_by_ch[ch_name] = {
            "cal_conf_exact_composition": {
                "n_cal_conflict": n_cc,
                "n_truth_equals_prior_top1_mode_false_alarm": n_cc_truth_is_prior_top1,
                "pct_truth_equals_prior_top1_mode": 100.0 * n_cc_truth_is_prior_top1 / float(n_cc),
                "n_truth_prior_ge_0p10_above_uniform": n_cc_truth_prior_ge_uniform10,
                "pct_truth_prior_ge_0p10_above_uniform": 100.0 * n_cc_truth_prior_ge_uniform10 / float(n_cc),
                "n_truth_prior_lt_0p10_strict_conflict": n_cc_truth_prior_lt_uniform10,
                "pct_truth_prior_lt_0p10_strict_conflict": 100.0 * n_cc_truth_prior_lt_uniform10 / float(n_cc),
                "n_pos0_leading_slots_in_cal_conf": n_cc_pos0_leading,
                "n_pos0_leading_1or2_in_cal_conf": n_cc_pos0_leading_1or2,
                "pct_pos0_leading_1or2_in_cal_conf": 100.0 * n_cc_pos0_leading_1or2 / float(n_cc),
            },
            "same_length_and_pos_matched_shuffled_context_Nat10_CFG2": {
                "zero_length_mismatch_slots": True,
                "overall_top1_pct": 100.0 * float(np.mean(corr_shuf_lp)),
                "cal_conflict_top1_pct": 100.0 * float(np.mean(corr_shuf_lp[cal_conf])),
            },
            "dev_cal_frozen_threshold_abstention_RX4": cal_abstention,
        }

    # 4. High-Noise Stress Point (`sigma = 1.85` AWGN) Diagnostic Check!
    rng_hi = np.random.default_rng(rx.SEED_MAIN + 185)
    H_hi = np.ones((len(y_ev), 16), dtype=np.float64)
    sig_hi = np.full(len(y_ev), 1.85, dtype=np.float64)
    noise_hi = rng_hi.standard_normal((len(y_ev), 16)) * 1.85
    ch_hi = {"H": H_hi, "sigma": sig_hi, "noise": noise_hi, "snr_eff": np.full(len(y_ev), 1.0 / (1.85 ** 2))}
    Y_hi = src_eval["z"] + noise_hi
    ev_mmse_hi = rx.evaluate_latents_on_readers(rx.wiener_mmse_equalize(Y_hi, H_hi, sig_hi, lat_prior), src_eval, nets, reader_blind)
    ev_unc0_hi = rx.evaluate_latents_on_readers(rx.sample_diffusion_10class(score_nat10, Y_hi, H_hi, sig_hi, np.zeros((len(Y_hi), 10)), 0.0), src_eval, nets, reader_blind)
    cpar_c0 = saved_summary["channels"]["C0_AWGN"]
    # Reuse C0_AWGN dev_cal calibrator (`cpar` from loop index 0 -> recompute quickly)
    ch_ca0 = rx.simulate_channel(len(y_ca), False, rx.SEED_MAIN + 100 + 2)
    Y_ca0 = src_cal["z"] + ch_ca0["noise"]
    ev_m0 = rx.evaluate_latents_on_readers(rx.wiener_mmse_equalize(Y_ca0, ch_ca0["H"], ch_ca0["sigma"], lat_prior), src_cal, nets, reader_blind)
    ev_u0 = rx.evaluate_latents_on_readers(rx.sample_diffusion_10class(score_nat10, Y_ca0, ch_ca0["H"], ch_ca0["sigma"], np.zeros((len(Y_ca0), 10)), 0.0), src_cal, nets, reader_blind)
    cp0 = rx.fit_visual_and_csimap_calibrators(ev_m0["logits_r001"], ev_u0["logits_r001"], np.log(np.clip(grammar.extrinsic_priors(cal_pool, softmax(0.25*(ev_m0["logits_r001"]+ev_u0["logits_r001"]), axis=1)), 1e-8, 1.0)), ch_ca0["snr_eff"], y_ca)
    q_ca0 = rx.apply_rx3(ev_m0["logits_r001"], ev_u0["logits_r001"], ch_ca0["snr_eff"], cp0["snr_quantiles"], cp0["w_rx3_mmse_unc0"])
    cp_c0_full = rx.fit_visual_and_csimap_calibrators(ev_m0["logits_r001"], ev_u0["logits_r001"], np.log(np.clip(grammar.extrinsic_priors(cal_pool, q_ca0), 1e-8, 1.0)), ch_ca0["snr_eff"], y_ca)

    q_rx3_hi = rx.apply_rx3(ev_mmse_hi["logits_r001"], ev_unc0_hi["logits_r001"], ch_hi["snr_eff"], cp_c0_full["snr_quantiles"], cp_c0_full["w_rx3_mmse_unc0"])
    ctx_hi = grammar.extrinsic_priors(eval_pool, q_rx3_hi)
    p_rx4_hi = rx.apply_rx4(ev_mmse_hi["logits_r001"], ev_unc0_hi["logits_r001"], ctx_hi, ch_hi["snr_eff"], cp_c0_full["snr_quantiles"], cp_c0_full["w_rx4_mmse_unc0_ctx"])
    ev_cfg2_hi = rx.evaluate_latents_on_readers(rx.sample_diffusion_10class(score_nat10, Y_hi, H_hi, sig_hi, ctx_hi, 2.0), src_eval, nets, reader_blind)

    part_1c = np.array(saved_summary["dev_train_learned_confusion_partitions"]["part_1bit_C_maxcut_2color"], dtype=np.int32)
    part_2c = np.array(saved_summary["dev_train_learned_confusion_partitions"]["part_2bit_C_maxcut_4color"], dtype=np.int32)
    psplits = saved_summary["dev_train_learned_confusion_partitions"]["dev_cal_selected_power_splits"]
    T_1c = rx.fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_1c, 2)
    T_2c = rx.fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], part_2c, 4)
    T_4f = rx.fit_imperfect_source_transition(src_train["clean_logits_r001"], train_pool["slot_digit"], np.arange(10, dtype=np.int32), 10)

    out_1c_hi = rx.run_hybrid_partition_scheme(
        src_eval, ch_hi, part_1c, np.array([[1.,1.,1.,1.],[-1.,-1.,-1.,-1.]]), [0,4,8,12],
        float(psplits["TX3_1Bit_E_prot_of_16"]), rx.fit_pca_subspace(src_train["z"], 12, 16.0 - float(psplits["TX3_1Bit_E_prot_of_16"])),
        T_1c, float(psplits["TX3_1Bit_prot_loglik_scale"]), nets, reader_blind, score_nat10, ctx_hi, cp_c0_full, eval_pool, grammar, False
    )
    out_2c_hi = rx.run_hybrid_partition_scheme(
        src_eval, ch_hi, part_2c, rx.build_code62_d4_codebook(), [0,2,4,8,10,12],
        float(psplits["TX4_2Bit_E_prot_of_16"]), rx.fit_pca_subspace(src_train["z"], 10, 16.0 - float(psplits["TX4_2Bit_E_prot_of_16"])),
        T_2c, float(psplits["TX4_2Bit_prot_loglik_scale"]), nets, reader_blind, score_nat10, ctx_hi, cp_c0_full, eval_pool, grammar, False
    )
    out_4f_hi = rx.run_hybrid_partition_scheme(
        src_eval, ch_hi, np.arange(10, dtype=np.int32), rx.build_hamming84_codebook(), [0,2,4,6,8,10,12,14],
        float(psplits["TX1_4Bit_E_prot_of_16"]), rx.fit_pca_subspace(src_train["z"], 8, 16.0 - float(psplits["TX1_4Bit_E_prot_of_16"])),
        T_4f, float(psplits["TX1_4Bit_prot_loglik_scale"]), nets, reader_blind, score_nat10, ctx_hi, cp_c0_full, eval_pool, grammar, False
    )

    fw_end = rx.verify_holdout_firewall()
    out_json = {
        "round": "R020",
        "addendum_id": "R020-STAGE5-FORENSIC-ADDENDUM",
        "holdout_firewall": {**fw, "verified_at_exit": fw_end["holdout_file_mode_octal"]},
        "protocol_and_accounting_clarifications": {
            "historical_hash_check_scope": "Checked all 19,700 published/dev_only R001+R004 crop SHA-256 hashes (0 collisions); intentionally did NOT re-open retired DS-009 .mat binaries or any holdout_locked split per Step-1 non-reopening rule.",
            "pca_subspace_fit_pool": "PCA subspace axes (center, axes, cross, u_cov) fitted strictly on dev_train latents alongside grammar/Score_Nat10/C_src, while (E_prot, E_vis) power splits and prot_loglik_scale were selected strictly on dev_cal.",
            "rx0_context_only_accounting": "RX0_ContextOnly_0Use is a zero-target-slot diagnostic (0 channel uses on target slot i, consuming the L-1 already-billed neighbor slot posteriors = 16*(L-1) plate symbols; visual PSNR/F columns copy RX1 raw placeholder only).",
        },
        "channels_forensic_addendum": addendum_by_ch,
        "high_noise_stress_point_sigma_1p85_AWGN": {
            "sigma": 1.85,
            "n_slots": int(len(y_ev)),
            "Nat10_Unc0_overall_top1_pct": 100.0 * float(np.mean(ev_unc0_hi["logits_r001"].argmax(1) == y_ev)),
            "Nat10_CFG2_overall_top1_pct": 100.0 * float(np.mean(ev_cfg2_hi["logits_r001"].argmax(1) == y_ev)),
            "RX4_CSIMAP_overall_top1_pct": 100.0 * float(np.mean(p_rx4_hi.argmax(1) == y_ev)),
            "TX3_1Bit_MaxCut2_overall_top1_pct": 100.0 * float(np.mean(out_1c_hi["probs"].argmax(1) == y_ev)),
            "TX4_2Bit_MaxCut4_overall_top1_pct": 100.0 * float(np.mean(out_2c_hi["probs"].argmax(1) == y_ev)),
            "TX1_4Bit_FairMAP_overall_top1_pct": 100.0 * float(np.mean(out_4f_hi["probs"].argmax(1) == y_ev)),
        },
    }
    dest = ROUND_DIR / "results" / "r020_stage5_forensic_addendum.json"
    dest.write_text(json.dumps(out_json, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("[R020 FORENSIC ADDENDUM PASS]", json.dumps(out_json["high_noise_stress_point_sigma_1p85_AWGN"], indent=2))
    print("C0 cal_conf composition:", json.dumps(addendum_by_ch["C0_AWGN"]["cal_conf_exact_composition"], indent=2))  # type: ignore[index]
    print("C1 cal_conf composition:", json.dumps(addendum_by_ch["C1_Fading_BurstErasure"]["cal_conf_exact_composition"], indent=2))  # type: ignore[index]


if __name__ == "__main__":
    main()
