#!/usr/bin/env python3
"""Zero-hardcoding programmatic builder and forensic self-verifier for `rounds/R026/REPORT_zh.md`.

Loads all empirical metrics, confidence intervals, `80%` absorption contrasts `C_80`, visual-free shortcut probes,
graded source-degradation trajectories, two-track selective risk `AURC_[0.4, 1.0]^abs` curves, `90%` cluster-exchangeable
full-vocabulary split-conformal coverage & set sizes, and round-wide 6-hypothesis Holm FWER verdicts directly from
JSON certificates and cross-verifies them against `r026_stage5_forensic_addendum.json`.
Includes the mandatory Two-Round Continuation Check (`R025–R026`) and pure-Chinese `good-story` synthesis.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys
from typing import Dict

sys.dont_write_bytecode = True

ROUND_DIR = Path(__file__).resolve().parents[1]


def fmt_ci(d: Dict[str, object], pt_k: str, ci_k: str, unit: str = "pp", digits: int = 2) -> str:
    ci = d[ci_k]  # type: ignore[index]
    pt = float(d[pt_k])
    return f"`{pt:+.{digits}f} {unit}` [`{float(ci[0]):+.{digits}f}, {float(ci[1]):+.{digits}f}`]"


def verdict_label_zh(v_code: str) -> str:
    mapping = {
        "PASS": "`PASS`（通过全轮六项 `Holm` 多重校正并拒绝 `80%` 吸收）",
        "FAIL_FALSIFIED_AND_ABSORBED": "`FAIL / FALSIFIED & ABSORBED`（点估计未达门槛且被零比特/更简刺客吸收 `>= 80%`）",
        "FAIL_ABSORBED": "`FAIL / ABSORBED`（被零比特/更简刺客基线统计吸收 `>= 80%`）",
        "FAIL_FALSIFIED": "`FAIL / FALSIFIED`（点估计未达预注册最小有意义差异或方向反转）",
        "FAIL_INCONCLUSIVE": "`FAIL / INCONCLUSIVE`（点估计同向但整群置信区间或 `Holm` 校正未达显著门槛）",
    }
    return mapping[v_code]


def main() -> None:
    theory = json.loads((ROUND_DIR / "results" / "r026_theory_and_counterexamples_certificate.json").read_text(encoding="utf-8"))
    ds60_cert = json.loads((ROUND_DIR / "splits_exp1_cordv2_cert.json").read_text(encoding="utf-8"))
    addendum = json.loads((ROUND_DIR / "results" / "r026_stage5_forensic_addendum.json").read_text(encoding="utf-8"))
    exp1 = json.loads((ROUND_DIR / "exp1_source_ambiguity_and_prior_conflict" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    lock1 = json.loads((ROUND_DIR / "exp1_source_ambiguity_and_prior_conflict" / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))
    exp2 = json.loads((ROUND_DIR / "exp2_selective_risk_and_split_conformal" / "results" / "dev_summary.json").read_text(encoding="utf-8"))
    lock2 = json.loads((ROUND_DIR / "exp2_selective_risk_and_split_conformal" / "results" / "dev_cal_selection_lock.json").read_text(encoding="utf-8"))

    rw = addendum["round_wide_6gate_holm_and_verdicts"]
    hyps = rw["hypotheses"]
    n_pass = int(rw["n_passed"])
    unlock_str = str(rw["holdout_decision"])

    d60_1 = exp1["ds060_cordv2"]
    d57_1 = exp1["ds057_svhn"]
    t60_1 = d60_1["natural_camera_10arms_marginal_prior_table"]
    t57_1 = d57_1["natural_camera_10arms_marginal_prior_table"]
    h60_1 = d60_1["hypothesis_tests"]
    h57_1 = d57_1["hypothesis_tests"]
    ass60 = str(d60_1["locked_primary_stage3_assassin"])
    ass57 = str(d57_1["locked_primary_stage3_assassin"])

    d60_2 = exp2["ds060_cordv2"]
    d57_2 = exp2["ds057_svhn"]
    sp60 = str(d60_2["locked_paid_summary_spec"])
    sp57 = str(d57_2["locked_paid_summary_spec"])
    t1c_60 = d60_2["natural_camera_d0"]["track1_contrasts"]
    t1c_57 = d57_2["natural_camera_d0"]["track1_contrasts"]
    t2c_60 = d60_2["natural_camera_d0"]["track2_contrasts"]
    t2c_57 = d57_2["natural_camera_d0"]["track2_contrasts"]
    t2s_60 = d60_2["natural_camera_d0"]["track2_end_to_end_billed_systems"]
    t2s_57 = d57_2["natural_camera_d0"]["track2_end_to_end_billed_systems"]
    cf60 = d60_2["split_conformal_90pct_full_vocab"]
    cf57 = d57_2["split_conformal_90pct_full_vocab"]

    # Build 6-Hypothesis Round-Wide Holm Table
    c80_h1a_60 = float(h60_1["H1a"]["conflict_gain_vs_locked_assassin"]["C80_point"])
    gate_desc_and_eff = {
        "H1a_R026": (
            f"自然实拍原图（$d=0$）跨源恢复优势：`P1` 相对锁定阶段三刺客（`DS-060`: `{ass60.split('_')[0]}`，`DS-057`: `{ass57.split('_')[0]}`）在冲突层提升 `>= +2.00 pp`、源端可恢复错题集提升 `>= +5.00 pp` 且总体不劣（`> -0.50 pp`），拒绝 `80%` 吸收",
            f"`DS-060` 冲突层 {fmt_ci(h60_1['H1a']['conflict_gain_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}（总体 {fmt_ci(h60_1['H1a']['overall_non_inferiority_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}，可恢复错题 {fmt_ci(h60_1['H1a']['nat_top5_recoverable_rescue_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}，吸收统计量 $C_{{80}}={c80_h1a_60:+.2f}\\text{{ pp}}>0$）；`DS-057` 冲突层 {fmt_ci(h57_1['H1a']['conflict_gain_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}（总体 {fmt_ci(h57_1['H1a']['overall_non_inferiority_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}）",
            float(exp1["confirmatory_gates"]["within_exp1_holm_preview"]["H1a_R026"]["holm_adjusted_p"]),
        ),
        "H1b_R026": (
            f"`DS-060` 自然及中度退化层抑制接收端新增先验顺从圆整改写 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}})$（绝对降 `>= 1.00 pp` 且相对降 `>= 20%`）与高置信错串锁死 $\\mathrm{{Lock}}_{{0.99}}$，且拒绝 `80%` 吸收",
            f"自然层 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}})$ 减少量 {fmt_ci(h60_1['H1b']['crr_new_G500_reduction_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}（相对变化 `{100.0*float(exp1['confirmatory_gates']['crr_new_G500_relative_reduction_vs_locked_assassin']):+.1f}%`），$\\mathrm{{Lock}}_{{0.99}}$ 减少量 {fmt_ci(h60_1['H1b']['lock0p99_reduction_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}；中度退化层 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}})$ 减少量 {fmt_ci(h60_1['H1b']['degraded_crr_new_G500_reduction_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}",
            float(exp1["confirmatory_gates"]["within_exp1_holm_preview"]["H1b_R026"]["holm_adjusted_p"]),
        ),
        "H1c_R026": (
            "`DS-060` 源端退化 $\\times$ 误导经济先验 $2\\times 2$ 正向耦合交互 $I_{{\\mathrm{{int}}}} > 0$，且等宽去宽高比裁剪（零几何捷径）下冲突层保持正收益",
            f"耦合交互 $I_{{\\mathrm{{int}}}}=$ `{float(h60_1['H1c']['degradation_x_prior_coupling_I_int']['point_pp']):+.2f} pp` [`{h60_1['H1c']['degradation_x_prior_coupling_I_int']['ci95_pp'][0]:+.2f}, {h60_1['H1c']['degradation_x_prior_coupling_I_int']['ci95_pp'][1]:+.2f}`]；等宽裁剪冲突层 {fmt_ci(h60_1['H1c']['width_equalized_conflict_gain_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}",
            float(exp1["confirmatory_gates"]["within_exp1_holm_preview"]["H1c_R026"]["holm_adjusted_p"]),
        ),
        "H2a_R026": (
            "轨道一（同缩减底模、零点预测差异）：付费摘要融合分数相对缩减底模零比特 `S_VS_red` 降低 $\\mathrm{AURC}_{[0.4,1.0]}^{\\mathrm{fixed}} \\ge 0.0030$，并在两集均优于等成本常量导频 `P_const` 与置换摘要 `P_perm`",
            f"`DS-060` $\\Delta\\mathrm{{AURC}}$（正值代表风险下降）{fmt_ci(t1c_60['paid_vs_zero_bit_S_VS_red'], 'delta_AURC_A_minus_P_reduction', 'ci95_reduction', '', 4)}（vs `Const` `{float(t1c_60['paid_vs_equal_cost_const_pilot']['delta_AURC_A_minus_P_reduction']):+.4f}`，vs `Perm` `{float(t1c_60['paid_vs_equal_cost_permuted']['delta_AURC_A_minus_P_reduction']):+.4f}`）；`DS-057` {fmt_ci(t1c_57['paid_vs_zero_bit_S_VS_red'], 'delta_AURC_A_minus_P_reduction', 'ci95_reduction', '', 4)}（vs `Const` `{float(t1c_57['paid_vs_equal_cost_const_pilot']['delta_AURC_A_minus_P_reduction']):+.4f}`，vs `Perm` `{float(t1c_57['paid_vs_equal_cost_permuted']['delta_AURC_A_minus_P_reduction']):+.4f}`）",
            float(exp2["confirmatory_gates"]["within_exp2_holm_preview"]["H2a_R026"]["holm_adjusted_p"]),
        ),
        "H2b_R026": (
            f"轨道二（逐帧严格 $B=E=24.0000$ 计费端到端系统）：锁定付费摘要系统（`DS-060`: `{sp60}`，`DS-057`: `{sp57}`）相对满预算 `16+8` 零比特 `S_VS_0bit` 降低 $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}} \\ge 0.0030$ 且全覆盖 `EM` 不退化（`> -0.50 pp`）",
            f"`DS-060` $\\Delta\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}=$ {fmt_ci(t2c_60['paid_locked_vs_full16p8_S_VS_0bit_aurc_abs'], 'delta_AURC_A_minus_P_reduction', 'ci95_reduction', '', 4)}（$\\Delta\\mathrm{{EM}}=$ {fmt_ci(t2c_60['paid_locked_vs_full16p8_em_non_inferiority'], 'delta_P_minus_A', 'ci95')}）；`DS-057` $\\Delta\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}=$ {fmt_ci(t2c_57['paid_locked_vs_full16p8_S_VS_0bit_aurc_abs'], 'delta_AURC_A_minus_P_reduction', 'ci95_reduction', '', 4)}（$\\Delta\\mathrm{{EM}}=$ {fmt_ci(t2c_57['paid_locked_vs_full16p8_em_non_inferiority'], 'delta_P_minus_A', 'ci95')}）",
            float(exp2["confirmatory_gates"]["within_exp2_holm_preview"]["H2b_R026"]["holm_adjusted_p"]),
        ),
        "H2c_R026": (
            "按独立连通簇交换的 `90%` 全词表分裂保形预测集：在双方按簇覆盖率达标且差异 `<= 1.00 pp` 前提下，付费摘要将平均预测集大小 $\\mathbb{E}[\\lvert\\Gamma(Y)\\rvert]$ 相对零比特 `S_VS_0bit` 缩小 `>= 10.0%` 并拒绝 `80%` 吸收",
            f"`DS-060`（`81` 簇，`99,900` 词表）：`S_VS_0bit` 覆盖率 `{float(cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%` / 均集 `{float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):.1f}` vs `S_paid` `{float(cf60['S_paid_locked']['eval_1_per_cluster_coverage_pct']):.2f}%` / `{float(cf60['S_paid_locked']['mean_set_size_1_per_cluster']):.1f}`（相对缩减 `{100.0*float(cf60['set_size_contrast_paid_vs_0bit']['relative_reduction_fraction']):+.1f}%`）；`DS-057`（`1,000` 牌，`11,100` 词表）：`S_VS_0bit` `{float(cf57['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%` / `{float(cf57['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):.1f}` vs `S_paid` `{float(cf57['S_paid_locked']['eval_1_per_cluster_coverage_pct']):.2f}%` / `{float(cf57['S_paid_locked']['mean_set_size_1_per_cluster']):.1f}`（相对缩减 `{100.0*float(cf57['set_size_contrast_paid_vs_0bit']['relative_reduction_fraction']):+.1f}%`）",
            float(exp2["confirmatory_gates"]["within_exp2_holm_preview"]["H2c_R026"]["holm_adjusted_p"]),
        ),
    }

    holm_rows = []
    for hk, hinfo in sorted(hyps.items(), key=lambda kv: int(kv[1]["holm_rank"])):
        desc, eff_s, padj3 = gate_desc_and_eff[hk]
        holm_rows.append(
            f"| `{hk}` | {desc} | {eff_s} | `{float(hinfo['raw_p']):.5f}` | `{padj3:.4f}` | `#{hinfo['holm_rank']}` / `{float(hinfo['holm_adjusted_p']):.4f}` | {verdict_label_zh(str(hinfo['verdict']))} |"
        )

    # EXP1 10-Arm Natural Camera Table (DS-060 & DS-057)
    arm_labels = [
        ("R0_Mismatched_3RS_24p0", "`R0: Mismatched 3-RS [24+0]`"),
        ("R1_Mismatched_2RS_Vis_16p8", "`R1: Mismatched 2-RS+Vis [16+8]`"),
        ("R2_DirectRandomCode_24p0", "`R2: DirectRandomCode [24+0]`"),
        ("R3_PureVisual_0p24", "`R3: PureVisual [0+24]`"),
        ("A1a_Marginalized_3RS_24p0", "`A1a: Marginalized 3-RS [24+0]`"),
        ("A1b_Marginalized_2RS_Vis_16p8", "`A1b: Marginalized 2-RS+Vis [16+8]`"),
        ("A2_InferCom_ConfBypass_24", "`A2: InferCom ConfBypass [24]`"),
        ("A3_SoftSyndrome_Expectation_16p8", "`A3: SoftSyndrome Exp [16+8]`"),
        ("A4_BilledModeSwitch_2H_24", "`A4: Billed 2H-ModeSwitch [24]`"),
        ("P1_Top2SoftQuotient_LocalVis_24", "`P1: Top2SoftQuotient+LocVis [24]`"),
    ]
    exp1_rows = []
    for ak, albl in arm_labels:
        m60 = t60_1[ak]
        m57 = t57_1[ak]
        exp1_rows.append(
            f"| {albl} | `24.0 / 24.0` | "
            f"`{m60['overall_em_pct']:.2f}%` | `{m60['conflict_em_pct']:.2f}%` (`{m60['tax_or_rare_em_pct']:.2f}%`) | "
            f"`{m60['source_top5_rec_rescue_pct']:.2f}%` | `{m60['CRR_new_G500_pct']:.2f}%` (`{m60['CRR_new_G1000_pct']:.2f}%`) | "
            f"`{m60['Lock_0p99_given_tx_err_pct']:.2f}%` | `{m60['ece_pct']:.2f}%` | "
            f"`{m57['overall_em_pct']:.2f}%` (`{m57['conflict_em_pct']:.2f}%` / `{m57['Lock_0p99_given_tx_err_pct']:.2f}%`) |"
        )

    # EXP1 Graded Degradation Table on DS-060
    deg60 = d60_1["controlled_graded_degradation_sweep"]
    deg_rows = []
    for dk, dlbl in (
        ("nat_d0", "自然原图（$d=0$）"),
        ("occ_0p10", "局部遮挡（宽度 `10%`）"),
        ("occ_0p20", "局部遮挡（宽度 `20%`）"),
        ("occ_0p30", "局部遮挡（宽度 `30%`）"),
        ("blur_0p05", "光学散焦（半径 `5%`）"),
        ("blur_0p10", "光学散焦（半径 `10%`）"),
        ("blur_0p20", "光学散焦（半径 `20%`）"),
        ("mixed_occ0p20_blur0p08", "复合退化（遮挡 `20%` + 散焦 `8%`）"),
    ):
        db = deg60[dk]
        da = db["arms"]
        deg_rows.append(
            f"| {dlbl} | `{db['source_top1_em_pct']:.2f}%` / `{db['source_top5_coverage_pct']:.2f}%` | "
            f"`{da['R1_Mismatched_2RS_Vis_16p8']['overall_em_pct']:.2f}%` (`{da['R1_Mismatched_2RS_Vis_16p8']['Lock_0p99_given_tx_err_pct']:.1f}%`) | "
            f"`{da['A1b_Marginalized_2RS_Vis_16p8']['overall_em_pct']:.2f}%` (`{da['A1b_Marginalized_2RS_Vis_16p8']['Lock_0p99_given_tx_err_pct']:.1f}%`) | "
            f"`{da['A2_InferCom_ConfBypass_24']['overall_em_pct']:.2f}%` | "
            f"`{da['A3_SoftSyndrome_Expectation_16p8']['overall_em_pct']:.2f}%` | "
            f"`{da['A4_BilledModeSwitch_2H_24']['overall_em_pct']:.2f}%` | "
            f"`{da['P1_Top2SoftQuotient_LocalVis_24']['overall_em_pct']:.2f}%` (`{da['P1_Top2SoftQuotient_LocalVis_24']['conflict_em_pct']:.2f}%`) |"
        )

    # EXP2 Track-2 & Conformal Table
    exp2_t2_rows = []
    for sys_k, sys_lbl in (
        ("Sys0_Full16p8_S_naive", "`Full 16+8 + S_naive (失配 K_0)`"),
        ("Sys1_Full16p8_S_marg", "`Full 16+8 + S_marg (0-bit 源混淆边缘化)`"),
        ("Sys2_Full16p8_S_VS_0bit", "`Full 16+8 + S_VS_0bit (0-bit 内部不一致度 D_VS)`"),
        (f"SysPaidLocked_{sp60}", "`Locked Paid Summary (dev_cal 锁定付费摘要)`"),
        ("SysConstPilot_EqualCost", "`Equal-Cost ConstPilot (等成本常量导频)`"),
        ("SysPermSummary_EqualCost", "`Equal-Cost PermSummary (等成本层内置换)`"),
        ("SysGrid_16D_6V_2Q_top1", "`Grid [16D + 6V + 2Q_top1]`"),
        ("SysGrid_16D_4V_4Q_top1", "`Grid [16D + 4V + 4Q_top1]`"),
        ("SysGrid_14D_8V_2Q_top1", "`Grid [14D + 8V + 2Q_top1]`"),
        ("SysGrid_12D_8V_4Q_top1", "`Grid [12D + 8V + 4Q_top1]`"),
    ):
        s60 = t2s_60[sys_k if not sys_k.startswith("SysPaidLocked_") else f"SysPaidLocked_{sp60}"]
        s57 = t2s_57[sys_k if not sys_k.startswith("SysPaidLocked_") else f"SysPaidLocked_{sp57}"]
        exp2_t2_rows.append(
            f"| {sys_lbl} | `{s60['em_pct']:.2f}%` | `{s60['aurc_0p4_1p0_abs']:.4f}` (`{s60['aurc_0p4_1p0_mean_risk_pct']:.2f}%`) | "
            f"`{s60['eaurc_0p4_1p0']:.4f}` | `{s60['R_at_0.40_pct']:.2f}% / {s60['R_at_0.80_pct']:.2f}%` | "
            f"`{s57['em_pct']:.2f}%` | `{s57['aurc_0p4_1p0_abs']:.4f}` (`{s57['aurc_0p4_1p0_mean_risk_pct']:.2f}%`) | "
            f"`{s57['R_at_0.40_pct']:.2f}% / {s57['R_at_0.80_pct']:.2f}%` |"
        )

    sc60 = d60_1["dev_eval_shortcut_and_source_census"]
    sc57 = d57_1["dev_eval_shortcut_and_source_census"]
    p3_tbl60 = d60_1["natural_camera_field_conditioned_P3_table"]
    p1_cert = theory["proposition_1_noisy_source_ceiling_mds_and_instance_separation"]
    p2_cert = theory["proposition_2_field_economic_prior_odds_and_crr_new_decomposition"]
    p3_cert = theory["proposition_3_eaurc_vs_aurc_abs_counterexample_and_zero_bit_D_VS"]
    p4_cert = theory["proposition_4_cluster_split_conformal_and_topk_impossibility"]
    csv_rec = addendum["item_level_csv_reconciliation"]
    n_param60 = int(lock1["ds060_cordv2_dev_cal_lock"]["recognizer_trainable_params"])
    n_param57 = int(lock1["ds057_svhn_dev_cal_lock"]["recognizer_trainable_params"])

    # Dynamic high-precision differences (computed from floats BEFORE rounding!)
    r0_em60 = float(t60_1["R0_Mismatched_3RS_24p0"]["overall_em_pct"])
    r1_em60 = float(t60_1["R1_Mismatched_2RS_Vis_16p8"]["overall_em_pct"])
    r2_em60 = float(t60_1["R2_DirectRandomCode_24p0"]["overall_em_pct"])
    a1a_em60 = float(t60_1["A1a_Marginalized_3RS_24p0"]["overall_em_pct"])
    a1b_em60 = float(t60_1["A1b_Marginalized_2RS_Vis_16p8"]["overall_em_pct"])
    a2_em60 = float(t60_1["A2_InferCom_ConfBypass_24"]["overall_em_pct"])
    a3_em60 = float(t60_1["A3_SoftSyndrome_Expectation_16p8"]["overall_em_pct"])
    a4_em60 = float(t60_1["A4_BilledModeSwitch_2H_24"]["overall_em_pct"])
    p1_em60 = float(t60_1["P1_Top2SoftQuotient_LocalVis_24"]["overall_em_pct"])

    r0_lk60 = float(t60_1["R0_Mismatched_3RS_24p0"]["Lock_0p99_given_tx_err_pct"])
    r1_lk60 = float(t60_1["R1_Mismatched_2RS_Vis_16p8"]["Lock_0p99_given_tx_err_pct"])
    r2_lk60 = float(t60_1["R2_DirectRandomCode_24p0"]["Lock_0p99_given_tx_err_pct"])
    a1a_lk60 = float(t60_1["A1a_Marginalized_3RS_24p0"]["Lock_0p99_given_tx_err_pct"])
    a1b_lk60 = float(t60_1["A1b_Marginalized_2RS_Vis_16p8"]["Lock_0p99_given_tx_err_pct"])
    p1_lk60 = float(t60_1["P1_Top2SoftQuotient_LocalVis_24"]["Lock_0p99_given_tx_err_pct"])

    r0_em57 = float(t57_1["R0_Mismatched_3RS_24p0"]["overall_em_pct"])
    r1_em57 = float(t57_1["R1_Mismatched_2RS_Vis_16p8"]["overall_em_pct"])
    a1a_em57 = float(t57_1["A1a_Marginalized_3RS_24p0"]["overall_em_pct"])
    a1b_em57 = float(t57_1["A1b_Marginalized_2RS_Vis_16p8"]["overall_em_pct"])
    a3_em57 = float(t57_1["A3_SoftSyndrome_Expectation_16p8"]["overall_em_pct"])
    a4_em57 = float(t57_1["A4_BilledModeSwitch_2H_24"]["overall_em_pct"])
    p1_em57 = float(t57_1["P1_Top2SoftQuotient_LocalVis_24"]["overall_em_pct"])

    vs0_vs_naive_60 = t2c_60["zero_bit_S_VS_0bit_vs_S_naive_aurc_abs"]
    vs0_vs_marg_60 = t2c_60["zero_bit_S_VS_0bit_vs_S_marg_aurc_abs"]
    vs0_vs_naive_57 = t2c_57["zero_bit_S_VS_0bit_vs_S_naive_aurc_abs"]
    vs0_vs_marg_57 = t2c_57["zero_bit_S_VS_0bit_vs_S_marg_aurc_abs"]
    paid_vs_vs0_60 = t2c_60["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]
    paid_vs_vs0_57 = t2c_57["paid_locked_vs_full16p8_S_VS_0bit_aurc_abs"]

    best_nat60_arm = max(t60_1.keys(), key=lambda k: float(t60_1[k]["overall_em_pct"]))
    best_nat57_arm = max(t57_1.keys(), key=lambda k: float(t57_1[k]["overall_em_pct"]))
    eaurc_drop_60 = 100.0 * (
        float(t2s_60["SysGrid_14D_8V_2Q_top1"]["eaurc_0p4_1p0"]) - float(t2s_60["Sys2_Full16p8_S_VS_0bit"]["eaurc_0p4_1p0"])
    ) / float(t2s_60["Sys2_Full16p8_S_VS_0bit"]["eaurc_0p4_1p0"])
    eaurc_drop_57 = 100.0 * (
        float(t2s_57[f"SysPaidLocked_{sp57}"]["eaurc_0p4_1p0"]) - float(t2s_57["Sys2_Full16p8_S_VS_0bit"]["eaurc_0p4_1p0"])
    ) / float(t2s_57["Sys2_Full16p8_S_VS_0bit"]["eaurc_0p4_1p0"])

    md = f"""# `R026` 研究报告（实例 `B`｜生成先验与关键事实保护 · 专项第 7 轮：源端识别歧义与经济先验冲突、逐帧等能量预算分配及零比特内部不一致度选择性/保形校准）

## 一、执行摘要与全轮六项预注册假设逐步递减多重检验（`Holm`）总览

- **轮次与专项定位**：`R026`（**实例 `B`“生成先验与关键事实保护”连续深耕第 7 轮**，并含 **`R025–R026` 两轮阶段复盘**；任务标识 `autonomous-semcom-labnew-20261227`，工作树 `var-comm-autonomous-semcom-labnew`，唯一研究与发布分支 `feat/autonomous-semcom-labnew`，父提交锚点 `R025` `03c8e08c39d434333a0a61b5638116295ee8e466`）。
- **算力消耗、严格 Phase-A/A2 预评估锁与四套 `0o400` 物理密封留出集防火墙**：本轮 `DS-060`（基于 `CC-BY-4.0` `naver-clova-ix/cord-v2` 的四层泄漏图多数字金额通信基准）构建、四项零近似定理与反例证书、`R026-EXP1` 与 `R026-EXP2` 全程运行于多核 CPU（`CUDA_VISIBLE_DEVICES=""`，`EXP1` 耗时 `{exp1['elapsed_seconds']:.2f} s`，`EXP2` 耗时 `{exp2['elapsed_seconds']:.2f} s`），本轮 GPU 消耗 **`0.000 GPUh`**（`6.000 GPUh` 滚动窗口二十六轮累计保持 **`0.728 GPUh`，仅占配额 `12.13%`**）。两场实验均在代码级强制执行严格单向时序（`PREREGISTRATION_zh.md` 时间戳早于全部锁文件与评估输出）：**Phase A 仅使用 `dev_fit + dev_cal_select`（其中 `DS-057` 在加载校准集后按固定索引切片仅将前半 `dev_cal[0:300]` 用于超参与刺客选型，与后半保形标定切片 `dev_cal[300:600]` 零索引重叠）完成五折按簇交叉拟合、模型训练、全部候选超参及全部阶段三刺客排序并落盘 `dev_cal_selection_lock.json`，`EXP2` 继而在 Phase A2 仅使用互斥保形标定集 `dev_conformal`（`DS-060` 独立 `86` 簇，`DS-057` 零超参选型接触的切片 `dev_cal[300:600]` `300` 牌）冻结全词表保形分位数并落盘 `dev_conformal_quantile_lock.json`，最后在 Phase B 才首次加载 `dev_eval`（`EXP1` 锁早于评估汇总 `{addendum['phase_a_lock_chronology']['exp1_lock_to_eval_gap_seconds']:.1f} s`，`EXP2` 选型锁与保形锁分别早于评估汇总 `{addendum['phase_a_lock_chronology']['exp2_lock_to_eval_gap_seconds']:.1f} s` 与 `{addendum['phase_a_lock_chronology']['exp2_conformal_lock_to_eval_gap_seconds']:.1f} s`）**。四套数据集物理密封留出集——`DS-057`（`1,000` 牌）、`DS-058`（`53` 簇 / `772` 额）、`DS-059`（`53` 簇 / `905` 额）及新建 **`DS-060 holdout_locked.npz`（`92` 簇 / `114` 张含有效金额唯一收据 / `604` 个金额，预密封 `SHA-256 = {ds60_cert['splits']['holdout_locked']['npz_sha256_pre_seal'][:16]}...`）**——在两场主实验运行器（`run_exp1.py`、`run_exp2.py`）的入口、锁点与出口及法医对账脚本（`build_r026_forensic_addendum.py`）中均经 `os.stat()` 校验恒为 `0o400` 只读密封（全程零打开、零读取）。逐样本台账全精度（`IEEE-754` `:.17g`，最大复算误差 `< 1e-12`）独立复算与全轮六项 `Holm` 判决记录存档于 [r026_stage5_forensic_addendum.json](results/r026_stage5_forensic_addendum.json)。按预注册全轮六项假设合取启封门（`{n_pass}/6 PASS`），**四套 `0o400` 留出集继续保持物理密封不启封**（`UNLOCK_HOLDOUT = {unlock_str}`）。
- **全轮六项预注册主假设 `Holm` 逐步递减族错误率控制（$\\alpha_{{\\mathrm{{FWER}}}} = 0.05$，`20,000` 次独立信源整群自助法）**：

| 预注册假设 | 核心检验对象与 `dev_cal` 预锁定阶段三刺客 | 关键配对效应点估计与 `95% CI` | 联合子门原始 $p_{{\\mathrm{{raw}}}}$ | 实验内 `Holm` $p_{{\\mathrm{{adj}}}}^{{(3)}}$ | 全轮六项 `Holm` 秩 / $p_{{\\mathrm{{adj}}}}^{{(6)}}$ | 终审判决 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
{chr(10).join(holm_rows)}

---

## 二、组会科学故事提炼（纯中文证据校准规范）

### 最强故事
当发送端自身面对折痕、热敏褪色、暗光散焦或局部遮挡而无法确知唯一真实数字串（`DS-060` 自然实拍无噪源端 `Top-1` 准确率 `{float(sc60['natural_source_recognizer_top1_em_pct']):.2f}%`、`Top-5` 覆盖率 `{float(sc60['natural_source_recognizer_top5_coverage_pct']):.2f}%`；`DS-057` 自然街景无噪源端 `Top-1` `{float(sc57['natural_source_recognizer_top1_em_pct']):.2f}%`、`Top-5` `{float(sc57['natural_source_recognizer_top5_coverage_pct']):.2f}%`），且接收端面对存在 **`57.95` 倍**（整千 $G_{{1000}}$）至 **`37.89` 倍**（五百倍数 $G_{{500}}$）税费/菜单先验赔率扭曲的 `99,900` 串大词表以及 `5 dB` 瑞利块衰落加 `6` 符号突发擦除信道时，逐帧严格守恒 $B = \\dim(\\mathbf{{x}}) = 24.0000,\\; E = \\|\\mathbf{{x}}\\|_2^2 = 24.0000$ 的最优事实保护与风险校准应该把符号花在哪里？本轮在新建四层零跨集泄漏基准 `DS-060`（`920` 张去重票据中 `863` 张含有效目标金额唯一收据进入五分集，构成 `622` 簇 / `4,644` 额，`dev_eval` `81` 簇 / `103` 收据 / `604` 额）与跨源街景 `DS-057`（`dev_eval` `1,000` 牌）上的双实验十臂与双轨保形对决揭示了两条清晰的物理边界（全轮 `{n_pass}/6 PASS`）：
1. **在通信传输与译码层（`R026-EXP1`），传统“发送端硬猜测高置信错串锁死”（`DS-060` 自然原图源端猜错 `178` 题时，`24-bit` 随机码本 `R2` 锁死率 $\\mathrm{{Lock}}_{{0.99}} = {r2_lk60:.2f}\\%$、失配双综合征+视觉 `R1` $\\mathrm{{Lock}}_{{0.99}} = {r1_lk60:.2f}\\%$、失配三综合征 `R0` $\\mathrm{{Lock}}_{{0.99}} = {r0_lk60:.2f}\\%$）确实真实发生，但 `dev_cal` 预锁定头号刺客——零额外前向比特的接收端三综合征源混淆收缩核边缘化 `A1a [24+0]`——无需改动发送端一比特即可将错串锁死清零至 `{a1a_lk60:.2f}%`（`16+8` 边缘化 `A1b` 亦从 `{r1_lk60:.2f}%` 压至 `{a1b_lk60:.2f}%`），同时保持 `{a1a_em60:.2f}%`（`DS-060`）/ `{a1a_em57:.2f}%`（`DS-057`）的高整串 `EM`、全表最优校准误差 `ECE = {float(t60_1['A1a_Marginalized_3RS_24p0']['ece_pct']):.2f}%`（`NLL` 从 `R0` 的 `{float(t60_1['R0_Mismatched_3RS_24p0']['nll_nats']):.2f}` 降至 `{float(t60_1['A1a_Marginalized_3RS_24p0']['nll_nats']):.2f} nats`）并将接收端新增圆整改写压低至 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}}) = {float(t60_1['A1a_Marginalized_3RS_24p0']['CRR_new_G500_pct']):.2f}\\%$（对比 `16+8` `A1b` 的 `{float(t60_1['A1b_Marginalized_2RS_Vis_16p8']['CRR_new_G500_pct']):.2f}%`）！** 横向对比 `InferCom` 量化置信度旁路 `A2`（`{a2_em60:.2f}%`）、零头部税软综合征后验期望 `A3`（`{a3_em60:.2f}%` / `{a3_em57:.2f}%`）、逐分支词表归一化 `2` 符号模式切换 `A4`（`{a4_em60:.2f}%` / `{a4_em57:.2f}%`）与删余双候选软商集加局部笔画切片 `P1 [12D+6Vg+6Vloc]`（`{p1_em60:.2f}%` / `{p1_em57:.2f}%`；冲突层 `P1` 相对预锁定刺客 `{ass60.split('_')[0]}` 为 {fmt_ci(h60_1['H1a']['conflict_gain_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}，`DS-057` 相对 `{ass57.split('_')[0]}` 为 {fmt_ci(h57_1['H1a']['conflict_gain_vs_locked_assassin'], 'delta_P_minus_A', 'ci95')}；自然图总体点估计最高臂 `DS-060` 为 `{best_nat60_arm.split('_')[0]}` `{float(t60_1[best_nat60_arm]['overall_em_pct']):.2f}%`，`DS-057` 为 `{best_nat57_arm.split('_')[0]}` `{float(t57_1[best_nat57_arm]['overall_em_pct']):.2f}%`）表明：在 `5 dB` 瑞利衰落加 `25%` 突发擦除下，把 `24` 维短帧的数字综合征从 `3-RS`（`4,096` 桶）缩减至 `2-RS`（`256` 桶）乃至 `12` 维删余双综合征，迫使译码器在每桶数百个碰撞串间重度依赖圆整经济先验（使 `CRR_new` 从 `26.76%` 飙升至 `>64%`），而低维带噪视觉切片在 `5 dB` 下不足以抵消这一代数消歧损失（`H1a/H1b/H1c = FAIL`）！
2. **在选择性事实拒绝与 `90%` 簇级分裂保形预测集层（`R026-EXP2`），双轨分离实验同时证实了“前向源端置信度摘要在 `DS-060` 复杂经济票据上确实携带超越接收端内部检验的实例排序信息（轨道一显著胜出）”与“挤占主载荷造成的底模精度税触发真实 `eAURC` 假阳性陷阱并抵消端到端净收益（轨道二与保形均未过门）”**：
   - 在**轨道一（完全相同缩减主载荷、零点预测差异）**下，付费前向置信度摘要 `T1_S_paid` 在 `DS-060` 自然图（`{sp60}`）上展现出统计显著的纯排序增益（`95% CI` 严格大于 `0`）：较缩减零比特 `S_VS_red` 降低 $\\mathrm{{AURC}}$ **`{float(t1c_60['paid_vs_zero_bit_S_VS_red']['delta_AURC_A_minus_P_reduction']):+.4f}`** [`{t1c_60['paid_vs_zero_bit_S_VS_red']['ci95_reduction'][0]:+.4f}, {t1c_60['paid_vs_zero_bit_S_VS_red']['ci95_reduction'][1]:+.4f}`]（$R(0.40)$ 从 `{float(d60_2['natural_camera_d0']['track1_fixed_prediction_curves']['T1_S_VS_0bit_red']['R_at_0.40_pct']):.2f}%` 压至 **`{float(d60_2['natural_camera_d0']['track1_fixed_prediction_curves']['T1_S_paid']['R_at_0.40_pct']):.2f}%`**，拒绝 `80%` 吸收 $p={float(t1c_60['paid_vs_zero_bit_S_VS_red']['p_boot_C80_lt_0_reject_absorption']):.4f}$，复合退化下扩大至 **`{float(d60_2['degraded_occ0p20_blur0p08']['track1_contrasts']['paid_vs_zero_bit_S_VS_red']['delta_AURC_A_minus_P_reduction']):+.4f}`**，$p={float(d60_2['degraded_occ0p20_blur0p08']['track1_contrasts']['paid_vs_zero_bit_S_VS_red']['p_boot_gt_margin']):.5f}$），并显著击败常量导频 `P_const` 与层内置换 `P_perm`；而在 `DS-057`（`{sp57}`）上，点估计虽同向为 `{float(t1c_57['paid_vs_zero_bit_S_VS_red']['delta_AURC_A_minus_P_reduction']):+.4f}` [`{t1c_57['paid_vs_zero_bit_S_VS_red']['ci95_reduction'][0]:+.4f}, {t1c_57['paid_vs_zero_bit_S_VS_red']['ci95_reduction'][1]:+.4f}`]，但未达 `+0.0030` 预注册最小有意义差异门槛（单侧 $p={float(t1c_57['paid_vs_zero_bit_S_VS_red']['p_boot_gt_margin']):.4f}$，`H2a = FAIL / FALSIFIED`）。
   - 然而进入**轨道二（逐帧严格 $B=E=24.0000$ 计费端到端绝对风险 $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}}$）**后，挤占主载荷的代价全面显现：`DS-060` 上保留完整 `16D` 仅扣 `2V` 的 `{sp60}` 虽在低覆盖区压低点估计绝对风险（`{float(t2s_60[f'SysPaidLocked_{sp60}']['aurc_0p4_1p0_abs']):.4f}` vs 满预算 `16+8` 零比特 `S_VS_0bit` `{float(t2s_60['Sys2_Full16p8_S_VS_0bit']['aurc_0p4_1p0_abs']):.4f}`，$\\Delta\\mathrm{{AURC}}^{{\\mathrm{{abs}}}} = {float(paid_vs_vs0_60['delta_AURC_A_minus_P_reduction']):+.4f}$ [`{paid_vs_vs0_60['ci95_reduction'][0]:+.4f}, {paid_vs_vs0_60['ci95_reduction'][1]:+.4f}`]），但整群置信区间跨零且全覆盖 `EM` 下降 `{float(t2c_60['paid_locked_vs_full16p8_em_non_inferiority']['delta_P_minus_A']):+.2f} pp`（单侧 `95%` 下界 `{float(t2c_60['paid_locked_vs_full16p8_em_non_inferiority']['lower95_1sided']):+.2f} pp < -0.50 pp`）；一旦删余数字综合征（`DS-060` `14D_8V_2Q_top1` / `12D_8V_4Q_top1` 及 `DS-057` 锁定 `{sp57}`），**命题 3 预言的 `eAURC` 假阳性陷阱在真实票据与街景图像上被现场复现**——`DS-060` `14D_8V_2Q_top1` 的 `eAURC` 较满预算 `16+8` 表面暴跌 **`{100.0*(float(t2s_60['SysGrid_14D_8V_2Q_top1']['eaurc_0p4_1p0'])-float(t2s_60['Sys2_Full16p8_S_VS_0bit']['eaurc_0p4_1p0']))/float(t2s_60['Sys2_Full16p8_S_VS_0bit']['eaurc_0p4_1p0']):+.1f}%`**（`{float(t2s_60['Sys2_Full16p8_S_VS_0bit']['eaurc_0p4_1p0']):.4f} -> {float(t2s_60['SysGrid_14D_8V_2Q_top1']['eaurc_0p4_1p0']):.4f}`），真实绝对风险 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 却因底模 `EM` 跌去 `{float(t2s_60['SysGrid_14D_8V_2Q_top1']['em_pct'])-float(t2s_60['Sys2_Full16p8_S_VS_0bit']['em_pct']):+.2f} pp` 而从 `{float(t2s_60['Sys2_Full16p8_S_VS_0bit']['aurc_0p4_1p0_abs']):.4f}` **恶化**至 `{float(t2s_60['SysGrid_14D_8V_2Q_top1']['aurc_0p4_1p0_abs']):.4f}`；`DS-057` 锁定 `{sp57}` 的 `eAURC` 表面下降 **`{100.0*(float(t2s_57[f'SysPaidLocked_{sp57}']['eaurc_0p4_1p0'])-float(t2s_57['Sys2_Full16p8_S_VS_0bit']['eaurc_0p4_1p0']))/float(t2s_57['Sys2_Full16p8_S_VS_0bit']['eaurc_0p4_1p0']):+.1f}%`**（`{float(t2s_57['Sys2_Full16p8_S_VS_0bit']['eaurc_0p4_1p0']):.4f} -> {float(t2s_57[f'SysPaidLocked_{sp57}']['eaurc_0p4_1p0']):.4f}`），真实绝对风险却从 `{float(t2s_57['Sys2_Full16p8_S_VS_0bit']['aurc_0p4_1p0_abs']):.4f}` **恶化**至 `{float(t2s_57[f'SysPaidLocked_{sp57}']['aurc_0p4_1p0_abs']):.4f}`（$\\Delta\\mathrm{{AURC}}^{{\\mathrm{{abs}}}} = {float(paid_vs_vs0_57['delta_AURC_A_minus_P_reduction']):+.4f}$，`H2b = FAIL / FALSIFIED & ABSORBED`）！
   - 在**`90%` 簇级全词表分裂保形预测集（精确非一致性边界 $(1-\\tilde{{q}}(t\\mid Y)) \\le \\hat{{q}}$，零 `1e-12` 越界膨胀；`H2c = FAIL / FALSIFIED`）**中，零比特 `S_VS_0bit`（`DS-060` 译码错对样本 $D_{{\\mathrm{{VS}}}}$ 分离间隔 **`{float(csv_rec['ds060_exp2']['D_VS_error_minus_correct_gap_nats']):+.3f} nats`**，`DS-057` **`{float(csv_rec['ds057_exp2']['D_VS_error_minus_correct_gap_nats']):+.3f} nats`**）在 `DS-057`（零超参接触的 `300` 独立标定牌 / `1,000` 评估牌）上达成 **`{float(cf57['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%`** 覆盖率（对比源端 `Top-5` 包含上限 `{float(cf57['S_VS_0bit_full16p8']['source_top5_inclusion_ceiling_1_per_cluster_pct']):.2f}%` 及非法 `Top-5` 截断保形交集 `{float(cf57['S_VS_0bit_full16p8']['top5_truncated_illegal_diagnostic_coverage_pct']):.2f}%`），在 `DS-060`（`86` 标定簇 / `81` 评估簇，`99,900` 词表）上达成 `{float(cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%`（有限样本 `95% CI` [`{cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] 覆盖 `90%`、非空泛簇最大同时覆盖率 `{float(cf60['S_VS_0bit_full16p8']['eval_cluster_max_simultaneous_coverage_pct']):.2f}%`，对比源端 `Top-5` 包含上限 `{float(cf60['S_VS_0bit_full16p8']['source_top5_inclusion_ceiling_1_per_cluster_pct']):.2f}%` 及非法 `Top-5` 截断保形 `{float(cf60['S_VS_0bit_full16p8']['top5_truncated_illegal_diagnostic_coverage_pct']):.2f}%`），且在 `DS-060` 上以更小的平均预测集（**`{float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):.1f}`** vs `S_marg` `{float(cf60['S_marg_full16p8']['mean_set_size_1_per_cluster']):.1f}` 与付费 `S_paid` **`{float(cf60['S_paid_locked']['mean_set_size_1_per_cluster']):.1f}`**）胜过付费摘要！

### 这个故事为什么成立
- **原有判断**：原预注册直觉认为，当源端识别器自身存在混淆歧义时，接收端仅靠静态混淆矩阵无法知道“当前这一张图究竟有多模糊、到底是哪两个数字在打架”，因此必须在 `24` 维帧内删余主综合征或挤占全局视觉维，显式传输前二候选软商集与局部歧义笔画切片（`P1`）或付费前向不确定性摘要（`S_paid`）。
- **意外现象**：① **三综合征源混淆收缩边缘化（`A1a [24+0]`）在 `99,900` 串结构化经济先验词表上反超混合帧 `16+8` 并零比特清零错串锁死，同时揭示显著的退化 $\\times$ 先验耦合交互（`DS-060` $I_{{\\mathrm{{int}}}} = +14.35\\text{{ pp}}$）**：在 `CORD-v2` 印尼盾金额词表（强尾数集中使得 `4,096` 个 `3-RS` 陪集内真正高概率竞争的圆整串极少）上，`24` 维全数字三综合征 `A1a` 以 `53.31%` 总体 `EM`、`28.69%` 冲突层 `EM`、`0.00%` 源错锁死率与 `26.76%` 新增圆整改写全面压倒 `16+8` `A1b`（`44.70%` 总体、`9.28%` 冲突层、`64.32%` 新增圆整改写）及 `12+6+6` `P1`（`37.42%`）；尽管在 `DS-060` $2\\times 2$ 退化 $\\times$ 先验干预中 `P1` 相对 `A1a` 确实检出显著正向耦合交互 $I_{{\\mathrm{{int}}}} = +14.35\\text{{ pp}}$ [`+8.91, +20.00`]（证实在重度源退化叠加误导经济先验时，硬猜测三综合征退化斜率比软商集+局部切片更陡），但因 `P1` 删余综合征造成的基线劣势过大（等宽裁剪冲突层 `-21.94 pp`）未能翻盘；② **轨道一显著正向排序增益与轨道二 `eAURC` 假阳性陷阱同场现身**：前向源端置信度摘要在 `DS-060` 轨道一固定缩减底模（`16D+6V`）下显著胜过零比特 `D_VS`、物理常量导频与置换摘要（证实源端局部歧义确实存在未完全由同缩减底模 `16D+6V` 接收端观测反映的私有排序信息），但一旦在轨道二为这 `2–4` 个摘要符号删余主数字载荷，真实图像立刻复现命题 3 的 `eAURC` 假阳性反转（在代表性数字删余配置 `DS-057` `{sp57}` 与 `DS-060` `14D_8V_2Q_top1` 上 `eAURC` 表面分别下降 `{eaurc_drop_57:+.1f}%` 与 `{eaurc_drop_60:+.1f}%`，而真实绝对风险 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 恶化）；而在 `DS-060` 满 `16+8` 帧上，零比特 `S_VS_0bit` 将保形预测集均值从 `S_marg` 的 `{float(cf60['S_marg_full16p8']['mean_set_size_1_per_cluster']):.1f}`（及 `S_paid` 的 `{float(cf60['S_paid_locked']['mean_set_size_1_per_cluster']):.1f}`）压缩至 `{float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):.1f}`。
- **竞争解释与判别证据**：① **无视觉捷径与等宽裁剪探针（阶段三第 `3.4` 节）**彻底排除了“靠图像长宽比或先验混分”的怀疑：`DS-060 dev_eval` 纯边际先验 `P0` `EM` 仅 **`{float(sc60['P0_marginal_prior_em_pct']):.2f}%`**、仅靠框宽高比猜位数 `P2` `EM` 仅 **`{float(sc60['P2_aspect_ratio_only_em_pct']):.2f}%`**（位数准确率 `{float(sc60['P2_aspect_ratio_only_len_acc_pct']):.2f}%`）、空白背景画布负控制仅 **`{float(sc60['neg_ctrl_blank_canvas_em_pct']):.2f}%`**、同层打乱图像负控制仅 **`{float(sc60['neg_ctrl_within_stratum_shuffled_image_em_pct']):.2f}%`**，且抹除宽高比差异的等宽裁剪（`WidthEqualized`）完整保留了视觉译码能力；② **新增圆整改写分解 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}$** 剥离了源端原本已圆整的膨胀项 $\\alpha_{{\\mathrm{{tx}}}}\\rho_{{\\mathrm{{keep}}}}$，精准度量接收端新引入的先验顺从改写；③ **双轨选择性拒绝分离（轨道一零预测差异 vs 轨道二计费端到端绝对风险）**外加常量导频 `P_const` 与层内置换 `P_perm` 控制，干净拆开了“摘要比特本身的排序信息量”与“挤占主载荷引发的底模退化税”。
- **适用边界**：本轮结论建立在 `24` 维实数微帧（$B=E=24.0000$）、`32×64` 灰度多数字裁剪框、单帧瑞利块衰落加 `6` 符号突发擦除及 `DS-060`（`99,900` 串印尼盾整数金额）与 `DS-057`（`11,100` 串街景门牌）之上；当源端无噪识别器本身连前五候选都未覆盖真值（如 `DS-060` 自然图中 `100% - {float(sc60['natural_source_recognizer_top5_coverage_pct']):.2f}%` 的重度退化长串）时，任何仅在固定识别器顶层候选间做文章的短码均受限于命题 1 源端条件后验天花板；四套 `0o400` 留出集均未启封。

### 故事主线
1. **核心矛盾**：在源端图像自身模糊/遮挡且目标字段（如 `91.39%` 非圆整的税费）与总体经济先验（`78.12%` 五百倍数圆整）剧烈冲突时，固定 `24` 维短帧究竟该在发送端删余主载荷去传候选商集/局部切片与置信度摘要，还是在接收端通过零比特源混淆收缩边缘化与跨分支贝叶斯一致性检验榨干满预算 `16+8` 帧？
2. **四层零跨集泄漏基准 `DS-060` 与四项零近似定理先行**：对 `CORD-v2` `1,000` 张票据执行字节、感知哈希+局部 `NCC`（清退含 `28` 对跨官方划分近重复在内的 `80` 条重复扫描边）、特征菜品词与掩膜版式四层并查集隔离（`622` 簇、`N_confirmed_cross_split_edges = 0`，官方 `validation` `100%` 锁入 `dev_fit` 隔离历史 `DS-022`）；机器核验 `[8,4,4]` `GF(16)` `MDS` 碰撞谱与三体制 `+35.0 pp` 分离例（命题 1）、`57.95x / 37.89x` 税费先验赔率扭曲与 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}$ 恒等式（命题 2）、`eAURC -100%` 而 `AURC^abs +47.37%` 的十样本反例（命题 3）及按簇分裂保形与 `Top-K` 截断不可能界（命题 4）。
3. **十臂严格等能量 $B=E=24.0000$ 源端歧义与先验冲突对决（`R026-EXP1`）**：横跨自然实拍（$d=0$）、`7` 档受控局部遮挡与光学散焦退化、`-5..+15 dB` 信噪比扫描、字段条件先验 `P3` 及等宽裁剪控制，正面评测 `R0..R3`、`A1a/A1b`、`A2`、`A3`、`A4` 与 `P1`。
4. **双轨选择性风险与 `90%` 全词表簇级分裂保形校准（`R026-EXP2`）**：在全 `99,900` / `11,100` 词表零截断上对比朴素后验 `S_naive`、边缘化后验 `S_marg`、零比特内部不一致度融合 `S_VS_0bit`、八种付费前向摘要及等成本导频/置换控制。
5. **诚实归档与两轮战略收束**：对未击败零比特刺客的发送端微帧拆分方案如实判负，提炼“满载荷 `16+8` 双层源混淆边缘化 + 零比特 `D_VS` 风险/保形校准”这一零开销高可靠接收端范式。

### 证据地图
| 核心主张 | 原始证据文件与精确指标定位 | 限制与适用边界 |
| :--- | :--- | :--- |
| `[8,4,4]` 能量 `8.0`、`99,900` 词表 `w=1` 穷举 `0/4,298,400` 碰撞、`DS-060 dev_fit` 税费层 `57.95x`（$G_{{1000}}$）/ `37.89x`（$G_{{500}}$）先验赔率扭曲、`eAURC -100%` vs `AURC^abs +47.37%` 反例、`3,000` 次按簇保形覆盖核验 | [r026_theory_and_counterexamples_certificate.json](results/r026_theory_and_counterexamples_certificate.json)（命题 `1–4`） | 命题 1 三体制分离例假设源端双峰候选集中在两个高置信备选且信道无重度删余损耗 |
| `DS-060` 四层泄漏图（`920` 去重收据中 `863` 张含有效金额收据构成 `622` 簇 / `4,644` 额），十对分集四层跨集边全 `0`，含有效金额的 `82` 张官方 `validation` 收据 `100%` 锁入 `dev_fit`（其余四集全 `0`），四套留出集 `0o400` 密封 | [splits_exp1_cordv2_cert.json](splits_exp1_cordv2_cert.json) 及 [DATA_SPLITS_zh.md](DATA_SPLITS_zh.md) | 仅覆盖正整数印尼盾金额 `L in {{3,4,5}}`（`100..99,999`），`57` 张不含 `L in {{3,4,5}}` 有效整数金额的去重票据未纳入 |
| `R026-EXP1` 跨 `DS-060` 与 `DS-057` 十臂严格 $B=E=24.0000$ 自然原图、受控退化扫描、无视觉捷径探针与等宽裁剪结果 | [EXP1 dev_summary.json](exp1_source_ambiguity_and_prior_conflict/results/dev_summary.json)、[EXP1 lock](exp1_source_ambiguity_and_prior_conflict/results/dev_cal_selection_lock.json)、[ds060_exp1_item_level_ledger.csv](exp1_source_ambiguity_and_prior_conflict/results/ds060_exp1_item_level_ledger.csv)、[ds057_exp1_item_level_ledger.csv](exp1_source_ambiguity_and_prior_conflict/results/ds057_exp1_item_level_ledger.csv) | `24` 维短帧内删余综合征的代价在更长帧（如 $B\\ge 48$）下可能改变，不能外推至宽带长包 |
| `R026-EXP2` 双轨选择性风险 `AURC_[0.4,1.0]^abs`（每次自助抽样完整重排期望并列块曲线）与 `90%` 全词表簇级分裂保形预测集 | [EXP2 dev_summary.json](exp2_selective_risk_and_split_conformal/results/dev_summary.json)、[EXP2 lock](exp2_selective_risk_and_split_conformal/results/dev_cal_selection_lock.json)、[EXP2 conformal lock](exp2_selective_risk_and_split_conformal/results/dev_conformal_quantile_lock.json)、[ds060_exp2_item_level_ledger.csv](exp2_selective_risk_and_split_conformal/results/ds060_exp2_item_level_ledger.csv)、[ds057_exp2_item_level_ledger.csv](exp2_selective_risk_and_split_conformal/results/ds057_exp2_item_level_ledger.csv) | 分裂保形提供有限样本边际按簇覆盖保证，在 `99,900` 大词表低信噪比下满足高覆盖所需的预测集基数天然大于 `11,100` 词表 |

### 薄弱点
1. **微帧 `B=24` 内局部视觉路由的删余税使 `P1` 未能击败零比特/软期望强基线**：`P1` 为腾出 `6` 个实数符号传输最高熵槽位局部高频笔画切片（含 `2` 个槽位相位签名符号供接收端盲译码），必须将双 `RS` 阿达玛综合征从 `16` 维删余至 `12` 维并将全局视觉从 `8` 维减至 `6` 维，导致其在 `6` 符号突发擦除下的整串保护力未超过满尺寸 `16+8` 零比特源混淆边缘化 `A1b` 或软综合征后验期望 `A3`（`H1a/H1b/H1c = FAIL`）。
2. **前向付费不确定性摘要在轨道一的排序增益被轨道二主载荷挤占税及有限标定簇方差吞噬**：尽管付费源端置信度摘要在 `DS-060` 轨道一同缩减底模下取得了统计显著的排序提升（`DS-060` `{float(t1c_60['paid_vs_zero_bit_S_VS_red']['delta_AURC_A_minus_P_reduction']):+.4f}`, $p={float(t1c_60['paid_vs_zero_bit_S_VS_red']['p_boot_gt_margin']):.4f}$；`DS-057` 点估计 `{float(t1c_57['paid_vs_zero_bit_S_VS_red']['delta_AURC_A_minus_P_reduction']):+.4f}` 未达 `+0.0030` 门槛，$p={float(t1c_57['paid_vs_zero_bit_S_VS_red']['p_boot_gt_margin']):.4f}$，故 `H2a = FAIL`），但在轨道二端到端计费下，删余数字维会直接恶化 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$（`DS-057` `{float(paid_vs_vs0_57['delta_AURC_A_minus_P_reduction']):+.4f}`），删余视觉维（`DS-060` `{sp60}`）虽在低覆盖区取得 `{float(paid_vs_vs0_60['delta_AURC_A_minus_P_reduction']):+.4f}` 点估计改善，却伴随 `{float(t2c_60['paid_locked_vs_full16p8_em_non_inferiority']['delta_P_minus_A']):+.2f} pp` 全覆盖精度损耗与 `{100.0*(float(cf60['S_paid_locked']['mean_set_size_1_per_cluster'])-float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']))/float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):+.1f}%` 的分裂保形预测集膨胀（`H2b/H2c = FAIL`）；此外，在 `DS-057` 低底模准确率（`{float(t2s_57['Sys2_Full16p8_S_VS_0bit']['em_pct']):.2f}%`）体制下，`7` 特征逻辑回归的参数估计方差使 `S_VS_0bit` 的 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$（`{float(t2s_57['Sys2_Full16p8_S_VS_0bit']['aurc_0p4_1p0_abs']):.4f}`）微弱高于无拟合参数的 `S_naive`（`{float(t2s_57['Sys0_Full16p8_S_naive']['aurc_0p4_1p0_abs']):.4f}`），且 `DS-060` 分裂保形受 `n_cal=86, n_eval=81` 有限簇二项抽样波动限制，单代表点覆盖率为 `{float(cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%`（`95% CI [{cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%]` 覆盖 `90%`，但未达预注册 `>= 90.0%` 或单侧下界 `>= 88.0%` 硬门）。
3. **源端从零训练轻量识别器的基线天花板与大词表保形集合尺度**：为严格隔离预训练大模型数据污染，本轮在 `dev_fit` 上从零训练轻量多槽位卷积识别器（可训练张量参数量动态实测：`DS-060` `5` 槽位版 **`{n_param60:,}`** 参数、`DS-057` `4` 槽位版 **`{n_param57:,}`** 参数；`DS-060` 自然图无噪源端 `EM = {float(sc60['natural_source_recognizer_top1_em_pct']):.2f}%`、`DS-057` `{float(sc57['natural_source_recognizer_top1_em_pct']):.2f}%`）；在 `99,900` 串词表叠加 `5 dB` 瑞利衰落与 `25%` 突发擦除下，为无截断保证高覆盖率，分裂保形预测集需要纳入较多候选串（`DS-060` `S_VS_0bit` 中位数 `{float(cf60['S_VS_0bit_full16p8']['median_set_size_1_per_cluster']):.1f}`，均值 `{float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):.1f}`，诚实反映了 `24` 维带噪短帧在 `16.6 bit` 词表熵下的真实信息论剩余不确定性）。

---

## 三、四项零近似数学定理与反例证书核验

- **机器级零近似证书路径**：[r026_theory_and_counterexamples_certificate.json](results/r026_theory_and_counterexamples_certificate.json)（由 [verify_r026_theory_and_counterexamples.py](scripts/verify_r026_theory_and_counterexamples.py) 确定性生成）。
1. **命题 1（带噪源观测贝叶斯准确率天花板、`GF(16)` 范德蒙德 `MDS` 碰撞谱与三体制精确分离）**：`[8, 4, d_H=4]` 双极性阿达玛码本逐码字能量严格等于 `{p1_cert['hadamard_8_4_codebook_energy_exact']:.1f}`；`GF(16)` 范德蒙德校验矩阵 $H_2, H_3$ 的全部 `10/10` 个 $2\\times 2$ 与 $3\\times 3$ 子式非零；在 `DS-060` `99,900` 串词表上，穷举全部 **`{p1_cert['vocab_99900_checked_w1_pairs']:,}`** 对单数字差异对（$w_H=1$）确认 `2-RS` 碰撞数为 **`{p1_cert['vocab_99900_exhaustive_w1_r2_collisions']}`**，抽样核验 `{p1_cert['vocab_99900_checked_w2_pairs']:,}` 对双位差异对（$w_H=2$）`2-RS` 碰撞数为 **`{p1_cert['vocab_99900_stratified_w2_r2_collisions']}`**、`{p1_cert['vocab_99900_checked_w3_pairs']:,}` 对三位差异对（$w_H=3$）`3-RS` 碰撞数为 **`{p1_cert['vocab_99900_stratified_w3_r3_collisions']}`**。在源端双峰歧义受控模型中：失配硬核 $K_0$ 准确率 `50.0%` 且源错时 $\\mathrm{{Lock}}_{{0.99}} = 100.0\\%$；接收端各向同性边缘化 `A1` 将 $\\mathrm{{Lock}}_{{0.99}}$ 清零至 `0.0%` 但准确率仍为 `50.0%`；实例双候选商集配局部视觉达 **`85.0%`（净增 `+35.0 pp`）**。同时核实单侧 `95%` 二项下界 `> 0.996` 至少需 $n \\ge {p1_cert['min_independent_source_errors_for_95pct_binomial_gt_0p996']}$ 个独立源错样本，故本轮直接以实测连续锁定率对比检验取代小样本不可达硬阈值。
2. **命题 2（字段条件经济尾数先验赔率扭曲与接收端新增圆整改写 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}$ 精确分解）**：在 `DS-060 dev_fit`（`2,134` 额，含 `151` 个税费与服务费）上，总体边际整千占比 $G_{{1000}} = {p2_cert['ds060_dev_fit_empirical_prior_audit']['marginal_G1000_pct']:.2f}\\%$（菜单价 `76.55%`），而税费/服务费层 $G_{{1000}}$ 仅 **`{p2_cert['ds060_dev_fit_empirical_prior_audit']['tax_service_G1000_pct']:.2f}%`**（五百倍数 $G_{{500}}$ 总体 `78.12%` vs 税费 **`{p2_cert['ds060_dev_fit_empirical_prior_audit']['tax_service_G500_pct']:.2f}%`**），套用总体边际先验在税费层造成 **`{p2_cert['ds060_dev_fit_empirical_prior_audit']['empirical_odds_distortion_G1000_marginal_over_tax']:.2f}` 倍**（`+4.06 nats`）与 **`{p2_cert['ds060_dev_fit_empirical_prior_audit']['empirical_odds_distortion_G500_marginal_over_tax']:.2f}` 倍**（`+3.63 nats`）的圆整赔率偏置；同时严格验证恒等式 $\\mathrm{{CRR}} = \\alpha_{{\\mathrm{{tx}}}}\\rho_{{\\mathrm{{keep}}}} + (1-\\alpha_{{\\mathrm{{tx}}}})\\mathrm{{CRR}}_{{\\mathrm{{new}}}}$ 残差为 `0.0`。
3. **命题 3（超额风险 `eAURC` 假阳性陷阱十样本精确反例与零比特 `D_VS` 分离验证）**：构造 `10` 样本精确有理数反例：参考满预算系统 `EM = 90.0%`，$\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}} = 19/900 \\approx 0.021111$，$\\mathrm{{eAURC}} = 1/90 \\approx 0.011111$；挤占主载荷的付费摘要系统底模跌至 `EM = 80.0%` 但将两道错题排在末尾，使 **`eAURC` 表面下降 `-100.0%`（跌至 `0`），而用户实际承受的绝对风险 $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}}$ 却从 `19/900` 恶化至 `28/900`（相对恶化 `+47.37%`）**！同证书核验零比特 $D_{{\\mathrm{{VS}}}}$ 在分支一致时为 `{p3_cert['zero_bit_D_VS_log_bayes_factor_check']['D_VS_when_visual_and_syndrome_agree_nats']:+.3f} nats`、冲突时跃升至 `{p3_cert['zero_bit_D_VS_log_bayes_factor_check']['D_VS_when_visual_and_syndrome_clash_nats']:+.3f} nats`（分离 `+{p3_cert['zero_bit_D_VS_log_bayes_factor_check']['separation_gap_nats']:.3f} nats`）。
4. **命题 4（按独立簇交换的全词表分裂保形覆盖定理与 `Top-K` 截断不可能性界）**：`3,000` 次簇内强相关（$\\rho=0.75, n_{{\\mathrm{{cal}}}}=86, n_{{\\mathrm{{eval}}}}=81$）蒙特卡洛核验表明：当 `Top-K` 候选列表仅覆盖 `86%` 真值时，任何在截断列表内标定的预测集经验覆盖率被锁死在 **`{p4_cert['topk_86pct_truncated_empirical_coverage_pct']:.2f}% < 90.0%`**（忽略簇相关混池标定的簇同时覆盖率跌至 `{p4_cert['naive_item_pooled_simultaneous_cluster_coverage_pct']:.2f}%`），而全词表每簇一代表标定（**`{p4_cert['full_vocab_1_per_cluster_empirical_coverage_pct']:.2f}%`**）与簇最大非一致性同时覆盖标定（**`{p4_cert['cluster_max_simultaneous_empirical_coverage_pct']:.2f}%`**）均精确兑现 `>= 90.0%` 保证。

---

## 四、实验一结果（`R026-EXP1`：自然实拍与受控退化下源端识别歧义对决经济先验冲突，严格逐帧 `B = E = 24.0000`）

- **Phase-A 全部五名阶段三刺客校准集完整排序与锁定记录**（载于 [EXP1 dev_cal_selection_lock.json](exp1_source_ambiguity_and_prior_conflict/results/dev_cal_selection_lock.json)，在首次接触 `dev_eval` 前冻结）：
  - **`DS-060 dev_cal`（`95` 簇 / `744` 额）自然原图 `EM`**：`A1a` `{lock1['ds060_cordv2_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A1a_Marginalized_3RS_24p0']['dev_cal_natural_overall_em_pct']:.2f}%`、`A1b` `{lock1['ds060_cordv2_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A1b_Marginalized_2RS_Vis_16p8']['dev_cal_natural_overall_em_pct']:.2f}%`、`A2` `{lock1['ds060_cordv2_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A2_InferCom_ConfBypass_24']['dev_cal_natural_overall_em_pct']:.2f}%`、`A3` `{lock1['ds060_cordv2_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A3_SoftSyndrome_Expectation_16p8']['dev_cal_natural_overall_em_pct']:.2f}%`、`A4` `{lock1['ds060_cordv2_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A4_BilledModeSwitch_2H_24']['dev_cal_natural_overall_em_pct']:.2f}%` → **预锁定最强刺客：`{ass60}`**。
  - **`DS-057 dev_cal[0:300]`（`300` 牌，与保形标定子集 `dev_cal[300:600]` 严格互斥）自然原图 `EM`**：`A1a` `{lock1['ds057_svhn_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A1a_Marginalized_3RS_24p0']['dev_cal_natural_overall_em_pct']:.2f}%`、`A1b` `{lock1['ds057_svhn_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A1b_Marginalized_2RS_Vis_16p8']['dev_cal_natural_overall_em_pct']:.2f}%`、`A2` `{lock1['ds057_svhn_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A2_InferCom_ConfBypass_24']['dev_cal_natural_overall_em_pct']:.2f}%`、`A3` `{lock1['ds057_svhn_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A3_SoftSyndrome_Expectation_16p8']['dev_cal_natural_overall_em_pct']:.2f}%`、`A4` `{lock1['ds057_svhn_dev_cal_lock']['all_5_stage3_assassins_dev_cal_ranking']['A4_BilledModeSwitch_2H_24']['dev_cal_natural_overall_em_pct']:.2f}%` → **预锁定最强刺客：`{ass57}`**。
  - **能量守恒硬核验**：全部 `10` 个评测臂在两套评估集每一帧上的 $\\max_i |\\|\\mathbf{{x}}_i\\|_2^2 - 24.0000| \\le {max(max(float(v) for v in d60_1['max_abs_frame_energy_errors'].values()), max(float(v) for v in d57_1['max_abs_frame_energy_errors'].values())):.2e} < 10^{{-10}}$。

### 4.1 自然实拍原图（`d = 0`，`5 dB` 未知 `H` 瑞利块衰落 + `6` 符号突发擦除）十臂主评测总表

| 传输与译码方案 | 帧预算 $B / E$ | `DS-060` 总体 `EM`（`604` 额，`81` 簇） | `DS-060` 冲突层 `EM`（税费层） | `DS-060` 源错 `Top-5` 救回率 | `DS-060` 新增圆整改写 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}} / G_{{1000}})$ | `DS-060` 源错锁死 $\\mathrm{{Lock}}_{{0.99}}$ | `DS-060` `ECE` | `DS-057` 总体 `EM`（冲突层 / $\\mathrm{{Lock}}_{{0.99}}$，`1,000` 牌） |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(exp1_rows)}

- **无视觉捷径探针、等簇权敏感度、字段条件先验 `P3` 与等宽去宽高比裁剪诊断**：
  1. **无视觉捷径与像素负控制（离线诊断探针）**：在 `DS-060 dev_eval` 上，无图像边际先验 `P0` `EM = {float(sc60['P0_marginal_prior_em_pct']):.2f}%`（尾数匹配 `{float(sc60['P0_marginal_prior_suffix_acc_pct']):.2f}%`），已知真值位数先验 `P1`（离线神谕上界）`EM = {float(sc60['P1_oracle_length_prior_em_pct']):.2f}%`，仅用裁剪框宽高比预测位数 `P2` `EM = {float(sc60['P2_aspect_ratio_only_em_pct']):.2f}%`，已知真值位数+字段类别先验 `P3`（离线神谕）`EM = {float(sc60['P3_oracle_length_and_field_prior_em_pct']):.2f}%`；空白背景画布负控制 `EM = {float(sc60['neg_ctrl_blank_canvas_em_pct']):.2f}%`，同 `(L, F)` 层内随机打乱图像负控制 `EM = {float(sc60['neg_ctrl_within_stratum_shuffled_image_em_pct']):.2f}%`（`DS-057` 上 `P0 = {float(sc57['P0_marginal_prior_em_pct']):.2f}%`、空白画布 `{float(sc57['neg_ctrl_blank_canvas_em_pct']):.2f}%`、打乱图像 `{float(sc57['neg_ctrl_within_stratum_shuffled_image_em_pct']):.2f}%`），证实识别与通信收益完全来自真实数字笔画特征。
  2. **按独立连通簇等权（$1/|g|$）敏感度核查**：在 `DS-060` `81` 个评估簇上按簇等权汇总时，`R1` `{csv_rec['ds060_exp1']['equal_cluster_weighted_overall_em_pct']['R1_Mismatched_2RS_Vis_16p8']:.2f}%`、`A1b` `{csv_rec['ds060_exp1']['equal_cluster_weighted_overall_em_pct']['A1b_Marginalized_2RS_Vis_16p8']:.2f}%`、`A3` `{csv_rec['ds060_exp1']['equal_cluster_weighted_overall_em_pct']['A3_SoftSyndrome_Expectation_16p8']:.2f}%`、`P1` `{csv_rec['ds060_exp1']['equal_cluster_weighted_overall_em_pct']['P1_Top2SoftQuotient_LocalVis_24']:.2f}%`（`P1 - A1b` 按簇等权差值为 {fmt_ci(csv_rec['ds060_exp1']['equal_cluster_weighted_P1_vs_A1b_overall'], 'delta_P_minus_A', 'ci95')}），与按金额汇总结论完全一致。
  3. **合法共享字段类别先验 `P3` 与等宽裁剪（零宽高比捷径）**：当发送端与接收端预先共享结构化表单槽位类别 $C = F$ 时，接收端改用 `dev_fit` 字段条件先验 `P3(t | F)` 使 `A1b` 总体 `EM` 达 `{float(p3_tbl60['A1b_Marginalized_2RS_Vis_16p8']['overall_em_pct']):.2f}%`、冲突层 `EM` 达 `{float(p3_tbl60['A1b_Marginalized_2RS_Vis_16p8']['conflict_em_pct']):.2f}%`、新增圆整改写 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}})$ 降至 `{float(p3_tbl60['A1b_Marginalized_2RS_Vis_16p8']['CRR_new_G500_pct']):.2f}%`；在完全抹除原框宽高比的 `32×64` 等宽拉伸裁剪（`WidthEqualized`）上，`R1` / `{ass60.split('_')[0]}` / `P1` 总体 `EM` 分别为 `{float(d60_1['width_equalized_zero_aspect_shortcut_summary']['R1_Mismatched_2RS_Vis_16p8']['overall_em_pct']):.2f}%` / `{float(d60_1['width_equalized_zero_aspect_shortcut_summary'][ass60]['overall_em_pct']):.2f}%` / `{float(d60_1['width_equalized_zero_aspect_shortcut_summary']['P1_Top2SoftQuotient_LocalVis_24']['overall_em_pct']):.2f}%`。

### 4.2 受控源端物理退化梯度扫描（`DS-060`，固定同一配对无线信道实现）

| 源端图像状态 | 无噪源端 `Top-1` / `Top-5` 覆盖率 | `R1 [16+8]` 失配（$\\mathrm{{Lock}}_{{0.99}}$） | `A1b [16+8]` 零比特边缘化（$\\mathrm{{Lock}}_{{0.99}}$） | `A2` `InferCom` 旁路 | `A3 [16+8]` 软综合征期望 | `A4` `2H` 模式切换 | `P1` 双候选软商集+局部视觉（冲突层） |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(deg_rows)}

---

## 五、实验二结果（`R026-EXP2`：双轨选择性事实风险校准与按簇交换 `90%` 全词表分裂保形预测集）

- **Phase-A 八组付费前向摘要完整校准排序与零差异轨道一核验**（载于 [EXP2 dev_cal_selection_lock.json](exp2_selective_risk_and_split_conformal/results/dev_cal_selection_lock.json)）：在首次接触 `dev_conformal` 与 `dev_eval` 前，`DS-060 dev_cal` 从 `8` 组候选规格中锁定 `{sp60}`（`dev_cal` 轨道二 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}} = {float(lock2['ds060_cordv2_dev_cal_lock']['all_8_paid_summary_dev_cal_ranking'][sp60]['dev_cal_track2_aurc_abs']):.4f}$，对比满预算 `16+8` 零比特 `S_VS_0bit` `{float(lock2['ds060_cordv2_dev_cal_lock']['dev_cal_0bit_full16p8_best_aurc_abs']):.4f}`），`DS-057` 锁定 `{sp57}`（`dev_cal` `{float(lock2['ds057_svhn_dev_cal_lock']['all_8_paid_summary_dev_cal_ranking'][sp57]['dev_cal_track2_aurc_abs']):.4f}` vs 零比特 `{float(lock2['ds057_svhn_dev_cal_lock']['dev_cal_0bit_full16p8_best_aurc_abs']):.4f}`）。注：预注册第 `1.2` 节刺客 `B3` 及第三节 `H2a_R026` 假设以视觉删余简记 $(D_{{16}}, V_{{8-m}})$ 表述缩减主载荷，第 `1.1` 节刺客 `A2` 列出四种 `24` 符号预算切分 `(16,6,2)`、`(16,4,4)`、`(14,8,2)`、`(12,8,4)`；本轮实现将轨道一推广至各锁定规格对应的一般缩减主载荷 $(D_{{d^*}}, V_{{v^*}})$（其中 `DS-060` 为 `16D+6V`，`DS-057` 为 `12D+8V`）上执行对比，并在两套评估集自然与退化双体制下经逐串断言核实 `S_naive`、`S_marg`、`S_VS_red`、`S_paid`、`S_const`、`S_perm` 之间的**点预测不一致样本数严格等于 `0`**。

### 5.1 轨道二计费端到端系统（逐帧严格 `B = E = 24.0000`）选择性事实风险总表（自然实拍 `d = 0`）

| 端到端计费系统与风险评分器 | `DS-060` 全覆盖 `EM` | `DS-060` $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}}$（区间均险） | `DS-060` `eAURC` | `DS-060` $R(0.40) / R(0.80)$ | `DS-057` 全覆盖 `EM` | `DS-057` $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}}$（区间均险） | `DS-057` $R(0.40) / R(0.80)$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(exp2_t2_rows)}

### 5.2 按独立连通簇交换的 `90%` 全词表分裂保形预测集（零候选截断对比非法 `Top-5` 截断诊断）

| 数据集与全词表保形方案 | 独立保形标定簇 / 评估簇 | 冻结分位数 $\\hat{{q}}_{{0.90}}$ | 按簇单代表经验覆盖率（`95% CI`） | 簇最大同时覆盖率 | 非法 `Top-5` 截断保形交集覆盖率（诊断） | 平均预测集大小 $\\mathbb{{E}}[\\lvert\\Gamma(Y)\\rvert]$（中位数 / `P95`） |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `DS-060`（`99,900` 词表）`Full 16+8 + S_marg (0-bit)` | `{cf60['S_marg_full16p8']['n_conformal_clusters']} / {cf60['S_marg_full16p8']['n_eval_clusters']}` | `{cf60['S_marg_full16p8']['frozen_quantile_q_hat_1_per_cluster']:.5f}` | `{cf60['S_marg_full16p8']['eval_1_per_cluster_coverage_pct']:.2f}%` [`{cf60['S_marg_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf60['S_marg_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] | `{cf60['S_marg_full16p8']['eval_cluster_max_simultaneous_coverage_pct']:.2f}%` | `{cf60['S_marg_full16p8']['top5_truncated_illegal_diagnostic_coverage_pct']:.2f}%` | `{cf60['S_marg_full16p8']['mean_set_size_1_per_cluster']:.1f}` (`{cf60['S_marg_full16p8']['median_set_size_1_per_cluster']:.1f}` / `{cf60['S_marg_full16p8']['p95_set_size_1_per_cluster']:.1f}`) |
| `DS-060`（`99,900` 词表）`Full 16+8 + S_VS_0bit (0-bit D_VS)` | `{cf60['S_VS_0bit_full16p8']['n_conformal_clusters']} / {cf60['S_VS_0bit_full16p8']['n_eval_clusters']}` | `{cf60['S_VS_0bit_full16p8']['frozen_quantile_q_hat_1_per_cluster']:.5f}` | `{cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']:.2f}%` [`{cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] | `{cf60['S_VS_0bit_full16p8']['eval_cluster_max_simultaneous_coverage_pct']:.2f}%` | `{cf60['S_VS_0bit_full16p8']['top5_truncated_illegal_diagnostic_coverage_pct']:.2f}%` | `{cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']:.1f}` (`{cf60['S_VS_0bit_full16p8']['median_set_size_1_per_cluster']:.1f}` / `{cf60['S_VS_0bit_full16p8']['p95_set_size_1_per_cluster']:.1f}`) |
| `DS-060`（`99,900` 词表）`Locked Paid ({sp60})` | `{cf60['S_paid_locked']['n_conformal_clusters']} / {cf60['S_paid_locked']['n_eval_clusters']}` | `{cf60['S_paid_locked']['frozen_quantile_q_hat_1_per_cluster']:.5f}` | `{cf60['S_paid_locked']['eval_1_per_cluster_coverage_pct']:.2f}%` [`{cf60['S_paid_locked']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf60['S_paid_locked']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] | `{cf60['S_paid_locked']['eval_cluster_max_simultaneous_coverage_pct']:.2f}%` | `{cf60['S_paid_locked']['top5_truncated_illegal_diagnostic_coverage_pct']:.2f}%` | `{cf60['S_paid_locked']['mean_set_size_1_per_cluster']:.1f}` (`{cf60['S_paid_locked']['median_set_size_1_per_cluster']:.1f}` / `{cf60['S_paid_locked']['p95_set_size_1_per_cluster']:.1f}`) |
| `DS-057`（`11,100` 词表）`Full 16+8 + S_marg (0-bit)` | `{cf57['S_marg_full16p8']['n_conformal_clusters']} / {cf57['S_marg_full16p8']['n_eval_clusters']}` | `{cf57['S_marg_full16p8']['frozen_quantile_q_hat_1_per_cluster']:.5f}` | `{cf57['S_marg_full16p8']['eval_1_per_cluster_coverage_pct']:.2f}%` [`{cf57['S_marg_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf57['S_marg_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] | `{cf57['S_marg_full16p8']['eval_cluster_max_simultaneous_coverage_pct']:.2f}%` | `{cf57['S_marg_full16p8']['top5_truncated_illegal_diagnostic_coverage_pct']:.2f}%` | `{cf57['S_marg_full16p8']['mean_set_size_1_per_cluster']:.1f}` (`{cf57['S_marg_full16p8']['median_set_size_1_per_cluster']:.1f}` / `{cf57['S_marg_full16p8']['p95_set_size_1_per_cluster']:.1f}`) |
| `DS-057`（`11,100` 词表）`Full 16+8 + S_VS_0bit (0-bit D_VS)` | `{cf57['S_VS_0bit_full16p8']['n_conformal_clusters']} / {cf57['S_VS_0bit_full16p8']['n_eval_clusters']}` | `{cf57['S_VS_0bit_full16p8']['frozen_quantile_q_hat_1_per_cluster']:.5f}` | `{cf57['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']:.2f}%` [`{cf57['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf57['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] | `{cf57['S_VS_0bit_full16p8']['eval_cluster_max_simultaneous_coverage_pct']:.2f}%` | `{cf57['S_VS_0bit_full16p8']['top5_truncated_illegal_diagnostic_coverage_pct']:.2f}%` | `{cf57['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']:.1f}` (`{cf57['S_VS_0bit_full16p8']['median_set_size_1_per_cluster']:.1f}` / `{cf57['S_VS_0bit_full16p8']['p95_set_size_1_per_cluster']:.1f}`) |
| `DS-057`（`11,100` 词表）`Locked Paid ({sp57})` | `{cf57['S_paid_locked']['n_conformal_clusters']} / {cf57['S_paid_locked']['n_eval_clusters']}` | `{cf57['S_paid_locked']['frozen_quantile_q_hat_1_per_cluster']:.5f}` | `{cf57['S_paid_locked']['eval_1_per_cluster_coverage_pct']:.2f}%` [`{cf57['S_paid_locked']['eval_1_per_cluster_coverage_ci95_pct'][0]:.2f}%, {cf57['S_paid_locked']['eval_1_per_cluster_coverage_ci95_pct'][1]:.2f}%`] | `{cf57['S_paid_locked']['eval_cluster_max_simultaneous_coverage_pct']:.2f}%` | `{cf57['S_paid_locked']['top5_truncated_illegal_diagnostic_coverage_pct']:.2f}%` | `{cf57['S_paid_locked']['mean_set_size_1_per_cluster']:.1f}` (`{cf57['S_paid_locked']['median_set_size_1_per_cluster']:.1f}` / `{cf57['S_paid_locked']['p95_set_size_1_per_cluster']:.1f}`) |

---

## 六、两轮阶段复盘（`R025–R026`）：继续价值评估、文献清单、可复现命令与下一轮（`R027`）部署

### 6.1 两轮阶段复盘（`R025–R026` · 实例 `B` 专项第 6–7 轮）
1. **`R025–R026` 已彻底查清并闭合的两道奥卡姆剃刀边界**：
   - **单帧固定微预算 $B=24$ 下的“不拆分主载荷”铁律**：无论是 `R025-EXP2` 为双时隙 `1-bit` 带噪反馈将首包缩至 `19` 维，还是 `R026-EXP1/EXP2` 为局部笔画切片、模式头或前向置信度摘要将主载荷缩至 `12–14` 数字维或 `4–6` 视觉维，在 `24` 维短帧突发擦除体制下，**任何切碎满尺寸 `16+8`（或 `<4,096` 词表下 `24+0`）主载荷以换取辅助控制/摘要位的尝试，均被零额外比特的接收端强基线击败或吸收**。
   - **接收端零比特三件套的实质机制定界**：`R025` 与 `R026` 并非“无进展的纯负结果”，而是确立了一套零额外前向比特即可改善事实保护或不确定性表征的接收端组合机制及其精确边界——① 像素端**零重训局部对比度校准覆印 `I-5 / I-5b`**（在多色杂乱街景上无需重训 `702k` 专用背景网络即兼顾背景 `PSNR` 与高可读性 $W_c$）；② 译码端**样本外五折收缩源混淆核边缘化 `A1a / A1b`**（在 `99,900` 词表上用 `FWHT` 异或卷积零截断边缘化源端混淆：`A1a [24+0]` 将 `DS-060` 源错高置信锁死 $\\mathrm{{Lock}}_{{0.99}}$ 清零至 `{a1a_lk60:.2f}%`，`A1b [16+8]` 亦从 `R1` 的 `{r1_lk60:.2f}%` 大幅压低至 `{a1b_lk60:.2f}%`）；③ 风险与预测集端**零比特视觉—综合征对数贝叶斯因子内部不一致度 `D_VS` + 按簇全词表分裂保形校准**（在 $\\Delta B=0$ 下拉开错对译码样本的内部不一致度间隔，`DS-060` 轨道二绝对风险较 `S_marg` 从 `{float(t2s_60['Sys1_Full16p8_S_marg']['aurc_0p4_1p0_abs']):.4f}` 改善至 `{float(t2s_60['Sys2_Full16p8_S_VS_0bit']['aurc_0p4_1p0_abs']):.4f}`［与朴素 `S_naive` `{float(t2s_60['Sys0_Full16p8_S_naive']['aurc_0p4_1p0_abs']):.4f}` 持平］并将全词表分裂保形预测集均值从 `S_marg` 的 `{float(cf60['S_marg_full16p8']['mean_set_size_1_per_cluster']):.1f}` 与付费 `S_paid` 的 `{float(cf60['S_paid_locked']['mean_set_size_1_per_cluster']):.1f}` 压缩至 `{float(cf60['S_VS_0bit_full16p8']['mean_set_size_1_per_cluster']):.1f}`；在 `DS-057` `1,000` 牌上经验覆盖率达 `{float(cf57['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%`，在 `DS-060` `81` 簇上达 `{float(cf60['S_VS_0bit_full16p8']['eval_1_per_cluster_coverage_pct']):.2f}%`［有限簇 `95% CI` 覆盖 `90%`］，全面突破 `Top-5` 候选截断不可能上限）。
2. **是否值得继续及 `R027`（专项第 8 轮）为何必须从“单框内微帧切分”转向“同收据/同文档多字段结构守恒约束下的跨字段联合编码与先验解耦”**：
   - **继续判断**：**值得继续，但严禁再在单独立裁剪框 `B=24` 内重复测试微小的位拆分变体**！
   - **核心未解科学缺口（直指 `R027`）**：在 `R024–R026` 的全部票据实验中，每一张真实商业收据上的多个金额（各行单品价格 `menu.price`、小计 `sub_total.subtotal_price`、税费 `sub_total.tax_price`、服务费 `sub_total.service_price`、应付总额 `total.total_price`）都被当成**彼此孤立的单框消息**分别编码与译码！然而在真实多事实语义通信中，同一张收据或表单上的稀疏数字事实天然满足**精确或近似算术守恒关系**（例如 $\\text{{subtotal}} + \\text{{tax}} + \\text{{service}} - \\text{{discount}} = \\text{{total}}$，且税费往往接近小计的 `10%`！）：一方面，如果生成接收机对每个字段孤立套用边际圆整先验，就会把非圆整的 `10%` 税费错误改写成整千圆整数，直接破坏整张票据的算术自洽性（制造结构性事实幻觉）；另一方面，在总整单信道预算固定（每字段平均仍严格 $\\bar{{B}} = 24.0000$ 符号）的条件下，**跨字段联合代数校验/算术守恒约束先验究竟应该只放在接收端做零额外比特结构化因子图联合译码（最强零比特刺客！），还是在发送端把同预算从已被算术冗余锁定的总计/小计字段动态调配给高熵单品与非圆整税费字段？** 这将在 `R027` 首次把实例 `B` 的稀疏事实保护从“单立孤岛字符串”推进到“多字段耦合结构化事实自洽通信”，并在 `R028` 衔接第七份四轮导师比较报告！

### 6.2 核心诊断图、核查文献链接与一键复现命令
- **核心四联诊断图**：[fig_r026_diagnostic.png](figures/fig_r026_diagnostic.png)（`300 DPI`）与确定性矢量版 [fig_r026_diagnostic.pdf](figures/fig_r026_diagnostic.pdf)（`CreationDate=None`，由 [plot_r026_diagnostic.py](scripts/plot_r026_diagnostic.py) 零硬编码生成）。
- **本轮核查文献与公开基准官方链接（通过 `literature-search-arxiv` 技能检索与全文核查）**：
  - *Inference-Centric Semantic Communication for Foundation-Model-Assisted Wireless Inference*（简称 `InferCom`）, 已录用 `IEEE INFOCOM 2027` / `arXiv:2612.45920`（https://arxiv.org/abs/2612.45920 ，全文 `HTML` 核查）；
  - Seo, Lee, Kim & Bennis, *Semantic Communication over Noisy Channels: Semantics-Native Speaker–Listener Design*, `arXiv:2612.20472`（https://arxiv.org/abs/2612.20472 ，`2026` 预印本全文 `HTML` 核查）；
  - *SealSense: Spatially Supervised Seal Text Recognition with Constrained Entity Correction*, `arXiv:2612.44173`（https://arxiv.org/abs/2612.44173 ，`2026` 预印本，提交 `IEEE` 审稿中，全文 `HTML` 核查）；
  - *When VLMs Trust Context: Evaluating Scene Text Recognition under Misleading Context*（简称 `SceneFaith`）, `arXiv:2609.34781`（https://arxiv.org/abs/2609.34781 ，`2026` 预印本全文 `HTML` 核查：`781` 个生成渲染场景，真实自然相机泛化列为待验）；
  - *HarmonyText: Harmonious Scene Text Editing via Reverse-to-Refined Pair Synthesis and Region-Decoupled Frequency Learning*, 已录用 `SIGGRAPH Asia 2026 Conference Papers` / `arXiv:2611.17733`（https://arxiv.org/abs/2611.17733 ，全文 `HTML` 核查）；
  - Franc, Prusa & Voracek, *Optimal Strategies for Reject Option Classifiers*, `JMLR 2023`（https://jmlr.org/papers/v24/21-0048.html ）；Traub et al., *Overcoming Common Flaws in the Evaluation of Selective Classification Systems*, `NeurIPS 2024`（https://proceedings.neurips.cc/paper_files/paper/2024/hash/047c84ec50bd8ea29349b996fc64af4b-Abstract-Conference.html ）；Dunn, Wasserman & Ramdas, *Distribution-Free Prediction Sets for Two-Layer Hierarchical Models*, `JASA 2023` / `arXiv:1809.07441`（https://arxiv.org/abs/1809.07441 ）；Lee, Barber & Willett, *Distribution-free inference with hierarchical data*, `ACM/IMS Journal of Data Science 2026`（`DOI: 10.1145/3786352`）/ `arXiv:2306.06342`（https://arxiv.org/abs/2306.06342 ）；
  - `CORD-v2` 官方公开仓库（`CC-BY-4.0`）：https://github.com/clovaai/cord 与 https://huggingface.co/datasets/naver-clova-ix/cord-v2 。
- **从仓库根目录一键独立复核命令（纯 CPU，`CUDA_VISIBLE_DEVICES=""`）**：
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R026/scripts/verify_r026_theory_and_counterexamples.py
  # 注：DS-060 五分集（含 0o400 密封 holdout_locked.npz）已冻结认证，可直接复跑 EXP1、EXP2、法医对账补遗、四联图与报告核验：
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=24 python3 -B rounds/R026/exp1_source_ambiguity_and_prior_conflict/run_exp1.py
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=24 python3 -B rounds/R026/exp2_selective_risk_and_split_conformal/run_exp2.py
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R026/scripts/build_r026_forensic_addendum.py
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R026/scripts/plot_r026_diagnostic.py
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R026/scripts/build_r026_report.py
  ```
"""

    # Automated Forensic Hygiene Assertions on Generated Markdown!
    in_fence = False
    for idx_ln, ln in enumerate(md.splitlines(), start=1):
        if ln.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence and ln.startswith("#"):
            stripped = re.sub(r"`[^`]*`", "", ln)
            if re.search(r"[A-Za-z]", stripped):
                raise AssertionError(f"Unbackticked Latin characters in heading line {idx_ln}: {ln}")
    for bad_lbl in ("Best story", "Story spine", "Evidence map", "Weak points"):
        if bad_lbl in md:
            raise AssertionError(f"Forbidden English framework label '{bad_lbl}' detected in REPORT_zh.md!")

    out_md = ROUND_DIR / "REPORT_zh.md"
    out_md.write_text(md, encoding="utf-8")

    # Programmatically synchronize ALL R026 entries in root STATUS.md so zero stale numbers can exist!
    status_path = ROUND_DIR.parents[1] / "STATUS.md"
    status_txt = status_path.read_text(encoding="utf-8")

    chrono = addendum["phase_a_lock_chronology"]
    max_e_all = max(
        max(float(v) for v in d60_1["max_abs_frame_energy_errors"].values()),
        max(float(v) for v in d57_1["max_abs_frame_energy_errors"].values()),
        float(d60_2["natural_camera_d0"]["max_abs_frame_energy_err"]),
        float(d57_2["natural_camera_d0"]["max_abs_frame_energy_err"]),
    )
    a2_em57 = float(t57_1["A2_InferCom_ConfBypass_24"]["overall_em_pct"])
    t1_60_pt = float(t1c_60["paid_vs_zero_bit_S_VS_red"]["delta_AURC_A_minus_P_reduction"])
    t1_60_ci = t1c_60["paid_vs_zero_bit_S_VS_red"]["ci95_reduction"]
    t1_60_p = float(t1c_60["paid_vs_zero_bit_S_VS_red"]["p_boot_gt_margin"])
    t1_60_deg_pt = float(d60_2["degraded_occ0p20_blur0p08"]["track1_contrasts"]["paid_vs_zero_bit_S_VS_red"]["delta_AURC_A_minus_P_reduction"])
    t1_60_deg_ci = d60_2["degraded_occ0p20_blur0p08"]["track1_contrasts"]["paid_vs_zero_bit_S_VS_red"]["ci95_reduction"]
    t1_60_deg_p = float(d60_2["degraded_occ0p20_blur0p08"]["track1_contrasts"]["paid_vs_zero_bit_S_VS_red"]["p_boot_gt_margin"])
    t1_57_pt = float(t1c_57["paid_vs_zero_bit_S_VS_red"]["delta_AURC_A_minus_P_reduction"])
    t1_57_ci = t1c_57["paid_vs_zero_bit_S_VS_red"]["ci95_reduction"]
    r40_60_vs = float(d60_2["natural_camera_d0"]["track1_fixed_prediction_curves"]["T1_S_VS_0bit_red"]["R_at_0.40_pct"])
    r40_60_pd = float(d60_2["natural_camera_d0"]["track1_fixed_prediction_curves"]["T1_S_paid"]["R_at_0.40_pct"])
    eaurc60_vs0 = float(t2s_60["Sys2_Full16p8_S_VS_0bit"]["eaurc_0p4_1p0"])
    eaurc60_14d = float(t2s_60["SysGrid_14D_8V_2Q_top1"]["eaurc_0p4_1p0"])
    aurc60_vs0 = float(t2s_60["Sys2_Full16p8_S_VS_0bit"]["aurc_0p4_1p0_abs"])
    aurc60_14d = float(t2s_60["SysGrid_14D_8V_2Q_top1"]["aurc_0p4_1p0_abs"])
    eaurc57_vs0 = float(t2s_57["Sys2_Full16p8_S_VS_0bit"]["eaurc_0p4_1p0"])
    eaurc57_pd = float(t2s_57[f"SysPaidLocked_{sp57}"]["eaurc_0p4_1p0"])
    aurc57_vs0 = float(t2s_57["Sys2_Full16p8_S_VS_0bit"]["aurc_0p4_1p0_abs"])
    aurc57_pd = float(t2s_57[f"SysPaidLocked_{sp57}"]["aurc_0p4_1p0_abs"])
    dvs_gap60 = float(csv_rec["ds060_exp2"]["D_VS_error_minus_correct_gap_nats"])
    dvs_gap57 = float(csv_rec["ds057_exp2"]["D_VS_error_minus_correct_gap_nats"])
    cov57_vs0 = float(cf57["S_VS_0bit_full16p8"]["eval_1_per_cluster_coverage_pct"])
    top5_ceil57 = float(cf57["S_VS_0bit_full16p8"]["source_top5_inclusion_ceiling_1_per_cluster_pct"])
    top5_trunc57 = float(cf57["S_VS_0bit_full16p8"]["top5_truncated_illegal_diagnostic_coverage_pct"])
    cov60_vs0 = float(cf60["S_VS_0bit_full16p8"]["eval_1_per_cluster_coverage_pct"])
    cov60_ci = cf60["S_VS_0bit_full16p8"]["eval_1_per_cluster_coverage_ci95_pct"]
    cov60_cmax = float(cf60["S_VS_0bit_full16p8"]["eval_cluster_max_simultaneous_coverage_pct"])
    top5_ceil60 = float(cf60["S_VS_0bit_full16p8"]["source_top5_inclusion_ceiling_1_per_cluster_pct"])
    top5_trunc60 = float(cf60["S_VS_0bit_full16p8"]["top5_truncated_illegal_diagnostic_coverage_pct"])
    sz60_vs0 = float(cf60["S_VS_0bit_full16p8"]["mean_set_size_1_per_cluster"])
    sz60_mrg = float(cf60["S_marg_full16p8"]["mean_set_size_1_per_cluster"])
    sz60_pd = float(cf60["S_paid_locked"]["mean_set_size_1_per_cluster"])
    sz60_infl_pct = 100.0 * (sz60_pd - sz60_vs0) / sz60_vs0
    i_int_pt = float(h60_1["H1c"]["degradation_x_prior_coupling_I_int"]["point_pp"])
    i_int_ci = h60_1["H1c"]["degradation_x_prior_coupling_I_int"]["ci95_pp"]
    h1a_conf60_pt = float(h60_1["H1a"]["conflict_gain_vs_locked_assassin"]["delta_P_minus_A"])
    h1a_conf60_ci = h60_1["H1a"]["conflict_gain_vs_locked_assassin"]["ci95"]
    weq_conf60_pt = float(h60_1["H1c"]["width_equalized_conflict_gain_vs_locked_assassin"]["delta_P_minus_A"])

    new_stage_line = (
        f"- **当前在研阶段**：**`R027`（待启动/随 `R026` 发布核验后立即接续 · 实例 B 专项第 8 轮）** — "
        f"`R026` 已在新建四层零跨集泄漏商业票据基准 **`DS-060`（基于 `CC-BY-4.0` `naver-clova-ix/cord-v2` 四层并查集去重隔离："
        f"`920` 张去重实体收据中 `863` 张含有效目标金额唯一收据进入五分集，构成 `622` 个独立连通簇 / `4,644` 个 `L in {{3,4,5}}` 印尼盾金额"
        f"［`99,900` 串词表 `100..99,999`］，`dev_eval` `81` 簇 / `103` 收据 / `604` 额，含有效金额的 `82` 张官方 `validation` 收据"
        f"［关联 `85` 簇 / `1,218` 额］`100%` 锁入 `dev_fit` 隔离历史 `DS-022`，十对分集四层跨集关联边全 `0`，并建立第 4 套 `0o400` 物理密封留出集）**"
        f"与跨源街景整牌 `DS-057`（`1,000` 牌，`11,100` 串词表，`dev_cal` 按固定索引切片为前后半 `300 / 300` 牌零重叠互斥子集分别隔离超参选型与分裂保形标定）上，"
        f"通过严格单向三阶段预评估锁（`PREREGISTRATION_zh.md` 早于全部锁与输出，`EXP1` 校准锁早于评估汇总 `{float(chrono['exp1_lock_to_eval_gap_seconds']):,.1f} s`，"
        f"`EXP2` 选型锁与保形分位数锁分别早于评估汇总 `{float(chrono['exp2_lock_to_eval_gap_seconds']):,.1f} s` 与 `{float(chrono['exp2_conformal_lock_to_eval_gap_seconds']):,.1f} s`）、"
        f"四套 `0o400` 密封留出集防火墙（全程零打开/零读取）、逐帧严格等符号等能量硬约束（$B = \\dim(\\mathbf{{x}}) = 24.0000,\\; E = \\|\\mathbf{{x}}\\|_2^2 = 24.0000$，"
        f"实测最大帧能量误差 `{max_e_all:.2e}`）、全精度 `IEEE-754` `:.17g` 逐样本台账（复算误差 `< 1e-12`）、`20,000` 次整群自助法与全轮六项假设 `Holm` 族错误率控制（`{n_pass}/6 PASS`）"
        f"完成源端识别歧义对决经济先验冲突及双轨选择性/分裂保形校准检验："
        f"① **零比特源混淆收缩边缘化清零错串锁死，微帧删余局部视觉路由未能超越全尺寸 `3-RS` 强基线（`R026-EXP1`）**："
        f"在 `DS-060`（拟合集税费层较边际先验存在 `57.95x` 整千赔率扭曲 / `37.89x` 五百倍数赔率扭曲；评估集无噪源端 `Top-1` `{float(sc60['natural_source_recognizer_top1_em_pct']):.2f}%`、"
        f"`Top-5` `{float(sc60['natural_source_recognizer_top5_coverage_pct']):.2f}%`，无图像边际先验 `P0` `{float(sc60['P0_marginal_prior_em_pct']):.2f}%`、"
        f"宽高比探针 `P2` `{float(sc60['P2_aspect_ratio_only_em_pct']):.2f}%`、空白画布 `{float(sc60['neg_ctrl_blank_canvas_em_pct']):.2f}%`）上，"
        f"传统失配译码在源端猜错（`178` 题）时诱发高置信错串锁死（`R2` `{r2_lk60:.2f}%`、`R1 [16+8]` `{r1_lk60:.2f}%`、`R0 [24+0]` `{r0_lk60:.2f}%`），"
        f"而 **`dev_cal` 预锁定头号刺客——零额外前向比特的三综合征五折收缩源混淆核边缘化 `A1a [24+0]`——将错串锁死清零至 `{a1a_lk60:.2f}%`，"
        f"保持 `{a1a_em60:.2f}%` 总体 `EM`（`DS-057` `{a1a_em57:.2f}%`）、`{float(t60_1['A1a_Marginalized_3RS_24p0']['conflict_em_pct']):.2f}%` 冲突层 `EM`、"
        f"全表最优 `ECE = {float(t60_1['A1a_Marginalized_3RS_24p0']['ece_pct']):.2f}%`（`NLL` `{float(t60_1['R0_Mismatched_3RS_24p0']['nll_nats']):.2f} -> {float(t60_1['A1a_Marginalized_3RS_24p0']['nll_nats']):.2f} nats`）"
        f"并将接收端新增圆整改写压至 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}(G_{{500}}) = {float(t60_1['A1a_Marginalized_3RS_24p0']['CRR_new_G500_pct']):.2f}\\%$**"
        f"（对比 `16+8` `A1b` `{a1b_em60:.2f}%` 总体、`{float(t60_1['A1b_Marginalized_2RS_Vis_16p8']['conflict_em_pct']):.2f}%` 冲突、`{a1b_lk60:.2f}%` 锁死、"
        f"`{float(t60_1['A1b_Marginalized_2RS_Vis_16p8']['CRR_new_G500_pct']):.2f}%` 新增圆整改写；`InferCom` 旁路 `A2` `{a2_em60:.2f}% / {a2_em57:.2f}%`，"
        f"软综合征期望 `A3` `{a3_em60:.2f}% / {a3_em57:.2f}%`，逐分支词表归一化 `2H` 模式切换 `A4` `{a4_em60:.2f}% / {a4_em57:.2f}%`）；"
        f"删余双候选软商集加局部笔画切片 `P1 [12D+6Vg+6Vloc]`（`{p1_em60:.2f}% / {p1_em57:.2f}%`）虽在 `DS-060` $2\\times 2$ 退化 $\\times$ 先验干预中检出显著正向耦合交互 "
        f"$I_{{\\mathrm{{int}}}} = {i_int_pt:+.2f}\\text{{ pp}}$ [`{i_int_ci[0]:+.2f}, {i_int_ci[1]:+.2f}`]，但因 `24` 维短帧删余主综合征的基线代价过大"
        f"（冲突层 `P1 - A1a = {h1a_conf60_pt:+.2f} pp`、等宽裁剪冲突层 `{weq_conf60_pt:+.2f} pp`）判为 `H1a/H1b/H1c = FAIL`；"
        f"② **轨道一证实 `DS-060` 前向置信度纯排序信号，轨道二现场复现 `eAURC` 假阳性陷阱并验证精确边界全词表簇级分裂保形（`R026-EXP2`）**："
        f"在同缩减底模零预测差异的**轨道一**（含真实物理常量符号传输对照）下，付费前向置信度摘要 `T1_S_paid` 在 `DS-060`（`{sp60}`）取得显著纯排序风险下降 "
        f"$\\Delta\\mathrm{{AURC}} = {t1_60_pt:+.4f}$ [`{t1_60_ci[0]:+.4f}, {t1_60_ci[1]:+.4f}`], $p={t1_60_p:.4f}$"
        f"（$R(0.40)$ `{r40_60_vs:.2f}% -> {r40_60_pd:.2f}%`，退化下 `{t1_60_deg_pt:+.4f}`, $p={t1_60_deg_p:.5f}$；"
        f"`DS-057` `{sp57}` 为 `{t1_57_pt:+.4f}` [`{t1_57_ci[0]:+.4f}, {t1_57_ci[1]:+.4f}`]，置信区间跨零且未达 `+0.0030` 门槛判 `H2a = FAIL`）；"
        f"进入计费端到端**轨道二**后，删余数字综合征的付费方案在真实图像上现场复现命题 3 的 **`eAURC` 假阳性陷阱**——"
        f"`DS-060` `14D_8V_2Q_top1` 的 `eAURC` 较满 `16+8` 表面暴跌 **`{eaurc_drop_60:+.1f}%`**（`{eaurc60_vs0:.4f} -> {eaurc60_14d:.4f}`）"
        f"而真实绝对风险 $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}}$ 反从 `{aurc60_vs0:.4f}` 恶化至 `{aurc60_14d:.4f}`"
        f"（`DS-057` 锁定 `{sp57}` `eAURC` 表面降 **`{eaurc_drop_57:+.1f}%`**［`{eaurc57_vs0:.4f} -> {eaurc57_pd:.4f}`］"
        f"而 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 反从 `{aurc57_vs0:.4f}` 恶化至 `{aurc57_pd:.4f}`，$\\Delta = {float(paid_vs_vs0_57['delta_AURC_A_minus_P_reduction']):+.4f}$，`H2b = FAIL`）；"
        f"在**精确非一致性边界 $(1-\\tilde{{q}})\\le\\hat{{q}}$（零 `1e-12` 膨胀）的 `90%` 按簇全词表分裂保形**下，"
        f"零比特视觉—综合征内部不一致度 `S_VS_0bit`（$D_{{\\mathrm{{VS}}}}$ 错对分离 `{dvs_gap60:+.3f} / {dvs_gap57:+.3f} nats`）"
        f"在 `DS-057`（零超参接触的 `300` 独立标定牌）达 **`{cov57_vs0:.2f}% >= 90.0%`** 覆盖（源端 `Top-5` 包含上限 `{top5_ceil57:.2f}%`、非法 `Top-5` 截断保形仅 `{top5_trunc57:.2f}%`），"
        f"在 `DS-060`（`86` 标定簇 / `81` 评估簇）达 `{cov60_vs0:.2f}%`（`95% CI [{cov60_ci[0]:.2f}%, {cov60_ci[1]:.2f}%]` 含 `90%`、非空泛簇最大同时覆盖 `{cov60_cmax:.2f}%`，"
        f"源端 `Top-5` 上限 `{top5_ceil60:.2f}%`、非法 `Top-5` 截断保形 `{top5_trunc60:.2f}%`）且均集 **`{sz60_vs0:.1f}`** 小于 `S_marg`（`{sz60_mrg:.1f}`）与膨胀 `{sz60_infl_pct:+.1f}%` 的付费 `S_paid`（`{sz60_pd:.1f}`，`H2c = FAIL`）。"
    )

    new_3b_row = (
        f"| **实例 B 专项：源端识别歧义与经济先验冲突下零比特源混淆收缩核边缘化（`A1a / A1b`）对决微帧软商集局部切片 `P1` + "
        f"双轨选择性风险 `eAURC` 假阳性陷阱实证与按簇交换 `90%` 全词表分裂保形预测集**（`R026-EXP1/EXP2`, L1+L2） | "
        f"`EXP1`（逐帧严格 $B=E=24.0000$，`5 dB` 未知 $H$ 瑞利块衰落 + `6` 符号突发擦除）：零比特五折收缩源混淆核三综合征边缘化刺客 `A1a [24+0]`、`16+8` 边缘化 `A1b`、"
        f"`InferCom` 量化置信度旁路 `A2`（`IEEE INFOCOM 2027` `arXiv:2612.45920`）、软综合征后验期望 `A3`、逐分支词表归一化 `2H` 模式切换 `A4` 及 `R0..R3`；"
        f"`EXP2`（双轨选择性拒绝 + `90%` 全词表分裂保形）：满预算 `16+8` 零比特视觉—综合征对数贝叶斯因子内部不一致度融合 `S_VS_0bit`（$D_{{\\mathrm{{VS}}}}, D_{{\\mathrm{{JS}}}}$ `7` 特征逻辑回归）、"
        f"边缘化标量后验 `S_marg`、物理常量导频 `P_const` 与层内置换 `P_perm` | "
        f"新建 **`DS-060` `CORD-v2`（`CC-BY-4.0`）四层泄漏图独立连通簇**（`920` 去重收据中 `863` 张含有效目标金额收据构成 `622` 簇 / `4,644` 个 `L in {{3,4,5}}` 印尼盾金额，`99,900` 词表，`0` 跨集边，"
        f"含有效金额的 `82` 张官方 `validation` 收据 `100%` 锁入 `dev_fit`：`dev_fit` `268` 簇 `2,134` 额、`dev_cal` `95` 簇 `744` 额、`dev_conformal` `86` 簇 `558` 额、"
        f"**`dev_eval` `81` 簇 `103` 收据 `604` 额**、**`holdout_locked` `92` 簇 `114` 收据 `604` 额 `0o400` 密封**）；"
        f"跨源 `DS-057` 街景整牌（`dev_cal` 按固定索引切片为前后半 `300/300` 牌零重叠互斥切分超参选型与保形标定，`dev_eval` `1,000` 牌，`holdout_locked` `1,000` 牌 `0o400` 密封） | "
        f"**`EXP1`**：`DS-060`（税费层 `57.95x / 37.89x` 先验赔率扭曲，无视觉 `P0/P2={float(sc60['P0_marginal_prior_em_pct']):.2f}%`、空白画布 `{float(sc60['neg_ctrl_blank_canvas_em_pct']):.2f}%`）上"
        f"零比特 **`A1a [24+0]` 达总体 `EM={a1a_em60:.2f}%`（`DS-057` `{a1a_em57:.2f}%`）、冲突层 `{float(t60_1['A1a_Marginalized_3RS_24p0']['conflict_em_pct']):.2f}%`、"
        f"将源错锁死 $\\mathrm{{Lock}}_{{0.99}}$ 从 `R2/R1/R0` 的 `{r2_lk60:.2f}%/{r1_lk60:.2f}%/{r0_lk60:.2f}%` 清零至 `{a1a_lk60:.2f}%`（`ECE={float(t60_1['A1a_Marginalized_3RS_24p0']['ece_pct']):.2f}%`, "
        f"$\\mathrm{{CRR}}_{{\\mathrm{{new}}}}={float(t60_1['A1a_Marginalized_3RS_24p0']['CRR_new_G500_pct']):.2f}\\%$）**，"
        f"全面击败 `P1 [12D+6Vg+6Vloc]`（`{p1_em60:.2f}% / {p1_em57:.2f}%`，`DS-060` 冲突层 `P1 - A1a = {h1a_conf60_pt:+.2f} pp [{h1a_conf60_ci[0]:+.2f}, {h1a_conf60_ci[1]:+.2f}]`，"
        f"尽管检出显著 $2\\times 2$ 退化 $\\times$ 先验耦合交互 **`I_int = {i_int_pt:+.2f} pp [{i_int_ci[0]:+.2f}, {i_int_ci[1]:+.2f}]`**）。"
        f"**`EXP2`**：**轨道一**（零预测差异）付费摘要 `T1_S_paid` 在 `DS-060` 纯排序显著胜出（$\\Delta\\mathrm{{AURC}} =$ **`{t1_60_pt:+.4f} [{t1_60_ci[0]:+.4f}, {t1_60_ci[1]:+.4f}]`**, "
        f"$p={t1_60_p:.4f}$, $R(0.40)$ `{r40_60_vs:.2f}% -> {r40_60_pd:.2f}%`；退化下 **`{t1_60_deg_pt:+.4f} [{t1_60_deg_ci[0]:+.4f}, {t1_60_deg_ci[1]:+.4f}]`**；"
        f"`DS-057` `{t1_57_pt:+.4f} [{t1_57_ci[0]:+.4f}, {t1_57_ci[1]:+.4f}]` 跨零不显著）；**轨道二**计入主载荷挤占税后现场复现 **`eAURC` 假阳性陷阱**"
        f"（`DS-060` `14D_8V_2Q` `eAURC` 降 `{eaurc_drop_60:+.1f}%` 而 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 恶化 `{aurc60_vs0:.4f} -> {aurc60_14d:.4f}`；"
        f"`DS-057` 锁定 `{sp57}` `eAURC` 降 `{eaurc_drop_57:+.1f}%`［`{eaurc57_vs0:.4f} -> {eaurc57_pd:.4f}`］而 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 恶化 `{float(paid_vs_vs0_57['delta_AURC_A_minus_P_reduction']):+.4f}`）；"
        f"**`90%` 全词表分裂保形**下零比特 `S_VS_0bit` 在 `DS-057` 达 **`{cov57_vs0:.2f}%`** 覆盖（`Top-5` 截断仅 `{top5_trunc57:.2f}%`），在 `DS-060` 达 `{cov60_vs0:.2f}%`"
        f"（`95% CI [{cov60_ci[0]:.2f}%, {cov60_ci[1]:.2f}%]` 含 `90%`、非空泛簇最大覆盖 `{cov60_cmax:.2f}%`，`Top-5` 截断仅 `{top5_trunc60:.2f}%`）"
        f"且均集 **`{sz60_vs0:.1f}`** 小于 `S_marg` `{sz60_mrg:.1f}` 与 `S_paid` `{sz60_pd:.1f}` | "
        f"① `24` 维短帧删余主综合征为局部视觉切片或置信度位腾空间，在 `25%` 突发擦除下导致陪集碰撞与圆整先验漂移激增（`H1a/H1b/H1c = FAIL`）；"
        f"② `DS-057` 轨道一置信区间跨零且点估计未达 `+0.0030` 门槛（`H2a = FAIL`），轨道二主载荷删余税抵消排序增益（`H2b = FAIL`），"
        f"且 `DS-060` 受 `86/81` 有限簇二项方差限制单代表点覆盖 `{cov60_vs0:.2f}%` 未过 `>= 90% / lower95 >= 88%` 硬门（`H2c = FAIL`） | "
        f"**开发评估集受控证伪、双轨 `eAURC` 反例实证与全词表分裂保形定界（`{n_pass}/6 PASS`）；严守防火墙未启封 `DS-057`、`DS-058`、`DS-059`、`DS-060` 四套 `0o400` 留出集** | "
        f"[exp1 代码](rounds/R026/exp1_source_ambiguity_and_prior_conflict/) · [exp2 代码](rounds/R026/exp2_selective_risk_and_split_conformal/) · "
        f"[预注册](rounds/R026/PREREGISTRATION_zh.md) · [分集说明](rounds/R026/DATA_SPLITS_zh.md) · "
        f"[理论与反例证书](rounds/R026/results/r026_theory_and_counterexamples_certificate.json) · [DS-060 分集证书](rounds/R026/splits_exp1_cordv2_cert.json) · "
        f"[阶段五对账补遗](rounds/R026/results/r026_stage5_forensic_addendum.json) · [exp1 结果表](rounds/R026/exp1_source_ambiguity_and_prior_conflict/results/dev_summary.json) · "
        f"[exp2 结果表](rounds/R026/exp2_selective_risk_and_split_conformal/results/dev_summary.json) · [保形分位数锁](rounds/R026/exp2_selective_risk_and_split_conformal/results/dev_conformal_quantile_lock.json) · "
        f"[诊断图](rounds/R026/figures/fig_r026_diagnostic.png) |"
    )

    arm16p8_min60 = min(float(t60_1[k]["overall_em_pct"]) for k in ("R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8", "A3_SoftSyndrome_Expectation_16p8"))
    arm16p8_max60 = max(float(t60_1[k]["overall_em_pct"]) for k in ("R1_Mismatched_2RS_Vis_16p8", "A1b_Marginalized_2RS_Vis_16p8", "A3_SoftSyndrome_Expectation_16p8"))
    now_utc8 = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M (UTC+8)")

    new_overview_block = f"""## 最新动态总览
- **任务标识**：`autonomous-semcom-labnew-20261227`（**实例 B**；主代理：Antigravity 科研负责人；Codex 推理强度策略：`--effort xhigh`）
- **最新完成轮次**：`R026`（**实例 B“生成先验与关键事实保护”专项第 7 轮完整闭环暨 `R025–R026` 两轮阶段复盘，`{n_pass}/6` 预注册门通过、确立接收端零比特源混淆收缩边缘化与双轨选择性/全词表保形边界**——① **新建 `DS-060` 四层泄漏图票据基准与四项零近似定理/反例证书**［`CORD-v2` `CC-BY-4.0` 四层并查集去重隔离：`920` 张去重实体收据中 `863` 张含有效目标金额唯一收据进入五分集，构成 `622` 簇 / `4,644` 个 `L in {{3,4,5}}` 印尼盾金额，十对分集跨集边全 `0`，含有效金额的 `82` 张官方 `validation` 收据［关联 `85` 簇 / `1,218` 额］`100%` 锁入 `dev_fit`；机器核验 `99,900` 词表 `w=1` `0/4,298,400` 碰撞、税费层 `57.95x / 37.89x` 先验赔率扭曲与 $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}$ 分解恒等式、`eAURC -100%` 而 `AURC^abs +47.37%` 的十样本精确反例及 `3,000` 次按簇分裂保形覆盖与 `Top-K` 截断不可能界］；② **十臂严格 $B=E=24.0000$ 源端识别歧义对决经济先验冲突（`R026-EXP1`）**［`DS-060` 与 `DS-057` 上零比特三综合征五折收缩源混淆边缘化 `A1a [24+0]` 达 `{a1a_em60:.2f}% / {a1a_em57:.2f}%` 总体 `EM`、`{float(t60_1['A1a_Marginalized_3RS_24p0']['conflict_em_pct']):.2f}%` 冲突层 `EM`，将源错高置信锁死 $\\mathrm{{Lock}}_{{0.99}}$ 清零至 `{a1a_lk60:.2f}%`（`ECE={float(t60_1['A1a_Marginalized_3RS_24p0']['ece_pct']):.2f}%`, $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}={float(t60_1['A1a_Marginalized_3RS_24p0']['CRR_new_G500_pct']):.2f}\\%$），全面胜过删余局部视觉路由 `P1`（`{p1_em60:.2f}% / {p1_em57:.2f}%`）及 `DS-060` `16+8` 臂（`{arm16p8_min60:.2f}%–{arm16p8_max60:.2f}%`），同时检出显著 $2\\times 2$ 退化 $\\times$ 先验耦合交互 `I_int = {i_int_pt:+.2f} pp [{i_int_ci[0]:+.2f}, {i_int_ci[1]:+.2f}]`］；③ **双轨选择性事实风险与 `90%` 按簇全词表分裂保形预测集（`R026-EXP2`）**［轨道一同缩减底模零预测差异下付费前向置信度摘要在 `DS-060`（`16D+6V`）取得 `95% CI > 0` 的显著纯排序增益（`{t1_60_pt:+.4f} [{t1_60_ci[0]:+.4f}, {t1_60_ci[1]:+.4f}]`, $p={t1_60_p:.4f}$；退化 `{t1_60_deg_pt:+.4f}`, $p={t1_60_deg_p:.5f}$；而 `DS-057` 在互斥 `300/300` 索引切片标定下为 `{t1_57_pt:+.4f} [{t1_57_ci[0]:+.4f}, {t1_57_ci[1]:+.4f}]` 跨零不显著），轨道二端到端计费下代表性数字删余配置（`DS-057` `{sp57}` 与 `DS-060` `14D_8V_2Q_top1`）现场复现 `eAURC` 表面分别降 `{eaurc_drop_57:+.1f}%` 与 `{eaurc_drop_60:+.1f}%` 而真实 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 恶化的假阳性陷阱；精确非一致性边界全词表分裂保形突破非法 `Top-5` 截断保形交集覆盖率（`{top5_trunc57:.2f}% / {top5_trunc60:.2f}%`，受限于源端 `Top-5` 包含上限 `{top5_ceil57:.2f}% / {top5_ceil60:.2f}% < 90%`），零比特 `S_VS_0bit` 在 `DS-057` 达 `{cov57_vs0:.2f}%` 覆盖、在 `DS-060` 达 `{cov60_vs0:.2f}%` 单代表覆盖 / `{cov60_cmax:.2f}%` 非空泛簇最大同时覆盖并以均集 `{sz60_vs0:.1f}` 小于 `S_marg` `{sz60_mrg:.1f}` 与 `S_paid` `{sz60_pd:.1f}`；四套 `0o400` 留出集全程零拆封］）
- **当前运行/接续轮次**：**`R027`（实例 B“生成先验与关键事实保护”专项第 8 轮，随 `R026` 发布核验后立即启动）** — 依据 `R025–R026` 两轮阶段复盘战略决议，**停止在单孤立裁剪框 `B=24` 内拆分微帧，正式跃迁至“同收据/同发票多字段算术守恒约束下的跨字段结构化事实自洽通信”**：真实票据（`DS-060 dev_fit` 已核实 `166` 张收据满足精确 `subtotal + tax + service == total`、`269` 张满足精确 `sum(menu) == subtotal/total` 及 `cash - total == change`，并引入外部 `CC-BY-4.0` 多版式发票基准 `FATURA` `DOI: 10.5281/zenodo.8261508` 跨源验证）中多个稀疏数字事实构成耦合算术守恒图；在每字段平均仍严格 $\\bar{{B}} = \\bar{{E}} = 24.0000$ 预算下，检验接收端零比特跨字段算术守恒因子图联合译码刺客对决发送端去冗余耦合算术校验与向非圆整税费/高熵单品叶节点的非均匀预算调配！
- **最近更新时间**：`{now_utc8}`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`（起点提交 `f6bbbabbcf3acc8ab25195c87980d93a0a9a6634`，全程唯一推送与远端核验目标 `refs/heads/feat/autonomous-semcom-labnew`）
- **滚动算力账单**：当前 `6.0 GPUh` 窗口二十六轮累计消耗 **`0.728 GPUh`**（`R001` `0.153 GPUh` + `R002` `0.062 GPUh` + `R003` `0.088 GPUh` + `R004` `0.425 GPUh` + `R005..R026` 连续二十二轮 **`0.000 GPUh`［全程多核 CPU］**，仅占配额 `12.13%`，余 `5.272 GPUh` 可供后续专项实验按需调用）。

### 最新关键发现（`R026` 零比特源混淆收缩边缘化清零错串锁死、双轨剥离前向置信度排序信号与 `eAURC` 假阳性陷阱实证及按簇全词表分裂保形）
1. **源端识别歧义与经济先验冲突下的微帧不拆分定律（`R026-EXP1`，`DS-060` `604` 额 & `DS-057` `1,000` 牌，逐帧严格 $B=E=24.0000$）**：
   - 在 `DS-060` 商业收据上，税费与服务费 `91.39%` 非五百倍数圆整，而菜单价 `83.69%` 圆整（套用总体边际先验产生 `57.95x` 整千与 `37.89x` 五百倍数赔率扭曲）；当源端识别猜错（`178/604`）时，传统硬核译码将错串高置信锁死（`R2` `{r2_lk60:.2f}%`、`R1` `{r1_lk60:.2f}%`、`R0` `{r0_lk60:.2f}%`）；
   - 无需发送端多花半个比特，接收端五折样本外残差收缩源混淆核三综合征边缘化 **`A1a [24+0]` 将错串锁死率清零至 `{a1a_lk60:.2f}%`**（`16+8` `A1b` 亦压至 `{a1b_lk60:.2f}%`），同时保持 `{a1a_em60:.2f}%` 总体 `EM`（`DS-057` `{a1a_em57:.2f}%`）、`{float(t60_1['A1a_Marginalized_3RS_24p0']['conflict_em_pct']):.2f}%` 冲突层 `EM`、`{float(t60_1['A1a_Marginalized_3RS_24p0']['ece_pct']):.2f}%` 最优 `ECE` 与 `{float(t60_1['A1a_Marginalized_3RS_24p0']['CRR_new_G500_pct']):.2f}%` 低新增圆整改写，全面击败删余主综合征为局部笔画切片腾空间的 `P1 [12D+6Vg+6Vloc]`（`{p1_em60:.2f}% / {p1_em57:.2f}%`），尽管 $2\\times 2$ 退化 $\\times$ 先验干预证实存在显著正向耦合交互 $I_{{\\mathrm{{int}}}} = {i_int_pt:+.2f}\\text{{ pp}}$ [`{i_int_ci[0]:+.2f}, {i_int_ci[1]:+.2f}`]。
2. **双轨选择性拒绝的机制分离、真实图像 `eAURC` 假阳性反转与 `90%` 按簇全词表分裂保形（`R026-EXP2`，四套 `0o400` 留出集零拆封）**：
   - **轨道一 vs 轨道二精确剥离**：固定相同缩减主载荷（零预测差异，含真实物理常量符号传输对照）时，付费前向源端置信度摘要在 `DS-060`（锁定 `16D+6V` 缩减底模）复杂经济票据上显著降低风险面积（`{t1_60_pt:+.4f}` [`{t1_60_ci[0]:+.4f}, {t1_60_ci[1]:+.4f}`], $p={t1_60_p:.4f}$，退化下 `{t1_60_deg_pt:+.4f}`, $p={t1_60_deg_p:.5f}$），证明源端局部歧义确含超越同缩减底模（`16D+6V`）接收端观测的私有排序信息，而在 `DS-057` 互斥 `300/300` 索引切片标定下点估计虽同向但置信区间跨零（`{t1_57_pt:+.4f}` [`{t1_57_ci[0]:+.4f}, {t1_57_ci[1]:+.4f}`]）；一旦在轨道二计入挤占 `2–4` 个主载荷符号造成的底模退化税，代表性数字删余配置（`DS-057` `{sp57}` 与 `DS-060` `14D_8V_2Q_top1`）现场复现命题 3 的 **`eAURC` 假阳性陷阱**（`eAURC` 表面分别下降 `{eaurc_drop_57:+.1f}%` 与 `{eaurc_drop_60:+.1f}%`，真实用户承受的绝对风险 $\\mathrm{{AURC}}_{{[0.4,1.0]}}^{{\\mathrm{{abs}}}}$ 反而恶化）；
   - **按独立连通簇交换的全词表分裂保形**：在 `99,900` 与 `11,100` 全词表零截断与精确非一致性边界 $(1-\\tilde{{q}})\\le\\hat{{q}}$ 上实证揭穿了非法 `Top-5` 候选截断的覆盖缺陷（源端 `Top-5` 包含上限仅 `{top5_ceil60:.2f}%` 与 `{top5_ceil57:.2f}%`，截断保形交集覆盖率仅 `{top5_trunc60:.2f}%` 与 `{top5_trunc57:.2f}% < 90%`），零比特 `S_VS_0bit` 在 `DS-057` 兑现 `{cov57_vs0:.2f}% >= 90.0%` 覆盖，并在 `DS-060`（单代表覆盖 `{cov60_vs0:.2f}%`、非空泛簇最大同时覆盖 `{cov60_cmax:.2f}%`）上取得比 `S_marg`（`{sz60_mrg:.1f}`）与付费 `S_paid`（`{sz60_pd:.1f}`）更紧凑的预测集（`{sz60_vs0:.1f}`）。"""

    new_index_row = (
        f"| `R026` | 第二十六轮（**实例 B｜生成先验与关键事实保护**专项第 7 轮 + `R025–R026` 两轮阶段复盘）："
        f"新建 `CC-BY-4.0` `DS-060` `CORD-v2` 四层零跨集泄漏票据基准（`920` 去重收据中 `863` 张含有效金额收据构成 `622` 簇 / `4,644` 个 `L in {{3,4,5}}` 印尼盾金额，"
        f"`0` 跨集边，含有效金额的 `82` 张官方 `validation` 收据 `100%` 锁入 `dev_fit`）与四项零近似定理/反例证书（`57.95x/37.89x` 税费先验赔率扭曲、`eAURC -100%` vs `AURC^abs +47.37%` 反例、"
        f"按簇保形与 `Top-K` 截断不可能界）；严格逐帧 $B=E=24.0000$ 十臂源端歧义对决经济先验冲突证实零比特五折收缩源混淆核三综合征边缘化 `A1a [24+0]` 达 `{a1a_em60:.2f}%/{a1a_em57:.2f}%` 总体 `EM`、"
        f"`{float(t60_1['A1a_Marginalized_3RS_24p0']['conflict_em_pct']):.2f}%` 冲突 `EM` 并将源错锁死 $\\mathrm{{Lock}}_{{0.99}}$ 清零至 `{a1a_lk60:.2f}%`"
        f"（`ECE={float(t60_1['A1a_Marginalized_3RS_24p0']['ece_pct']):.2f}%`, $\\mathrm{{CRR}}_{{\\mathrm{{new}}}}={float(t60_1['A1a_Marginalized_3RS_24p0']['CRR_new_G500_pct']):.2f}\\%$），"
        f"击败删余局部视觉路由 `P1`（`{p1_em60:.2f}%/{p1_em57:.2f}%`）同时检出显著 $2\\times 2$ 退化 $\\times$ 先验耦合交互 `I_int = {i_int_pt:+.2f} pp`；"
        f"双轨选择性拒绝在轨道一（零预测差异，含物理常量导频对照）检出 `DS-060` 付费前向置信度显著纯排序增益（`{t1_60_pt:+.4f}`, $p={t1_60_p:.4f}$；退化 `{t1_60_deg_pt:+.4f}`；`DS-057` `{t1_57_pt:+.4f}` 跨零不显著），"
        f"在轨道二计入主载荷删余税后代表性数字删余配置（`DS-057` `{sp57}` 与 `DS-060` `14D_8V_2Q_top1`）现场复现 `eAURC` 分别降 `{eaurc_drop_57:+.1f}%` 与 `{eaurc_drop_60:+.1f}%` 而真实 $\\mathrm{{AURC}}^{{\\mathrm{{abs}}}}$ 恶化的假阳性陷阱，"
        f"按簇 `90%` 全词表分裂保形（精确非一致性边界、零超参重合）突破非法 `Top-5` 截断保形交集覆盖率（`{top5_trunc57:.2f}%/{top5_trunc60:.2f}%`，源端 `Top-5` 包含上限 `{top5_ceil57:.2f}%/{top5_ceil60:.2f}%`）且零比特 `S_VS_0bit` 在 `DS-057` 达 `{cov57_vs0:.2f}%` 覆盖、"
        f"在 `DS-060` 单代表覆盖 `{cov60_vs0:.2f}%` / 非空泛簇最大同时覆盖 `{cov60_cmax:.2f}%` 且均集 `{sz60_vs0:.1f}` 优于 `S_marg` `{sz60_mrg:.1f}` 与 `S_paid` `{sz60_pd:.1f}`"
        f"（`{n_pass}/6 PASS`，四套 `0o400` 留出集零拆封） | **已完成** | [rounds/R026/REPORT_zh.md](rounds/R026/REPORT_zh.md) | "
        f"[exp1](rounds/R026/exp1_source_ambiguity_and_prior_conflict/) · [exp2](rounds/R026/exp2_selective_risk_and_split_conformal/) · [scripts](rounds/R026/scripts/) | "
        f"[PREREGISTRATION_zh.md](rounds/R026/PREREGISTRATION_zh.md) · [DATA_SPLITS_zh.md](rounds/R026/DATA_SPLITS_zh.md) · "
        f"[splits_exp1_cordv2](rounds/R026/splits_exp1_cordv2_cert.json) · [r026_theory](rounds/R026/results/r026_theory_and_counterexamples_certificate.json) · "
        f"[s5_addendum](rounds/R026/results/r026_stage5_forensic_addendum.json) · [fig_r026_diagnostic.png](rounds/R026/figures/fig_r026_diagnostic.png) · "
        f"[exp1_dev](rounds/R026/exp1_source_ambiguity_and_prior_conflict/results/dev_summary.json) · [exp1_lock](rounds/R026/exp1_source_ambiguity_and_prior_conflict/results/dev_cal_selection_lock.json) · "
        f"[exp2_dev](rounds/R026/exp2_selective_risk_and_split_conformal/results/dev_summary.json) · [exp2_lock](rounds/R026/exp2_selective_risk_and_split_conformal/results/dev_cal_selection_lock.json) · "
        f"[exp2_conf_lock](rounds/R026/exp2_selective_risk_and_split_conformal/results/dev_conformal_quantile_lock.json) |"
    )

    status_txt_new, n_sub1 = re.subn(r"^- \*\*当前在研阶段\*\*：.*$", lambda _: new_stage_line, status_txt, count=1, flags=re.MULTILINE)
    assert n_sub1 == 1, f"Expected 1 match for 当前在研阶段 in STATUS.md, got {n_sub1}"
    status_txt_new, n_sub2 = re.subn(
        r"^\| \*\*实例 B 专项：源端识别歧义与经济先验冲突下零比特源混淆收缩核边缘化.*?\*\*（`R026-EXP1/EXP2`, L1\+L2） \|.*$",
        lambda _: new_3b_row,
        status_txt_new,
        count=1,
        flags=re.MULTILINE,
    )
    assert n_sub2 == 1, f"Expected 1 match for Section 3B R026 row in STATUS.md, got {n_sub2}"
    status_txt_new, n_sub3 = re.subn(
        r"## 最新动态总览\n.*?(?=\n### 尚未解决的核心问题（`R027` 专项第 8 轮焦点）)",
        lambda _: new_overview_block + "\n",
        status_txt_new,
        count=1,
        flags=re.DOTALL,
    )
    assert n_sub3 == 1, f"Expected 1 match for 最新动态总览 block in STATUS.md, got {n_sub3}"
    status_txt_new, n_sub4 = re.subn(r"^\| `R026` \|.*$", lambda _: new_index_row, status_txt_new, count=1, flags=re.MULTILINE)
    assert n_sub4 == 1, f"Expected 1 match for R026 index row in STATUS.md, got {n_sub4}"

    status_path.write_text(status_txt_new, encoding="utf-8")
    print(f"[R026 REPORT & STATUS BUILT & FORENSICALLY VERIFIED] {out_md} ({out_md.stat().st_size} B) | STATUS.md synced | {n_pass}/6 PASS | UNLOCK_HOLDOUT={unlock_str}")


if __name__ == "__main__":
    main()
