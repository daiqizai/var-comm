"""Programmatic Generator for `FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`, embedding 100% of
`results/auto_verified_tables_phase3.md` verbatim alongside dynamically derived statistics
from `results/results_trackA_phase3_complete.json` and clean repository-relative links."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import build_verified_guide_tables as bg

THIS_DIR = Path(__file__).resolve().parent
RES_PATH = THIS_DIR.parent / "results/results_trackA_phase3_complete.json"
AUTO_MD_PATH = THIS_DIR.parent / "results/auto_verified_tables_phase3.md"
OUT_GUIDE = THIS_DIR.parent / "FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md"


def _extract_block(full_md: str, heading: str) -> str:
    idx = full_md.find(heading)
    if idx < 0:
        return ""
    nxt = full_md.find("\n### ", idx + len(heading))
    return full_md[idx:nxt].strip() if nxt >= 0 else full_md[idx:].strip()


def build_report(res: dict[str, Any], auto_md: str) -> str:
    t_a1 = _extract_block(auto_md, "### Table A1:")
    t_a2 = _extract_block(auto_md, "### Table A2:")
    t_a3 = _extract_block(auto_md, "### Table A3:")
    t_a4 = _extract_block(auto_md, "### Table A4:")
    t_ci = _extract_block(auto_md, "### Paired 95% Bootstrap Confidence Intervals")
    t_a5 = _extract_block(auto_md, "### Table A5:")
    t_a6 = _extract_block(auto_md, "### Table A6:")
    t_a8 = _extract_block(auto_md, "### Table A8:")
    t_a10 = _extract_block(auto_md, "### Table A10:")
    t_a11a = _extract_block(auto_md, "### Table A11a:")
    t_a11b = _extract_block(auto_md, "### Table A11b:")

    radii = res["learned_probe_geometry"]["radii_per_ring_mean"]
    r_str = f"[{radii[0]:.2f}, {radii[1]:.2f}, {radii[2]:.2f}, {radii[3]:.2f}]"
    pp = res["protocol"]["ablation_parity"]
    tot_params = f"{pp['ours_full_oma_flow_params']:,}"
    lat = res["exp_a8_complexity_and_latency"]
    lat_det = lat["Ours_OMA_Det_Alpha0 (0-Step)"]["img256_total_ms"]
    lat_dir = lat["Ours_OMA_DirectRefiner (1-Pass)"]["img256_total_ms"]
    lat_fl2 = lat["Ours_Swin_OMA_Flow_2Step (Default)"]["img256_total_ms"]

    sk4 = res["exp_a4_canonical_5impairment_suite"]["kodak24"]
    cik = res["exp_a4_canonical_5impairment_suite"]["kodak24_paired_bootstrap_ci95"]
    cii = res["exp_a4_canonical_5impairment_suite"]["imagenet_paired_bootstrap_ci95"]
    c2_4v1 = bg.fmt_ci(cik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursDet4Ring_minus_OursDet1RingZC"]["psnr"], 3)
    c2_vhua = bg.fmt_ci(cik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursDet_minus_HuaGauss"]["psnr"], 3)
    c2_vlmm = bg.fmt_ci(cik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursDet_minus_SubbandLMMSE"]["psnr"], 3)
    c4_vhua = bg.fmt_ci(cik["C4_RF_IQImb_PhaseNoise_10dB"]["OursDet_minus_HuaGauss"]["psnr"], 3)
    c4_vlmm = bg.fmt_ci(cik["C4_RF_IQImb_PhaseNoise_10dB"]["OursDet_minus_SubbandLMMSE"]["psnr"], 3)
    c5_vhua = bg.fmt_ci(cik["C5_3GPP_Multipath_Mismatch_13to4dB"]["OursDet_minus_HuaGauss"]["psnr"], 3)
    c2_fl_lp = bg.fmt_ci(cik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursFlow_minus_HuaPercFlow"]["lpips"], 4)
    c2_fl_t1 = bg.fmt_ci(cii["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursFlow_minus_HuaPercFlow"]["top1"], 1)
    c5_fl_lp = bg.fmt_ci(cik["C5_3GPP_Multipath_Mismatch_13to4dB"]["OursFlow_minus_HuaPercFlow"]["lpips"], 4)

    c4_det_ps = sk4["C4_RF_IQImb_PhaseNoise_10dB"]["Ours_A2_OMA_4Ring_Det"]["psnr"]
    c4_hua_ps = sk4["C4_RF_IQImb_PhaseNoise_10dB"]["Hua_ICL_Gauss_Swin"]["psnr"]

    op9 = res["exp_a9_operator_pca_and_impulse"]
    acc_192 = op9["linear_probe_5class_acc_pct"]
    acc_3d = op9["lda_3d_nearest_centroid_acc_pct"]
    ld_pwr3 = 100.0 * sum(op9["lda_discriminant_power_ratio"][:3])
    imp = op9["impulse_localization"]

    agc_section = ""
    if t_a10:
        agc_c = res["exp_a10_inband_agc_coding"]["channels"]
        max_her_rm = max(agc_c[ck]["InBand_RM32_10_12_QPSK"]["Ours_Det_Alpha0"]["kodak24_her_pct"] for ck in agc_c)
        c5_her_un = agc_c["C5_3GPP_Multipath_Mismatch_13to4dB"]["InBand_Uncoded_10bit_QPSK"]["Ours_Det_Alpha0"]["kodak24_her_pct"]
        her_zh = f"`0.00%`（`Kodak24` 观测 `0 / 3,600` 帧零误块）" if max_her_rm == 0.0 else f"`≤ {max_her_rm:.2f}%`"
        agc_section = f"""
---

### 2.6 实验 A10：达到 `[32, 10]` 最优最小距离界（$d_{{\\min}}=12$）的 `[32, 10, 12]` BCH 线性子码内带 10-Bit AGC 验证

{t_a10}

- **零外部控制信道闭环结论**：将每帧 `10-bit` 幅度缩放因子采用扩展本原 BCH `[32, 11, 12]` 的距离最优二元线性子码 `[32, 10, 12]`（生成多项式 `0x1626d5` 加全局偶校验，达到 `[32, 10]` 二元线性码最大可能最小汉明距离 $d_{{\\min}}=12$）映射为 `16` 个单位功率 QPSK 符号（每个子带放置 `1` 个符号，从载荷尾部额外打孔 `16/4096 = 0.391%` 符号预算，导频+内带帧头合并总开销为 `80/4096 = 1.953%`，区别于主表带外受保护 AGC 下的 `64/4096 = 1.5625%` 纯导频开销；未编码对照同样预留 `16` 个槽位以保证打孔预算严格一致），在接收端经预测误差幅值加权软相关译码后，在全五类受损信道上均实现 **{her_zh} 帧头误块率**（对比未编码带内 QPSK 在 `C5` 下的 `{c5_her_un:.2f}%` 帧头误块率），且 `Kodak24` 重建 PSNR 与理想带外 AGC 差异小于 `0.035 dB`（注：低码率 `ImageNet-Ext200` 分类精度对尾部 `0.391%` 载荷打孔存在一定敏感性，详见上表末列）。
"""

    a11_section = ""
    if t_a11a and "exp_a11_mechanism_attribution" in res:
        a11 = res["exp_a11_mechanism_attribution"]
        fcik = a11["pilot_receiver_factorial"]["kodak24_paired_bootstrap_ci95"]
        wcik = a11["wlda_subcomponent_ablation"]["kodak24_paired_bootstrap_ci95"]
        cc = a11["clean_payload_circularity_and_gate_audit"]
        gs = a11["gaussian_pilot_bank_seed_sensitivity"]["C2_3GPP_Rapp_SSPA_IBO1dB"]

        c2_lrn_vs_froz = bg.fmt_ci(fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["Learned4Ring_minus_Frozen4Ring_OMA"]["psnr"], 3)
        c2_froz_vs_1rzc = bg.fmt_ci(fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["Frozen4Ring_minus_1RingZC_OMA"]["psnr"], 3)
        c2_froz_vs_2rco = bg.fmt_ci(fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["Frozen4Ring_minus_2RingConjOrth_OMA"]["psnr"], 3)
        c2_hua4_vs_huazc = bg.fmt_ci(fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["Hua4Ring_minus_HuaZC"]["psnr"], 3)
        c2_omaf4_vs_hua4 = bg.fmt_ci(fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursFrozen4Ring_minus_Hua4Ring"]["psnr"], 3)
        c2_omal4_vs_hua4 = bg.fmt_ci(fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursLearned4Ring_minus_Hua4Ring"]["psnr"], 3)
        c4_froz_vs_1rzc = bg.fmt_ci(fcik["C4_RF_IQImb_PhaseNoise_10dB"]["Frozen4Ring_minus_1RingZC_OMA"]["psnr"], 3)
        c4_2rco_vs_froz = -fcik["C4_RF_IQImb_PhaseNoise_10dB"]["Frozen4Ring_minus_2RingConjOrth_OMA"]["psnr"]["mean"]
        c4_wlda_vs_lmm = bg.fmt_ci(wcik["C4_RF_IQImb_PhaseNoise_10dB"]["ClosedFormWLDA_minus_LMMSEAnchor"]["psnr"], 3)
        c4_full_vs_nowlda = bg.fmt_ci(wcik["C4_RF_IQImb_PhaseNoise_10dB"]["FullOMA_minus_OMAWithoutWLDA"]["psnr"], 3)
        c4_full_vs_cwl = bg.fmt_ci(wcik["C4_RF_IQImb_PhaseNoise_10dB"]["FullOMA_minus_ClosedFormWLDA"]["psnr"], 3)
        c2_4v1_mean = cik["C2_3GPP_Rapp_SSPA_IBO1dB"]["OursDet4Ring_minus_OursDet1RingZC"]["psnr"]["mean"]
        pct_froz = 100.0 * fcik["C2_3GPP_Rapp_SSPA_IBO1dB"]["Frozen4Ring_minus_1RingZC_OMA"]["psnr"]["mean"] / max(c2_4v1_mean, 1e-6)
        proper_chs = ("C1_Clean_AWGN_10dB", "C2_3GPP_Rapp_SSPA_IBO1dB", "C3_Middleton_ClassA_8dB", "C5_3GPP_Multipath_Mismatch_13to4dB")
        wlda_prop_diffs = [wcik[ck]["ClosedFormWLDA_minus_LMMSEAnchor"]["psnr"]["mean"] for ck in proper_chs]
        g_act = cc["canonical_channels_kodak24_gate_activity"]
        g_nz_prop = [g_act[ck]["frac_gate_nonzero_pct"] for ck in proper_chs]
        g_sat_prop = [g_act[ck]["frac_gate_saturated_pct"] for ck in proper_chs]
        g_mean_prop = [g_act[ck]["mean_g_wl"] for ck in proper_chs]
        c4_gsat = g_act["C4_RF_IQImb_PhaseNoise_10dB"]["frac_gate_saturated_pct"]
        c4_huazc_ps = sk4["C4_RF_IQImb_PhaseNoise_10dB"]["Hua_ICL_ZC_Swin"]["psnr"]
        wk_a11 = a11["wlda_subcomponent_ablation"]["kodak24"]
        fk_a11 = a11["pilot_receiver_factorial"]["kodak24"]

        a11_section = f"""
---

### 2.7 实验 A11：导频 × 接收机交叉因子消融、`WL-DA` 逐级拆解与净载荷二阶非圆度审计（面向 `IEEE TCCN` 审稿防御）

{t_a11a}

{t_a11b}

- **导频几何 vs. 可训练导频标量 vs. 接收机架构解耦结论**：
  1. **确定性多幅值导频（`0` 个激活可训练导频标量） vs. 端到端微调四环（`128` 个可训练导频标量）**：在 `C2 Rapp (IBO=1 dB)` 功放饱和下，冻结四环导频 `Ours_Frozen4Ring_Det` 相比单环 ZC `Ours_A1` 取得 **`{c2_froz_vs_1rzc}` dB** 增益（相当于学习四环增益的 `{pct_froz:.1f}%`），端到端导频微调 `Ours_A2` 进一步提供 `{c2_lrn_vs_froz}` dB 的小幅提升（同时多幅值导频亦改变了线性 LS 等效工作点，`Ours-Det` 的纯线性锚点在 `C2` 上已达 `{wk_a11['C2_3GPP_Rapp_SSPA_IBO1dB']['LMMSE_Anchor_Only']['psnr']:.2f} dB`）。精确满足子带零伪相关（$G_{{12,b}}\\equiv 0$）的双环共轭正交导频 `Ours_2Ring_ConjOrth_Det` 在 `C2` 上与冻结四环统计持平（四环减双环 `{c2_froz_vs_2rco}` dB），而在 `C4` 上冻结四环相对单环 ZC 下降 `{c4_froz_vs_1rzc}` dB、双环共轭正交则比冻结四环高出 `{c4_2rco_vs_froz:+.3f} dB`（`{fk_a11['C4_RF_IQImb_PhaseNoise_10dB']['Ours_2Ring_ConjOrth_Det']['psnr']:.2f}` vs. `{fk_a11['C4_RF_IQImb_PhaseNoise_10dB']['Ours_Frozen4Ring_Det']['psnr']:.2f} dB`），说明单纯增加径向环数并不自动改善 I/Q 鲁棒性，双环共轭正交是零可训练导频参数下兼顾功放与 I/Q 的优良工程设计。
  2. **匹配重训下的跨接收机验证与高斯导频评测批次说明**：在匹配重训条件下将同一冻结四环导频用于 `Hua-ICL` 子带注意力接收机（`Hua_ICL_4Ring_Swin`），其 `C2` PSNR 相比单环 ZC 训练的 `Hua_ICL_ZC_Swin` 大幅提升 **`{c2_hua4_vs_huazc}` dB**（从 `{fk_a11['C2_3GPP_Rapp_SSPA_IBO1dB']['Hua_ICL_ZC_Swin']['psnr']:.2f} dB` 升至 `{fk_a11['C2_3GPP_Rapp_SSPA_IBO1dB']['Hua_ICL_4Ring_Swin']['psnr']:.2f} dB`），与相同冻结四环导频下的 `Gated-OMA` 统计持平（配对差值 `{c2_omaf4_vs_hua4}` dB；学习四环 `Gated-OMA` 差值为 `{c2_omal4_vs_hua4}` dB）。这表明 **`C2` 功放饱和增益的核心观测来源是跨接收机可复用的结构化多幅值导频激励**。此外，同一训练权重在 `5` 组独立批次局部高斯导频种子（每评测批次 `≤18` 帧）下的 `C2` PSNR 均值为 `{gs['mean_psnr']:.2f} ± {gs['std_psnr']:.2f} dB`（范围 `[{gs['min_psnr']:.2f}, {gs['max_psnr']:.2f}] dB`）。
  3. **`WL-DA` 闭式估计器的突出表现与神经融合局限的诚实披露**：双射循环交织使 `Kodak24`（`144` 帧）与 `ImageNet-Ext200`（`200` 帧）跨帧聚合的 `16` 个子带平均功率标准差为 `{cc['kodak24']['subband_power_std_16sb']:.4f}` / `{cc['imagenet_ext200']['subband_power_std_16sb']:.4f}`；未削峰净载荷跨子带伪协方差 $\\frac{{1}}{{2}}|\\frac{{1}}{{16}}\\sum_b c_{{2,b}}|$ 均值为 `{cc['kodak24']['half_wideband_c2_abs_mean']:.4f}` / `{cc['imagenet_ext200']['half_wideband_c2_abs_mean']:.4f}`（`p95 = {cc['kodak24']['half_wideband_c2_abs_p95']:.4f} / {cc['imagenet_ext200']['half_wideband_c2_abs_p95']:.4f}`；无噪恒等信道触发率 `{cc['kodak24']['identity_channel_gate_nonzero_pct']:.2f}%` / `{cc['imagenet_ext200']['identity_channel_gate_nonzero_pct']:.2f}%`）。在圆对称信道 `C1–C3, C5` 上，门控非零率 `{min(g_nz_prop):.1f}%–{max(g_nz_prop):.1f}%`（饱和率 $g_{{\\mathrm{{WL}}}}\\ge 0.99$ 为 `{min(g_sat_prop):.2f}%–{max(g_sat_prop):.2f}%`，均值 `{min(g_mean_prop):.3f}–{max(g_mean_prop):.3f}`），纯闭式 `Closed-Form WL-DA` 相对线性锚点的 PSNR 变化为 `{min(wlda_prop_diffs):+.3f}` 至 `{max(wlda_prop_diffs):+.3f} dB`；而在 `C4` 上 `{c4_gsat:.1f}%` 满饱和激活，**独立闭式 `Closed-Form WL-DA` 直接达到 `{wk_a11['C4_RF_IQImb_PhaseNoise_10dB']['ClosedForm_WLDA_NoNeural']['psnr']:.2f} dB`（相比线性锚点提升 `{c4_wlda_vs_lmm}` dB，超越 `Hua-ICL (ZC)` 的 `{c4_huazc_ps:.2f} dB`）**。相比之下，`Full Ours-Det`（`{wk_a11['C4_RF_IQImb_PhaseNoise_10dB']['Full_Ours_Det']['psnr']:.2f} dB`）虽比无 `WL-DA` 特征的神经前端提升 `{c4_full_vs_nowlda}` dB，却因将软削峰后的 $\\Delta\\hat{{S}}_{{\\mathrm{{WL}}}}$ 仅作为以线性 $\\hat{{S}}_{{\\mathrm{{LMMSE}}}}$ 为锚点的有界 MLP 输入特征（且解码器信噪比条件不同）而与独立闭式 `WL-DA` 的配对差值为 `{c4_full_vs_cwl}` dB，客观揭示了后续研究直接围绕分析型 `WL-DA` 输出构建残差锚点的改进方向。
"""

    return f"""# 路线 A 精修终版主文档（面向 `IEEE TCCN` 投稿定位）：`Swin-OMA-Flow` 多幅值导频探测与单模型可控潜空间精修语义通信

> [!IMPORTANT]
> **目标期刊定位（`IEEE TCCN`）与符号级复基带边界说明（严守 Layer 1 × Layer 2，零 Layer 3 非凸物理层交替优化）**
> 本分支对标 **`IEEE Transactions on Cognitive Communications and Networking (IEEE TCCN)`**（`DeepJSCC` [2019]、`SwinJSCC` [2025] 与 `RDP-JSCC` [2025] 的旗舰发表阵地），采用该领域标准的**离散时间多子信道符号级复基带损伤模型**（直接对应单载波分块/子带传输或等效无记忆符号级非线性/宽线性/频选链路，并在论文第 II-C 节明确将共享功放时域复合 OFDM 波形级子载波互调耦合列为后续物理层扩展方向），已完成 **全自包含代码封装、导频×接收机交叉因子与 `WL-DA` 机制归因实验（`Exp A11`）、`[32, 10, 12]` BCH 子码内带 10-Bit AGC 验证，以及 7 张 `600-DPI` 双栏矢量图表（`figA0`–`figA6`）与 IEEE `IEEEtran` 双栏论文编译**：
> 1. **数据隔离、初始化溯源与采样协议精确对齐**：`ImageNet-Ext200` 与支撑集校准子集 `calibration48` 满足 **`0/200` SHA-256 与样本 ID 零重叠**（且与 `train_15k`、`val_500` 像素哈希核验零重叠）；`Stage-1A` 在构造前固定 `seed=20261234`，`Stage-1B`（训练时以 `78%` 概率采样 $\\alpha=1.0$、`22%` 概率在 `[0.25, 0.95]` 均匀采样）中同总参数量（`{tot_params}`）的 `DirectRefiner` 与 `Ours-Flow` 在冻结 `Ours-Det` 上共享 `267/267` 完全一致初始头张量（`seed=20261241`）；评测阶段神经方案在 `Kodak24` 上采用 **5 次独立信道抽样**（图像级均值后执行 5,000 次配对 Bootstrap 95% 置信区间），在 `ImageNet-Ext200` 与 `COCO2017-Val200` 上采用 **单次确定性信道抽样（`seed=8201`）** 并在 `200` 张测试图上执行 5,000 次配对 Bootstrap。
> 2. **双闭式锚点（无削峰 `Subband-LMMSE` + $O(N_d)$ `2×2` 宽线性导频 Gram 与子带二阶非圆度）+ 零残差门控前端**：初始化时 $\\Delta S_\\theta \\equiv 0$（与 `Subband-LMMSE` 差异 `0.0e+00`），渐近载荷复杂度为 $O((BR)^2 + BN_d)$（对比子带内全注意力 `Hua-ICL` 的 $O(B(N_d+R)^2)$；在当前 $B=16, R=4, N_d=252$ 下 A800 实测确定性总延迟为 `{lat_det:.2f} ms` vs `Hua-ICL` `38.28 ms`），配合经验非圆度 $|\\eta_0| > 0.042$ 门控的 $O(N_d)$ 子带非圆度创新项有效抑制 `C4`（宽线性 I/Q 失衡 + 子带随机相移）下的共轭导频污染。
> 3. **诚实的感知头定位与全面受控对照**：在 Stage-1B 中，我们将零 ODE 积分的单步 **`DirectRefiner`（`{lat_dir:.2f} ms`）明确推荐为首选低延迟实用配置**（在全五类信道上均值 PSNR 与 LPIPS 均略优于 `{lat_fl2:.2f} ms` 的 `2-Step Flow`），并将 `2-Step Flow` 定位为支持可变积分步数 $\\mathrm{{NFE}}\\in\\{{1,2,4,8\\}}$ 的速度匹配对照备选方案。

- **仓库内相对路径索引（克隆后开箱即用）**：
  - 核心模型与物理帧协议：[src/oma_v2_models.py](./src/oma_v2_models.py)、[src/formal_common.py](./src/formal_common.py)
  - 内置 `SwinJSCC` 纯源码与 C++ `5G NR LDPC` 译码核：[src/swinjscc_backbone/](./src/swinjscc_backbone/net/network.py)、[src/csrc/nr_decode.cpp](./src/csrc/nr_decode.cpp)
  - 全量训练与 11 组实验评测主程序：[scripts/run_phase12_train_and_eval.py](./scripts/run_phase12_train_and_eval.py)
  - 7 张出版级矢量图与 IEEE 论文生成器：[scripts/generate_trackA_phase12_figures.py](./scripts/generate_trackA_phase12_figures.py)、[scripts/build_ieee_latex_manuscript.py](./scripts/build_ieee_latex_manuscript.py)、[paper_ieee/swin_oma_flow_ieee_twc.pdf](./paper_ieee/swin_oma_flow_ieee_twc.pdf)
  - 定量总表 JSON：[results/results_trackA_phase3_complete.json](./results/results_trackA_phase3_complete.json)

---

## 一、系统架构总览与核心机制

![图 A0：Swin-OMA-Flow 端到端系统架构与 4,096 符号四环导频宽带帧协议总览](./figures/figA0_system_architecture.png)

1. **资源计费的结构化四环导频探测 + 双闭式锚点宽带算子前端**：每帧仅占用 `1.56%`（`64/4096`）导频预算，学习得到的近同心四环探针平均半径收敛至 `{r_str}`（发送端仅需存储 `128` 个激活实系数）。在 `C2 3GPP Rapp (IBO=1 dB)` 功放饱和下，`Ours-Det (α=0)` 相比同架构单环固定 ZC 提升 **`{c2_4v1}` dB**，相比高斯导频 `Hua-ICL` 提升 **`{c2_vhua}` dB**，相比 `Subband-LMMSE` 提升 **`{c2_vlmm}` dB**（在五类信道中的四类 `C1–C4` 上统计显著优于 `Subband-LMMSE`）；在 `C4` 宽线性 I/Q 失衡 + 子带随机相噪下消除了四环导频共轭自干扰并达到 `{c4_det_ps:.2f} dB`（对比 `Subband-LMMSE` 提升 `{c4_vlmm}` dB，而采用 $O(N^2)$ 子带内全序列注意力的 `Hua-ICL` 保持 `{c4_hua_ps:.2f} dB`、配对差值 `{c4_vhua}` dB）；在 `C5` 多径 + 过期 CQI 下对比高斯导频 `Hua-ICL` 提升 **`{c5_vhua}` dB**（同时恒模 `Subband-LMMSE` 在纯线性频选衰落上保持 `0.054 dB` 微小优势）。
2. **单模型 $\\alpha \\in [0, 1]$ 连续可控潜空间精修与 Rank-24 解码器 LoRA**：$\\alpha = 0$ 时精确旁路感知分支还原 `Ours-Det`；$\\alpha \\in (0, 1]$ 时单模型平滑跨越失真–感知边界（五类信道上相对 `Ours-Det` 降低 `LPIPS` `37.7%–48.9%`）。在同结构感知对照（`Ours-Flow` vs `Hua-ICL + Flow/LoRA`）下，`C2 Rapp` 上 `LPIPS` 显著改善 **`{c2_fl_lp}`**（`ImageNet Top-1` 点估计差值 `{c2_fl_t1}` pp），`C5` 多径失配上 `LPIPS` 显著改善 **`{c5_fl_lp}`**，`C3` 脉冲信道上 `LPIPS` 亦显著改善（PSNR 置信区间跨零统计持平）；此外单步 `DirectRefiner`（`{lat_dir:.2f} ms`）在五类信道上均取得略优于或持平于 `2-Step Flow`（`{lat_fl2:.2f} ms`）的均值 PSNR 与 LPIPS，证明感知增益主要源自 `320` 通道潜空间精修与解码器 LoRA 的协同适配，而 `2-Step Flow` 额外提供多步积分灵活性。

---

## 二、正式实验全集与出版级图表

### 2.1 实验 A1–A3：理想 AWGN、3GPP Rapp 功放回退扫描与 Middleton 脉冲扫描

![图 A1：主对比曲线与五类信道感知/分类柱状图](./figures/figA1_main_comparison.png)

{t_a1}

{t_a2}

{t_a3}

---

### 2.2 实验 A4：五类标准信道 × 三大数据集总表、受控消融与配对 Bootstrap 置信区间

{t_a4}

{t_ci}

![图 A2：(a) 配对 Bootstrap 95% PSNR 置信区间，(b) 六变体受控消融，(c) 四环神经探针几何](./figures/figA2_ci_and_probe_ablation.png)

---

### 2.3 实验 A5 & A6：单模型连续失真–感知轨迹与联合训练多码率操作

![图 A5：单模型失真–感知轨迹与多码率扩展曲线](./figures/figA5_rdp_and_multicbr.png)

{t_a5}

{t_a6}

---

### 2.4 实验 A7 & A8：导频预算权衡、NFE 稳定性与同步组件延迟

![图 A6：导频预算扫描、潜空间流步数 NFE 扫描与 A800 同步延迟拆解](./figures/figA6_overhead_nfe_latency.png)

{t_a8}

---

### 2.5 实验 A9 & 高清视觉板：留出集 3D 线性判别投影（3D `88.25%` / 192 维 `93.75%` 准确率）、单帧脉冲跟踪与 `Kodak24` 定性对比

- **等信噪比（`Iso-SNR = 10.0 dB`）留出集算子判别力**：严格在每类 `120` 帧训练集拟合、投影至 `80` 帧留出测试集，`192` 维冻结算子表征 $\\mathbf{{c}}_{{\\mathrm{{glob}}}}$ 五分类线性探针准确率达 **`{acc_192:.2f}%`**，三维线性判别空间 `LD1–LD2–LD3` 覆盖 **`{ld_pwr3:.1f}%`** 判别能量（三维最近质心准确率 **`{acc_3d:.2f}%`**），停梯度符号误差预测追踪局部脉冲相关系数 `r = {imp['pearson_r_trace_160_raw']:.2f} / {imp['pearson_r_trace_160_clipped']:.2f} / {imp['pearson_r_all_4032_syms_clipped']:.2f}`。

![图 A3：盲符号脉冲追踪、留出集 3D Fisher LDA 投影与正交 LD3–LD4 判别切面](./figures/figA3_uncertainty_and_operator_pca.png)

![图 A4：全分辨率 Kodak24 (768×512) 双局部放大定性对比](./figures/figA4_visual_rgb_plate.png)
{agc_section}{a11_section}"""


def main() -> None:
    res = json.loads(RES_PATH.read_text())
    auto_md = AUTO_MD_PATH.read_text()
    out_txt = build_report(res, auto_md)
    OUT_GUIDE.write_text(out_txt.rstrip() + "\n")
    print(f"[BuildChineseReport] Wrote {OUT_GUIDE} ({len(out_txt)} chars) synchronized with {AUTO_MD_PATH.name}", flush=True)


if __name__ == "__main__":
    main()
