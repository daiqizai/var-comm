# 第 45 轮（实例 C 新分工第 3 轮）科研组会摘要

- **轮次定位与分工**：实例 `C` (`semcom-research-lead`) 新持续分工第 3 轮；主线执行 `R45-C1`（外部监管隔离下 `ALOI-CALIB` 宿主机 PID 独立显存监控修复 + 纯 `FP32` 前瞻校准，`ALOI-CONFIRM` 100% 零触碰），并行辅线执行 `R45-V1`（冻结 `VAR-d16` 干净原图 vs 无噪生成图类别/存在性可读性摸底 + 近期 arXiv 全文文献核查），并交付独立 `--effort xhigh` 敌对法证审计 `R45-AUDIT`（[R45_audit_codex.md](../reviews/R45_audit_codex.md)）。
- **核心裁决（严格执行独立法证审计意见）**：
  - **`R45-C1`**：**`INVALID_BUG_FOUND`**（已在不改原始产物的前提下独立归档 [AUDIT_AMENDMENT.md](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/AUDIT_AMENDMENT.md)）——抓获并提前拦住致命 `P0` 代码缺陷：**`fixed_beta1` 对照误写为字面量 `1.0` 而非 R28 规定的单视角拟合温度 $(\hat\beta_1,\hat\beta_1,\hat\beta_1)$**（致全部 90 行 `fixed_beta1` 与 3 行三路径分解机制主张撤回）；**`ALOI-CONFIRM` 保持 `NO-GO` 100% 封存**！
  - **`R45-V1`**：**`PASS_WITH_AMENDMENTS`**（独立归档 [AUDIT_AMENDMENT.md](../../../experiments/R45-V1_var_readability_probe/AUDIT_AMENDMENT.md)）——主效应无噪 AR 7–10 严格二元可读性下降 `-18.75 pp`（`2/14`, 精确 McNemar $p=0.00418$）复现无误；修正四选一遮蔽计数 `11/14 → 10/14 (71.4%)` 及 `STAC/SAVAR` 文献表述。
- **决策分类**：**先修 `P0` 缺陷并完善无歧义确认锁（第 46 轮 `R46-C1` 仅限 `ALOI-CALIB` 重跑修复 + 完整 R28/双轴双轨预注册提交独立审核），达标后再于第 47 轮一次性启封 `ALOI-CONFIRM`**。

---

## 一、原有判断与意外现象

1. **原有判断**：期望在 `R45-C1` 一次性完成 `ALOI-CALIB` 宿主机 PID 外部显存监控修复、纯 `FP32` 预处理认证、R28 `S2` 档位锁定与三路径分解/双轴前瞻校准后，第 46 轮即解封 `ALOI-CONFIRM`；同时对辅线 `VAR-d16` 检验无噪生成图的物体类别与存在性可读性。
2. **意外现象与法证拦停价值**：
   - **法证抓获 `P0` 代码缺陷（挽救了不可逆的 `ALOI-CONFIRM` 确认集！）**：`R45-AUDIT` 在零导入复算 `aloi_calib_r28proto_per_object.npz` 时发现 `run_r45_c1.py:406` 将 `fixed_beta1` 误写为字面量 `1.0` 而非 R28 规定的单视角拟合温度 $\hat\beta_1 \in [6.54, 19.04]$，导致 36,000/36,000 个单视角效用均与 `subset_beta` 失配（最大差 `3.801 nat`）。该缺陷直接导致三路径分解与 `J < 0` 机制复制主张失效，必须撤回并在 `ALOI-CALIB` 上修复重跑后才允许触碰 `ALOI-CONFIRM`。
   - **不受 `fixed_beta1` 影响的 `ALOI-CALIB` 诊断性证据依然高度清晰**（仅作校准侧内部同对象、视角互异诊断，非对象互异外部确认）：
     - ① **宿主机 PID 独立外部显存监控修复 R32 `P0` 缺陷**：外部监管 `supervisor_r45_c1.py` 经 `+768 MiB` 握手唯一绑定宿主机 PID `2720740`（实测精确回落 `1,182 → 414 = 768 MiB`），记录 **`953 / 953` 次正值外部采样（`0` `UNKNOWN`，峰值 `5,426 MiB <= 16,384 MiB`）**（注：启动前 `0–83.8 s` 未监控，平均间隔 `1.088 s`，收窄“连续监控”措辞）；`external_open_audit.log` `14,444` 行严格 `0` 条 `CONFIRM`/`DENIED`。
     - ② **R28 `S2` 档位锁定无误**：`ALOI-CALIB L2` 单视角 `Acc1 = 5,972/36,000 = 16.589%`（距 `COIL M1` 参照 `16.686%` 仅差 `0.097 pp`），唯一合格锁定 `L2`（`L3: 5.756%`, `M1: 2.375%`）。
     - ③ **`subset_beta` 双轴区间与 `D=N1−N2` 跨库诊断**：在 `L2 subset_beta` 上，校准选优 `strong_rx_fa_cp (FFCFFCC)` 在全部 `7/7` 掩码汇总均胜纯 `FA/CP`（注：逐对象层面在 `32–52/100` 对象上弱于纯接收机）；其 `110` 配对在 R43 COIL 先验权重 **`w=0.20`** 处实现 **`Full−Static = +0.008065 [+0.003131, +0.012924] nat`**、**`Full−Six = +0.002639 [+0.001747, +0.003525] nat`**、1D `D = +0.007880`（`97.71%`，线性留存差 $\Delta_D - 0.95\Delta_{\rm Full}$ 95% CI `[+0.000150, +0.000287] > 0`），而旧 R28 权重 `w=0.23` 下 `feature_avg` 恰好越界归零（`0.00000`）。有效 `subset_beta` 组区间命中 **`89/90 (98.89%)`**（70 个互异配置）。
     - ④ **审计补算的关键敏感度暴露**：此前 R44 提及的 `strong_rx (101) w=0.20` 在 `ALOI-CALIB` 上 `Full−Static = +0.008115 [-0.001153, +0.017436]`（**95% CI 跨零**，仅 `Full−Six = +0.002641 [+0.001685, +0.003605]` 为正），且 50/50 对象切分下路由随对象子集变化（前 50 选 `FFFFFFC`、后 50 选 `FFCFCCC`）——凸显对象互异 `ALOI-CONFIRM` 独立检验的不可替代性！
   - **辅线 `R45-V1`（`VAR-d16` 无噪可读性，`N=64` COCO DEV）**：在冻结 `Qwen2-VL-2B` 判读器与当前提示词下，`VQ_Full10`（`87.50%`）相对 `Clean_GT`（`89.06%`）未检出显著方向差（`p=1.0`，95% CI 允许 `-9.38 pp` 损失）；但即便前 6 尺度无误送达，无条件贪心 `AR 7–10` 续写仍使严格二元存在性成对准确率 `YN_pair` 下降 **`-18.75 pp`（`70.31%`, `2/14`, 精确 McNemar $p=0.00418$）**，其中 **`10/14`（`71.4%`，已按审计修正原 `11/14` 误计数）** 仍被四选一 `MCQ` 判对；尺度-6（`432b`）相对仅前 5 尺度提升 `+10.94 pp` `YN_pair`（`p=0.0923`，`>0.5` 严口径下 `p=0.146`）与 `-0.0671` LPIPS。

![R45 审计修订后四联核心图：ALOI-CALIB L2 subset_beta 双轴几何与 1D D、宿主机 PID 外部显存轨迹及 VAR-d16 无噪可读性](fig_R45_most_explanatory.png)

## 二、负面证据、算力超限披露与适用边界

1. **已撤回/无效部分**：`R45-C1` 全部 90 行 `fixed_beta1` 行与 3 行三路径分解作为 R28 机制验证均无效（已通过独立 `AUDIT_AMENDMENT.md` 留痕并从本轮核心图 Panel C 移除）；`interleave_rho_star` 在 76 个 `Full==Static` 平局行上存在 `56` 空/`20` 约 `1.0` 的浮点边界抖动；生产退化前向实为混合 `HF-FP32 图库 + Torch 双三次 FP32 退化`（非端到端纯 PIL），且 `64` 张一致性校验未设为强制中止门禁。
2. **诚实披露算力与队列上限超支**：本轮总计实耗 **`31.4015` A800 GPU 分钟（`0.5234` GPU 小时）**——含官方监管 `R45-C1` `18.6945` 分（超运行前本地 `QUEUE.json` `15.0` 分记录上限 `+3.69` 分）+ 废弃初探 `R45-C1` `9.0167` 分（总 `27.7112` 分）+ 有效 `R45-V1` `2.7237` 分 + 失败初试 `0.9667` 分（总 `3.6904` 分，占本轮算力 `11.75%`）。全窗口累计滚动用量诚实更新为 **`2.4898 / 6.00` A800 GPU 小时（`149.39 / 360` GPU 分钟，余量 `58.5%`）**。
3. **封存与文献修正**：`ALOI-CONFIRM`（`100` 对象）与 `18/18` 历史确认集继续 **100% 封存**；[R45_lit_var_soft_rx.md](../literature/R45_lit_var_soft_rx.md) 已修正 `STAC (2612.42184v1)`（补充其 AWGN/Rayleigh + 5G NR LDPC/Polar 误码实验）、`SAVAR (2611.11200v1)`（标注为微调 `VAR-d36`）及 `RSGP (2611.21238v1)` 的准确口径。

## 三、原始证据链与第 46 轮立即执行计划

- 主线证据：[REPORT.md](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/REPORT.md) ｜ **[审计修正案 AUDIT_AMENDMENT.md](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/AUDIT_AMENDMENT.md)** ｜ [supervisor_r45_c1.py](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/supervisor_r45_c1.py) ｜ [run_r45_c1.py](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/run_r45_c1.py) ｜ [r45_aloi_calib_twoaxis.csv](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/r45_aloi_calib_twoaxis.csv) ｜ [supervisor_receipts.jsonl](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/supervisor_receipts.jsonl) ｜ [sha256_ledger.json](../../../experiments/R45-C1_aloi_calib_qual_twoaxis/sha256_ledger.json)
- 辅线与审计：[R45-V1 报告](../../../experiments/R45-V1_var_readability_probe/REPORT.md) ｜ **[R45-V1 审计修正案](../../../experiments/R45-V1_var_readability_probe/AUDIT_AMENDMENT.md)** ｜ [VAR 文献核查](../literature/R45_lit_var_soft_rx.md) ｜ **[R45-AUDIT 全文](../reviews/R45_audit_codex.md)**
- **第 46 轮（已入队，`ALOI-CONFIRM` 仍 100% 封存！）**：
  1. **`R46-C1`（前瞻授权 `25` GPU-min 预算 · `ALOI-CALIB` 严格修复版）**：严格修复 `fixed_beta1 = {1:b1, 2:b1, 3:b1}` 并强制断言全部 36,000 单视角效用/准确率与 `subset_beta` 误差 `<= 1e-12`；导出全部 beta 拟合梯度残差/目标值、全部 `110` 与 `101` 强接收机对照、确定性 `rho*` 端点分类、双参考退化预处理硬门禁、原始退出后 `nvidia-smi` 快照与 `50/50` 对象敏感度；并据此产出**完全无歧义的 `R47` `ALOI-CONFIRM` 双轨预注册规范（完整保留 R28 原 Gates A/B/C + 精确合取的新双轴确认规则）**，经独立 `xhigh` 审计签发 `GO` 后才在第 47 轮启封 `ALOI-CONFIRM`！
