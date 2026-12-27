# 语义通信科研持续探索总台账（STATUS.md）

- **当前时间**：2026-12-28 05:02 (+08:00)
- **探索分支**：`explore/semcom-scientific-loop-20261227`（R1 `9a5bcdb47` $\to$ R2 `424109dc2` $\to$ R3 预解封锁定 `d8f801aa9` $\to$ R3/R4 第一周期收官与导师总报告 `ab1cfe069` $\to$ R5 第二周期首轮收官提交）
- **当前轮次与阶段**：**第 5 轮（第二周期首轮发散）阶段 1–6 已 100% 闭环（阶段 5 独立法医审查复算 `329,840` 个 CSV 单元格与 `1,129` 个数值字段，签发 `0/2` 解封，两份留出集保持 `100% SEALED_NOT_RUN`，交付一页摘要 `R5_ONE_PAGE_SUMMARY_zh.md` 与四联诊断图 `fig_r5_diagnostic_mechanism.{pdf,png}`）；第 6 轮（第二周期第二轮：从通信以外学科迁移新机制）已完成阶段 1（`3,861` 行盲态提案）与阶段 2（跨六轮去重 + 8 篇 2024–2026 原文全文 PDF 核查），正在并发执行阶段 3 匿名盲态反方审查（`R6_S3_REVIEW`）**
- **停止哨兵与磁盘安全**：项目根目录无 `STOP` 文件；根分区 `/` 新增占用 `0 MB`（全程 100% 运行于 PFS 存储卷）。
- **滚动 GPU 预算账本**：6.0 GPU 小时复盘窗口内累计消耗 **`3.21` / `6.00` GPU 小时**（R1 `0.22h` + R2 `0.00h` + R3 `1.68h` + R4 `1.15h` + R5 `0.16h` [`EXP-R5-01` `0.03h` + `EXP-R5-02` `0.13h`]；剩余 **`2.79` GPU 小时**）。

---

## 一、第一至五轮全周期核心结论与数据封存状态

1. **第一轮（全面发散，`9a5bcdb47`）**：4 项实测实验，`802/802` 字段独立复算，**`0/4` 晋级**。确立光滑凹失真下均摊策略统治律与零成本结构基线准则。
2. **第二轮（跨领域机制迁移与语音/可穿戴/文本新模态，`424109dc2`）**：2 项实测实验，`569/569` 字段独立复算，**`0/2` 晋级**。确立 `1行 CSV = 1个天然物理独立源` 铁律。
3. **第三轮（推翻常见直觉与严格反例专场，预解封锁定 `d8f801aa9`）**：
   - **`EXP-R3-01`（`UCI Optdigits #80`）获唯一一次留出集独立确认（`CONFIRMED`）**：13 名不相交书写人留出集（`1,797` 张）一次性确认 `+1.43 pp`（`CI [+1.31, +1.56] pp`，$p=2.22\times 10^{-121}$，$D_W(2)=+2.96\to D_G(2)=0.00\text{ pp}$），`73,677/73,677` CSV 单元格复算通过。
4. **第四轮（集中挑战幸存者四维边界，`ab1cfe069`，`0/4` 解封留出集）**：
   - 阶段 5 独立审查复算 `801,759` 单元格与 `1,403` 字段，标定先验偏斜解耦律、十亿表 `(3,3)` 互补三符号零经验间隙坍缩（`+1.56 -> +0.007 pp`）、双向等总比特反馈成本悬崖与属性相关性衰减，并交付累计四轮导师报告 `rounds/round4/reports/R1_TO_R4_SUPERVISOR_REPORT_zh.md`。
5. **第五轮（第二周期首轮：弥散视觉后验下的主动消歧崩塌与真实 GPU 投机前沿证伪，`0/2` 解封留出集）**：
   - 阶段 3 盲审（`rounds/round5/reviews/R5_adversarial_review.md`，2,225 行）以精确子集枚举与五变量帕塞瓦尔展开当场淘汰 `#1/#3/#4/#6`。
   - **`EXP-R5-01`（`SVHN Full Numbers`，`dev = 5,292` 张未裁剪真实街景门牌）**：尽管玩具 4 候选有向函数分布上 `1+2=3 bit` 主动查询以 `0.00%` 严格突破全部 `65,535` 子集八箱单向编码 `6.25%` 理论下界，真实门牌 `3.92 bit` 弥散后验中前四候选高达 `91.42%` 存在双向二维碰撞，令查询选择价值坍缩至 $V_{\mathrm{select}}=-0.09\text{ pp}$，而第 3 个正向比特分箱细化价值达 $V_{\mathrm{extra}}=+28.51\text{ pp}$，单向精确 $O(3^{16})$ 八箱 DP（`36.15%`）反超主动查询（`64.76%`）达 **`-28.61 pp`**（`CI [-29.86, -27.36] pp`，精确双侧 $p=2.71\times 10^{-414}$）。确立交互通信前置必要判据 $V_{\mathrm{select}} > V_{\mathrm{extra}}$。
   - **`EXP-R5-02`（`CIFAR-100` 清洗集，`dev = 4,787` 张自然图像）**：单卡 `batch_size=1` 计时代理下，零投机开销的二阶共享骨干加末端 $O(1)$ 百类粗掩码 `Flat100_Depth2_CoarseMask`（`p95 = 1.93 ms`，`78.04%`）在 `{0.9x, 1.0x, 1.1x}` 全部截止期与早/晚到先验下一致占优（$\Delta_5^{\mathrm{frontier}}=0.00\text{ pp}$，阶段 2 $\Delta_5=0.00\text{ pp}$，`Holm p = 1.00`）。
   - **法医审计与封存**：`rounds/round5/confirmation/R5_S5_independent_audit_dev.md`（832 行）复算 `329,840` 个 CSV 单元格、`1,129` 个数值字段及 `10/10` 折离散八箱 DP 全局最优值，披露 `F-01..07` 偏差（已在第六轮前置立规根治），签发 `HOLDOUT_AUTHORIZATION_DENIED_ALL`；`svhn_full_confirm_holdout.json`（`a0da348d...`）与 `cifar100_purged_confirm_holdout.json`（`ad5bf0ef...`）及前四轮未用留出集共 **12 份外部留出集全部保持 `100% SEALED_NOT_RUN`**。

---

## 二、第六轮（第二周期第二轮：从通信以外学科迁移新机制并切换非图像/集值决策对象）活跃任务快照

| 任务 ID | 阶段 | 负责人 / 隔离模式 | 状态 | 输出路径 |
| :--- | :---: | :--- | :---: | :--- |
| `R6-A-PROPOSE` | R6-S1 | Codex `gpt-6.3-astra` (`R6_A`, `shell_exec=0`, 808 行) | 已完成 | `rounds/round6/proposals/R6_A_cross_domain_sender_proposals.md` |
| `R6-B-PROPOSE` | R6-S1 | Codex `gpt-6.3-astra` (`R6_B`, `shell_exec=0`, 869 行) | 已完成 | `rounds/round6/proposals/R6_B_cross_domain_receiver_proposals.md` |
| `R6-C-PROPOSE` | R6-S1 | Codex `gpt-6.3-astra` (`R6_C`, `shell_exec=0`, 1,143 行) | 已完成 | `rounds/round6/proposals/R6_C_cross_domain_channel_proposals.md` |
| `R6-D-PROPOSE` | R6-S1 | Codex `gpt-6.3-astra` (`R6_D`, `shell_exec=0`, 1,041 行) | 已完成 | `rounds/round6/proposals/R6_D_cross_domain_modality_proposals.md` |
| `R6-S2-DEDUP-LIT-DATA` | R6-S2 | PI + `literature-search-arxiv` / `openalex` (8 篇全文 PDF 精读) | 已完成 | `rounds/round6/literature/R6_dedup_and_literature_matrix.md` |
| `R6-S3-BLIND-REVIEW` | R6-S3 | Independent Blind Codex Reviewer (`R6_S3_REVIEW`) | 进行中 | `rounds/round6/reviews/R6_adversarial_review.md` |
| `R6-S4..S6` | R6-S4..6 | 事前 Git 锚定 + 零偏差预注册实验 + 独立法医复算 | 已入队 | `rounds/round6/` |
