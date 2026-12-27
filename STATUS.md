# 语义通信科研持续探索总台账（STATUS.md）

- **当前时间**：2026-12-28 05:49 (+08:00)
- **探索分支**：`explore/semcom-scientific-loop-20261227`（R1 `9a5bcdb47` $\to$ R2 `424109dc2` $\to$ R3 预解封锁定 `d8f801aa9` $\to$ R3/R4 第一周期收官与导师总报告 `ab1cfe069` $\to$ R5 收官 `9db9401ee` $\to$ R6 阶段 4 事前锁定 `96624c28e` $\to$ R6 收官提交）
- **当前轮次与阶段**：**第 6 轮（第二周期第二轮：跨学科机制迁移）阶段 1–6 已 100% 闭环（阶段 5 独立只读审计 `R6_S5_independent_audit_dev.md` 核验事前 Git 锁定 `0` 字节偏差、`14/14` 指纹全匹配、独立枚举 `4,247,991` 组编码三元组并复算 `13,616` 个 CSV 数据单元格，签发 `0/2` 解封，两份留出集保持 `100% SEALED_NOT_RUN`，交付 `R6_ONE_PAGE_SUMMARY_zh.md` 与 `fig_r6_diagnostic_mechanism.{pdf,png}`）；第 7 轮（第二周期第三轮：推翻常见直觉与严格反例专场）已完成阶段 1（4 间物理隔离盲室产出 12 项精确有限枚举反例共 `4,675` 行，全部 `cmd_exec=0`），正在执行阶段 2 跨七轮查重、全文文献精读与新公开数据获取**
- **停止哨兵与磁盘安全**：项目根目录无 `STOP` 文件；根分区 `/` 新增占用 `0 MB`（全程 100% 运行于 PFS 存储卷）。
- **滚动 GPU 预算账本**：6.0 GPU 小时复盘窗口内累计消耗 **`3.211` / `6.00` GPU 小时**（R1 `0.22h` + R2 `0.00h` + R3 `1.68h` + R4 `1.15h` + R5 `0.16h` + R6 `0.001h`；剩余 **`2.789` GPU 小时**）。

---

## 一、第一至六轮全周期核心结论与数据封存状态

1. **第一轮（全面发散，`9a5bcdb47`）**：4 项实测实验，`802/802` 字段独立复算，**`0/4` 晋级**。确立光滑凹失真下均摊策略统治律与零成本结构基线准则。
2. **第二轮（跨领域机制迁移与语音/可穿戴/文本新模态，`424109dc2`）**：2 项实测实验，`569/569` 字段独立复算，**`0/2` 晋级**。确立 `1行 CSV = 1个天然物理独立源` 铁律。
3. **第三轮（推翻常见直觉与严格反例专场，预解封锁定 `d8f801aa9`）**：
   - **`EXP-R3-01`（`UCI Optdigits #80`）获唯一一次留出集独立确认（`CONFIRMED`）**：13 名不相交书写人留出集（`1,797` 张）一次性确认 `+1.43 pp`（`CI [+1.31, +1.56] pp`，$p=2.22\times 10^{-121}$，$D_W(2)=+2.96\to D_G(2)=0.00\text{ pp}$），`73,677/73,677` CSV 单元格复算通过。
4. **第四轮（集中挑战幸存者四维边界，`ab1cfe069`，`0/4` 解封留出集）**：
   - 阶段 5 独立审查复算 `801,759` 单元格与 `1,403` 字段，标定先验偏斜解耦律、十亿表 `(3,3)` 互补三符号零经验间隙坍缩（`+1.56 -> +0.007 pp`）、双向等总比特反馈成本悬崖与属性相关性衰减，并交付累计四轮导师报告 `rounds/round4/reports/R1_TO_R4_SUPERVISOR_REPORT_zh.md`。
5. **第五轮（第二周期首轮：弥散视觉后验下的主动消歧崩塌与真实 GPU 投机前沿证伪，`9db9401ee`，`0/2` 解封留出集）**：
   - `EXP-R5-01`（`SVHN Full Numbers`，`5,292` 张未裁剪门牌）证实 `3.92 bit` 弥散后验下 `91.42%` 双向碰撞令查询选择价值坍缩至 $V_{\mathrm{select}}=-0.09\text{ pp}$，单向精确 $O(3^{16})$ 八箱 DP 反超 `1+2=3 bit` 主动查询 `-28.61 pp`（$p=2.71\times 10^{-414}$）。`EXP-R5-02`（`CIFAR-100` 清洗集，`4,787` 张）证实末端 $O(1)$ 百类粗掩码 `Flat100_Depth2_CoarseMask`（`1.93 ms`，`78.04%`）在全部截止期一致帕累托支配多分支投机专家（$\Delta_5^{\mathrm{frontier}}=0.00\text{ pp}$）。
6. **第六轮（第二周期第二轮：跨学科高阶相关性与马氏记忆停时被等预算重分配与前缀重传消解，`0/2` 解封留出集）**：
   - 阶段 3 盲审（`rounds/round6/reviews/R6_adversarial_review.md`，`2,379` 行）以解析证明淘汰 `#2`（`FAB` 退化为列表大小控制）、`#3`（无地址 $\mathbb F_{251}$ 随机线性校验 `99.602%` 支配）、`#4`（无地址 3 包重复发送树关系全区间占优，判别式 `-10.08 < 0`）、`#6`（违反 $2^{12}$ 容量界且被扩展汉明码支配）。
   - **事前 Git 提交锁定（`96624c28e`）**：在运行阶段 4 前锁定两份留出集 SHA-256、协议与代码，闭环第五轮 `§2.2` 缺陷。
   - **`EXP-R6-01`（`UCI Abalone #1`，`train=2,506` + `val=835` 只物理个体）**：穷举 `21` 种 5-bit 分配下逾四百万组受限增长串编码三元组；固定 `(1,2,2)` 时主码虽发生 `[0,1,1,0,0,1] -> [0,0,0,1,1,1]` 重组，但跨传感器重分配 `BestFixed(2,2,1)`（`0.6228`）反超 `MainAdapt(1,2,2)`（`0.6583`）达 **`-0.0355`**（`CI [-0.0533, -0.0188]`），全适应残差仅 **`+0.0053 < 0.010`**，触发第一阶段即时熔断。
   - **`EXP-R6-02`（`Speech Commands Full v0.02` 字节去重与历史说话人净化版，`val=211` 名说话人）**：虽观测到 `11.79%` 严格置信反转，但十代价点总改善仅 **`+0.484 pp < +0.500 pp`**（`CI [-0.81, +1.79] pp`，$p=0.663$），且 `wav[:10666]` 零末段新音频对照达 **`+0.471 pp`（占总收益 `97.2%`）**，末段新语义净贡献 $G_{\mathrm{tail}}=+0.014\text{ pp} < +0.100\text{ pp}$。
   - **法医审计与封存**：`rounds/round6/confirmation/R6_S5_independent_audit_dev.md`（`757` 行）独立复算 `13,616` 个 CSV 数据单元格与 `14/14` 指纹，签发 `0/2` 授权（`BOTH_PERMANENTLY_SEALED`），并指出 `F6-01..08` 确认入口与序列化改进项（将在第七轮 `experiments/r7_exact_stats.py` 彻底根治）。截至第六轮收官，跨六轮其余 **14 份外部 `*_confirm_holdout.json` 全部保持 `100% SEALED_NOT_RUN`**。

---

## 二、第七轮（第二周期第三轮：推翻常见直觉、寻找严格反例与异常专场）活跃任务快照

| 任务 ID | 阶段 | 负责人 / 隔离模式 | 状态 | 输出路径 |
| :--- | :---: | :--- | :---: | :--- |
| `R7-A-PROPOSE` | R7-S1 | Codex `gpt-6.3-astra` (`R7_A`, `cmd_exec=0`, 1,372 行) | 已完成 | `rounds/round7/proposals/R7_A_sender_counterexamples.md` |
| `R7-B-PROPOSE` | R7-S1 | Codex `gpt-6.3-astra` (`R7_B`, `cmd_exec=0`, 1,377 行) | 已完成 | `rounds/round7/proposals/R7_B_receiver_counterexamples.md` |
| `R7-C-PROPOSE` | R7-S1 | Codex `gpt-6.3-astra` (`R7_C`, `cmd_exec=0`, 978 行) | 已完成 | `rounds/round7/proposals/R7_C_channel_counterexamples.md` |
| `R7-D-PROPOSE` | R7-S1 | Codex `gpt-6.3-astra` (`R7_D`, `cmd_exec=0`, 948 行) | 已完成 | `rounds/round7/proposals/R7_D_nonimage_counterexamples.md` |
| `R7-S2-DEDUP-LIT-DATA` | R7-S2 | PI + `literature-search-arxiv` / `openalex` + 外部新数据集获取 | 进行中 | `rounds/round7/literature/R7_dedup_and_literature_matrix.md` |
| `R7-S3-BLIND-REVIEW` | R7-S3 | Independent Blind Codex Reviewer (`R7_S3_REVIEW`) | 已入队 | `rounds/round7/reviews/R7_adversarial_review.md` |
| `R7-S4..S6` | R7-S4..6 | 根治 `F6-01..08` + 事前 Git 锚定 + 实测与法医复算 + 下轮排队 | 已入队 | `rounds/round7/` |
