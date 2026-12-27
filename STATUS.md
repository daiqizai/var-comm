# 语义通信科研持续探索总台账（STATUS.md）

- **当前时间**：2026-12-27 23:25 (+08:00)
- **探索分支**：`explore/semcom-scientific-loop-20261227`（独立工作树 `var-comm-sci-explore`，仅本地提交，不推送远端）
- **当前轮次与阶段**：**第 1 轮已完整闭环归档（0 项晋级，留出集完好封存） → 第 2 轮（通信之外新机制迁移与全新模态）阶段 1 盲态独立提案（`R2_A..D`）运行中**
- **停止哨兵与磁盘安全**：项目根目录无 `STOP` 文件；根分区 `/` 新增占用 `0 MB`，全部日志、环境、数据与产物均在 PFS 存储卷。
- **滚动 GPU 预算账本**：6.0 GPU 小时复盘窗口内累计消耗 **`0.22` GPU 小时**（剩余 `5.78` GPU 小时）。

---

## 一、第一轮（全面发散）闭环总结与核心方法论收获

1. **完整走通六阶段严格闭环**：
   - **阶段 1–3**：4 个物理隔离盲态提案室（`shell_exec=0`）产出 16 项问题 → 59 个探针完成全历史数据污染法医审计（查获 `Clean300 ⊂ Ext400`、`resized640` 衍生泄漏等）→ 全文/摘要精读近两年与经典文献去重收敛为 6 项 → 盲态反方审查用闭合数学反例直接淘汰 3 项（含公共 BSC 二元翻转不可能定理）。
   - **阶段 4–5**：4 项预注册真实实验（`EXP-R1-01..04`）在 `ETHZ DAVIS-2017`（人工多实例像素真值）、`2WikiMultiHopQA`、`CORD-v2` 的 `dev` 集上完成评测；独立 Codex 审查员使用纯 Python 自写 PCG64 Bootstrap 对 4 份原始逐源 CSV 的 **802 个数值字段**完成机器精度独立复算（最大误差 $\le 4.93\times 10^{-13}$，详见 `rounds/round1/confirmation/R1_S5_independent_audit_dev.md`）。
   - **阶段 5–6 裁决**：**正式候选晋级留出集 = 0 项**（`EXP-R1-01` 短期冲激 $S=-6.78$ pp·帧全负且退化为不写；`EXP-R1-02` 黑盒伪答案自探测 `45.43%` 惨败于零成本 `Shared-Bridge-Entity` 启发式 `89.62%`；`EXP-R1-03` 在 `30/30` 视频上被 `Equal-Split Strict` 半算力均摊击败，包括单次先知上界；`EXP-R1-04` 在真实票据上实证支持淘汰 `#2/#5` 原主张）。全部 `*_confirm_holdout.json` 保持 `NOT_RUN` 原封不动！
2. **立即落实的工程合规加固（回应阶段 5 独立审计 P0/P1）**：
   - 已修复 `experiments/common_stats.py` 中的 `load_locked_manifest`：当 `--split dev` 运行时**物理禁止打开或读取任何 `*_confirm_holdout*.json` 文件**；
   - 第二轮阶段 4 所有实验脚本强制增加：① 完整子事件/窗口/候选级明细日志落盘（确保所有相关系数与翻转率 100% 可由离线审计脚本重算）；② 模型权重文件 SHA-256 写入 `summary_dev.json`；③ 定长比特包真实填充与侧信息/算力显式计费。
3. **第一轮一页中文组会摘要与四联诊断图**：
   - 摘要：`rounds/round1/reports/R1_ONE_PAGE_SUMMARY_zh.md`
   - 诊断图：`rounds/round1/reports/fig_r1_diagnostic_mechanism.pdf` / `.png`

---

## 二、第二轮（通信之外新机制迁移）活跃任务快照（与 `QUEUE.json` 同步）

| 任务 ID | 阶段 | 负责人 / 隔离模式 | 状态 | 输出路径 |
| :--- | :---: | :--- | :---: | :--- |
| `R2-A-PROPOSE` | R2-S1 | Codex `gpt-6.3-astra` (Blind Room `R2_A`) | 派发运行中 | `rounds/round2/proposals/R2_A_sender_mechanisms.md` |
| `R2-B-PROPOSE` | R2-S1 | Codex `gpt-6.3-astra` (Blind Room `R2_B`) | 派发运行中 | `rounds/round2/proposals/R2_B_receiver_mechanisms.md` |
| `R2-C-PROPOSE` | R2-S1 | Codex `gpt-6.3-astra` (Blind Room `R2_C`) | 派发运行中 | `rounds/round2/proposals/R2_C_channel_control_mechanisms.md` |
| `R2-D-PROPOSE` | R2-S1 | Codex `gpt-6.3-astra` (Blind Room `R2_D`, 新模态专场) | 派发运行中 | `rounds/round2/proposals/R2_D_new_modality_mechanisms.md` |
| `R2-S2..S6` | R2-S2..6 | PI + 盲审反方 + 独立复核员 | 已入队 | `rounds/round2/` |
