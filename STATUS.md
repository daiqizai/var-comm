# 语义通信科研持续探索总台账（STATUS.md）

- **当前时间**：2026-12-27 21:46 (+08:00)
- **探索分支**：`explore/semcom-scientific-loop-20261227`（基于 `main` @ `0b4321537` 建立独立工作树 `var-comm-sci-explore`，不改动原分支，默认仅本地提交）
- **当前轮次与阶段**：**第 1 轮（全面发散）— 阶段 1：盲态独立提案（A–D）与并行历史数据审计（E）**
- **停止哨兵检查**：项目根目录无 `STOP` 文件，持续自动推进中。

---

## 一、环境、算力、工具与持续运行边界盘点

1. **GPU 与并发边界（4 × NVIDIA A800-SXM4-80GB）**
   - **GPU 0**：可用。当前仅驻留一个 0% 利用率的空闲推理服务（占用 30.5 GiB，剩余 **50.6 GiB 空闲显存**，功耗 83W）。本工作树所有重型 GPU 实验严格绑定 `CUDA_VISIBLE_DEVICES=0`，单任务串行或轻量显存受控（上限 <= 40 GiB），绝不干扰驻留服务。
   - **GPU 1 / GPU 2 / GPU 3**：当前均有其他活跃任务满载运行（GPU 利用率 100%，功耗 330–408W）。严格遵守多用户与多任务隔离规则，**不抢卡、不终止他人或其他任务进程**；每次提交新 GPU 作业前重新采样状态。
   - **CPU 与内存**：128 核 CPU，1.0 TiB 内存（当前可用 **858 GiB**），可充分并行文献检索、数据哈希去重、离线解析推算与多进程统计复算。
2. **磁盘空间重大风险与主动隔离措施**
   - **关键风险**：容器根文件系统 `/`（`overlay`）`df` 显示可用空间为 **0 MB（Use% 100%）**，仅剩约 4.93 GiB root 保留块；而个人共享存储挂载卷拥有 **313 TiB 可用空间**。
   - **工程对策**：严禁使用默认将临时工作树或运行日志写往根分区的路径；通过 `scripts/pfs_codex.sh` 将所有临时目录（`TMPDIR`）、运行日志、缓存、外部小规模公开数据集与实验产物强制重定向至本工作树下的 `runtime/` 与 `datasets/`（位于 313 TiB 存储卷），并配合 `--ephemeral` 防止根分区 SQLite 历史库膨胀导致整机 `ENOSPC`。
3. **网络、Codex 模型与上下文隔离机制**
   - **网络**：本地代理 `container-outbound-proxy` 连通正常（已实测 `arxiv.org` HTTP 200），支持近两年最新文献与公开数据集官方源检索下载。
   - **Codex 调度架构**：已核实 `gpt-6.3-astra` 可用（`codex-cli 0.177.3`）。审计 `codex-mcp/server.py` 源码发现其 stdio 模式为单线程顺序循环（`for line in sys.stdin:`），若在同一轮并发发起 5 个 MCP 调用会串行阻塞甚至超时；因此采用 **`scripts/pfs_codex.sh` 直接并发调度 5 个独立 `codex exec -m gpt-6.3-astra` 进程**（同时保留 `codex` MCP 供单点交互审查），实现真正的 5 路并发。
   - **盲态与模型同源真实披露**：A–D 四个提案代理分别在工作树外部的空白隔离目录（`semcom_blind_rooms_20261227/R1_A..D`）以独立全新上下文启动，输入仅含《研究边界》与各自视角指令，**完全屏蔽仓库历史结论、现成数据加载器与他人提案**；E 独立以只读模式审计历史项目与数据资产，待 A–D 全部落盘后再汇总。所有子代理均使用 `gpt-6.3-astra`（辅以主代理跨模型核查），同一底层模型权重但上下文与文件系统严格物理隔离，特此如实记录。
4. **无人值守与平台唤醒真实限制**
   - 当前平台支持会话内后台异步任务完成自动唤醒（Reactive Wakeup）与会话内定时触发器（`schedule`），**不支持脱离当前活跃会话的操作系统级永久守护跨会话自唤醒**。主代理将在当前会话内连续跑通“提案 → 检索 → 反方审查 → 实验 → 独立确认 → 组会摘要 → 下一轮”闭环，并在每次派工前将恢复点落盘至 `STATUS.md`、`QUEUE.json` 与 `DATASETS.csv`。

---

## 二、首轮初步发现的重大数据风险（详见 `DATASETS.csv`，正由任务 E 深化审计）

1. **缩放混合衍生池伪独立风险（高危）**：本地 `public_vision_datasets/resized640_part1`（145,403 张）与 `part2`（66,473 张）文件名前缀揭示其为 `coco__`、`bg__`（含 COCO 12 位 ID 与 OpenImages `oidneg_` ID）、`oid_pos__`、`portrait__`、`crowd__`、`wider__` 的 640px 缩放混合衍生图。若将其当作新测试集，会与 COCO2017、OpenImages、CrowdHuman、WIDERFace 发生**直接源图泄漏**。已将其在 `DATASETS.csv` 标记为禁止用于独立确认。
2. **跨名同源碰撞风险（高危）**：本地 `lvis`（`lvis_v1`）与 `coco_wholebody` 底层原图与 `coco2017` 完全同源。换标注只能测试新任务维度，绝不能作为独立于 COCO 的新信源样本池。
3. **历史基准反复调参耗尽与未用池缺口（高危）**：`VAR_COMM` 历史记录明确显示 `common500`（500 张 ImageNet-val 原图，4500 次传输事件为 3 SNR × 3 种子重复传输，非 4500 独立信源）、`cal1000`、`development100`、`historical1900_v1`、`ImageNet-Clean300` 与 `Kodak24` 已在多轮自适应/重传/JSCC 方案中反复用于调参与主表汇报，且历史 `README.md` 已注明 `NEW200 remains blocked by the missing auditable unused raw pool`。此外 VAR/VQGAN/DINOv2/CLIP 均与 ImageNet-1K 存在强预训练分布/类别先验重合。上述集合**全部降级为快速探索或历史锚点**，禁止再充当晋级方向的独立确认集。
4. **场景相关性与伪样本量风险（中危）**：`WIDERFace` 同一事件（如 `9--Press_Conference`）包含多张强相关图像，随机单图切分会导致近重复泄漏；且历史日志中“单图多 SNR × 多种子”易被误计为独立样本数，本轮所有统计脚本强制以**独立源单位（原图/视频序列/文档/事件）**作为分母与配对检验单位。

---

## 三、任务进展快照（与 `QUEUE.json` 同步）

| 任务 ID | 阶段 | 负责人 | 状态 | 输出路径 | 预算 |
| :--- | :---: | :--- | :---: | :--- | :--- |
| `R1-A-PROPOSE` | R1-S1 | Codex `gpt-6.3-astra` (Blind A, `task-60`) | 运行中 | `rounds/round1/proposals/R1_A_sender_proposals.md` | CPU/API <=8m |
| `R1-B-PROPOSE` | R1-S1 | Codex `gpt-6.3-astra` (Blind B, `task-61`) | 运行中 | `rounds/round1/proposals/R1_B_receiver_proposals.md` | CPU/API <=8m |
| `R1-C-PROPOSE` | R1-S1 | Codex `gpt-6.3-astra` (Blind C, `task-62`) | 运行中 | `rounds/round1/proposals/R1_C_channel_adapt_proposals.md` | CPU/API <=8m |
| `R1-D-PROPOSE` | R1-S1 | Codex `gpt-6.3-astra` (Blind D, `task-63`) | 运行中 | `rounds/round1/proposals/R1_D_cross_domain_proposals.md` | CPU/API <=8m |
| `R1-E-AUDIT` | R1-S1 | Codex `gpt-6.3-astra` (Read-Only E, `task-64`) | 运行中 | `rounds/round1/audits/R1_E_history_and_data_audit.md` | CPU/API <=10m |
