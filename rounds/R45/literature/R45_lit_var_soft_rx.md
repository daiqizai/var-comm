# R45 专题文献核查：近期 VAR 压缩、离散视觉令牌语义通信与软译码/码本索引映射（Section 三.6）

- **检索日期与工具**：`2026-12-29` ｜ 使用 `literature-search-arxiv` 限速检索脚本（`uv run scripts/search_arxiv.py`，间隔 `>=3 s`）与 `download_paper.py` 下载 HTML 全文核对，共检索 3 组查询并完成 **3 篇最接近预印本全文核对 + 2 篇摘要核对**。

---

## 一、核查清单与原文重合/差异对照表

| 论文与状态 | 原始链接 | 核实深度 | 与本课题（VAR 软接收 / 可读性）的重合点 | 实质差异与对我们的最强基线警示 |
|---|---|---|---|---|
| **Wang et al. (2026-11-08)**, *Source-Anchored Visual Autoregression for Extreme Image Compression (SAVAR)* — 预印本 | https://arxiv.org/abs/2611.11200v1 ｜ https://arxiv.org/pdf/2611.11200v1 | **HTML 全文核实**（3.1–3.3 节公式、比特流记账、实验设置） | 使用多尺度 `VAR` 范式（$V=4096$，固定 `12 bit/token`）保留早期尺度令牌 + 自回归续写细尺度；并显式指认早期尺度令牌下物体身份欠定导致的**语义漂移（semantic drift）**，与本轮 `R45-V1` 实测无噪 `GT_s1to6 + AR_7to10` 在冻结 `Qwen2-VL-2B` 下二元可读性跌 `-18.75 pp`（`p=0.00418`）高度呼应。 | **架构与训练差异**：SAVAR 使用的是**针对重建微调的 `VAR-d36` 主干**（含更新自回归 Transformer 与条件投影），而非本课题冻结 `VAR-d16`；同时 SAVAR 面向无噪极低码率压缩（额外传输 BLIP-2 文本字幕），未研究有噪信道下的软输入贝叶斯接收机与短码长软译码对决。 |
| **Xi et al. (2026-12-25)**, *Adaptive Semantic Token Communication for Image Transmission with Generative Completion (STAC)* — 预印本 | https://arxiv.org/abs/2612.42184v1 ｜ https://arxiv.org/pdf/2612.42184v1 | **HTML 全文核实**（流匹配目标 Eq.4、链路自适应 Eq.6–7、物理层误码实验 Figs.14–17） | 面向无线链路的离散视觉令牌变长传输与生成补全，在共享码本连续嵌入空间利用条件变分流匹配补全缺失尾部令牌；**原文 Figs.14–17 亦实际评测了 AWGN/Rayleigh 衰落、BPSK/QPSK/16QAM 及 5G NR LDPC/Polar 译码后的误比特率瀑布区及低信噪比令牌错误导致的 PSNR/SSIM 退化**。 | STAC 采用 `DINOv2` 对齐的一维重排令牌与独立信道编码（Eq.7 含下取整信息比特容量），其物理层实验评测的是标准硬/分层译码输出后的端到端退化；**实质差异**收窄为“残余比特误码感知的联合视觉令牌贝叶斯软估计 vs 同码长短码软译码 + 语义重排”的受控机制对决。 |
| **Roque et al. (2026-11-16)**, *Recursive Spectral Graph Partitioning Coding for Index Assignment in Semantic Communications (RSGP)* — 预印本 | https://arxiv.org/abs/2611.21238v1 ｜ https://arxiv.org/pdf/2611.21238v1 | **HTML 全文核实**（引言、Fiedler 谱二分与 UEP 结论） | 面向有噪比特翻转信道上离散 VQ 码本索引的二进制映射（Index Assignment）与不等错保护（UEP），证明谱二分层次码字映射可使保护高位比特带来系统性正收益。 | RSGP 仅评测文本嵌入（Banking77/MTEB）而非视觉自回归模型；**重要基线警示**：本轮尚未直接测量 `VAR-d16` 原始 4,096 码本的二进制汉明结构，但未来任何声称 `VAR` 软 MMSE 胜过硬判/UEP 的实验，应先实测原码本结构并纳入零额外传输比特的离线 `RSGP` 谱码字重映射基线（注：仍需离线构建与查表开销）。 |
| **Ren et al. (2026-12-06)**, *EAAR: Reliability-Controlled Verification for Visual Autoregressive Speculative Decoding* — 预印本 | https://arxiv.org/abs/2612.09566v1 ｜ https://arxiv.org/pdf/2612.09566v1 | 仅核查摘要 | 针对冻结 VAR 提出了基于目标熵的局部嵌入邻域支持门控（reliability-controlled token verification），揭示高熵令牌在嵌入邻域内存在不破坏保真的可容许替换。 | 面向推理加速（投机解码），而非无线有噪信道软接收或语义可读性评测。 |
| **Zhang & Su (2026-12-16)**, *Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures* — 预印本 | https://arxiv.org/abs/2612.26515v1 ｜ https://arxiv.org/pdf/2612.26515v1 | 仅核查摘要 | 研究有限字母表包擦除语义通信中的源条件动作风险矩阵与四类译码结果分解，与本课题强调“真值任务效用而非汉明/像素失真”方法论相近。 | 聚焦单步控制 Lyapunov 漂移风险而非多视角三阶联合擦除律或视觉自回归软译码。 |

---

## 二、对 `VAR` 辅线（Section 三.6）的可执行约束

1. **可读性先行已被 `SAVAR` 与 `R45-V1` 共同印证**：在冻结无条件 `VAR-d16` 与 `Qwen2-VL-2B` 判读器上，仅保留前 6 尺度无噪令牌再自回归续写 7–10 尺度已导致二元物体存在性可读性损失 `-18.75 pp`（`p=0.00418`），且四选一 `MCQ` 在 `10/14`（`71.4%`）的失败样例上仍给出正确选项。
2. **未来若重启 `VAR` 软译码实验，必过三道强基线**：
   - ① 实测 `VAR-d16` 原码本汉明几何并纳入离线零额外传输比特的 **`RSGP` 谱索引重映射**（配对硬判与 UEP）；
   - ② 真正合格的 **`n=432` 信道使用短码长软输入信道编码**（如冻结 `PEG-LDPC + OSD-1` 或缩短 `N=512→432` `Polar-SCL`，明确扣减信息载荷码率以容纳冗余校验位，配合 `R28-REV` 第 3.3 节 10,000 次均匀消息资格认证）；
   - ③ **双轨分账**：严格分开“条件尺度-6（`432` 信道使用，前 5 尺度 `660b` 无误共享）”与“端到端全有噪前缀（前 1–6 尺度全计费 `1,092b` 源载荷）”，并以独立多类别存在性/细粒度属性读取与足够统计把握度样本量统计正确变错、错误修复与净变化。
