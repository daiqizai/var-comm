# 第 25 轮（`round25` · 第七周期 `R25–R28` 首轮）一页中文组会总结报告（`R25_ONE_PAGE_SUMMARY_zh.md`）

- **实例与轮次节点**：实例 A ｜ `var-comm-sci-explore` ｜ 分支 `explore/semcom-scientific-loop-20261227` ｜ 第 25 轮（开放科研探索第 10 轮 · 第七观察窗口 `R25–R28` 第 1 轮 · `2026-12-30` 持续执行授权第 3 轮）
- **锚定与锁仓链**：R24 已核验远端发布基准 `6daf3fad8ac5ab9d899d21093aa5a9eb1cb45427` $\to$ 查重前阶段 A+B 五份盲选与盲评原稿逐字节恒等 Git 锚定 `c0a78964b99498ae39fba67d671298aa186c5d39`（`106,291` 字节，`320/320` 十六进制 SHA-256 零差异，`4/4` 盲选室与盲评室均 `0` 次 Shell 调用）$\to$ 阶段 4 初始锁仓 `66d5a5811a005e2c17c59374415d54cbc37a8536` $\to$ 首跑产出前放宽分词长度 `max_length=192` 与 `FP64` GPU 矩阵乘分支及轨道 A 无穷大字符串化窄补丁 `617658a4ab970efed67ce29dfa36912e7f4da472`（`EXP-R25-02` 正式运行提交）$\to$ 首跑产出前放宽稀疏邮件特征分位数跨度检查 `require_quantile_span=False` 的 `+2/-2` 行窄补丁 `10ade43b0fcd3057e3f916db548587415a10a33b`（`EXP-R25-01` 正式运行提交；预注册协议、划分证书与数据脚本全程 `0` 字节改动，阶段 5 核验 `6/6` 锁定文件相对 `10ade43b0f` 严格 `0` 字节差异）
- **独立审计与确认集裁决**：已完成阶段 5 独立只读 `xhigh` 法医终审（[R25_S5_independent_audit_dev.md](../confirmation/R25_S5_independent_audit_dev.md)，`1,816` 行，`0` 次确认留出集与测试文件触碰，在无 NumPy 纯标准库环境下独立重实现 `PCG64`、`45` 位十进制 Gauss–Legendre 求积、`.npz` 解析、正则逻辑回归/岭回归与统计核，复原全部 `79/79` 个派生随机种子、`9/9` 份产物 SHA-256、`26/26` 组统计输出 `0 ULP`、`EXP-R25-01` 全部 `6,700` 个逐段格与 `224` 个方案均值 `0 ULP` 及 `EXP-R25-02` `5,160` 条记录与 `112` 个分体制汇总格，透明检出 2 项需修订理论表数值的 `[S0]` 计算问题 `R25-F01/F02` 与 `R25-F03..F42` 协议及机制校准项，并将 `EXP-R25-02` 严格 `G3` 重判为 `False`），签发 **`0 / 2` 解封授权**——全部确认留出集与官方 `test.parquet` 维持 **`100% SEALED_NOT_RUN`**。
- **实际算力与资源账本**：`EXP-R25-01`（CPU `124.37s = 0.000h`）+ `EXP-R25-02`（首跑前 `max_length=48` 分词截断断言中止调试墙钟 `373s = 0.104h` 如实计账 + 正式单卡 `A800 GPU 0` 双异构预训练掩码语言模型 `ALBERT-base-v2` / `ELECTRA-small-generator` 补全与多类执行头评测全进程墙钟 `343.23s = 0.096h`［进程内 GPU 计时 `0.0886h`］，本轮合计 **`0.200` GPU 小时**）；6.0h 滚动窗口累计消耗 **`5.514 / 6.000` GPU 小时**，剩余可用额度 **`0.486` GPU 小时**。

---

## 一、科学故事诊断与主线（按 `good-story` 中文规范构建）

### 最强故事
当通信预算紧缩到每步只能发送 `1 bit` 判断、或在多跨度连续丢包后只允许重传 `1` 个缺失跨度时，**“利用模型自身的置信度结构（决策边界低把握样本、或生成式语境补全引发的任务置信度大跳变）去引导探测与重传，究竟在什么条件下优于公开均匀基线，又会在哪道机制边界上被更简单的校准统计量击败？”** 作为第七观察窗口（`R25–R28`）的首轮，本轮将全部实测资源投入两项查重前独立 Git 锚定的非重复零背景盲选新问题（`Track N-1`：`EXP-R25-01` 与 `Track N-2`：`EXP-R25-02`），得到了两条互补且经受住 `1,816` 行独立法医审计的清晰结论。在**发送端 `1-bit` 休眠线索环境变化探测（`EXP-R25-01`）**中，我们证明了无穷小预测损失下无标记边界探测相对公开定时探测的单步局部 Fisher 信息比由边界密度指数 $\alpha=1$ 分界，且一切对数几率在零点具正有限连续密度的平滑分类器恒落入 $\alpha=1$ 临界类、服从闭式临界常数 $\Lambda_0 = \frac{8f_Z(0)\mu}{1-\mu^2}$（四套 `1:1` 类别平衡数据上 `cal_a` 临界比方向对验证集经验几何信息比方向预测 `4/4` 一致）；但同时发现，**单步渐近 Fisher 排序并不等于有限段序贯决策排序**——在双峰谷 $\widehat{\Lambda}_0 < 1$ 的真实邮件集 `Spambase #94` 与射电脉冲星集 `HTRU2 #372` 上，公开定时探测因被迫在 `80.2%–86.5%` 高准确率内部样本上承受近似随机猜测的巨大即时损失，使无标记边界探测 `P1` 在全部三套真实观测数据上反而一致显著胜出（`+6.56, +8.31, +2.76 pp`），而单一无标记通道在未知基线漂移下确实遭受秩一不可辨识风险（`MAGIC` 正漂移虚警膨胀 **`11` 倍**，负漂移真检出率由 `81.25%` 跌至 `12.50%`，叠加 8 步换码代价后在三库上反转为双体制 `KB1` 占优）。在**接收端多跨度丢包生成式补全与单跨度选择性 ARQ（`EXP-R25-02`）**中，我们首先证明双跨度 $M=2$ 下双博弈方 Shapley 置信度跳变差恒等于单留一补全置信度差 $\Delta c_0 - \Delta c_1 \equiv c_0 - c_1$（从而 `P1` 与留一低任务置信度 `B2` 在全部 `5,160/5,160` 条指令上严格等价）；进而在两套零历史暴露真实人类指令集（`CLINC150` `n=1,200` 与 `Banking77` `n=900`）配两套异构预训练掩码语言模型（`ALBERT-base-v2` 与 `ELECTRA-small-generator`）的全部 `4/4` 套自然双跨度丢包组合上证实：**生成补全置信度跳变刻画的是“编造词对分类分布的扰动幅度”而非“恢复真实跨度的净纠错价值”，盲评杀手基线“不含任何跳变量的位置/不确定度校准净纠错价值预测器 `KB1_CalibratedNetVoI_NoJump`”在 `4/4` 套组合上全面击败 `P1`（`+8.42, +3.00, +2.50, +3.11 pp`），且即使完全剥离位置特征、首槽截距与字节长度信息后优势依然成立，额外并入跳变特征亦未带来任何显著正向增益（`-0.33 ~ +0.11 pp`）**。

### 这个故事为什么成立
- **核心矛盾**：
  1. 在 `Track N-1` 中，单步局部信息论直觉认为“只要双峰分类器满足 $\Lambda_0 < 1$，公开定时探测在有限流上就应击败边界探测”；
  2. 在 `Track N-2` 中，生成式语义通信直觉认为“预训练语言模型补全某缺失跨度后若令任务分类置信度剧烈跳变，该跨度就最值得优先重传”。
- **关键转折（改变判断的证据）**：
  1. `EXP-R25-01` 揭示了“局部渐近信息效率”与“有限时域检测前即时猜测代价 + 换码收益符号”的解耦，而阶段 5 法医反事实进一步抓出了原序贯实现中 $\mathcal{W}_0$ 与 $\mathcal{W}_1$ 共用真实配对联合码 $A_{\mathrm{joint}}$ 使虚警白拿正收益的隐藏混杂（`R25-F03`），通过同步分层置换 $\mathcal{W}_0$ 辅助输入与引入 8 步重同步换码代价，精确还原了 `B0` 虚警退化与漂移下 `KB1 > P1` 的机制反转；同时用 `45` 位高精度求积修正了双峰高斯积分分位点配对错误（`R25-F01 [S0]`）并撤回了 `KB2` 未联立主时隙似然的二维行列式误记（`R25-F02 [S0]`）。
  2. `EXP-R25-02` 用精确代数恒等式消解了 $M=2$ 下“Shapley 联盟跳变”的表面复杂性（`R25-F11`），并用阶段 5 交换对称无位置无字节五折反事实（`R25-F12/F13`）排除了“受控套件固定首槽位置先验或分包字节长度”的替代解释，证明在真实口语与银行指令中，直接针对掩码间隙不确定度校准净纠错价值（`KB1`）比观察单次确定性生成补全引起的置信度跳变稳健得多。
- **对领域的意义**：为低比特在线监控与生成式语义重传确立两条可复用的设计判据：① 平滑分类器的边界探测效率在 $\eta\to 0$ 时由单一无量纲常数 $\Lambda_0 = \frac{8f_Z(0)\mu}{1-\mu^2}$ 决定，但有限时域协议必须同时约束未知基线漂移（双体制混合破除秩一混淆）与误切换代价；② 双跨度选择性 ARQ 无需计算单跨度生成补全后的任务置信度跳变（其与留一置信度等价且易受虚构词误导），直接在掩码间隙分布熵与蒙特卡洛动作分歧上校准净纠错价值即可支配跳变排序。

### 故事主线
1. **研究背景与未解问题**：第 25 轮开启第七周期，聚焦两个去掉通信约束后即完全消失的核心问题——每步 `1 bit` 下如何兼顾当下预测与休眠线索激活检测（`EXP-R25-01`），以及多跨度丢包仅能重传 `1` 跨度时生成补全先验如何扭曲重传排序（`EXP-R25-02`）。
2. **解析理论与代数支点**：导出 $\alpha=1$ 幂律相变、平滑对数几率分类器 $\Lambda_0$ 闭式公式与单一无标记通道漂移秩一坍缩 $\det\mathbf{I}=0$，同时证明 $M=2$ 下 Shapley 跳变排序与留一低任务置信度排序严格恒等（$\Delta c_0 - \Delta c_1 = c_0 - c_1$）。
3. **严格类别平衡与改写簇隔离实验**：在 4 套严格 `1:1` 类别平衡多视图流（`Rice #545`、`Spambase #94`、`HTRU2 #372`、`MAGIC #159`）与 2 套同意图改写簇隔离真实人类指令集（`CLINC150`、`Banking77`）+ 受控反事实槽位对（`PairedSlot`）配两套离线异构 MLM（`ALBERT`、`ELECTRA`）上完成开发集锁仓实测。
4. **实证对比与意外现象**：`EXP-R25-01` 中 $\widehat{\Lambda}_0$ 方向 `4/4` 命中单步经验几何信息比，但有限段双世界准确率却是 `P1` 在三套真实流上全胜 `B1`（`+2.76 ~ +8.31 pp`）且 `G4/G6` 落败；`EXP-R25-02` 中自然语料 `4/4` 套组合上无跳变 `KB1` 一致击败 `P1`（`+2.50 ~ +8.42 pp`），跳变特征增量不显著。
5. **阶段 5 独立法医终审与七组反事实闭环**：独立重算 `6,700` 段级格、`5,160` 指令行与 `26/26` 统计输出达 `0 ULP`，如实披露并修订 `R25-F01/F02` 两项 `[S0]` 理论表计算错误，严格重判 `EXP-R25-02` `G3_strict = False`，并用同步辅助置换、负漂移、8 步换码代价与交换对称无位置无字节重拟合彻底厘清机制边界。
6. **封存保护与下一轮推进**：两项实验均维持 `0/2` 解封（全部确认集 `100% SEALED_NOT_RUN`），带着经审计校准的理论推论与实验防混杂准则无缝接续第 26 轮开放盲选。

### 证据地图

| 核心主张 | 支撑证据与统计区间（开发集 `dev`） | 证据边界与限制（阶段 5 法医校准） |
|---|---|---|
| **主张 1**：对称独立模型下边界探测信息呈 $\Theta(\delta^{2\alpha/(1+\alpha)})$ 相变，零点具正连续对数几率密度的平滑分类器恒有 $\alpha=1$ 且 $\Lambda_0 = \frac{8f_Z(0)\mu}{1-\mu^2}$；单无标记通道在未知基线漂移下 $\det\mathbf{I}(\theta,u)=0$ | `EXP-R25-01` 轨道 A `30` 个幂律点、原提案 `5` 个扰动比值与单无标记/双体制 Fisher 矩阵 `0 ULP` 复算；阶段 5 `45` 位精度求积核实单峰/双峰 $\Lambda_0 \gtrless 1$ 收敛；`MAGIC` 正漂移下 `P1` 虚警率 `34.38%` 为 `KB1` `3.125%` 的 `11×` | 必须采用阶段 5 修正后的双峰积分值（$\Lambda_0 = 0.5859, 0.2517$，`R25-F01 [S0]`），撤回 `KB2` 未联立主时隙似然的 5 行二维行列式记录（`R25-F02 [S0]`），并将数值凹包限定于登记 `501` 阈值族（`R25-F08`） |
| **主张 2**：四库校准 $\widehat{\Lambda}_0$ 方向与验证集经验几何信息比方向 `4/4` 一致，而原有限段序贯实现中 `P1` 在三套真实观测流上显著优于 `B1` | `cal_a -> val` 方向命中 `4/4`；`P1 - B1`：`Rice +6.56 pp`（`CI [+2.63, +10.23]`, $p=0.00153$）、`Spambase +8.31 pp`（`CI [+5.37, +11.12]`, $p=1.55\times 10^{-5}$）、`HTRU2 +2.76 pp`（`CI [+0.67, +4.71]`, $p=0.00953$） | 验证经验比属边际分布代入几何代理量（`R25-F28`）；原实现中 $\mathcal{W}_0$ 与 $\mathcal{W}_1$ 共用真实配对 `A_joint` 使误报具正收益且 `16` 段门限未保证 `10%` 等虚警（`R25-F03..F06`），`G4/G6` 均失败，高换码代价（8 步重同步）下 `Rice/Spambase/MAGIC` 反转为 `KB1 > P1`（`R25-F42`） |
| **主张 3**：双跨度 $M=2$ 丢包下 Shapley 置信度跳变排序 `P1` 与留一残余任务不确定度排序 `B2` 代数恒等（$\Delta c_0 - \Delta c_1 \equiv c_0 - c_1$） | 严格代数证明（系数为 `1`）及 `EXP-R25-02` 全部 `6` 套组合 `5,160 / 5,160` 条记录上 `P1` 与 `B2` 执行结果 `100%` 一致 | 仅靠 $M=2$ 实验无法识别 Shapley 联盟交互的独立价值，至少需 $M\ge 3$ 且存在改变排序的非可加交互（`R25-F11`） |
| **主张 4**：等单跨度重传名额下，不含显式跳变的校准净纠错价值预测器 `KB1_NoJump` 在全部 `4/4` 套真实人类指令与异构 MLM 组合上一致优于 `P1`，并入跳变特征未获显著正向增量 | 开发集诊断统计（`0 ULP`）：`KB1_NoJump - P1` 在 `CLINC150-A +8.42 pp`（$p=5.0\times 10^{-5}$）、`Banking77-A +3.00 pp`（$p=0.00960$）、`CLINC150-E +2.50 pp`（$p=0.00070$）、`Banking77-E +3.11 pp`（$p=0.00155$）；阶段 5 交换对称无位置无字节五折重拟合仍保持 `82.92%, 73.00%, 86.33%, 72.67%`；`KB1_Plus - KB1_NoJump = -0.33 ~ +0.11 pp` | 因 3 项 `KB1_Plus vs KB1` 非零差异 `<15` 条，严格 `G3_strict` 改判为 `False`，全部统计定性为**开发集诊断结论**（`R25-F15`）；优势限定于等单跨度重传名额（`KB1` 均重传 `6.12–7.23 B` 高于 `P1` `4.80–5.50 B`，`R25-F29`），实际跨度决策一致率为 `91.22%–96.00%`（正误结果一致率 `97.44%–99.50%`，`R25-F18/F19`） |

### 薄弱点
1. **序贯换码实验的世界反事实一致性与虚警标定（`R25-F03..F06`）**：任何检验“环境未变时误切换有代价”的序贯实验，必须在 $\mathcal{W}_0$ 的切换后解码器输入端同步切断或置换休眠特征配对关系，并使门限校准段长 $T_{\mathrm{cal}}$ 与验证段长 $T_{\mathrm{val}}$ 严格一致。
2. **多跨度重传的协议头字节可见性与完整逐跨度中间量落盘（`R25-F13, R25-F15..F17`）**：若接收端重传策略使用包长信息，须显式建模分包头部开销或默认采用无字节长度特征；且 `.npz` 必须落盘每个候选跨度的独立单补全置信度 $(c_0,c_1)$、独立熵 $(H_0,H_1)$ 与校准池特征矩阵，避免比率型基线（如 `B3`）部分记录无法独立反推。

### 重写目标
- 在第七周期（`R25–R28`）后续候选对比与周期总结中，将 `EXP-R25-01` 的平滑对数几率 $\Lambda_0 = \frac{8f_Z(0)\mu}{1-\mu^2}$ 定律与漂移秩一混淆明确定位为**经高精度求积勘误校准的理论主结果 + 有限段即时损失与换码代价双因素实证边界**，并将 `EXP-R25-02` 明确定位为**双跨度生成补全置信跳变重传假说的清晰开发集诊断证伪（由无位置无字节校准净纠错价值预测器 `KB1` 支配而正式收束归档）**。

---

## 二、最具解释力的四联机制诊断图

![Round 25 Diagnostic Mechanism Figure](./fig_r25_diagnostic_mechanism.png)

- **图件文件与读图注记**：矢量版 [fig_r25_diagnostic_mechanism.pdf](./fig_r25_diagnostic_mechanism.pdf) ｜ 高清位图 [fig_r25_diagnostic_mechanism.png](./fig_r25_diagnostic_mechanism.png)（图中四联所绘幂律曲线、`224` 个轨道 B 均值与 `112` 个分体制 ARQ 汇总格均经阶段 5 `0 ULP` 复算通过；注：子图 c/d 中双跨度 `P1 Shapley Jump` 与留一低任务置信度 `B2` 代数恒等，且子图 c 受控套件 `PairedSlot` 上 `KB1` 含固定首跨度角色先验，无位置无字节真实自然语料裁决以子图 d 及阶段 5 反事实七为准）。

---

## 三、公开文献检索说明与核验原文链接清单

本轮文献查重与先例核验使用 `literature-search-arxiv` 技能获取并核对了以下公开论文全文 HTML 或公开权威链接：
- Lahoud & Khawam (*IEEE Globecom Workshops* 2025)，*Joint Semantic Encoder and Power Allocation via Multi-Armed Bandits*：https://arxiv.org/abs/2508.10350 （已核全文 HTML）
- Wei et al. (*IEEE TWC* 2025)，*Task-Oriented Semantic Communication for Multi-Task Inference*：https://arxiv.org/abs/2504.21723 （已发表，已核全文 HTML）
- Wang et al. (2026-11 预印本)，*Adaptive Semantic Communication under Distribution Drift*：https://arxiv.org/abs/2611.23722 （已核全文 HTML）
- Sailor et al. (2026-10 预印本)，*Probing Acoustic Reliance in Speech Large Language Models via Localized Removal*：https://arxiv.org/abs/2610.33077 （已核全文 HTML）
- *Tube-Structured Semantic HARQ for Generative Video Receivers* (2026-05 预印本)：https://arxiv.org/abs/2605.09897 （已核全文 HTML）
- Shamir (*NeurIPS* 2014)，*Fundamental Limits of Online and Distributed Algorithms for Statistical Learning and Estimation*：https://arxiv.org/abs/1311.3494 （已发表，已核附录 A.5 定理 6 原文）
- Giobergia et al. (*KDD* 2025)：https://arxiv.org/abs/2408.14682 （已发表，公开原文核对）
- Gao et al. (2026-10 预印本)，*Copies or Sources?*：https://arxiv.org/abs/2610.06192 （预印本核对）
- *Bringing Order to Asynchronous SGD* (2026-05 预印本)：https://arxiv.org/abs/2605.02043 （预印本核对）
- Yan (2026-11 预印本)：https://arxiv.org/abs/2611.22439 ｜ Sun et al. (`CoMET`, 2026-11 预印本)：https://arxiv.org/abs/2611.09121 ｜ `V2X-NeSy` (2026-12 预印本)：https://arxiv.org/abs/2612.42001 （盲选淘汰项查重核对）
- Dissen et al. (*IEEE TASLP* 2025 已发表)：https://doi.org/10.1109/TASLPRO.2025.3574840

---

## 四、代码版本、配置、原始结果路径、复算命令与下轮（第 26 轮）已排队任务

- **锚定与执行代码提交**：盲选锚定 `c0a78964b99498ae39fba67d671298aa186c5d39` ｜ 初始锁仓 `66d5a5811a005e2c17c59374415d54cbc37a8536` ｜ `EXP-R25-02` 执行锁仓 `617658a4ab970efed67ce29dfa36912e7f4da472` ｜ `EXP-R25-01` `+2/-2` 行稀疏特征检查执行锁仓 `10ade43b0fcd3057e3f916db548587415a10a33b`
- **协议、划分证书与选题记录**：[R25_S4_PREREGISTERED_PROTOCOL.md](../protocols/R25_S4_PREREGISTERED_PROTOCOL.md) · [R25_split_verification_report.json](../audits/R25_split_verification_report.json) · [R25_OPEN_TOPIC_SELECTION_RECORD_zh.md](./R25_OPEN_TOPIC_SELECTION_RECORD_zh.md)
- **实验代码与可公开结果产物**：
  - 公共统计核、数据核验与绘图：[r25_exact_stats.py](../../../experiments/r25_exact_stats.py) · [prepare_and_verify_r25_datasets.py](../../../scripts/prepare_and_verify_r25_datasets.py) · [plot_r25_diagnostic.py](../../../scripts/plot_r25_diagnostic.py)
  - `EXP-R25-01`（`Track N-1`）：[run_exp_r25_01.py](../../../experiments/exp_r25_01_margin_exponent_probing_phase_transition/run_exp_r25_01.py) · [summary_dev.json](../experiments/exp_r25_01_margin_exponent_probing_phase_transition/results/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r25_01_margin_exponent_probing_phase_transition/results/frozen_params_dev.json) · [幂律相变与平滑 Lambda0 CSV](../experiments/exp_r25_01_margin_exponent_probing_phase_transition/results/track_a_phase_and_smooth_lambda0_dev.csv) · [漂移坍缩与反馈 CSV](../experiments/exp_r25_01_margin_exponent_probing_phase_transition/results/track_a_drift_collapse_and_feedback_dev.csv) · [四库 100 段逐段结果 CSV](../experiments/exp_r25_01_margin_exponent_probing_phase_transition/results/track_b_episode_metrics_dev.csv)（本地同步保留 `.gitignore` 过滤的中间流 `track_b_intermediate_streams_dev.npz`，SHA-256 `9c01c3d0...`）
  - `EXP-R25-02`（`Track N-2`）：[run_exp_r25_02.py](../../../experiments/exp_r25_02_generative_infill_retransmission_inversion/run_exp_r25_02.py) · [summary_dev.json](../experiments/exp_r25_02_generative_infill_retransmission_inversion/results/summary_dev.json) · [frozen_params_dev.json](../experiments/exp_r25_02_generative_infill_retransmission_inversion/results/frozen_params_dev.json) · [分体制 ARQ 汇总 CSV](../experiments/exp_r25_02_generative_infill_retransmission_inversion/results/regime_separated_arq_summary_dev.csv) · [5,160 条逐指令双跨度 ARQ CSV](../experiments/exp_r25_02_generative_infill_retransmission_inversion/results/per_utterance_2span_arq_metrics_dev.csv)（本地同步保留 `.gitignore` 过滤的中间可观测量 `intermediate_arq_observables_dev.npz`，SHA-256 `16cbc15b...`）
- **阶段 5 独立只读法医终审**：[R25_S5_independent_audit_dev.md](../confirmation/R25_S5_independent_audit_dev.md)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 experiments/r25_exact_stats.py
python3 scripts/prepare_and_verify_r25_datasets.py --verify-only
python3 experiments/exp_r25_01_margin_exponent_probing_phase_transition/run_exp_r25_01.py --mode dev
CUDA_VISIBLE_DEVICES=0 python3 experiments/exp_r25_02_generative_infill_retransmission_inversion/run_exp_r25_02.py --mode dev
python3 scripts/plot_r25_diagnostic.py
```

- **下轮（第 26 轮 · 第七周期 `R25–R28` 第 2 轮）已排队并即将启动的任务**：
  1. 在本轮成果完成远端快进推送与 `git ls-remote` 核验后，立即在最新远端发布 SHA 之上**逐字节恒等 Git 锚定**本轮运行期间已于中性空目录后台完成并保持未读冻结的第 26 轮阶段 A+B 五份零背景盲选与 `0%` 本地资产权重盲评原稿（`all_rooms_shell_hits = 0`，`reviewer_shell_hits = 0`，`review_sha256 = 695e0e71e02f...`），同时后台启动第 27 轮零背景盲选；
  2. 执行跨 25 轮全历史与兄弟实例公开固定提交查重，严格吸收 `R25-F01..F42` 防混杂硬约束（世界反事实切换目标隔离、匹配段长门限标定、协议头长度可见性显式计费、全部正式对比项覆盖 `G3` 非零分辨率筛查、独立逐候选中间量完整落盘），在剩余 `0.486` GPU 小时及 CPU 精确实验容量内推进第七周期第 2 轮判别实测。
