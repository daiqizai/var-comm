# R006 研究轮次报告：跨界机制向高泛函熵媒体的四场检验——压缩 RS 饱和墙、KLT 相位商吸收、双峰承重最优传输反例与观测分裂税

- **轮次编号**：`R006`（第二组四轮探索循环第二轮：针对 `R005` 暴露的微载荷答案向量天花板与变更清单保护税，将外存树算法、偏振光学几何相位、连续介质最优传输与统计信号检测分裂 GLRT 迁移至无共享旧底本 $S_0$、高泛函熵的新型三维/生理/力学/视觉媒体与风险受控接收机）
- **完成时间**：`2026-12-28 05:50 (UTC+8)`
- **唯一探索分支**：`feat/autonomous-semcom-labnew`
- **算力消耗账单**：本轮全部四项阶段 4 真实外部数据实验与四路阶段 5 独立只读法医审计**全程运行于多核 CPU，实耗 `0.000 GPUh`**（零抢占同组在跑 GPU 任务）；`6.0 GPUh` 滚动窗口六轮累计消耗仍为 **`0.728 / 6.000 GPUh`（`12.13%`）**。
- **本轮最终裁决**：**`12` 项跨界盲态提案 → 查重并完成 11 篇 2021–2026 arXiv HTML 全文公式核查入围 `7` 项 → 阶段 3 独立盲审凭 Rao-Blackwell 条件独立上界、泛函熵地板与群测试矩不可辨识证明淘汰 `3` 项 → 阶段 4 新建 4 套全新官方外部公开数据物理零交集划分（`DS-023..DS-026`）并完成 4 项纯 CPU 严苛交并检验 → 阶段 5 四路独立只读法医审计（复算超 `63,000` 项标量，$E_{\max} \le 3.33\times 10^{-16}$，从原始 EDF/NIfTI/QSM/ROI 重放验证）全部确认 `NO-GO`（`0 / 4` 开启留出集，4 套新留出集共 `70` 棵三维树、`32` 名脑电受试者、`22` 名步态参与者、`331` 条物理路牌轨迹 100% 保持原封不动；严格按总指令“一轮无人晋级就切换任务、数据类型或研究假设，不降低标准”自动进入 `R007`“专门推翻常见直觉、寻找严格反例与异常”第三主题轮）**。
- **关联公开产物**：
  - 预注册方案：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md)
  - 脱敏数据与物理实体零交集说明：[DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)（公开零交集数字证书：[splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json) · [splits_exp3_cert.json](splits_exp3_cert.json) · [splits_exp4_cert.json](splits_exp4_cert.json)；生成脚本：[prepare_r006_splits.py](scripts/prepare_r006_splits.py)）
  - 四联出版级诊断总图：[fig_r006_diagnostic.png](figures/fig_r006_diagnostic.png) / [fig_r006_diagnostic.pdf](figures/fig_r006_diagnostic.pdf)（生成脚本：[plot_r006_summary.py](scripts/plot_r006_summary.py)）
  - 四个实验目录与机器可读摘要：
    1. [exp1_tree_qsm/](exp1_tree_qsm/)（[dev_summary.json](exp1_tree_qsm/results/dev_summary.json) · [per_tree_metrics.csv](exp1_tree_qsm/results/per_tree_metrics.csv) · [track_a_eta_sweep.csv](exp1_tree_qsm/results/track_a_eta_sweep.csv) · [README_zh.md](exp1_tree_qsm/README_zh.md)）
    2. [exp2_eeg_phase/](exp2_eeg_phase/)（[dev_summary.json](exp2_eeg_phase/results/dev_summary.json) · [per_subject_metrics.csv](exp2_eeg_phase/results/per_subject_metrics.csv) · [engineering_checks.json](exp2_eeg_phase/results/engineering_checks.json) · [README_zh.md](exp2_eeg_phase/README_zh.md)）
    3. [exp3_cadwalk_ot/](exp3_cadwalk_ot/)（[dev_summary.json](exp3_cadwalk_ot/results/dev_summary.json) · [per_participant_metrics.csv](exp3_cadwalk_ot/results/per_participant_metrics.csv) · [stance_phase_variance_and_counterexample.csv](exp3_cadwalk_ot/results/stance_phase_variance_and_counterexample.csv) · [README_zh.md](exp3_cadwalk_ot/README_zh.md)）
    4. [exp4_gtsrb_glrt/](exp4_gtsrb_glrt/)（[dev_summary.json](exp4_gtsrb_glrt/results/dev_summary.json) · [observation_splitting_tax.csv](exp4_gtsrb_glrt/results/observation_splitting_tax.csv) · [frozen_plan.json](exp4_gtsrb_glrt/results/frozen_plan.json) · [README_zh.md](exp4_gtsrb_glrt/README_zh.md)）

![R006 四项跨学科高泛函熵与风险控制实验诊断总图](figures/fig_r006_diagnostic.png)

---

## 一、中文组会核心摘要（原有判断 → 意外现象 → 竞争解释 → 判别证据 → 适用边界）

1. **原有判断**：
   - 鉴于 `R005` 的结构化任务被 `< 64 B` 短答案向量、变更清单保护税或 `2 B` 伴随速度击穿，本轮强制引入 `> 8,192 bits` 条件 Fano 门槛与 `< 1 KiB` 真实短码攻击筛查，测试四项跨学科迁移机制：（a）外存树布局结合系统式 `RS(n,k)` 离散凸部分幸存公式 $S_{n,k}(d)$，通过主动增大三维激光雷达树木根-叶路径内部擦除相关性提升完整路径交付率；（b）偏振光学 Pancharatnam 联络在复射影商空间 $\mathbb{C}^{64}/U(1)$ 中以 `0 bit` 开销消去 64 通道脑电互谱 $C_{t,f} = x_{t,f} x_{t,f}^H$ 的公共相位自由度，并检验 Bargmann 闭环几何相位 $\Phi$ 对二维联合预测的受挫阻碍；（c）连续介质最优传输 McCann 位移插值对比欧拉原地生灭预测动态足底压力场；（d）空间异质分块噪声下将接收观测对半拆分为生成集 $Y_A$ 与独立审计集 $Y_B$，用竞争假设白化 GLRT + Learn-Then-Test (LTT) 控制选择性事实确认风险 $R_{\mathrm{sel}} \le 5\%$。
2. **意外现象**：
   - **现象 A（固定记录下“联合路径存活 vs 单枝段边际召回”发生 `+43.55 pp` vs `0.001 pp` 极端分离，但放开包内差分压缩后全体撞上 `100%` 全局 RS 饱和墙）**：在 `Zenodo 6981485` 真实热带森林激光雷达三维树木 `QSM`（`32` 棵高熵准入校准树，`0` 错误完整声明）的轨道 A（固定 `24 B/记录`、`RS(12,10)`、`p=0.20`）中，把装包归属从路径聚簇（$\eta=0$）随机交换至 $\eta=1$，**单枝段边际恢复率保持 `86.444% -> 86.444%` 恒定不变（全方法最大极差仅 `0.00101 pp`），根到叶完整路径交付率却从 `46.23%`（Demaine 树背包 DP 更达 `51.03%`）暴跌至 `2.67%`（`-43.55 pp`）**！然而一旦在轨道 B 开放包内 `18 B` 同包父子差分与列转置 `Zstd` 压缩，系统帧体积收缩至总包预算的 `53.45%`，腾出的 `~46.5%` 均衡 RS 校验冗余直接把 `B1..B7` 及提议方案在 `IID p=0.20` 下全部推至 **`100.0%` 饱和**（`GE4` 突发擦除下 `B5_HLD = 99.6665%` vs `Proposed = 99.6665%`，仅差 1 条轨迹上的 1 个叶节点 `-0.000044 pp`；反而单独拆分 `RS(12,6)` 主干 UEP 块因分块与填充损耗掉至 `98.85%–99.43%`）。
   - **现象 B（Pancharatnam `0-bit` 相位商大胜零相位 `-43.05%` 且 Bargmann 几何受挫在 `21/21` 名受试者全员为负，但 KLT 空间能量集中让简单因果最大电极吃掉了 `96.74%` 零比特收益；同时“付费 `1 B` 可观测幅值 + `0-bit` 不可观测相位商”在 `21/21` 人上完胜“付费 `2 B` 复增益”）**：在 `PhysioNet EEGMMIDB`（`21` 名样本外受试者、`32` 包 `16,704 B`、`RS(16,13)`、`p=0.10`）上，`KLT + Pancharatnam` 将最坏后选空间滤波算子误差 $E_P$ 从零相位的 `0.051539` 降至 `0.029353`（`-43.05%`）、从时域 DPCM 的 `0.086110` 降至 `0.029353`（`-65.91%`），且在 `33,264` 个时频三角回路上验证闭式 $D_{\mathrm{joint}}^*$ 误差 `2.11e-15`、控制 $(a,b,c)$ 后 `21/21` 名受试者的双参考预测收益随 $|\Phi|$ 增大严格负斜率衰减（`-0.2264 / rad`）。**但同基底零比特因果最大电极相位匹配（`0.030075`）已吸收了 `96.74%`（95% CI `[96.00%, 97.66%]`）的相位增益**，使全向量 Pancharatnam 剩余净增益仅 `+2.40% < 3.0%`（且个体第一 KLT 模态能量占比与剩余边际增益呈显著负相关 Spearman $\rho = -0.651, p=0.0014$）！更具启发性的是：**`1 B` 非负实增益 + `0-bit` Pancharatnam 相位商（`0.027911`）在 `21/21` 名受试者上 100% 击败了同时为幅值和相位付费的 `2 B` 复最小二乘增益（`0.028823`，改善 `+3.16%`，`LCB99.375 = +2.42%`，精确符号检验 $p = 9.54\times 10^{-7}$）与 `4 B` 复增益（`0.030928`）**！
   - **现象 C（方差收缩恒等式精确至 `5.78e-12`，但人类中立支撑期双峰承重让 McCann 最优传输以 `0% vs 100%` 完败于欧拉原地生灭，并在无接触足弓制造 `+7.49 pp` 虚假压力）**：在 `Zenodo 1265420 CAD WALK`（`11` 名样本外参与者、`7,392` 段精确整数最小费用流最优传输）上，连续粒子矩恒等式 $V(\mu_s^L) - V(\mu_s^W) = s(1-s)C_{\pi^*}$ 残差仅 `5.78e-12`；但在真实步态中立承重转移的 **`1,238` 个确认双峰（后足减载 + 前足加载）非锚点帧上，欧拉原地生灭取得 `1,238 : 0`（`100% vs 0%`）全胜**，McCann 位移插值把压力质量强行推过腾空的中足足弓，使中足虚假接触质量从 `0.244%` 暴增至 `7.733%`（恶化 `+7.49 pp`，`LCB99.375 = +5.18 pp`）！自适应 `2-bit` 四级混合虽在 `86.2%` 分段聪明退回纯欧拉并优于打乱模式（`0.036934` vs `0.040016`, `LCB +4.30%`），整体仍输给零接触足迹游程编码 `B1_ZeroMaskRLE`（`0.036086`，`LCB -7.82%`）。
   - **现象 D（`50%` 观测分裂付出 `-12.27 ~ -25.46 pp` 准确率重税，被完整观测收缩判别 + 局部块 SNR 校准器在 5% 经验风险下以 `32.5% vs 15.6%` 覆盖率碾压；且单包 `522 B` PCA256 击穿局部对比度准入线）**：在 `GTSRB` 真实物理路牌轨迹（`326` 条校准轨迹、每条物理路牌仅取 1 帧）上，拆出 `50%` 空间块做独立生成竞争审计（`M1`）直接损失 `12.27 pp`（高冲突档）至 `25.46 pp`（轻噪档）原始 Top-1 准确率，首阈值样本外错误率高达 `38.89%`；反观不拆分观测的**非生成完整观测收缩 LDA + 局部高低噪块统计逻辑校准器 `A3`** 将原始准确率推至 `64.42%`、首阈值错误率压至 `9.86%`（在 `5%` 经验选择性风险下覆盖率 `32.52%` 超过 `M1` `15.64%` 两倍以上），且所有 11 种方法在 Bonferroni 精确二项 LTT 门控（零错误最小确认数 $n_{\min}=129$）下认证覆盖率均为 `0%`。同时，在裁剪平滑的 $48\times 48$ 路牌 ROI 上，单包 `522 B`（`256` 个 FP16 全局 PCA 系数）把 `50` 次后选局部光度对比误差压到 `14.17% < 14.47%` 冻结准入线。
3. **竞争解释**：
   - 本轮四个 `NO-GO` 共同揭示了高熵媒体跨界机制能否转化为净通信收益的**四道物理分水岭**：
     1. **压缩释放的全局纠删冗余饱和效应（`EXP1`）**：拓扑聚簇只有在**欠容量/局部部分存活区**（$K_{\mathrm{comp}} \approx N$ 或严苛低延迟小块）才决定生死；一旦预算允许整对象自包含压缩释放 `>40%` 全局校验冗余，系统式 RS 的全或无恢复悬崖在设计擦除率内将所有布局推向同一 `100%` 平台。
     2. **正交基能量集中对商空间对齐的吸收与“可观测自由度付费、不可观测规范免单”法则（`EXP2`）**：当多通道信号经 KLT 旋转后第一特征模态集中了过半能量（`56.6%`）时，对齐单一最大参考通道相位已近似对齐全向量内积；而把宝贵字节只花在**任务可观测的实幅值增益（`1 B`）**上、用零比特几何相位对齐消去**任务不可观测的 $U(1)$ 规范相位**，严格优于同时为实虚部付费的传统复标量预测（`2 B`）。
     3. **非连通支撑集上的质量守恒错配（`EXP3`）**：Wasserstein 位移插值隐含“质量沿欧氏测地线连续搬运”的守恒律，一旦物理过程是跨零接触禁区的双中心独立生灭，测地线搬运必然在禁区中央制造虚假质量。
     4. **有限观测下的信息分裂税与高斯失配反常（`EXP4`）**：在信源维度受限且观测稀缺时，留出一半像素给独立审计器造成的声明退化远大于独立似然比带来的检验收益；且在 `[0,255]` 截断失配的高斯模型下，精确局部方差白化虽大幅提升对数似然比绝对分差（`+124.9`），却未必改善正确/错误声明的全局排序 AUROC（打乱方差 `0.8498` vs 真实方差 `0.8158`）。
4. **判别证据**：
   - 阶段 3 盲审给出匹配可枚举先验下 **扩散去噪轨迹条件独立马氏链 $X \perp Z_{1:K} \mid (Y,M)$ 的 Rao-Blackwell 最优性证明**（斩 `Item-4`）与 **群测试密度曲线 $g(\rho) = \sum_s a_s \rho^s(1-\rho)^{N-s}$ 的位置不可辨识证明**（斩 `Item-7`）。
   - 阶段 5 四路独立只读法医审计从原始 CSV 及原始二进制数据（EDF/NIfTI/QSM/ROI）逐项复算：`EXP1` `4,356` 项标量 $E_{\max}=0$ 并重放 `13,212,842` 次 GF(256) 分片恢复、`EXP2` `6,888` 行与 `288` 组 Bootstrap $E_{\max}=0$ 并从原始 EDF 重放至 $8.67\times 10^{-17}$、`EXP3` `49,583` 项标量 $E_{\max}=0$ 并独立用 HiGHS LP 核验最小费用流、`EXP4` `3,066` 项标量 $E_{\max}=3.33\times 10^{-16}$ 并对 `1,563/1,563` 个评测实例执行反事实像素翻转确认零 $Y_B$ 泄漏。
5. **适用边界与审计透明披露**：
   - **包头字段布局偏差备案**：四项实验均严格遵守每包 `522 B` 总线字节与 `512 B` 负载上限，但 `EXP1/EXP2` 的 `8 B` 包头具体子字段顺序及 `EXP3/EXP4` 的 `6 B 头 + 4 B CRC32` 与预注册通用字段表存在格式差异（方法间完全公平，无额外负载空间获益）。
   - **指标与实现范围备案**：`EXP1` 代码将叶路径作为主列并漏实现了独立付费复制基线，阶段 5 审计补充复算了叶+分叉等权合并指标 $C^{L+B}$，确认 `NO-GO` 不变；`EXP2` 仅评测规范运动想象 `R04` 记录（`106` 名 `160 Hz` 受试者），其 `1 B 实增益 + Pancharatnam` 胜过 `2 B 复 LS` 属开发集探索性发现，严禁事后替换主方法开启留出集；`EXP4` 的 `M5` 使用完整观测声明配两半竞争分（非严格双向独立声明交叉拟合），且 `PCA256` 单包攻击在赋予无丢包保证时达标（计入 `2%` 单包丢包回退后误差升至 `15.65% > 14.47%`）。四项任务的 Fano 下界均为明确指定局部扰动/误码模型下的条件性下界。全部四套留出集保持 100% 物理封存。

---

## 二、基于证据边界的科学故事梳理（应用 `good-story` 校准）

### 最强故事
把其他学科里数学上无懈可击的优美定理搬进语义通信，并不自动产生物理链路上的净胜，因为**真实信源的几何集中性、非连通生灭物理与传统压缩纠删的容量释放，会在定理假设的边缘重塑胜负**：在四项零 GPU 消耗、复算精度达 $10^{-16}$ 的全新外部公开数据实验中，外存树聚簇在固定字长下虽将根-叶完整率拉开 `+43.55 pp`（单枝段召回率仅差 `0.001 pp`），却在包内差分 `Zstd` 释放 `47%` 校验冗余后与经典重链分解双双撞上 `100%` RS 恢复天花板；偏振光学 Pancharatnam 相位商虽零开销砍掉 `43.1%` 互谱误差并在 `21/21` 名受试者上证实 Bargmann 闭环受挫，却被 KLT 第一空间模态能量集中支持的简单最大电极相位匹配吃掉 `96.74%` 收益——反而意外揭示“**只为可观测实幅值付 `1 B`、对不可观测全局相位用 `0-bit` 商对齐**”在 `21/21` 人上一致击败付 `2 B` 传复增益；最优传输位移插值虽将二阶矩恒等式验准到 `5.8e-12`，却在人类步态双峰承重期以 `0 : 1,238` 帧完败于欧拉生灭并向腾空足弓灌入 `+7.49 pp` 虚假压力；而接收端 `50%` 观测分裂审计因 `-12.27 ~ -25.46 pp` 分裂税被完整观测收缩判别器拉开两倍以上安全覆盖率——这四道精确测出的物理边界，直接把下一轮（`R007`）引向**欠容量/全或无悬崖反常、多付费传不可观测自由度反而劣化率失真、以及高斯模型失配下精确噪声白化反不如粗糙权重的反直觉悖论**。

### 这个故事为什么成立
- **关键矛盾**：跨界语义通信研究常满足于“证明数学恒等式成立，且优于未对齐/随机打包的朴素基线”，却忽略了同预算下**正交变换能量集中、自包含压缩释放的高码率 RS、解剖学非连通支撑集与完整观测判别器**这四类真正致命的竞争机制。
- **改变判断的证据**：本轮每一项负结果都同时拿出了**强正方向的单变量机制证据**（`+43.55 pp` 路径聚簇效应、`21/21` 人 Bargmann 负斜率、`5.8e-12` 运输方差恒等式、`+124.9` 异质白化分差）与**击穿工程门槛的硬反例**，让审稿人看清机制在哪里真实作用、又在哪里被什么物理量抵消。
- **对领域的实质贡献**：提炼出四条可定量检验的设计准则——（1）拓扑装包必须在压缩后冗余不足以整块恢复的欠容量区工作；（2）商空间编码应遵循“可观测模长付费、不可观测规范相位免单”；（3）在含零接触禁区的物理场上慎用欧氏测地线最优传输；（4）小样本接收端事实风险控制优先采用不损失声明信息的完整观测收缩判别与局部信噪比校准，而非粗暴对半留出观测。

### 故事主线
1. **跨界立项与全文核查**：12 项跨学科盲态提案经历史查重与 11 篇 arXiv 原文 HTML 全文核对，浓缩为 7 项匿名候选。
2. **定理与红线先斩三项**：盲审证明匹配先验下去噪轨迹受 Rao-Blackwell 后验上界约束、单比特星系分类触碰泛函熵红线、群测试密度曲线无法定位具体时频单元。
3. **四套新数据零交集对决**：在森林激光雷达三维树、64 通道脑电、动态足底压力阵列与物理路牌轨迹上同步验证机制闭式与传统刺客上包络。
4. **法医零误差复核与反常线索提炼**：四路独立只读审计以 $E_{\max} \le 3.33\times 10^{-16}$ 确认 `0/4` 解锁留出集，并从实验内部发现的三项反常现象自然导出 `R007` 直觉推翻专场。

### 证据地图

| 核心主张 | 支撑原始证据位置 | 独立核验与限制（证据边界） |
| :--- | :--- | :--- |
| 固定 `24 B` 记录与 `RS(12,10)`（`p=0.20`）下，跨路径随机交换 $\eta:0\to 1$ 使单枝段恢复率保持 `86.444%`（极差 `0.001 pp`）而根-叶完整率跌落 `-43.55 pp`；但包内 `18 B` 差分+`Zstd` 释放冗余后 `B1..B7` 与提议法同达 `100%` 饱和 | [exp1/dev_summary.json](exp1_tree_qsm/results/dev_summary.json) · [track_a_eta_sweep.csv](exp1_tree_qsm/results/track_a_eta_sweep.csv)（`4,356` 项审计复算 $E_{\max}=0$） | **开发集证伪归档**（`70` 棵留出树封存）；饱和结论限于 $N=12\lceil m/200\rceil$ 充裕包预算，欠容量预算下的非饱和区待单独立项检验。 |
| 64 通道脑电互谱传输中，KLT 基底下因果最大电极（`0 bit`）吸收 `96.74%` 相位商增益（留给全向量 Pancharatnam `+2.40% < 3%`）；探索性对比中 `1 B 实增益 + 0-bit Pancharatnam` 在 `21/21` 人上胜 `2 B 复 LS`（`+3.16%`, $p=9.54\times 10^{-7}$），且 `33,264` 个 Bargmann 回路斜率 `21/21` 为负 | [exp2/dev_summary.json](exp2_eeg_phase/results/dev_summary.json) · [per_subject_metrics.csv](exp2_eeg_phase/results/per_subject_metrics.csv)（审计重放至 $8.67\times 10^{-17}$，$E_{\max}=0$） | **开发集证伪归档**（`32` 名留出受试者封存）；仅覆盖 `160 Hz` 标准 `R04` 记录，Bargmann 压缩字节斜率基于离线双参考诊断，`1B 实增益+Pan` 需未来独立预注册验证。 |
| `CAD WALK` 足底压力场 `7,392` 段满足连续方差恒等式（最大残差 `5.78e-12`），但在校准集 `1,238` 个双峰承重帧上欧拉生灭 `100% vs 0%` 全胜 McCann OT（OT 中足虚假接触质量 `+7.49 pp`, `LCB99.375 = +5.18 pp`），整体 `16` 包 $E_Q$ 由 `B1_ZeroMaskRLE`（`0.0361`）夺冠 | [exp3/dev_summary.json](exp3_cadwalk_ot/results/dev_summary.json) · [stance_phase_variance_and_counterexample.csv](exp3_cadwalk_ot/results/stance_phase_variance_and_counterexample.csv)（`49,583` 项复算 $E_{\max}=0$） | **开发集证伪归档**（`22` 名留出参与者封存）；双峰筛选属探索性形态诊断，压力阵列不代表皮肤组织微观拉格朗日位移真值。 |
| `GTSRB` 物理路牌轨迹上，`50%` 观测留出造成 `12.27–25.46 pp` 原始准确率损失；完整观测 `A3`（收缩 LDA+局部块 SNR 逻辑校准）将主档首阈值错误率从 `38.89%` 压至 `9.86%`，但 `0/11` 通过精确二项 LTT 认证，且无丢包单包 `522 B` `PCA256` 达 `14.17% < 14.47%` 局部对比准入线 | [exp4/dev_summary.json](exp4_gtsrb_glrt/results/dev_summary.json) · [observation_splitting_tax.csv](exp4_gtsrb_glrt/results/observation_splitting_tax.csv)（`3,066` 项复算 $E_{\max}=3.33\times 10^{-16}$） | **开发集证伪归档**（`331` 条留出轨迹封存）；`M5` 为完整观测声明配两半竞争分，`PCA256` 计入 `2%` 单包丢包回退后误差升至 `15.65%`。 |

### 薄弱点（本轮审计主动暴露并记入交接的局限）
1. 四个实验脚本虽严格执行了 `522 B/包` 总线长与 `512 B/包` 净负载上限，但各自自定义了 `8 B`（或 `6 B + 4 B CRC32`）包头内部字段，未统一复用同一公共二进制包封装模块；下一轮起若涉及多实验共享分组层，建议提供公共只读校验规范。
2. 三个超过 `1.8 MB` 的逐段/逐轨迹长明细文件（`EXP2` `bargmann_holonomy_strata.csv` `1.85 MB`、`EXP3` `trial_metrics.csv` `3.9 MB`、`EXP4` `per_tracklet_decisions.csv` `2.1 MB`）按仓库单文件轻量纪律移存服务器本地归档并在 [ARCHIVED_LARGE_CSVS.json](ARCHIVED_LARGE_CSVS.json) 中登记精确 SHA-256 与一键重生成命令；各实验的实体级原始汇总表（`per_tree_metrics.csv`、`per_subject_metrics.csv`、`per_participant_metrics.csv`、`observation_splitting_tax.csv`）与 `dev_summary.json` 全部完整保留在 GitHub 仓库中。

---

## 三、阶段 4–5 四项实验家族多重校正与独立法医审计总表（单侧置信水平 `99.375%`）

| 实验编号 | 层级 | 独立物理单位与开发/校准规模 | 主工作点核心结果（点估计与对比） | 交并检验 `LCB99.375` vs 门槛 | 最强获胜基线 / 关键反例 | 独立法医审计 $E_{\max}$ | 阶段 6 决策 |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| `R006-EXP1` | L2 | `Zenodo 6981485` 物理树（`91` 训练 + `40` 校准［`32` 棵 $\ge 1024$ 枝段］） | 轨道 A $\eta:0\to 1$ `-43.55 pp`（单枝段差 `0.001 pp`）；轨道 B `100.0%` 与 `B1..B7` 平局 | **`0.00 pp` <= `+5.0 pp`（失败）** | `B5_HLD_Delta_Zstd_RS`（`100%` IID / `99.67%` GE4 饱和平局） | **$0.0$**（`4,356` 项 + `1,321 万` 分片恢复） | **归档淘汰**（`70` 棵留出树封存） |
| `R006-EXP2` | L1 | `PhysioNet EEGMMIDB` 受试者（`53` 训练 + `21` 校准，`160 Hz` `64` 通道） | `KLT+Pan` $E_P=0.02935$（胜零角 `+43.05%`；胜因果最大电极 `+2.40%`；输 `1B实增益+Pan` `-5.16%`） | **最低 `-6.72%` <= `+10.0%`；同基净增益 `+2.40% < 3%`（失败）** | `1B RealGain + 0-bit Pan`（`0.02791`，`21/21` 人胜 `2B ComplexLS` `0.02882`）& `KLT CausalMax`（`0.03008`） | **$0.0$**（`6,888` 行 + EDF 重放 $8.67\times 10^{-17}$） | **归档淘汰**（`32` 名留出受试者封存） |
| `R006-EXP3` | L1 | `Zenodo 1265420 CAD WALK` 参与者（`22` 训练 + `11` 校准，`132` 条支撑期压力视频） | `2-bit` 四级混合 $E_Q=0.03693$ vs `Euler` `0.03833` vs `McCann OT` `0.08456`；双峰 `1,238` 帧欧拉 `100:0` 全胜 | **对 `B1` `-7.82%` <= `+10.0%`；对欧拉 `+0.024%` <= `+5.0%`（失败）** | `B1_ZeroMaskRLE_Quant_Zstd_RS`（`0.03609`）& 双峰中足虚假压力反例（`+7.49 pp`） | **$0.0$**（`49,583` 项 + HiGHS LP 复核） | **归档淘汰**（`22` 名留出参与者封存） |
| `R006-EXP4` | L2 | `GTSRB` 物理路牌轨迹（`455` 训练 + `195` 选择 + `326` LTT 校准，每轨迹 1 帧） | `50%` 分裂税 `-12.27 pp`（轻噪 `-25.46 pp`）；`0/11` 通过 LTT 二项认证；`A3` 首阈值风险 `9.86%` vs `M1` `38.89%` | **认证覆盖率差 `0.00 pp` <= `+5.0 / +3.0 pp`；`PCA256` `14.17% < 14.47%`（失败）** | `A3_FullY_ShrinkageLDA_Plus_LocalSNR`（`5%` 经验风险覆盖率 `32.5%` vs `M1` `15.6%`）& `1-pkt PCA256` | **$3.33\times 10^{-16}$**（`3,066` 项 + `1,563` 反事实零泄漏） | **归档淘汰**（`331` 条留出轨迹封存） |

---

## 四、可复现配置与脱敏执行命令（仓库根目录相对路径）

```bash
# 1. 重建并核验 R006 四套全新公开外部数据源的物理实体零交集划分与证书（原始数据置于本地非版本控制目录 $LOCAL_DATA_DIR）
python -B rounds/R006/scripts/prepare_r006_splits.py --local-dir "$LOCAL_DATA_DIR" --worktree .

# 2. 运行 R006 四项纯多核 CPU 开发/校准集配对实验与内置独立复算校验
(cd rounds/R006/exp1_tree_qsm && \
  python -B run_exp1_tree_qsm.py \
    --raw-dir "$LOCAL_DATA_DIR/datasets/r006_raw" \
    --dev-manifest "$LOCAL_DATA_DIR/splits/R006/dev_only/exp1_qsm_dev_manifest.json" \
    --workers 6 && \
  python -B audit_results.py)

(cd rounds/R006/exp2_eeg_phase && \
  python -B run_exp2_eeg_phase.py \
    --raw-dir "$LOCAL_DATA_DIR/datasets/r006_raw" \
    --dev-manifest "$LOCAL_DATA_DIR/splits/R006/dev_only/exp2_eeg_dev_manifest.json" \
    --workers 16 && \
  python -B audit_results.py)

(cd rounds/R006/exp3_cadwalk_ot && \
  python -B run_exp3_cadwalk_ot.py \
    --raw-dir "$LOCAL_DATA_DIR/datasets/r006_raw" \
    --dev-manifest "$LOCAL_DATA_DIR/splits/R006/dev_only/exp3_cadwalk_dev_manifest.json" \
    --workers 16 && \
  python -B audit.py)

(cd rounds/R006/exp4_gtsrb_glrt && \
  python -B run_exp4_gtsrb_glrt.py \
    --raw-dir "$LOCAL_DATA_DIR/datasets/r006_raw" \
    --dev-manifest "$LOCAL_DATA_DIR/splits/R006/dev_only/exp4_gtsrb_dev_manifest.json" \
    --workers 8 && \
  python -B verify_exp4.py)

# 3. 从四个实验的公开 dev_summary.json 一键渲染 R006 四联出版级诊断总图（300 DPI PNG + 矢量 PDF）
python -B rounds/R006/scripts/plot_r006_summary.py
```

---

## 五、本轮文献全文核查与公开数据源链接清单

> **arXiv API 与版权合规声明**：本轮阶段 2 文献检索通过 `literature-search-arxiv` 工具按速率限制调用 arXiv API（使用条款参见 https://info.arxiv.org/help/api/index.html ），共下载并核对以下 11 篇论文的 HTML 全文公式与实验设定（使用者在引用或复用相关论文内容时请核查各论文具体开源/版权许可）：

1. Zhang & Su (2026-12), *Finite-Alphabet Action-Risk Design for Semantic Communication under Packet Erasures*, https://arxiv.org/abs/2612.26515v1 （预印本 HTML 全文核实）
2. Zhang & Huang (2026-12), *Common-Refinement Theory for Quotient Compressions of Binary Ideal Sequences*, https://arxiv.org/abs/2612.03150v1 （预印本 HTML 全文核实）
3. *Fixed modal compression makes delay-augmented covariance estimable for motor-imagery EEG decoding: a cross-disciplinary benchmark* (2026-09), https://arxiv.org/abs/2611.34959v1 （预印本 HTML 全文核实）
4. *Chance-Constrained Inference for Hallucination Risk Control in Large Language Models*, *TMLR* (2026), https://arxiv.org/abs/2602.01637v1 （已发表期刊 HTML 全文核实）
5. *CoPHo: Classifier-guided Conditional Topology Generation with Persistent Homology* (2025-12, DOI `10.1145/3770854.3780317`), https://arxiv.org/abs/2512.19736v1 （已发表 HTML 全文核实）
6. Lahoud & Khawam (2025-08), *Semantic Communication with Distribution Learning through Sequential Observations*, https://arxiv.org/abs/2508.10350v1 （预印本 HTML 全文核实）
7. *Conformal Object Detection by Sequential Risk Control (SeqCRC)* (2025-05), https://arxiv.org/abs/2505.24038v2 （预印本 HTML 全文核实）
8. Khamlich et al. (2024-11), *Optimal Transport-Based Displacement Interpolation with Data Augmentation for Reduced Order Modeling of Nonlinear Dynamical Systems*, https://arxiv.org/abs/2411.08750v1 （预印本 HTML 全文核实）
9. Pang, Bui & Tian (2024-02), *PIVOT-Net: Heterogeneous Point-Voxel-Tree-based Framework for Point Cloud Compression*, https://arxiv.org/abs/2402.07243v1 （预印本 HTML 全文核实）
10. Angelopoulos et al. (2021-10 / v5), *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control*, https://arxiv.org/abs/2110.01052v5 （HTML 全文核实）
11. Bernard et al. (2021-11), *Noisy Adaptive Group Testing via Noisy Binary Search*, https://arxiv.org/abs/2106.12193v2 （HTML 全文核实）
12. 经典先例与公开官方数据源：Demaine, Iacono & Langerman (*ESA* 2002, External-Memory Tree Layout, https://erikdemaine.org/papers/TreeLayout_ESA2002/paper.pdf )；Zenodo 6981485 三维激光雷达树木 QSM (https://zenodo.org/records/6981485 , CC BY 4.0)；PhysioNet EEGMMIDB v1.0.0 (https://physionet.org/content/eegmmidb/1.0.0/ , ODC-By 1.0)；Zenodo 1265420 CAD WALK 动态足底压力集 (https://zenodo.org/records/1265420 , CC BY 4.0)；GTSRB 德国交通标志官方轨迹存档 (https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html )。
