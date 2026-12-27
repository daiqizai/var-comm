# R002 第四阶段：跨领域迁移机制小规模真实配对实验预注册方案（PREREGISTRATION_zh.md）

> **预注册锁定时间**：`2026-12-28 00:05 (UTC+8)`（在任何 `R002` 实验数据评估与任何 `holdout_locked` 清单解锁之前写入）
> **第 3 阶段盲态反方审查淘汰记录**：独立反方审稿人对去重入围的 7 项跨界匿名候选（`Cand-1..7`）执行解析推导与刺客基线审查后，**直接解析淘汰 4 项**：
> 1. `Cand-7`（投机解码耦合悖论）：被**次可加纠错码三角不等式定理**击穿——当 $c(i,k)\le c(i,j)+c(j,k)$ 时，始终存在同时达到最大草稿接受率 $1-\operatorname{TV}(p,q)$ 且最小化期望纠错码长的最优耦合；
> 2. `Cand-3`（随时有效 `E-process` 视差提交）：被“光度模板匹配代价最优 $\not\Rightarrow$ 真实几何视差正确”的遮挡反例及有限时域高斯组序贯动态规划优势淘汰；
> 3. `Cand-4`（`CountSketch` 局部事实篡改指纹）：被无害稠密配准残差碰撞信噪比上界（$N=4096,B=32,\delta=0.2\Rightarrow \mathrm{SNR}\approx 0.195$）与稀疏 OCR 数字坐标侧信道淘汰；
> 4. `Cand-5`（语音丢包补全音素修复幻觉 $R_{\mathrm{HC}}$）：被对数几率尺度放大 $L'=cL$ 混淆（预测词与风险-覆盖率曲线完全不变即可推高 $R_{\mathrm{HC}}$）及马尔可夫链 $I(W;\tilde Y\mid Y_{\mathrm{obs}},M)=0$ 下的按突发长度温度校准淘汰。
>
> **最终严格放行 3 项机制正交的实验（`EXP-1`、`EXP-2`、`EXP-3`，不凑第 4 项；0 项旧项目续作，0 项触碰历史污染自然图集或 R001 已消耗 `SVHN` 留出池）。**

---

## 全局统计与防泄漏红线

1. **物理隔离留出集**：每项实验按真实物理独立单位（说话人 `speaker_id`、立体物理场景 `scene_id`、图表底层哈希 `table_sha256`）切分校准/探索区（`dev_explore`）与物理隔离的锁定确认区（`holdout_locked`），脚本校验跨组 ID 与原始字节 SHA-256 交集严格为 `0`。
2. **单一主终点与上界先行**：每项仅设一个预注册主终点；先核验理论 Oracle 上界，若可部署策略输给反方零训练刺客基线（Killer Baseline），如实归档负结果，严禁事后更换指标。
3. **三方条件对照与先跑小批量自检（`n=4` Preflight）**：所有自适应策略强制执行 `最佳条件盲固定策略` vs `真实可见条件策略` vs `仅打乱可见条件策略` 配对对照，并核验逐样本 `.jsonl` 重算误差 $<10^{-12}$。

---

## 实验一（`R002-EXP1`，对应 `Cand-2` / 第一层表示几何 × 第二层丢包解码门控）
### 神经语音编解码器 RVQ 粗层丢包后的条件残差几何：有效细层何时有害且可由方向几何提前预测？

- **科学问题**：在冻结神经音频残差向量量化编解码器（`EnCodec 24 kHz`, $z^\star = \sum_{k=1}^K q_k$）中，当早期粗码层 $j$ 发生突发丢包并由因果邻帧隐藏器估计为 $\bar q_j$（误差 $e = q_j - \bar q_j$），而后续细层 $u = \sum_{k>j} q_k$ 完好通过 CRC 时，局部解码失真差满足修正关系 $D_{\mathrm{drop}} - D_{\mathrm{keep}} \approx u^\top G u + 2 e^\top G u$。接收端能否仅利用因果邻帧上下文预测方向 $w = \hat z_{\mathrm{ctx}} - (\sum_{k<j} q_k + \bar q_j)$ 与已收细层 $u$ 的方向一致性 $\hat\alpha_{\mathrm{dir}} = \operatorname{clip}_{[0,1]}\!\big(\frac{u^\top w}{\|u\|^2+\varepsilon}\big)$，在线识别“把完好细层直接加回去反而劣化真实解码波形”的事件，并击败反方的**分层级-能量-邻帧跳变分箱条件 Wiener 收缩刺客基线**？
- **数据源与独立单位**：官方外部真实连续英语语音（`LibriSpeech / OpenSLR 31 dev-clean-2`，此前本地从未使用），严格按**说话人 `speaker_id`** 不重叠划分为 `dev_cal`（拟合分箱 Wiener 表）、`dev_eval`（第四阶段主评估）与物理隔离的 `holdout_locked`（跨组说话人交集 = `0`）。
- **对照方案**（同一丢包轨迹、同一因果粗层隐藏器、零额外传输比特）：
  1. `Zero-Fill-KeepAll`（缺失层置零，保留全部有效细层 $\alpha=1$）；
  2. `Prefix-Truncate`（遇首个丢层即截断后续细层 $\alpha=0$）；
  3. `Causal-Interp-KeepAll`（因果邻帧隐藏粗层 + 保留全部细层 $\alpha=1$）；
  4. `Causal-Interp-DropFine`（因果邻帧隐藏粗层 + 丢弃细层 $\alpha=0$）；
  5. `Killer-Binned-Wiener`（**反方头号刺客基线**：在独立校准说话人上按 `(丢层位置 j, ||u||^2 分位, 邻帧能量跳变分位)` 网格搜索真实波形最优衰减表 $\alpha_B \in \{0, 0.25, 0.5, 0.75, 1.0\}$）；
  6. `Adaptive-Directional-Gate`（零训练方向几何门控 $\hat\alpha_{\mathrm{dir}}$ 及分箱结合方向门控）；
  7. `Shuffled-Direction-InBin`（在相同 Wiener 分箱内随机打乱 $\hat\alpha_{\mathrm{dir}}$，隔离方向几何净贡献）；
  8. `Oracle-Waveform-Alpha`（使用真实未损波形选取最优 $\alpha$，仅作诊断上界）。
- **主终点、MMI 与硬性放弃条件**：
  - **主终点**：真实非线性解码器输出波形在受损时间窗上的对数多分辨率频谱+波形复合失真（同步报告受损段 `SI-SDR` 与最差 5% 尾部失真）。
  - **联合 MMI**：（1）预测有害集 $\mathcal{H}=\{\hat\alpha_{\mathrm{dir}}<0.5\}$ 上真实波形失真差 $\mathbb{E}[D_{\mathrm{drop}}-D_{\mathrm{keep}}\mid \mathcal{H}] < 0$（按说话人聚类 95% CI `< 0`）；（2）`Adaptive-Directional-Gate` 相对 `Killer-Binned-Wiener` 平均受损段失真相对降低 $\ge 3.0\%$ 且最差 5% 尾部事件相对降低 $\ge 5.0\%$（95% CI 排除 0）；（3）分箱内打乱方向分数后收益损失 $>25\%$。
  - **放弃条件**：若 `Killer-Binned-Wiener` 已吸收大部分收益（相对改善 $<3.0\%$）或预测有害集真实 $\Delta \ge 0$，则判定反方“普通能量失配收缩”成立，归档该方向。

---

## 实验二（`R002-EXP2`，对应 `Cand-1` / 第二层链路共损相关性改变主动双目采集决策）
### 等边缘送达率下链路突发共损相关性 $q$ 能否驱动主动双目视觉“分散覆盖 ↔ 互补精查”相变？

- **科学问题**：接收端已收到低分辨率双目预览（计入精确图像编码字节），发送端仅能再采集并发送 2 个等字节高清图像块，两包边际送达率恒为 $p=0.5$，仅联合送达率 $q = P(S_1=1,S_2=1) \in \{0.0, 0.125, 0.25, 0.375, 0.50\}$ 变化。真实双目立体匹配（`StereoSGBM / Census-SGM`）是否存在足够强的正超模互补收益 $\Gamma_P = g_P^{11}-g_P^{10}-g_P^{01} > 0$，使最优主动采集随 $q$ 增大从“分散覆盖不同不确定区域”定性反转为“左右双视角精查同一区域”？
- **数据源与独立单位**：官方外部 **`Middlebury Stereo`（`2003 / 2005 / 2006` 官方真实双目场景与亚像素真实视差图）**，此前本地从未使用，严格按**物理场景 `scene_id`** 切分为 `dev_explore`（内部含校准折与评估折）和物理隔离的 `holdout_locked`（跨组场景交集 = `0`）。
- **对照方案**（对所有四种到达状态精确积分期望视差误差，总前向字节与头部索引严格配平）：
  1. `Fixed-Dispersed (D)`：增强两个不同高不确定区域；
  2. `Fixed-Complementary-Stereo (P)`：左右双视角同时增强头号不确定区域；
  3. `Killer-Stereo-MultiDescription`（**反方多描述刺客基线**：每包独立携带双视角中分辨率压缩描述，单包到达即可双目匹配）；
  4. `Best-Correlation-Blind`（**反方全动作相关性盲刺客基线**：枚举全部合法双块动作，利用预览立体置信特征在 $p=0.5$ 下选最优动作，但不知道 $q$）；
  5. `Adaptive-True-q`：结合预览立体特征与真实可见 $q$ 选择采集动作；
  6. `Adaptive-Shuffled-q`：置换输入策略的 $q$；
  7. `No-Joint-Stereo-Ablation`：禁止两个高清块做联合双目立体匹配（仅各自独立融合），直接检验立体三角化净交互 $I_{\mathrm{stereo}} = \Delta\Gamma_{\mathrm{joint}} - \Delta\Gamma_{\mathrm{indep}} > 0$。
- **主终点、MMI 与硬性放弃条件**：
  - **主终点**：候选目标区域（及全图有效视差像素）上的 `Bad2` 视差错误率（$|\hat d - d^*| > 2\text{ px}$，百分点）。
  - **联合 MMI**：（1）$q=0$ 与 $q=0.5$ 两端发生稳定动作最优性反转且 $\mathbb{E}[\Gamma_P] > 0$（按场景聚类 95% CI `> 0`）；（2）关闭联合立体匹配后反转幅度衰减 $>25\%$（排除单纯收益饱和伪反转）；（3）`Adaptive-True-q` 相对 `Best-Correlation-Blind`、`Adaptive-Shuffled-q` 与 `Killer-Stereo-MultiDescription` 将期望 `Bad2` 降低 $\ge 0.50\text{ pp}$（95% CI 排除 0）。
  - **放弃条件**：若无稳定反转、或 `Killer-Stereo-MultiDescription` / `Best-Correlation-Blind` 差距 $<0.50\text{ pp}$、或关闭联合匹配仍保留 $\ge 75\%$ 反转，则归档淘汰。

---

## 实验三（`R002-EXP3`，对应 `Cand-6` / 一二层交叉：未知查询原始图表栅格的主动中央凹阅读与反馈时效反转）
### 发送端仅有原始图表 PNG 像素且未知私有查询时，反馈及时率 $\rho$ 能否使中央凹像素概览击败 OCR 数字布局索引刺客？

- **科学问题**：发送端仅输入**原始 `ChartQA` PNG 像素图像**（严禁读取底层 CSV 表！），接收端持有发送端未知的私有查询 $Q$。系统拥有两轮等字节前向预算 `(B1, B2)` 与一次 `4-bit`（$4\times 4$ 网格）切片请求反馈（所有策略享有完全相同的反馈权利，反馈在第二包编码前及时到达的概率为 $\rho \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$）。首包发送低清全图中央凹概览能否显著提升接收端反馈切片命中率（$A_{\mathrm{full}} - A_{\mathrm{blind}} > 0$），并在高及时率下击败反方的**发送端在线轻量 OCR 数字布局索引 + 高清局部 ROI 刺客基线**？
- **数据源与独立单位**：官方外部 **`ChartQA` 原始图表 PNG 图像（`val/png` + `test/png`）与人工问答**，严格继承 `R001` 的底层表 `table_sha256` 物理隔离边界（仅使用 `R001` `dev_only` 552 表对应的原始 PNG 图做第四阶段开发，保持 `holdout_locked` 552 表对应的原始 PNG 100% 锁定未触碰！）。
- **对照方案**（计入 WebP/布局字节、4-bit 反馈封装及超时回退）：
  1. `Uniform-Full-WebP`：将 `B1+B2` 全部用于全图高压缩 WebP 传输；
  2. `Exploit-HighPrior-ROI (X)`：首包发先验最高数字密集区高清切片，同样允许及时反馈决定第二包；
  3. `Explore-Foveated-Overview (E)`：首包发低清全图 WebP 概览辅助接收端按 $Q$ 定向请求第二包高清切片；
  4. `Killer-Digital-OCR-Layout`（**反方头号刺客基线**：发送端在原始 PNG 上运行固定轻量视觉文字检测/OCR，首包优先传输量化文本框坐标+短标签数字布局索引并用剩余字节填充高先验高清块，同样使用 4-bit 反馈请求第二包高清切片！）；
  5. `Blind-Feedback-Ablation`：首包像素不变并仍供终端读数，但禁止反馈选择器看首包（直接测 $A_{\mathrm{full}} - A_{\mathrm{blind}}$）；
  6. `Best-rho-Blind` vs `Adaptive-True-rho` vs `Adaptive-Shuffled-rho`。
- **主终点、MMI 与硬性放弃条件**：
  - **主终点**：截止期内基于接收端像素/布局读出的严格答案精确匹配率（`Strict-EM`）。
  - **联合 MMI**：（1）首包概览提升反馈目标切片命中率 $A_{\mathrm{full}} - A_{\mathrm{blind}} \ge +10.0\text{ pp}$；（2）$\rho=0$ 与 $\rho=1$ 两端发生探索-利用反转（$I_{\mathrm{feedback}} > 0$）；（3）在高及时率端（$\rho \ge 0.75$）及跨 $\rho$ 平均上，`Adaptive-True-rho`（或像素中央凹探索）的 `Strict-EM` 超越 `Killer-Digital-OCR-Layout`、`Uniform-Full-WebP`、`Best-rho-Blind` 与 `Adaptive-Shuffled-rho` 均 $\ge +3.0\text{ pp}$（按 `table_sha256` 聚类 95% CI 排除 0）。
  - **放弃条件**：若 `Killer-Digital-OCR-Layout` 凭借少量数字布局字节追平或击败像素概览（差距 $<3.0\text{ pp}$），则如实裁定数字化布局索引刺客胜出并归档像素中央凹探索主张。
