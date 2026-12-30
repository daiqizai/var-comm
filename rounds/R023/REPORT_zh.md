# R023 研究报告（实例 B｜生成先验与关键事实保护 · 专项第 4 轮）

## 一、执行摘要与预注册假设判决总览

- **轮次与专项定位**：`R023`（**实例 B“生成先验与关键事实保护”连续深耕第 4 轮**；工作树 `var-comm-autonomous-semcom-labnew`，唯一发布分支 `feat/autonomous-semcom-labnew`）。
- **算力、预锁定防火墙与留出集状态**：本轮两场主实验全程运行于多核 CPU（`CUDA_VISIBLE_DEVICES=""`，`EXP1` 耗时 `7643.22 s`，`EXP2` 耗时 `935.88 s`），本轮 GPU 消耗 **`0.000 GPUh`**（`6.000 GPUh` 滚动窗口二十三轮累计保持 **`0.728 GPUh`，占比 `12.13%`**）。两场实验均在代码中强制执行 **Phase A 先仅用 `dev_train + dev_cal` 完成五折交叉拟合、校准选择并落盘 `dev_cal_selection_lock.json`，Phase B 才首次读取 `dev_eval` 及评估证书**（`strict_pre_eval_lock_verified = true`）。`DS-057` 物理密封留出集 `holdout_locked.npz`（`1,000` 牌 / `2,718` 字）在实验前后均核验权限为 **`0o400`**；因四项预注册复合确认门中至少一项未全部同时达标，**严格执行留出集防火墙不启封**（`UNLOCK_HOLDOUT = NO`）。本轮在 `DS-057 dev_eval` 上的全部结论如实标定为**同开发评估集严格配对机制拆解与因果消融**。
- **四项预注册子假设终审判决**：
  1. **`H1a_R023`（零额外线比特下显式解析笔画拓扑画布超越无字形空间广播门）→ `FAIL（受控证伪 / 效应收窄）`**：
     - **锁定代表与精确条件书写分解**：在 `100%` 冻结 `R022` 通信前端（`B=24 C3 [16+8]` 整牌译码完全匹配率 `C0/C1 = 48.50% / 30.10%`，零额外线比特、零人工边界框）下，Phase A 仅凭 `dev_cal` `PSNR` 非劣与未耦合交叉开发教师得分唯一预锁定字形画布代表 **`C1_TA_CanonicalGlyph_TeacherA`**（匹配无字形空间广播控制 **`B1_TA_SpatialNoGlyph_TeacherA`**）。
     - **空间槽位寻址 vs 显式笔画几何拓扑的精确因果阶梯（`W_correct` 与整牌 `EM` 显著胜出、槽位 `CI` 跨零致联立门判负 + `C1` 联合后验锐化归因诊断）**：在 `B=24 C3 · C0_AWGN`（单信道子门 `passed_channel = False`）上，进程隔离异构盲评器 `IsolatedSepPyramidWholePlateReader`（权重 `SHA-256 = 6160d6c6...`，`0o400` 密封子进程判卷）的条件正确整牌书写率 $W_{\mathrm{correct}}^{\mathrm{plate}} = P(R=D\mid D=T)$ 从 `Legacy_R022_Dec24` 的 **`40.82%`**（总体盲评整牌 `EM` `20.40%`，与 `R022` 已发布历史值 `20.40%` 逐牌零偏差复现）与全局后验条件 `A1_TA` 的 **`59.79%`**（总体 `EM` `29.50%`），经同参数无字形空间广播 `B1_TA_SpatialNoGlyph_TeacherA` 的 **`58.97%`**（总体 `EM` `28.70%`），跃升至逐整数同参数量（$\Delta\text{params}=0$）显式解析笔画画布 `C1_TA_CanonicalGlyph_TeacherA` 的 **`67.01%`**（总体 `EM` **`33.10%`**；无噪 `24-D` 上更呈单调阶梯 `Legacy` `16.10%` -> `A1_TA` `39.50%` -> `B1_TA_SpatialNoGlyph_TeacherA` `43.10%` -> `C1_TA_CanonicalGlyph_TeacherA` **`54.40%`**）：`C1_TA_CanonicalGlyph_TeacherA` 在 `C0` 上相对 `B1_TA_SpatialNoGlyph_TeacherA` 的 $\Delta W_{\mathrm{correct}}^{\mathrm{plate}}$ 达 **+8.04 pp [+2.85, +13.18]**、整牌 `EM` 达 **+4.40 pp [+1.90, +6.90]**（相对 `A1_TA` 的 $\Delta W_{\mathrm{correct}}^{\mathrm{plate}}$ 达 **+7.22 pp [+2.22, +12.10]**、整牌 `EM` 达 **+3.60 pp [+1.10, +6.10]**，整牌 `PSNR` 相对 `A1_TA` 净增 `+0.07 / +0.09 dB`），但因逐槽位总准确率差值（`C0` 相对 `B1_TA_SpatialNoGlyph_TeacherA` 为 +0.63 pp [-0.95, +2.16]，`C1` 为 -2.10 pp [-3.74, -0.51]，且 `C1` $\Delta W_{\mathrm{correct}}^{\mathrm{plate}}$ 为 +4.65 pp [-1.29, +10.51]、整牌 `EM` 为 +1.00 pp [-0.90, +2.90]）未跨过严苛联立显著性门槛，**如实判 `H1a_R023 = FAIL`**。针对 `C1` 的两组单变量干预进一步澄清了退化边界：`C0 -> C1` 预测墨迹矩误差 `$\|\hat{\theta}-\theta_{\mathrm{clean}}\|_1$` 基本不变（`0.0292 -> 0.0296`），而槽位边缘后验熵从 `0.806` 升至 **`1.349 nats`**；仅替换为干净图自监督墨迹矩（`DIAG_CLEAN_THETA_ONLY`）未带来改善（盲评 `EM` `13.60% -> 12.00%`，$W_{\mathrm{correct}}^{\mathrm{plate}}$ `44.19% -> 37.21%`），**反之保持接收端预测矩 `theta_hat` 不变、将弥散边缘后验 $(M_{\mathrm{rx}}, q_{\mathrm{len,rx}})$ 联合锐化为接收端已解出的零线比特 `DEC_JOINT_MBR` 离散串（`DIAG_SHARP_MBR_POST_ONLY`）即令 `B=24 C1` 盲评 `EM` 跃升至 `22.60%`、条件正确书写率 $W_{\mathrm{correct}}^{\mathrm{plate}}$ 升至 `74.09%`（注：该干预同时消除了软数字边缘的跨模板混合与软串长分布的槽位窗口加权混合，二者独立拆解留待下一轮单独消融）**。
     - **事实安全双刃剑如实披露**：当通信解码本身出错（$D\neq T$，`B=24 C0` 共 `515` 张牌）时，`C1_TA_CanonicalGlyph_TeacherA` 的错误消息忠实固化率 $W_{\mathrm{wrong}}^{\mathrm{plate}} = P(R=D\mid D\neq T)$ 亦从 `A1_TA` 的 `33.20%`（`B1_TA_SpatialNoGlyph_TeacherA` 为 `31.65%`）变化至 **`30.29%`**，视觉残差被动纠错率 $C_{\mathrm{visual}}^{\mathrm{plate}} = P(R=T\mid D\neq T)$ 为 `1.17%`（对照 `A1_TA` `0.97%`），定量证实**强字形结构先验提升的是“对接收后验的忠实书写率”，而非绕过信道解码错误的魔术纠错**。
  2. **`H1b_R023`（单一辅助分类器教师快捷适应因果识别与移除收益门）→ `FAIL（揭示“存在教师特异性适应但辅助语义梯度仍有净正或中性跨架构贡献”的精细结论）`**：
     - 在 `B=24 C0` 上，双异构开发教师（`T_A` vs 空洞卷积序列教师 `T_B`）的对称快捷适应交互项 $S_{\mathrm{teacher}}$ 在三种空间架构下分别为：全局条件 `A` **+24.80 pp [+22.65, +26.95]**、无字形空间广播 `B` **+20.30 pp [+18.50, +22.20]**、显式字形画布 `C` **+14.25 pp [+12.65, +15.90]**（经 $\sigma=0.75\text{ px}$ 温和低通滤波后分别变为 `+26.90 / +24.20 / +19.05 pp`）；而完全移除辅助分类梯度（`ZeroCE - TeacherA`）在第三路隔离盲评器上的整牌 `EM` 变化分别为 `A0 - A1_TA = -27.90 pp [-30.70, -25.10]`、`B0 - B1_TA = -27.00 pp [-30.00, -24.20]`、`C0 - C1_TA = -26.20 pp [-29.10, -23.30]`。
  3. **`H2a_R023`（等源准确率异质局部遮挡下实例伙伴身份超越 `16` 态伙伴盲置信分裂与随机化伙伴门）→ `FAIL（受控证伪 / 有限码长截断与伙伴盲可靠性吸收）`**：
     - **源端准确率对齐与样本外伙伴决策价值 $\widehat{\Delta}_{\mathrm{partner}}$**：在 `dev_cal` 盲校准下，`REG1_HomogHorizBlur`（`dev_cal` `75.60%`，`dev_eval` `72.11%`）与 `REG2_HeterogLocalStrokeOcc_Intact`（`dev_cal` `75.41%`，`dev_eval` `72.33%`）把样本外条件伙伴熵 $H(J\mid K)$ 从 `2.839 bits` 推升至 **`2.920 bits`**，在目标边信息 `WZ1_WeakOrthoVert` 下高歧义槽位的无噪嵌套贝叶斯 $\widehat{\Delta}_{\mathrm{partner}}^{\mathrm{ambig}}$ 从 `REG1` 的 `+4.96 pp` 变化为 `REG2` 的 **`+3.97 pp`**（层内条件随机化伙伴 `REG3` 显著衰减至有限样本小幅正估值 `+0.77 pp`）。
     - **带噪 `[8,4,4]`（`8+8`）截断吸收 vs 全对集探索端点 `Q2o_NR16`（`16+0`）在 `C0` 上的真实伙伴增益**：`dev_cal` 预锁定伙伴代表 `P2o_OrderedPartner16_8p8` 与目标档 `WZ1_WeakOrthoVert` 后，在 `REG2 · WZ1_WeakOrthoVert` 高歧义槽位（`599` 字）上，受 `16` 态 `[8,4,4]` 仅能额外容纳 `6/90` 个有序对限制，`P2o_OrderedPartner16_8p8` 相对硬判决 `D1` 为 `C0: +1.00 pp [-0.17, +2.26]` / `C1: -0.67 pp [-1.84, +0.37]`，相对代码级完全屏蔽伙伴身份的 `16` 态置信分裂基线 **`D3b_PartnerBlind16_8p8`** 为 `C0: +6.01 pp [+3.18, +8.88]` / `C1: +0.50 pp [-1.94, +3.01]`，完整减随机化伙伴在 `C0/C1` 高歧义槽位为 `+0.33 pp [-1.04, +1.73]` / `-0.67 pp [-2.19, +0.81]`；**反观容纳全部 `90` 个有序对的探索性无截断 `100` 码字诊断端点 `Q2o_NR16`（`16+0`）在 `WZ1_WeakOrthoVert · C0_AWGN` 高歧义槽位上完整减随机化伙伴达 `+2.84 pp [+0.17, +5.62]`（对照 `WZ2_MatchedOrthoVert · C0` 为 `-0.17 pp [-2.39, +2.02]`，印证 `Proposition-1b` 弱/中等边信息似然比否决窗下伙伴价值更大的预测；且 `WZ1_WeakOrthoVert C0` 相对 `10` 码字 `D1_NR16` 为 `-1.17 pp [-4.36, +2.08]`）**，而在 `C1` 突发擦除下因 `100` 码字球填充距离收缩回落至 `+1.17 pp [-1.16, +3.44]`（相对 `D1_NR16` `-3.84 pp [-7.06, -0.65]`），与 `Proposition-2` 的有限码长截断/球填充预测完全吻合。
  4. **`H2b_R023`（固定像素三读出器解耦下强引导渲染 + 离散后验拒答降低 `AURC_[0.4, 1.0]` 门）→ `部分通过/总门判负（REG2 渲染子门=True、排序子门=False；REG1 伴随渲染子门=False、排序子门=False）`**：
     - **渲染子门（`H2b_reg2_rendering_subgate_passed = True`，固定 `S_disc` 打分规则，`10,000` 次整牌自助法）**：在 `REG2 · WZ2 · C1` 锁定方案 `P2o_OrderedPartner16_8p8` 上，$\gamma^*=1.60$ 强常值引导 `G1` 相对 `G0`（$\gamma=1.0$）与 `G3`（后验熵衰减引导）将全覆盖率（$c=1.0$）盲评像素准确率分别显著提升 **+11.48 pp [+10.21, +12.80]** 与 **+7.14 pp [+6.00, +8.31]**，将归一化总风险面积 $\mathrm{AURC}_{[0.4, 1.0]}$ 分别显著压低 **-13.63 pp [-15.22, -12.12]** 与 **-4.18 pp [-5.01, -3.42]**（超额风险 $\Delta\mathrm{eAURC}$ 分别为 `-3.28 pp [-4.09, -2.47]` 与 `+1.81 pp [+1.23, +2.41]`，`PSNR` 变化 `+0.03 / +0.01 dB`；严格单调递增立方负控制 `S_disc^3` 将有符号像素校准偏差从 `+19.26 pp` 压低至 `+3.46 pp`［单向偏移 `-15.80 pp`］、无符号 `ECE` 从 `19.26%` 变为 `10.28%`［`-8.98 pp`］，而 `|ΔAURC| == 0.000000%` 且 `|ΔeAURC| == 0.000000%`）。
     - **固定像素拒答排序子门（Phase A 与 Part A 零调用 `Reader_Blind_Eval`，同一批 `G1` 像素三读出器物理分离）**：在 `Reader_Blind_Eval` 专属判卷的同一批 `G1` 像素上，纯通信离散后验 `S_disc` 相对独立视觉打分器 `S_ocr` 在总体与高歧义子集上均显著降低风险面积（总体 $\Delta\mathrm{AURC} = \Delta\mathrm{eAURC} =$ **-3.76 pp [-5.07, -2.45]**；高歧义 **-4.12 pp [-6.55, -1.58]**，双双超越 `-0.80 pp` 门限），且 `dev_cal` 盲锁定的双源对数线性融合 **`S_joint`（$\alpha_{\mathrm{disc}}=0.25$）** 因同时捕获通信歧义与渲染器像素缺陷，相对纯 `S_ocr` 再降 **-5.76 pp [-6.74, -4.79]**、相对纯 `S_disc` 再降 **-2.00 pp [-2.66, -1.37]**；`P2o + S_disc` 相对对称校准硬判决 `D1 + S_disc` 的 $\Delta\mathrm{eAURC}$ 为 `+0.06 pp [-0.11, +0.24]`（`ΔAURC` `-0.02 pp [-0.14, +0.10]`）。

---

## 二、组会科学故事提炼（证据校准版）

### 最强故事
当低码率语义通信接收机已经依靠有限域综合征在消息层解对了近一半整串门牌（`B=24 C0` 解码完全匹配 `48.50%`），为什么独立异构视觉读出器在原始解码像素上却只能读对约两成（`R022` 已发布实测 `20.40%`，本轮同前端 `Legacy_R022_Dec24` 逐牌零偏差复现 `20.40%`）？反过来，当源端图像本身遭受局部笔画遮挡时，多出的保护比特究竟该传“我是哪两个数字在混淆”，还是只传“我这一位没把握”，下游又该信信道译码置信度还是信生成图像 OCR 置信度？本轮在 `DS-057` `1,000` 张完整门牌上用三组严格配对、逐整数同参数量（$\Delta\text{params}=0$）的因果干预给出了定量答案：第一，在零额外线比特与零人工边界框下，整牌“解对却写不出”在 `Stage2_Noiseless` 与 `B=24 C0` 上的核心瓶颈并非“仅缺空间槽位窗口”——同参数无字形空间后验广播控制（`B1_TA_SpatialNoGlyph_TeacherA`）在 `B=24 C0` 上盲评 `EM` 为 `28.70%`（对照全局条件 `A1_TA` `29.50%`），唯有注入**显式解析几何笔画画布（`C1_TA_CanonicalGlyph_TeacherA`）**才将条件正确书写率 $W_{\mathrm{correct}}^{\mathrm{plate}}$ 推升至 **`67.01%`**（总体盲评 `EM` 达 **`33.10%`**，无噪 `24-D` 下达 **`54.40%`**，并将双教师快捷适应 $S_{\mathrm{teacher}}$ 压至 `+14.25 pp`、单槽位反事实翻转跟随率提升至 `74.80%`［分别为 `A1_TA` 的 `2.77` 倍与 `B1_TA` 的 `1.63` 倍］），同时通过受控单变量干预暴露其在 `C1` 突发擦除下的回落边界（干净墨迹矩替换 `EM` `12.00%` vs 接收端 $(M_{\mathrm{rx}}, q_{\mathrm{len,rx}})$ 联合 `MBR` 锐化 `EM` `22.60%`）以及把解码错串也写得更清晰（$W_{\mathrm{wrong}}^{\mathrm{plate}}$ `30.29%`）的双重物理边界；第二，我们用精确反例推翻了“高条件伙伴熵 $H(J\mid K)$ 必然需要传第二候选”的粗糙二分，并在等源准确率（`dev_cal` `75.60%` vs `75.41%`）的实例异质局部笔画遮挡下证实：探索性无截断 `100` 码字 `Q2o_NR16` 在 `C0` 下确有 `+2.84 pp` 真实伙伴增益，而 `16` 态 `[8,4,4]` `P2o` 虽在 `REG2 · WZ1 · C0` 高歧义槽位上显著优于伙伴盲 `D3b_PartnerBlind16`（`+6.01 pp [+3.18, +8.88]`），相对条件随机化伙伴的点估计为 `+0.33 pp [-1.04, +1.73]`（差异未达统计显著），且因仅容 `6/90` 个伙伴态未能相对校准 `D1` 跨过 `+2.00 pp` 门槛（`C0/C1`: `+1.00 / -0.67 pp`）并在 `C1` 突发擦除下回落至与 `D3b_PartnerBlind16` 并跑（`+0.50 pp`）；第三，在固定生成像素与三读出器物理分离下，$\gamma^*=1.60$ 强常值引导显著降低选择性风险（较 `G0` `-13.63 pp`），在同一批 `G1` 像素上通信后验 `S_disc` 显著优于视觉 `S_ocr`（`-3.76 pp`），而双源融合 **`S_joint`** 进一步压低风险至 `20.80%`（较 `S_ocr` `-5.76 pp`、较纯 `S_disc` `-2.00 pp`）。

### 这个故事为什么成立
- **原有判断**：`R022` 之后，一种直观假设认为 ① 整牌 `48.50% -> 20.40%`（至少 `281` 张、实测 `287` 张已解对门牌写错）的像素落差主要源于单一辅助教师 `T_A` 交叉熵诱导了对抗式高频伪影，或者无需显式笔画模板仅靠空间窗口即可解决；② 只要构造高条件伙伴熵 $H(J\mid K)$ 的实例异质遮挡，`16` 态伙伴编码就一定能在 `[8,4,4]` 上大幅击败硬判决；③ `R022` `WZ2 C1` 下伙伴码相对硬判决更低的分类校准误差（`ECE` `2.05%` vs `7.73%`）会自动转化为固定像素上更低的拒答风险面积 `AURC`。
- **意外现象**：① 理论与反例首先击穿两处常见误区：最高伙伴熵 $H(J\mid K)=3.17\text{ bits}$ 在边信息已暴露混淆对的 World 1 中 $\Delta_{\mathrm{partner}}=0.00\text{ pp}$，而严格单调立方变换虽令 `ECE` 恶化 `+28.16 pp` 却使 `AURC` 保持严格 `0.000000` 不变；② 在整牌渲染中，双异构教师虽存在真实可测的教师特异性交互 $S_{\mathrm{teacher}}$（`A/B/C` 分别为 `+24.80 / +20.30 / +14.25 pp`），但直接砍掉教师梯度（`ZeroCE`）能否提升第三路盲评严重依赖空间归纳偏置（`A0 - A1_TA = -27.90 pp`，`B0 - B1_TA = -27.00 pp`，`C0 - C1_TA = -26.20 pp`）；③ 在异质局部笔画遮挡下，即便样本外 $H(J\mid K)$ 升至 `2.920 bits`，`[8,4,4]` 仅能额外容纳 `6` 个伙伴态且承受短码噪声，代码级完全屏蔽伙伴身份的 `D3b_PartnerBlind16` 与全数字距离收缩共同构成了严苛物理上限。
- **竞争解释与判别证据**：每一条结论均由阶段三 `--effort xhigh` 反方盲审预设的决定性控制直接裁决——`B`（同窗口无字形空间后验广播）剥离了“空间槽位寻址”与“`C` 的显式笔画几何”；`T_A / T_B` 对称交叉加 `0.75 px` 低通滤波剥离了“教师专属高频捷径”与“跨架构通用笔画锐化”；`D3b_PartnerBlind16`（物理屏蔽非 Top-1 身份）与 `REG3_RandPartner`（保持 `(K, margin)` 不变仅层内随机化 `J` 并重拟合接收转移矩阵）剥离了“实例低置信度标记”与“真实第二候选身份”；三读出器物理分离与 `S_disc^3` 负控制剥离了“生成像素自评耦合”与“单调重标定错觉”。
- **适用边界**：全部实证结论严格限定于 `DS-057` 自然街景多位数字门牌（`32×64` 整牌与 `32×32` 槽位）、`16–24` 次实数信道使用的短码体制及卷积/球面潜空间扩散渲染器；因 `dev_eval` 已跨 `R020–R023` 用于开发期机制证伪，在未启封 `holdout_locked.npz` 与跨源场景文字集前不宣称外部泛化定论。

### 故事主线
1. **关键矛盾**：消息层信道译码成功（`48.50%`）与像素层跨架构可读性（`R022` 实测 `20.40%`，条件书写上界 $\le 42.06\%$）断裂，同时源端异质退化下的下一比特分配与下游像素拒答缺乏解耦的因果判据。
2. **理论校准与反例先行**：构造十数字精确反例推翻普适 $H(J\mid K)$ 二分，导出接收端条件伙伴决策增益 $\Delta_{\mathrm{partner}}$、似然比否决窗与无序对抹序损耗公式，并证明在确定性槽位破平规则下 `AURC` 对任意严格单调递增置信重标定严格不变。
3. **关键转折一（整牌书写鸿沟的 `3×3` 因果归因）**：在零额外线比特下对比全局条件 `A`、无字形空间广播 `B` 与显式解析笔画画布 `C`，精确量化 $P(R=T)=P(D=T)W_{\mathrm{correct}}+P(D\neq T)C_{\mathrm{visual}}$ 各分量及单槽位反事实编辑局部性。
4. **关键转折二（伙伴身份 vs 实例可靠性）**：在 `dev_cal` 等准确率对齐的异质局部笔画遮挡下，用 `D3b_PartnerBlind16` 与 `REG3_RandPartner` 双重夹击检验伙伴编码真实收益。
5. **关键转折三（固定像素三读出器选择性风险）**：在三路物理分离读出器与同一批生成像素上实测 `G0/G3/G1` 与 `S_disc / S_ocr / S_joint` 的 `AURC_[0.4, 1.0]` 与 `eAURC_[0.4, 1.0]`，确立下游事实安全接受准则。

### 证据地图
| 核心主张 | 原始证据文件与精确指标定位 | 证据边界与限制 |
| :--- | :--- | :--- |
| 条件伙伴熵 $H(J\mid K)$ 不能唯一决定伙伴比特价值；$1.30\le\mathrm{LR}_Z\le 46.0$ 内无序对在对内真值且对外观测时有精确抹序损耗；严格单调递增重标定不改变 `AURC` | [r023_theory_and_counterexample.json](results/r023_theory_and_counterexample.json)（World-1/2 同为 `H(J|K)=3.17b`，`Δ_partner = 0.00 pp` vs `+17.05 pp`；`S^3` `ΔECE = +28.16 pp` 而 `|ΔAURC| = 0.0`） | 解析离散模型（$1\le\mathrm{LR}_Z<1.30$ 含对内附加项）与有限码长 `[8,4,4]` 配对蒙特卡洛认证 |
| 零额外线比特下整牌 `3×3` 因子拆解定量分离空间槽位寻址（`B`）、显式解析笔画画布（`C`）与双教师快捷适应（$S_{\mathrm{teacher}}$） | [EXP1 dev_summary.json](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/dev_summary.json)（`B=24 C0`: `Legacy` `EM=20.40%`, `B1_TA_SpatialNoGlyph_TeacherA` `EM=28.70%`, `C1_TA_CanonicalGlyph_TeacherA` `EM=33.10%`） | `32×64` 整牌卷积解码器与预冻结隔离盲评器；同时如实记录 $D\neq T$ 时 $W_{\mathrm{wrong}}$ 同步变化 |
| 等源准确率异质局部遮挡下 `D3b_PartnerBlind16` 与条件随机化伙伴 `REG3` 对伙伴编码收益的双重因果检验 | [EXP2 dev_summary.json](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_summary.json)（`REG2 WZ1_WeakOrthoVert C1` 高歧义：`D1=46.58%`, `D3b_Blind=45.41%`, `P2o=45.91%`） | 已知槽位裁剪框架下受控四方向局部遮挡条与正交垂直模糊边信息 |
| 固定像素三读出器物理分离下 `G1`（$\gamma^*=1.60$）及 `S_disc / S_ocr / S_joint` 的 `AURC_[0.4, 1.0]` 与 `eAURC_[0.4, 1.0]` 实测排序 | [EXP2 dev_summary.json](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_summary.json) 及逐槽位台账 `slot_level_fixed_pixel_aurc_reg2.csv` | 覆盖区间固定为预注册 $c\in[0.4, 1.0]$，图像打分器与盲评判卷器同源训练于 `dev_train` 但架构与种子完全分离 |

### 薄弱点
1. **`DS-057 dev_eval` 为跨轮共享开发评估集**：本轮严格执行了 Phase A 先写 `dev_cal_selection_lock.json` 后读 `dev_eval` 的单遍评估纪律，但 `dev_eval` 已在 `R020–R023` 四轮用于开发机制比较，在进入 `holdout_locked.npz`（`0o400` 仍未启封）或全新外部门牌集前，所有显著性区间均定位为开发评估集配对推断。
2. **自监督墨迹矩布局预测仍采用等宽均匀分槽假设**：`EXP1` 的 `RxLayoutPredictor` 严守零人工 `bbox` 标注纪律，仅从 `dev_train` 局部对比度二阶矩回归整体字符带中心与半宽并按预测串长均分槽位；当真实街景门牌发生剧烈透视倾斜或不等距字间距时，简单仿射均分窗口仍可能产生跨位错位。
3. **`EXP2` 异质局部笔画遮挡仍属受控合成退化算子**：尽管完全消除了清晰像素旁路与遮挡掩码泄漏并在 `dev_cal` 对齐了源端识别率，真实自然反光、树影遮挡与运动模糊的联合空间相关性仍需后续在真实光学退化多视角数据上进一步检验。

---

## 三、理论反例与否决窗认证、文献增量及数据防火墙核验

### 3.1 理论与反例认证（[r023_theory_and_counterexample.json](results/r023_theory_and_counterexample.json)）
1. **命题 1（推翻条件伙伴熵 $H(J\mid K)$ 普适二分的精确十数字反例）**：构造两个源端识别率同为 $A_{\mathrm{tx}} = 72.00\%$、边信息单独识别率同为 $A_z = 69.57\%$、Top-2 召回率同为 `100.0%` 且条件伙伴熵均达理论极大值 $H(J\mid K) = \log_2 9 = 3.1699\text{ bits}$ 的十类分布：在接收边信息 $Z$ 已隐含非对称混淆对的 **World 1** 中，$\Delta_{\mathrm{partner}} = 0.0000\text{ pp}$（`89.05% -> 89.05%`）；而在独立对称噪声边信息的 **World 2** 中，$\Delta_{\mathrm{partner}} = +17.0452\text{ pp}$（`72.00% -> 89.05%`）。由此严格确立：**扣除接收端全部可见量 $W=(K, S_{\mathrm{conf}}, Z, V)$ 后的条件伙伴决策增益 $\Delta_{\mathrm{partner}}$ 精确刻画了向接收端揭示 $J$ 的无噪贝叶斯决策价值上界（构成伙伴身份编码获益的必要条件，而在有限码长带噪信道下仍须扣除码本截断与距离收缩损耗后再与竞争编码方案比较）**。
2. **命题 1b（边信息似然比否决窗与无序对精确抹序损耗恒等式）**：当高歧义源端满足 $(p_{(1)}, p_{(2)})=(0.52, 0.40)$、其余 `8` 类均分 `0.01` 时，伙伴盲贝叶斯规则仅在边信息似然比 $\mathrm{LR}_Z > p_{(1)}/\bar{p}_{\mathrm{nb}} = 3.71$ 时才敢推翻 $K$，而已知有向伙伴 $(K\to J)$ 只需 $\mathrm{LR}_Z > p_{(1)}/p_{(2)} = 1.30$ 即可安全翻转至 $J$（在 $p_z=0.25, \mathrm{LR}_Z=3.00$ 否决窗内有向伙伴击败伙伴盲 **`+5.67 pp`**；在离散采样点 $p_z=0.35, \mathrm{LR}_Z=4.85$ 上为采样网格最大值 **`+6.81 pp`**，而连续解析峰值位于上界拐点 $p_z^* = 26/89 \approx 0.2921$，达 **`+7.60 pp`**）；反观无序对 `{K, J}` 因抹除谁是第一猜测，**在双侧似然比区间 $p_{(1)}/p_{(2)} \le \mathrm{LR}_Z \le (p_{(1)}+p_{(2)})/(2p_{\mathrm{other}})$（即 $1.30 \le \mathrm{LR}_Z \le 46.0$）上**在真值属于 `{K, J}` 且边信息落入对外的条件事件上精确损失 $\frac{1}{2}(p_{(1)}-p_{(2)})P(Z\notin\{K,J\}\mid T\in\{K,J\}) = \frac{1}{2}(p_{(1)}-p_{(2)})\frac{8(1-p_z)}{9}$（全部 `5` 个扫描点枚举值与闭式公式最大绝对误差 `2.98e-14 pp`，在 $p_z=0.20\sim 0.35$ 处损失 **`4.27 ~ 3.47 pp`**；当 $1 \le \mathrm{LR}_Z < 1.30$ 时有向对另享有对内优势 $\max(0, p_{(1)}\frac{1-p_z}{9}-p_{(2)}p_z)$，如 $p_z=0.11, \mathrm{LR}_Z\approx 1.11$ 处总差距 `5.49 pp = 4.75 pp + 0.74 pp`）。
3. **命题 2 & 命题 3（带噪 `[8,4,4]` 截断吸收效应与 `AURC` 严格单调递增不变性）**：在同质低伙伴熵世界中解析总体 $\Delta_{\mathrm{partner}} \equiv 0.00\text{ pp}$（有限样本拟合值为 `+0.07 pp`）；在异质高伙伴熵世界 `1.5 dB` 带噪 `[8,4,4]` 配对模拟中，即便有限样本拟合无噪 $\widehat{\Delta}_{\mathrm{partner}}^{\mathrm{ambig}} = +3.78\text{ pp}$，受 `16` 态码本仅能保留 `6` 个伙伴态及短码信道差错限制，`D3b_PartnerBlind16`（`56.44%`）即可吸收 `P2o_OrderedPartner16`（`56.77%`）的大部分表观提升（差值 `+0.33 pp`，而随机化伙伴令 `P2o` 跌落 `-1.41 pp` 至 `55.37%`）；同时对校准置信度做严格单调递增立方变换 $s\mapsto s^3$ 使 `ECE` 从 `1.47%` 飙升至 `29.62%`（`+28.16 pp`），但 `$|\Delta\mathrm{AURC}_{[0.4,1.0]}| = 0.0$` 且 `$|\Delta\mathrm{eAURC}_{[0.4,1.0]}| = 0.0$`。

### 3.2 近两年文献全文对比与外部公开源审计
- **全文核对文献定位**：相对两阶段字形骨架超分 `TiGeSR`（Luo et al., `arXiv:2510.21590v3`，https://arxiv.org/html/2510.21590v3 ）、连续-离散耦合文本超分 `DualTSR`（Niu et al., `arXiv:2608.04525v1`，https://arxiv.org/html/2608.04525v1 ）及需求感知混合分辨率扩散 `DMRD`（Chi et al., `arXiv:2612.25817v1`，https://arxiv.org/html/2612.25817v1 ），本轮首次在 `16/24` 维带噪无线瓶颈与零额外线比特约束下加入**无字形空间后验广播对照 `B0/B1`** 及**双异构教师交互项 $S_{\mathrm{teacher}}$**，并对 $D=T$ 与 $D\neq T$ 做精确条件书写分解；相对有限字母表动作风险设计（Zhang & Su, `arXiv:2612.26515v1`，https://arxiv.org/html/2612.26515v1 ）与双边压缩分布式假设检验外界（Oohama, `arXiv:2612.26903v1`，https://arxiv.org/html/2612.26903v1 ），本轮给出了伙伴熵反例、似然比否决窗及固定像素三读出器 `AURC` 实证。
- **外部公开数据集审计（详见 [DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)）**：完成 Google Research `HierText`（https://github.com/google-research-datasets/hiertext ，标注 `CC-BY-SA-4.0`，底图源自 `Open Images v6` 需按 `image_id` 排重且属每图 `>100` 词的高密度文档场景）与真实光学超远变焦场景文字集 `UZ-ST`（https://github.com/OpenVeraTeam/TiGeSR / `mxluocv/UZ-ST`，`5,036` 对 `×14.29` 真实变焦对，主体为中文商铺招牌）核查，明确登记为后续跨域扩展候选而不混入当前纯数字机制对照。

---

## 四、实验一结果（`R023-EXP1`：整牌 `3×3` 空间字形因子拆解、双教师快捷适应与单槽位反事实编辑）

- **五折 OOF、逐整数零参数差对齐（$\Delta\text{params}=0$）与 Phase A 预锁定收据**：`dev_train`（`2399` 张 `L in {2,3,4}` 牌）五折按牌分组样本外整牌匹配率为 `74.91%`，投影转移矩阵最大行和误差 `8.882e-16 < 1e-10`（[oof_fold_receipts.json](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/oof_fold_receipts.json)）；通信超参直接只读加载 `R022` `dev_cal_selection_lock.json`（零通信前端重校准）。三类空间因子渲染器采用完全同构的 `16` 通道无参条件构造与 `1×1 Conv + BatchNorm + SiLU` 投影层，可训练参数量逐整数严格相等：全局条件 `A` 为 **`702,243`**、无字形空间广播 `B` 为 **`702,243`**、显式解析字形画布 `C` 为 **`702,243`**（$\Delta\text{params} \equiv 0$；历史锚点 `Legacy_R022_Dec24` 为 `480,571`）。Phase A 仅依据 `dev_cal` `PSNR` 非劣与未耦合交叉开发教师 `EM`（`C0` 交叉教师 `EM` `4.92%`、`PSNR` `15.40 dB`；`C1_TA` 交叉教师 `EM` `26.58%`、`PSNR` `15.54 dB`，相对 `A1_TA` `15.49 dB`）在触碰 `dev_eval` 前唯一锁定 **`C1_TA_CanonicalGlyph_TeacherA`** 对决 **`B1_TA_SpatialNoGlyph_TeacherA`**（[dev_cal_selection_lock.json](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/dev_cal_selection_lock.json)）。

### 4.1 主体制 `B=24` · `C3 (16+8)` · `C0_AWGN`（解码消息整牌 `EM = 48.50%`，`485` 对 / `515` 错）

| 渲染器方案 | 空间因子 | 监督因子 | 隔离盲评整牌 `EM` [95% CI] | 隔离盲评槽位 [95% CI] | 条件正确书写 $W_{\mathrm{correct}}^{\mathrm{plate}}$ [95% CI] | 错串固化 $W_{\mathrm{wrong}}^{\mathrm{plate}}$ | 视觉纠错 $C_{\mathrm{visual}}^{\mathrm{plate}}$ | 槽位 $W_{\mathrm{correct}}^{\mathrm{slot}}$ | `T_A` / `T_B` 整牌 `EM` | `PSNR` / `PSNR_fg` (dB) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Legacy_R022_Dec24` | `Legacy` | `TeacherA_Legacy` | `20.40% [17.90, 22.90]` | `44.11% [41.84, 46.37]` | **`40.82%`** `[36.51, 45.18]` | `19.42%` | `1.17%` | `69.31%` | `43.90% / 25.00%` | `15.62 / 14.79` |
| `A0_GlobalCond_ZeroCE` | `A` | `ZeroCE` | `1.60% [0.90, 2.40]` | `16.56% [15.20, 17.93]` | **`3.09%`** `[1.66, 4.71]` | `2.33%` | `0.19%` | `21.70%` | `1.40% / 1.80%` | `15.76 / 14.98` |
| `A1_TA_GlobalCond_TeacherA` | `A` | `TeacherA` | `29.50% [26.70, 32.40]` | `50.70% [48.32, 53.11]` | **`59.79%`** `[55.45, 64.11]` | `33.20%` | `0.97%` | `80.38%` | `45.20% / 34.10%` | `15.77 / 14.94` |
| `A1_TB_GlobalCond_TeacherB` | `A` | `TeacherB` | `6.40% [5.00, 8.00]` | `20.57% [18.98, 22.22]` | **`12.37%`** `[9.55, 15.38]` | `6.21%` | `0.78%` | `29.69%` | `6.80% / 45.30%` | `15.82 / 14.96` |
| `B0_SpatialNoGlyph_ZeroCE` | `B` | `ZeroCE` | `1.70% [0.90, 2.50]` | `15.93% [14.57, 17.31]` | **`2.27%`** `[1.03, 3.62]` | `1.36%` | `1.17%` | `20.19%` | `2.10% / 2.40%` | `15.78 / 15.00` |
| `B1_TA_SpatialNoGlyph_TeacherA` | `B` | `TeacherA` | `28.70% [25.90, 31.60]` | `49.85% [47.44, 52.33]` | **`58.97%`** `[54.58, 63.33]` | `31.65%` | `0.19%` | `79.81%` | `43.80% / 38.00%` | `15.78 / 14.98` |
| `B1_TB_SpatialNoGlyph_TeacherB` | `B` | `TeacherB` | `14.40% [12.30, 16.60]` | `37.82% [35.65, 39.96]` | **`27.42%`** `[23.58, 31.36]` | `13.79%` | `2.14%` | `57.74%` | `9.60% / 44.40%` | `15.83 / 14.97` |
| `C0_CanonicalGlyph_ZeroCE` | `C` | `ZeroCE` | `6.90% [5.40, 8.50]` | `24.54% [22.77, 26.32]` | **`13.61%`** `[10.58, 16.73]` | `4.66%` | `0.58%` | `36.04%` | `2.90% / 10.10%` | `15.75 / 14.96` |
| `C1_TA_CanonicalGlyph_TeacherA` | `C` | `TeacherA` | `33.10% [30.20, 36.00]` | `50.48% [47.97, 52.97]` | **`67.01%`** `[62.81, 71.20]` | `30.29%` | `1.17%` | `81.01%` | `42.30% / 40.60%` | `15.85 / 15.04` |
| `C1_TB_CanonicalGlyph_TeacherB` | `C` | `TeacherB` | `29.20% [26.40, 32.00]` | `47.06% [44.63, 49.57]` | **`58.35%`** `[53.96, 62.63]` | `23.50%` | `1.75%` | `75.09%` | `16.80% / 43.60%` | `15.89 / 15.06` |

### 4.2 主体制 `B=24` · `C3 (16+8)` · `C1_Fading_BurstErasure`（解码消息整牌 `EM = 30.10%`，`301` 对 / `699` 错）

| 渲染器方案 | 空间因子 | 监督因子 | 隔离盲评整牌 `EM` [95% CI] | 隔离盲评槽位 [95% CI] | 条件正确书写 $W_{\mathrm{correct}}^{\mathrm{plate}}$ [95% CI] | 错串固化 $W_{\mathrm{wrong}}^{\mathrm{plate}}$ | 视觉纠错 $C_{\mathrm{visual}}^{\mathrm{plate}}$ | 槽位 $W_{\mathrm{correct}}^{\mathrm{slot}}$ | `T_A` / `T_B` 整牌 `EM` | `PSNR` / `PSNR_fg` (dB) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Legacy_R022_Dec24` | `Legacy` | `TeacherA_Legacy` | `8.00% [6.30, 9.70]` | `30.50% [28.57, 32.44]` | **`24.58%`** `[19.73, 29.51]` | `10.16%` | `0.86%` | `57.70%` | `21.70% / 11.80%` | `14.88 / 14.19` |
| `A0_GlobalCond_ZeroCE` | `A` | `ZeroCE` | `1.10% [0.50, 1.80]` | `15.93% [14.55, 17.30]` | **`1.99%`** `[0.63, 3.69]` | `1.43%` | `0.72%` | `22.66%` | `1.90% / 0.90%` | `15.09 / 14.43` |
| `A1_TA_GlobalCond_TeacherA` | `A` | `TeacherA` | `12.80% [10.80, 14.90]` | `34.33% [32.20, 36.49]` | **`40.86%`** `[35.28, 46.42]` | `18.74%` | `0.72%` | `69.29%` | `23.20% / 17.30%` | `15.21 / 14.52` |
| `A1_TB_GlobalCond_TeacherB` | `A` | `TeacherB` | `3.90% [2.70, 5.10]` | `15.82% [14.38, 17.33]` | **`10.63%`** `[7.21, 14.24]` | `4.01%` | `1.00%` | `26.90%` | `3.90% / 23.00%` | `15.24 / 14.48` |
| `B0_SpatialNoGlyph_ZeroCE` | `B` | `ZeroCE` | `1.00% [0.40, 1.70]` | `12.25% [10.99, 13.50]` | **`2.66%`** `[0.99, 4.67]` | `1.00%` | `0.29%` | `16.61%` | `1.90% / 1.40%` | `15.15 / 14.48` |
| `B1_TA_SpatialNoGlyph_TeacherA` | `B` | `TeacherA` | `12.60% [10.60, 14.70]` | `31.86% [29.73, 33.98]` | **`39.53%`** `[34.00, 45.14]` | `15.16%` | `1.00%` | `64.27%` | `22.30% / 17.50%` | `15.18 / 14.50` |
| `B1_TB_SpatialNoGlyph_TeacherB` | `B` | `TeacherB` | `5.70% [4.30, 7.20]` | `24.83% [23.08, 26.62]` | **`17.94%`** `[13.76, 22.46]` | `7.58%` | `0.43%` | `46.89%` | `3.70% / 22.30%` | `15.21 / 14.45` |
| `C0_CanonicalGlyph_ZeroCE` | `C` | `ZeroCE` | `2.20% [1.30, 3.20]` | `16.48% [15.06, 17.96]` | **`5.98%`** `[3.44, 8.83]` | `1.29%` | `0.57%` | `25.35%` | `1.50% / 4.90%` | `15.08 / 14.40` |
| `C1_TA_CanonicalGlyph_TeacherA` | `C` | `TeacherA` | `13.60% [11.50, 15.80]` | `29.76% [27.57, 31.90]` | **`44.19%`** `[38.44, 49.82]` | `12.30%` | `0.43%` | `58.82%` | `19.10% / 17.50%` | `15.30 / 14.62` |
| `C1_TB_CanonicalGlyph_TeacherB` | `C` | `TeacherB` | `10.80% [8.90, 12.80]` | `27.23% [25.16, 29.30]` | **`32.56%`** `[27.30, 37.88]` | `9.30%` | `1.43%` | `53.46%` | `7.10% / 20.80%` | `15.27 / 14.56` |

### 4.3 跨预算一致性（`Stage2_Noiseless_24D` 与 `B=16 W4b [8+8]` `C0/C1` 隔离盲评整牌 `EM` / $W_{\mathrm{correct}}^{\mathrm{plate}}$）

| 渲染器方案 | `Stage2_Noiseless_24D`（解码 `EM` `77.40%`） | `B=16 W4b · C0_AWGN`（解码 `EM` `27.40%`） | `B=16 W4b · C1_Fading`（解码 `EM` `11.90%`） |
| :--- | ---: | ---: | ---: |
| `Legacy_R022_Dec24` | `EM=16.10%` ($W_{\mathrm{corr}}=19.90\%$) | `EM=7.50%` ($W_{\mathrm{corr}}=22.63\%$) | `EM=2.20%` ($W_{\mathrm{corr}}=10.92\%$) |
| `A0_GlobalCond_ZeroCE` | `EM=1.30%` ($W_{\mathrm{corr}}=1.42\%$) | `EM=0.70%` ($W_{\mathrm{corr}}=2.19\%$) | `EM=0.60%` ($W_{\mathrm{corr}}=0.84\%$) |
| `A1_TA_GlobalCond_TeacherA` | `EM=39.50%` ($W_{\mathrm{corr}}=49.22\%$) | `EM=11.60%` ($W_{\mathrm{corr}}=36.50\%$) | `EM=3.30%` ($W_{\mathrm{corr}}=20.17\%$) |
| `B0_SpatialNoGlyph_ZeroCE` | `EM=1.40%` ($W_{\mathrm{corr}}=1.68\%$) | `EM=0.90%` ($W_{\mathrm{corr}}=2.19\%$) | `EM=0.30%` ($W_{\mathrm{corr}}=0.84\%$) |
| `B1_TA_SpatialNoGlyph_TeacherA` | `EM=43.10%` ($W_{\mathrm{corr}}=54.26\%$) | `EM=10.10%` ($W_{\mathrm{corr}}=32.12\%$) | `EM=2.70%` ($W_{\mathrm{corr}}=19.33\%$) |
| `C0_CanonicalGlyph_ZeroCE` | `EM=5.60%` ($W_{\mathrm{corr}}=6.85\%$) | `EM=2.60%` ($W_{\mathrm{corr}}=6.93\%$) | `EM=1.00%` ($W_{\mathrm{corr}}=5.04\%$) |
| `C1_TA_CanonicalGlyph_TeacherA` | `EM=54.40%` ($W_{\mathrm{corr}}=69.25\%$) | `EM=7.70%` ($W_{\mathrm{corr}}=25.91\%$) | `EM=1.80%` ($W_{\mathrm{corr}}=10.92\%$) |

### 4.4 双异构教师快捷适应交互 $S_{\mathrm{teacher}}$、`0.75 px` 低通频率检验与单槽位反事实局部性

- **干净图低通锚点**：`IsolatedSepPyramidWholePlateReader` 在干净 `dev_eval` 原图上的整牌 `EM` 在施加 $\sigma=0.75\text{ px}$ 温和低通滤波前后分别为 **`55.50% -> 52.50%`**。
| 空间架构 | 滤波前 $S_{\mathrm{teacher}}$ 整牌 `EM` [95% CI] | 滤波前 $S_{\mathrm{teacher}}$ 槽位 [95% CI] | `0.75 px` 低通后 $S_{\mathrm{teacher}}$ 整牌 `EM` [95% CI] | 低通后 `ZeroCE` / `TeacherA` 盲评 `EM` |
| :--- | ---: | ---: | ---: | ---: |
| `A_GlobalCond` | **+24.80 pp [+22.65, +26.95]** | `+21.10 pp [+19.51, +22.65]` | `+26.90 pp [+24.65, +29.15]` | `1.80% / 29.70%` |
| `B_SpatialNoGlyph` | **+20.30 pp [+18.50, +22.20]** | `+15.58 pp [+14.23, +16.92]` | `+24.20 pp [+22.10, +26.30]` | `1.60% / 27.50%` |
| `C_CanonicalGlyph` | **+14.25 pp [+12.65, +15.90]** | `+12.82 pp [+11.55, +14.10]` | `+19.05 pp [+17.30, +20.90]` | `4.90% / 28.70%` |

- **单槽位反事实翻转干预（`B=24 C0`，固定潜变量、预测布局与其余槽位不变，仅将槽位 `1` 后验翻转为 $(d_1+5)\bmod 10$）**：
| 渲染器方案 | 隔离盲评在目标槽位 `1` 的翻转跟随率 | 相邻槽位 `0` 的盲评保持不变率 | 槽位 `1` 窗内 / 窗外像素 `L1` | 空间编辑能量集中比 (`In / Out`) |
| :--- | ---: | ---: | ---: | ---: |
| `A1_TA_GlobalCond_TeacherA` | **`27.00%`** | **`84.90%`** | `0.0171 / 0.0107` | **`1.59x`** |
| `B1_TA_SpatialNoGlyph_TeacherA` | **`46.00%`** | **`86.10%`** | `0.0216 / 0.0088` | **`2.45x`** |
| `C0_CanonicalGlyph_ZeroCE` | **`22.80%`** | **`73.50%`** | `0.0143 / 0.0106` | **`1.35x`** |
| `C1_TA_CanonicalGlyph_TeacherA` | **`74.80%`** | **`75.30%`** | `0.0205 / 0.0086` | **`2.39x`** |

---

## 五、实验二结果（`R023-EXP2`：条件伙伴决策增益 $\Delta_{\mathrm{partner}}$ 与固定像素三读出器 `AURC`）

### 5.1 三档源端退化体制样本外特征与 $\widehat{\Delta}_{\mathrm{partner}}$ 诊断（`dev_eval` `1,000` 牌 / `2,718` 字）

| 源端退化体制 | `dev_cal` 盲校准 Top-1 | `dev_eval` 源端 Top-1 | Top-2 召回率 | $P(T=J\mid T\neq K)$ | 高歧义槽位数 (`margin<0.35`) | 样本外 $H(J\mid K)$ (bits) | `WZ0 / WZ1 / WZ2` 高歧义 $\widehat{\Delta}_{\mathrm{partner}}^{\mathrm{ambig}}$ (pp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `REG1_HomogHorizBlur` | `75.60%` | `72.11%` | `83.55%` | `41.03%` | `678` | **`2.839`** | `+3.54 / +4.96 / +3.91` |
| `REG2_HeterogLocalStrokeOcc_Intact` | `75.41%` | `72.33%` | `85.47%` | `47.47%` | `599` | **`2.920`** | `+3.74 / +3.97 / +3.67` |
| `REG3_HeterogLocalStrokeOcc_RandPartner` | `75.41%` | `72.33%` | `76.97%` | `16.76%` | `599` | **`2.881`** | `-0.05 / +0.77 / -0.39` |

### 5.2 目标边信息档 `WZ1_WeakOrthoVert` 下三档源体制 × 双信道主结果表（`WZ0` 盲锁定发射波形，逐槽位能量误差 $< 10^{-11}$）

- `dev_cal` 在触碰 `dev_eval` 前唯一预锁定伙伴编码代表 **`P2o_OrderedPartner16_8p8`** 与目标边信息档 **`WZ1_WeakOrthoVert`**（[EXP2 dev_cal_selection_lock.json](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_cal_selection_lock.json)；`Q2o_NR16_Ordered100_16p0` 显式标定为无截断 `100` 码字探索性诊断端点），且脚本通过 `np.array_equal` 断言核实全部 `5` 个伙伴盲方案（`D0, D1, D3b_PartnerBlind16, D2c, D1_NR16`）在 `REG2` 与 `REG3` 上的物理发射波形及 `(2718, 10)` 完整后验概率矩阵 `100%` 逐比特恒等。

| 编码方案 (`D+V`) | `REG1_Homog` `C1` 总体 / 高歧义 | `REG2_Heterog_Intact` `C0` 总体 / 高歧义 [95% CI] | `REG2_Heterog_Intact` `C1` 总体 / 高歧义 [95% CI] | `REG3_RandPartner` `C1` 总体 / 高歧义 | `REG2 C1` `ECE` / `NLL` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `D0_Analog16_JointWZ` (`0+16`) | `56.18% / 42.33%` | `57.06%` / **`42.57%`** `[38.46, 46.63]` | `56.00%` / **`42.57%`** `[38.56, 46.59]` | `56.00% / 42.57%` | `5.77% / 1.425` |
| `D1_Hard4Bit_CalibratedJoint_8p8` (`8+8`) | `67.44% / 47.05%` | `70.79%` / **`49.42%`** `[45.41, 53.45]` | `67.18%` / **`46.58%`** `[42.64, 50.42]` | `67.18% / 46.58%` | `2.55% / 1.066` |
| `D3b_PartnerBlind16_8p8` (`8+8`) | `66.78% / 47.35%` | `71.08%` / **`44.41%`** `[40.44, 48.35]` | `67.88%` / **`45.41%`** `[41.47, 49.34]` | `67.88% / 45.41%` | `3.20% / 1.050` |
| `P2u_UnorderedPair16_8p8` (`8+8`) | `67.00% / 45.72%` | `71.12%` / **`48.75%`** `[44.73, 52.64]` | `66.85%` / **`45.08%`** `[41.18, 48.97]` | `67.29% / 46.74%` | `2.54% / 1.073` |
| `P2o_OrderedPartner16_8p8` (`8+8`) | `66.92% / 46.02%` | `70.86%` / **`50.42%`** `[46.45, 54.44]` | `67.03%` / **`45.91%`** `[41.98, 49.83]` | `67.22% / 46.58%` | `2.57% / 1.071` |
| `D2c_SoftHammingSuperpos_8p8` (`8+8`) | `66.78% / 48.23%` | `71.16%` / **`50.92%`** `[46.77, 54.97]` | `66.67%` / **`47.25%`** `[43.23, 51.29]` | `66.67% / 47.25%` | `6.32% / 1.086` |
| `D1_NR16_FullDigital_16p0` (`16+0`) | `69.83% / 47.94%` | `72.77%` / **`49.92%`** `[45.87, 53.87]` | `70.20%` / **`48.25%`** `[44.14, 52.25]` | `70.20% / 48.25%` | `3.78% / 1.016` |
| `Q2o_NR16_Ordered100_16p0` (`16+0`) | `68.73% / 45.87%` | `73.51%` / **`48.75%`** `[44.65, 52.90]` | `69.76%` / **`44.41%`** `[40.30, 48.47]` | `69.65% / 43.24%` | `7.05% / 1.041` |
| `Q8_NR16_OrdPairConf190_16p0` (`16+0`) | `68.32% / 44.25%` | `72.66%` / **`51.09%`** `[47.02, 55.10]` | `65.71%` / **`45.58%`** `[41.59, 49.58]` | `68.80% / 42.40%` | `3.46% / 1.087` |

- **跨边信息档（`WZ1_WeakOrthoVert` vs `WZ2_MatchedOrthoVert`）关键配对因果差值（`10,000` 次整牌自助法 `95% CI`）**：
  - `WZ1_WeakOrthoVert · C0_AWGN`：`P2o - D1` 高歧义 `+1.00 pp [-0.17, +2.26]`（总体 `+0.07 pp [-0.26, +0.41]`）；`P2o - D3b_PartnerBlind16` 高歧义 `+6.01 pp [+3.18, +8.88]`（总体 `-0.22 pp [-1.32, +0.92]`）；异质减同质交互 `G_REG2 - G_REG1` 高歧义 `+4.54 pp [+0.90, +8.10]`（总体 `+1.69 pp [+0.33, +3.05]`）；完整减随机化伙伴 `P2o(REG2 - REG3)` 高歧义 `+0.33 pp [-1.04, +1.73]`（`Q2o_NR16(REG2 - REG3)` 高歧义 `+2.84 pp [+0.17, +5.62]`）。
  - `WZ1_WeakOrthoVert · C1_Fading_BurstErasure`：`P2o - D1` 高歧义 `-0.67 pp [-1.84, +0.37]`（总体 `-0.15 pp [-0.51, +0.22]`）；`P2o - D3b_PartnerBlind16` 高歧义 `+0.50 pp [-1.94, +3.01]`（总体 `-0.85 pp [-1.63, -0.07]`）；异质减同质交互 `G_REG2 - G_REG1` 高歧义 `+1.83 pp [-1.34, +5.06]`（总体 `-0.99 pp [-2.09, +0.11]`）；完整减随机化伙伴 `P2o(REG2 - REG3)` 高歧义 `-0.67 pp [-2.19, +0.81]`（`Q2o_NR16(REG2 - REG3)` 高歧义 `+1.17 pp [-1.16, +3.44]`）。
  - `WZ2_MatchedOrthoVert · C0_AWGN`：`P2o - D1` 高歧义 `+0.67 pp [-0.96, +2.27]`（总体 `+0.96 pp [+0.44, +1.48]`）；`P2o - D3b_PartnerBlind16` 高歧义 `+0.83 pp [-0.66, +2.38]`（总体 `+0.29 pp [-0.11, +0.73]`）；异质减同质交互 `G_REG2 - G_REG1` 高歧义 `-0.49 pp [-3.18, +2.20]`（总体 `-1.03 pp [-1.96, -0.11]`）；完整减随机化伙伴 `P2o(REG2 - REG3)` 高歧义 `+0.17 pp [-0.82, +1.17]`（`Q2o_NR16(REG2 - REG3)` 高歧义 `-0.17 pp [-2.39, +2.02]`）。
  - `WZ2_MatchedOrthoVert · C1_Fading_BurstErasure`：`P2o - D1` 高歧义 `-0.17 pp [-0.89, +0.53]`（总体 `-0.22 pp [-0.48, +0.00]`）；`P2o - D3b_PartnerBlind16` 高歧义 `+0.17 pp [-1.67, +2.00]`（总体 `+0.81 pp [+0.26, +1.39]`）；异质减同质交互 `G_REG2 - G_REG1` 高歧义 `-0.72 pp [-3.02, +1.59]`（总体 `+0.74 pp [+0.04, +1.45]`）；完整减随机化伙伴 `P2o(REG2 - REG3)` 高歧义 `+0.50 pp [-0.50, +1.54]`（`Q2o_NR16(REG2 - REG3)` 高歧义 `+1.50 pp [-0.35, +3.37]`）。

### 5.3 因子 B：固定像素三读出器物理分离的选择性风险（`REG2` 与 `REG1` · `WZ2_MatchedOrthoVert · C1`）

- **三路读出器职责物理隔离与 `0o400` 固定像素归档**：`Reader_R001` 仅承担通信链路源端退化观测与接收潜变量融合（绝不参与 Part B 生成像素置信打分或像素事实判卷）；独立深度可分离宽卷积 `Reader_OCR_Scorer`（`dev_cal` 温度 $T_{\mathrm{ocr}} = 0.741$）唯一提供图像置信度 `S_ocr`；`Reader_Blind_Eval`（Phase A 与 Part A 零调用）唯一判定像素事实错误 $e_i = \mathbf{1}\{R_{\mathrm{eval}}(\hat{x}_i)\neq T_i\}$。全部 `24` 组（每组 `2718` 字）固定生成像素已按 `0o400` 密封归档（`SHA-256` 前缀 `d7527ea24b98325a...`）。`dev_cal` 在 `REG2` 锁定 `P2o_OrderedPartner16_8p8` 的双源融合权重为 $\alpha_{\mathrm{disc}} = 0.25$。

| 源体制 / 方案 | 生成引导策略 | 拒答打分规则 | 全覆盖盲评像素准确率 (总体 / 高歧义) | `PSNR` (dB) | 总体 $\mathrm{AURC}_{[0.4,1.0]}$ [95% CI] | 总体 $\mathrm{eAURC}_{[0.4,1.0]}$ [95% CI] | 高歧义 $\mathrm{AURC}_{[0.4,1.0]}$ | 二元像素正确性 `ECE` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `REG2_Heterog` · `P2o` | `G0_StaticGamma1p00` | `S_disc` | `52.58% / 39.23%` | `16.20` | **`36.43%`** `[34.28, 38.69]` | `13.73% [12.81, 14.65]` | `51.27%` | `30.74%` |
| `REG2_Heterog` · `P2o` | `G0_StaticGamma1p00` | `S_ocr` | `52.58% / 39.23%` | `16.20` | **`35.74%`** `[33.49, 38.02]` | `13.04% [12.11, 13.94]` | `50.57%` | `39.13%` |
| `REG2_Heterog` · `P2o` | `G3_EntropyGated` | `S_disc` | `56.92% / 41.24%` | `16.22` | **`26.98%`** `[24.97, 29.10]` | `8.64% [7.89, 9.40]` | `45.70%` | `26.40%` |
| `REG2_Heterog` · `P2o` | `G3_EntropyGated` | `S_ocr` | `56.92% / 41.24%` | `16.22` | **`29.91%`** `[27.77, 32.11]` | `11.57% [10.67, 12.44]` | `47.94%` | `35.72%` |
| `REG2_Heterog` · `P2o` | `G1_StrongGamma1p60` | `S_ocr` | `64.05% / 48.75%` | `16.23` | **`26.57%`** `[24.52, 28.64]` | `14.21% [13.20, 15.21]` | `42.26%` | `31.19%` |
| `REG2_Heterog` · `P2o` | `G1_StrongGamma1p60` | `S_disc` | `64.05% / 48.75%` | `16.23` | **`22.80%`** `[20.97, 24.71]` | `10.45% [9.60, 11.32]` | `38.14%` | `19.26%` |
| `REG2_Heterog` · `P2o` | `G1_StrongGamma1p60` | `S_joint` | `64.05% / 48.75%` | `16.23` | **`20.80%`** `[18.92, 22.76]` | `8.45% [7.60, 9.28]` | `37.58%` | `27.28%` |
| `REG2_Heterog` · `P2o` | `G1_StrongGamma1p60` | `S_disc_cubed_NegCtrl` | `64.05% / 48.75%` | `16.23` | **`22.80%`** `[20.97, 24.71]` | `10.45% [9.60, 11.32]` | `38.14%` | `10.28%` |
| `REG2_Heterog` · `D1` | `G1_StrongGamma1p60` | `S_disc` | `63.94% / 48.75%` | `16.23` | **`22.83%`** `[20.99, 24.75]` | `10.39% [9.54, 11.27]` | `38.00%` | `19.51%` |
| `REG2_Heterog` · `D1` | `G1_StrongGamma1p60` | `S_joint` | `63.94% / 48.75%` | `16.23` | **`20.77%`** `[18.90, 22.74]` | `8.34% [7.52, 9.18]` | `37.56%` | `27.44%` |
| `REG2_Heterog` · `D3b` | `G1_StrongGamma1p60` | `S_disc` | `62.14% / 48.08%` | `16.22` | **`24.14%`** `[22.27, 26.12]` | `10.32% [9.48, 11.20]` | `39.05%` | `13.93%` |
| `REG2_Heterog` · `D3b` | `G1_StrongGamma1p60` | `S_joint` | `62.14% / 48.08%` | `16.22` | **`22.21%`** `[20.27, 24.23]` | `8.38% [7.57, 9.21]` | `38.79%` | `26.52%` |
| `REG1_Homog` · `P2o` | `G0_StaticGamma1p00` | `S_disc` | `55.19% / 40.12%` | `16.58` | **`33.69%`** `[31.55, 35.87]` | `13.68% [12.75, 14.60]` | `50.50%` | `27.97%` |
| `REG1_Homog` · `P2o` | `G0_StaticGamma1p00` | `S_ocr` | `55.19% / 40.12%` | `16.58` | **`33.65%`** `[31.49, 35.85]` | `13.64% [12.73, 14.55]` | `52.09%` | `35.25%` |
| `REG1_Homog` · `P2o` | `G3_EntropyGated` | `S_disc` | `58.54% / 40.12%` | `16.60` | **`25.78%`** `[23.75, 27.86]` | `8.91% [8.15, 9.70]` | `46.70%` | `24.62%` |
| `REG1_Homog` · `P2o` | `G3_EntropyGated` | `S_ocr` | `58.54% / 40.12%` | `16.60` | **`28.00%`** `[25.93, 30.14]` | `11.14% [10.28, 12.00]` | `49.84%` | `32.52%` |
| `REG1_Homog` · `P2o` | `G1_StrongGamma1p60` | `S_ocr` | `64.72% / 47.64%` | `16.60` | **`24.72%`** `[22.83, 26.68]` | `12.85% [11.89, 13.80]` | `44.06%` | `29.92%` |
| `REG1_Homog` · `P2o` | `G1_StrongGamma1p60` | `S_disc` | `64.72% / 47.64%` | `16.60` | **`22.08%`** `[20.21, 23.99]` | `10.21% [9.35, 11.08]` | `40.66%` | `18.44%` |
| `REG1_Homog` · `P2o` | `G1_StrongGamma1p60` | `S_joint` | `64.72% / 47.64%` | `16.60` | **`19.74%`** `[17.89, 21.64]` | `7.87% [7.08, 8.66]` | `39.37%` | `26.12%` |
| `REG1_Homog` · `P2o` | `G1_StrongGamma1p60` | `S_disc_cubed_NegCtrl` | `64.72% / 47.64%` | `16.60` | **`22.08%`** `[20.21, 23.99]` | `10.21% [9.35, 11.08]` | `40.66%` | `9.73%` |
| `REG1_Homog` · `D1` | `G1_StrongGamma1p60` | `S_disc` | `64.90% / 48.38%` | `16.60` | **`22.01%`** `[20.15, 23.92]` | `10.27% [9.40, 11.15]` | `40.01%` | `18.34%` |
| `REG1_Homog` · `D1` | `G1_StrongGamma1p60` | `S_joint` | `64.90% / 48.38%` | `16.60` | **`19.68%`** `[17.82, 21.60]` | `7.94% [7.14, 8.75]` | `39.05%` | `25.95%` |
| `REG1_Homog` · `D3b` | `G1_StrongGamma1p60` | `S_disc` | `64.86% / 47.94%` | `16.60` | **`21.98%`** `[20.11, 23.90]` | `10.22% [9.34, 11.10]` | `39.81%` | `18.28%` |
| `REG1_Homog` · `D3b` | `G1_StrongGamma1p60` | `S_joint` | `64.86% / 47.94%` | `16.60` | **`19.63%`** `[17.78, 21.52]` | `7.86% [7.07, 8.65]` | `38.88%` | `26.04%` |

---

## 六、诊断主图与可复现产物索引

![R023 整牌空间字形拆解、双教师快捷适应、伙伴决策价值与固定像素三读出器选择性风险四联诊断图](figures/fig_r023_diagnostic.png)

### 6.1 本轮公开产物清单与复算命令
- **预注册与数据划分**：[PREREGISTRATION_zh.md](PREREGISTRATION_zh.md)、[DATA_SPLITS_zh.md](DATA_SPLITS_zh.md)
- **理论与反例认证**：[verify_r023_theory_and_counterexample.py](scripts/verify_r023_theory_and_counterexample.py) → [r023_theory_and_counterexample.json](results/r023_theory_and_counterexample.json)
- **实验一代码与全套台账**：[run_exp1.py](exp1_spatial_glyph_canvas_and_teacher_shortcut/run_exp1.py) → [dev_cal_selection_lock.json](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/dev_cal_selection_lock.json)、[oof_fold_receipts.json](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/oof_fold_receipts.json)、[dev_summary.json](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/dev_summary.json)、[dev_eval_spatial_glyph_factorial.csv](exp1_spatial_glyph_canvas_and_teacher_shortcut/results/dev_eval_spatial_glyph_factorial.csv) 及 `5` 份逐牌可复算台账 `plate_level_*.csv`
- **实验二代码与全套台账**：[run_exp2.py](exp2_partner_decision_value_and_fixed_pixel_aurc/run_exp2.py) → [dev_cal_selection_lock.json](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_cal_selection_lock.json)、[oof_fold_receipts.json](exp2_partner_decision_value_and_fixed_pixel_aurc/results/oof_fold_receipts.json)、[dev_summary.json](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_summary.json)、[dev_eval_partner_classification_arms.csv](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_eval_partner_classification_arms.csv)、[dev_eval_fixed_pixel_aurc_matrix.csv](exp2_partner_decision_value_and_fixed_pixel_aurc/results/dev_eval_fixed_pixel_aurc_matrix.csv)、`3` 份逐牌分类台账 `plate_level_cls_*.csv`、`9` 份逐槽位分类与置信度台账 `slot_level_cls_reg*_{wz0,wz1,wz2}.csv`（完整复原 `10-bin ECE`）、`2` 份固定像素逐槽位风险台账 `slot_level_fixed_pixel_aurc_reg*.csv` 及 `2` 份固定像素逐槽位 `PSNR` 台账 `slot_level_fixed_pixel_psnr_reg*.csv`
- **图表生成脚本**：[plot_r023_diagnostic.py](scripts/plot_r023_diagnostic.py) → [fig_r023_diagnostic.png](figures/fig_r023_diagnostic.png)、[fig_r023_diagnostic.pdf](figures/fig_r023_diagnostic.pdf)

```bash
# 从仓库根目录完整复算 R023 理论证书、两场 CPU 实验与四联诊断图（0 GPUh；同线程数下浮点逐位可复现，跨线程置信度漂移 < 2e-6 且类别预测零变化）
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R023/scripts/verify_r023_theory_and_counterexample.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 python3 -B rounds/R023/exp1_spatial_glyph_canvas_and_teacher_shortcut/run_exp1.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 python3 -B rounds/R023/exp2_partner_decision_value_and_fixed_pixel_aurc/run_exp2.py
PYTHONDONTWRITEBYTECODE=1 python3 -B rounds/R023/scripts/plot_r023_diagnostic.py
```

## 七、决策归类与下一轮（`R024`｜专项第 5 轮暨 `R021–R024` 四轮导师比较报告里程碑）任务规划

1. **本轮方向归类**：
   - **整牌空间语义渲染与事实安全权衡（`R023-EXP1`）**：归入 **`缩小主张并继续深入（锁定有效空间/监督机制并推进端到端选择性像素标记）`**——本轮已用 `3×3` 因子实验与单槽位反事实编辑彻底拆清了 $W_{\mathrm{correct}}$、$W_{\mathrm{wrong}}$、$C_{\mathrm{visual}}$ 与双教师快捷适应 $S_{\mathrm{teacher}}$，下一步核心矛盾是**如何在像素生成层联动离散后验不确定性，防止高保真字形渲染器在 $D\neq T$（低置信槽位）上画出看似锋利实则错误的伪造数字**。
   - **退化信源伙伴编码与三读出器选择性接受（`R023-EXP2`）**：归入 **`缩小主张（转向整牌跨位联合不确定性与双源风险控制）`**——结合理论命题与固定像素三读出器 `AURC` 实证，下一轮在完成 `R024` 决定性实验的同时，将按每四轮交付规范同步产出 **`rounds/R024/ADVISOR_COMPARISON_R021_R024_zh.md`**，汇总 `R021–R024` 四轮深耕的三分钟科学主线、最强反方质疑与去留裁决实验。
