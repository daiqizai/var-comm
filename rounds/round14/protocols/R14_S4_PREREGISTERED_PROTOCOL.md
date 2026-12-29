# 第 14 轮阶段 4 预注册实验协议（R14_S4_PREREGISTERED_PROTOCOL.md）

- **实验编号**：`EXP-R14-01`（唯一获阶段 3 反方盲审有条件放行方向 `候选 #5`，占用 `1` 个正式确认候选实验位，Holm 族大小 $m = 1$）
- **核心科学问题**：**在保持原始谐波能量偏斜、跨谐波相位锁定与真实周期传感器波形不变的前提下，具有完全相同时间误差均值、方差、$|E|$ 分布与香农熵的互补同步误差状态（$q_L=1/5$ vs $q_H=4/5$），能否改变有限码率（`2 bit/周期` = 4 码字）四维全空间联合矢量量化的最优信源分区，并在独立未见受试者上严格击败经连续 $\mathbb R^4$ 全局下界认证的最优固定四维联合量化器及状态标签开销补偿（$K=5$ 中心）静态基线？**
- **协议冻结与防泄漏承诺**：本协议与实验求解代码、零重叠受试者划分证书 [R14_split_verification_report.json](../audits/R14_split_verification_report.json)（`SHA-256: 0672cd42e7b87982056ba6966087e8b172f362fe3233bef969f6e47d38dced24`）在 `rounds/round14/experiments/` 目录生成前完成 Git 锁仓。`--mode dev` 严禁读取任何 `*confirm_holdout.json` 清单；所有门禁参数由下方唯一结构化常量块单源加载（闭环 `R13-F04/F16`）。

<!-- R14_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP_R14_01": {
    "experiment_id": "EXP-R14-01",
    "family_size": 1,
    "rate_bits_per_cycle": 2,
    "num_codewords_primary": 4,
    "num_codewords_tag_compensated": 5,
    "block_tag_cycles_conservative": 16,
    "phase_group_order": 12,
    "q_low": "1/5",
    "q_high": "4/5",
    "state_prior_low": "1/2",
    "expected_jitter_mean": "-1/6",
    "expected_jitter_second_moment": "9/2",
    "w1_q_low": "1/75",
    "w2_q_low": "16/75",
    "w1_q_high": "16/75",
    "w2_q_high": "1/75",
    "w1_bar": "17/150",
    "w2_bar": "17/150",
    "int_jitter_w1_c": "1/9",
    "int_jitter_w2_c": "1/1",
    "int_jitter_w1_d": "61/100",
    "int_jitter_w2_d": "13/100",
    "ms_sampling_hz": 50,
    "ms_min_period_samples": 22,
    "ms_max_period_samples": 80,
    "dp_sampling_hz": 64,
    "dp_min_period_samples": 29,
    "dp_max_period_samples": 102,
    "min_fit_subjects": 6,
    "min_val_subjects_dev": 10,
    "min_confirm_subjects_holdout": 8,
    "min_periodic_cycles_per_subject": 20,
    "prereq_min_median_acf_peak": "3/10",
    "prereq_min_median_two_harmonic_var_share": "1/5",
    "mde_norm_gain": "1/200",
    "max_fit_cert_norm_gap": "1/500",
    "max_shuffled_excess_over_static": "1/2000",
    "mild_state_error_zeta": "1/10",
    "alpha_one_sided": "1/40",
    "kmeans_restarts": 64,
    "kmeans_max_iter": 100,
    "bnb_max_iters": 4500,
    "mc_shared_draws_per_cycle": 64,
    "bootstrap_iters": 10000,
    "moving_block_len": 2,
    "moving_block_boot_iters": 2000,
    "seed_kmeans_fit": 1401101,
    "seed_kmeans_oracle_val": 1401102,
    "seed_bnb_cutting_plane": 1401103,
    "seed_mc_shared_jitter": 1401104,
    "seed_shuffled_state_tags": 1401105,
    "seed_cross_cycle_harmonic_perm": 1401106,
    "seed_subject_bootstrap": 1401107,
    "seed_moving_block_bootstrap": 1401108
  }
}
```
<!-- R14_EXECUTABLE_CONSTANTS_JSON_END -->

---

## 一、精确数学分解、完全锁相临界定理与三种竞争科学假说

### 1.1 互补等熵同步抖动族与任意信源间接失真分解
接收端目标参考相位 $S \sim \mathrm{Unif}(\mathbb Z_{12})$ 对发送端不可见；接收端获得压缩码字 $M \in \{0,1,2,3\}$ 与带抖动参考 $Z = (S + E)\bmod 12$，需恢复目标相位对齐后的两阶谐波向量 $Y_j = R(j\pi S / 3) X_j \in \mathbb R^2$（$j=1,2$）。
主实验比较一对互补状态 $q_L = 1/5$ 与 $q_H = 4/5$（等概率 $1/2$ 出现），其中不可见符号 $s=+1$ 概率为 $q$、$s=-1$ 概率为 $1-q$，误差分布为：
$$P(E=0)=\frac{3}{18},\quad P(E=1)=\frac{6}{18},\quad P(E=-3)=\frac{3}{18},\quad P(E=2s)=\frac{4}{18},\quad P(E=-4s)=\frac{2}{18}.$$
- **严格不变量**：在 $q_L=1/5$ 与 $q_H=4/5$ 之间，$\mathbb E[E] = -1/6$、$\mathbb E[E^2] = 9/2$、$\operatorname{Var}(E) = 161/36$、完整 $|E|$ 边缘分布、香农熵 $H(E) = H(|E|) + \frac{1}{3}h_2(1/5)$ 以及参考链路互信息 $I(S;Z) = \log_2 12 - H(E)$ **100% 精确相等**（已修正阶段 1 提案将等熵误写为全体 $q\in[0,1]$ 的陈述）。
- **任意相关/非高斯信源的精确条件均值失真分解**：由 $S$ 均匀且独立于 $(X_1,X_2,M,E)$，最优解码 $\hat Y_j(M,Z,q) = R(j\pi Z/3)\mathbb E[R(-j\pi E/3)]\hat X_{j,q}(M)$ 给出：
  $$D(q, f, \hat X) = (P_1 + P_2) - \sum_{j=1}^2 w_j(q)\,\mathbb E\!\left[2\langle X_j, \hat X_{j,q}(M)\rangle - \|\hat X_{j,q}(M)\|^2\right], \qquad w_1(q)=\frac{q^2}{3},\; w_2(q)=\frac{(1-q)^2}{3}.$$
  特别地，$(w_1(q_L), w_2(q_L)) = (\frac{1}{75}, \frac{16}{75})$，$(w_1(q_H), w_2(q_H)) = (\frac{16}{75}, \frac{1}{75})$，静态平均权重为 $(\bar w_1, \bar w_2) = (\frac{17}{150}, \frac{17}{150})$。
- **阶段 3 完全锁相八相位临界能量偏斜定理（求解器启动自检必验）**：在二次谐波由基频 100% 确定性锁相决定的八相位信源 $X_1=\sqrt{2c}(\cos\Theta,\sin\Theta), X_2=\sqrt{2}(\cos 2\Theta,\sin 2\Theta)$（$\Theta\in\frac{\pi}{4}\mathbb Z_8$）上，穷举全体 `2,795` 种四码字划分的精确零间隙净收益为：
  $$\Delta D_{\mathrm{locked}}(c) = \frac{\big[16 - (1 + 1/\sqrt{2})\,c\big]_+}{150}, \qquad c_{\mathrm{lock}} = 32 - 16\sqrt{2} \approx 9.372583.$$

### 1.2 三种竞争科学假说（正负结果均具清晰机制判别力）
- **$H_1$（频带近似独立外推）**：原始锁相周期与跨周期打散谐波耦合（`Grid 2`）上均出现大幅正适配收益；
- **$H_2$（跨谐波锁相复用/强能量偏斜吸收）**：独立白化（`Grid 3`）或跨周期打散后出现明显正收益，但**原始未白化真实周期波形上认证全空间四维静态联合码饱和吸收收益（$\bar\Delta_{\mathrm{deploy}} < 0.5\%$）**；
- **$H_3$（真实锁相周期下的有限码率分区冲突幸存）**：未经白化的原始真实波形在未见受试者上仍以 $\ge 0.5\%$ 总能量优势严格击败全局认证四维静态联合码及 $K=5$ 标签补偿基线，且收益随自然能量比 $c = P_1/P_2$ 增大按理论预测单调衰减。

---

## 二、可见信息、码率开销对齐与零间隙全局下界认证

| 方案标识 | 编码端输入 | 编码端知晓真实状态 $q$ | 解码端输入 | 每周期前向码字数（码率） | 角色定位 |
| :--- | :--- | :---: | :--- | :---: | :--- |
| `Static_SplitBand_Fit` | $(X_1, X_2)$ | 否 | $(M, Z, q)$ + `fit` 冻结表 | $2\times 2 = 4$（`2.000 bit`） | 弱分频解释参照（严禁充当唯一对手，`K3`） |
| **`Static_Joint4D_Fit`** | $(X_1, X_2)$ | **否** | $(M, Z, q)$ + `fit` 冻结四维表 | **$4$（`2.000 bit`）** | **主部署基线（全四维联合量化）** |
| **`Static_Joint4D_K5_Fit`** | $(X_1, X_2)$ | **否** | $(M, Z, q)$ + `fit` 冻结五中心表 | **$5$（`2.322 bit`）** | **扣除块状态标签开销（$B_{\mathrm{blk}}\ge 4$）的超额静态补偿基线（`K7`）** |
| `Shuffled_Joint4D_Fit` | $(X_1, X_2, \tilde q \perp q)$ | 仅独立置换标签 $\tilde q$ | $(M, Z, q, \tilde q)$（无解码失配） | $4$（`2.000 bit`） | 硬负对照（理论须满足 $\le$ 静态最优，`K5`） |
| `Adaptive_SplitBand_Fit` | $(X_1, X_2, q)$ | 是 | $(M, Z, q)$ + `fit` 冻结 `(0,2)/(2,0)` | $4$（`2.000 bit`） | 简单分频自适应参照 |
| **`Adaptive_Joint4D_Fit`** | $(X_1, X_2, q)$ | **是** | $(M, Z, q)$ + `fit` 冻结双态四维表 | **$4$（`2.000 bit`）** | **主检验方案（状态感知全四维联合量化）** |
| **`Static_Oracle_Val_CertLB`** | 测试集经验分布先知 | 否（获测试源先知） | 测试集精确条件均值 + $\mathbb R^4$ 全局下界 | $4$（`2.000 bit`） | **诊断先知静态全局下界对手（纯 NumPy 割线抛物面四维分支定界认证）** |
| `Oracle_KnownError_Fit` / `Oracle_Uncompressed` | 含真实误差 $E$ 或无限码率 | 是 | 真实 $S$ 或精确 $X_j$ | `2 bit` / $\infty$ | 物理可恢复能量上界（严格隔离为诊断上界） |

- **连续 $\mathbb R^4$ 四维四中心全局下界证书（零外部求解器信任假设）**：对任意权重 $p_i\ge 0,\sum_i p_i=1$ 与四维加权点 $v_i=(\sqrt{\bar w_1}X_{1i},\sqrt{\bar w_2}X_{2i})\in\mathbb R^4$，由对偶势向量 $\beta\in\mathbb R_+^N$ 及纯 NumPy 四维超盒割线凹抛物面分支定界（Secant-Paraboloid 4D Branch-and-Bound）严格认证连续上界 $B_{\mathrm{UB}}(\beta) \ge \sup_{z\in\mathbb R^4}\sum_{i=1}^N p_i[\beta_i - \|v_i - z\|^2]_+$，给出 100% 确定性全局下界：
  $$C_4^\star = \min_{c_1,\dots,c_4\in\mathbb R^4}\sum_{i=1}^N p_i \min_{1\le k\le 4}\|v_i - c_k\|^2 \;\ge\; \sum_{i=1}^N p_i\beta_i - 4\,B_{\mathrm{UB}}(\beta).$$
  同时对 1-bit（2 中心）补测无分布假设谱上界 $\operatorname{tr}\operatorname{Cov}(\mathbb E[V\mid M]) \le \lambda_{\max}(\operatorname{Cov}(V))$。

---

## 三、数据预处理、天然独立单位与阶段 4 预注册硬门禁（`G1..G8` 对应 `K1..K8`）

1. **物理 $g$ 单位无白化周期提取规则（事前完全固定）**：
   - `MotionSense`（`50 Hz`，单位 $g$）与 `UCI Daphnet #245`（`64 Hz` 踝部三轴，单位 $\mathrm{mg}/1000 \to g$）统一采用重力方向无关的去均值动态加速度模信号 $u(t) = \sqrt{a_x(t)^2+a_y(t)^2+a_z(t)^2} - \bar u_{\mathrm{seg}}$；
   - 在每条连续试验段内由无偏自相关在人体步态频带（`[0.44s, 1.60s]`，即 `50 Hz` 下 `[22, 80]` 采样、`64 Hz` 下 `[29, 102]` 采样）取主峰周期 $L = \tau^\star$（若静止/冻结段自相关峰 $<0.30$，采用 `dev_fit` 中位步态周期 $L_{\mathrm{fallback}}$，不丢弃任何 OOD 段），切分**不重叠连续周期块** $u_i[0..L-1]$；
   - 计算精确物理均方根功率谐波向量 $X_{ji} = \frac{\sqrt{2}}{L}\sum_{t=0}^{L-1} u_i[t](\cos\frac{2\pi j t}{L}, \sin\frac{2\pi j t}{L}) \in \mathbb R^2$（$j=1,2$），完整保留原始能量比 $c_i = \|X_{1i}\|^2 / \|X_{2i}\|^2$ 与跨谐波相位关系。
2. **主指标（独立受试者等权归一化失真净收益）**：
   对每位独立受试者 $u$ 的全部正常周期运动块（`wlk, jog, ups, dws`），计算
   $$\Delta_{u,\mathrm{deploy}} = \frac{D_{u,\mathrm{static,joint}}^{\mathrm{fit}} - D_{u,\mathrm{adaptive,joint}}^{\mathrm{fit}}}{P_{1u} + P_{2u}}, \qquad \bar\Delta_{\mathrm{deploy}} = \frac{1}{N_{\mathrm{subj}}}\sum_{u=1}^{N_{\mathrm{subj}}}\Delta_{u,\mathrm{deploy}}.$$
3. **八项预注册硬门禁（`G1..G8` 全部通过方可申请阶段 5 解封 `motionsense_confirm_holdout.json` 的 8 名封存受试者）**：
   - **`G1`（独立性与样本量前置门禁）**：跨划分受试者与文件 SHA-256 交集严格为 `0`，`dev_val` 独立受试者数 $= 10$（`confirm_holdout` $= 8$），且每位受试者正常周期运动块数 $\ge 20$；
   - **`G2`（周期谐波信号有效性前置门禁）**：正常周期运动下受试者中位自相关主峰 $\ge 0.30$ 且前两阶谐波占周期动态方差中位比例 $\ge 0.20$（若 `G1` 或 `G2` 未过，`evaluate_prerequisite_gates_r14` 自动熔断为探索性诊断，闭环 `R13-F01`）；
   - **`G3`（`K1/K3` 实际意义门槛与受试者簇置信下界）**：相对全四维静态联合量化 `Static_Joint4D_Fit` 的受试者等权均值 $\bar\Delta_{\mathrm{deploy}} \ge 0.005$（两谐波总能量的 `0.5%`），且 `B = 10,000` 受试者簇 Bootstrap 单侧 `97.5%` 置信下界（$\alpha = 0.025$）严格 `> 0.0`；
   - **`G4`（可执行因果盲性与预算/等熵守恒断言）**：`run_causal_and_budget_assertions_r14` 实时执行未来相位/误差反事实篡改零泄漏测试与有理数矩/等熵测试为 `True`（闭环 `R13-F02`）；
   - **`G5`（`K4` 连续 $\mathbb R^4$ 全局下界认证）**：`dev_fit` 静态四中心认证间隙 $\mathrm{gap}_{\mathrm{fit,norm}} \le 0.002$，扣除该间隙后 $\bar\Delta_{\mathrm{deploy}} - \mathrm{gap}_{\mathrm{fit,norm}} \ge 0.005$，且相对测试集先知全局下界 `Static_Oracle_Val_CertLB` 的汇总认证净收益 $\Delta_{\mathrm{pool,cert}} > 0.0$；
   - **`G6`（`K5/K6` 精确受试者符号翻转显著性与 Shuffled 硬负对照）**：全体 $2^{10}=1,024$ 精确单侧受试者配对符号翻转检验 $p < 0.025$，且独立置换负对照 `Shuffled_Joint4D_Fit` 相对静态联合码的超额收益 $\le +0.0005$；
   - **`G7`（`K7` 扣除块状态标签开销净正收益）**：4 中心自适应联合码严格击败赋予额外码字补偿的 **5 中心全四维静态联合码** `Static_Joint4D_K5_Fit`（$\bar\Delta_{\mathrm{vs\_K5}} > 0.0$）；
   - **`G8`（`K8` 状态估计误差与第二种零均值等方差整数抖动族稳健性）**：在 $\zeta = 10\%$ 状态误判率及整数抖动对 $(E_C, E_D)$（$\mathbb E[E]=0,\operatorname{Var}(E)=2$）下，受试者等权净收益均严格 `> 0.0`。
4. **八格机制判别矩阵（`Grid 1..8` 无论晋级或熔断均完整输出）**：覆盖原始锁相周期、跨周期谐波重配（`H2` 检验）、独立白化（`K2` 检验）、预固定四档能量比分层（$c<4, [4,10), [10,20), \ge 20$）、整数抖动对 $(E_C,E_D)$、状态误判曲线 $\zeta\in\{0,0.1,0.25,0.5\}$、四类动作与静止 `{sit,std}` OOD，以及 **`UCI Daphnet #245` 五名帕金森患者零样本跨数据集踝部步态（`annot=1`）与病理步态冻结（`annot=2`）OOD 压力测试**。
