# 第五轮（第二周期首轮）阶段 4 预注册实验协议（`EXP-R5-01` & `EXP-R5-02`）

- **协议锁定时间**：`2026-12-28 04:36 (+08:00)`（在运行任何第五轮阶段 4 实验脚本之前写入磁盘锁定）
- **授权依据**：`rounds/round5/reviews/R5_adversarial_review.md` 第九节（正式放行候选 `#2` $\to$ `EXP-R5-01`）与第十节（限额放行候选 `#5` $\to$ `EXP-R5-02`）；其余四项候选（`#1, #3, #4, #6`）已在阶段 3 盲审中由精确解析与枚举淘汰归档。
- **第四轮法医整改继承铁律（零偏差承诺）**：
  1. **物理封存红线（P0）**：阶段 4 所有脚本在 `--split dev` 下仅允许加载 `svhn_full_dev.json` 与 `cifar100_purged_dev.json`（及与测试集零交集清洗后的 `cifar100_purged_arrays.npz` 训练骨干池），物理零读取 `svhn_full_confirm_holdout.json`（预锚定 SHA-256 `a0da348d6c35616b62230b2c1f2e5acf445c8757d95ee495c9cec71798520d09`）与 `cifar100_purged_confirm_holdout.json`（预锚定 SHA-256 `ad5bf0efbf4d7b1a58d4e5e31380983fc215e9dd81879e40923589390c354daa`）。
  2. **防 `-O` 绕过门禁**：所有 `--split confirm_holdout` 入口必须使用显式 `if not (...): raise RuntimeError(...)`（严禁仅依赖可被 `-O` 剥离的 `assert`）在加载清单前强制校验 `--expected-frozen-sha256`、`--expected-git-commit`、`--expected-holdout-manifest-sha256` 及锁定文件 `git status --porcelain == ""`。
  3. **统计重抽样次数与哈希全绑定统一**：本协议中两项实验的全部配对 Bootstrap 置信区间**统一采用 `B = 10,000` 次重抽样**（PCG64 固定种子 `2026122805`），消除第四轮不同辅助指标混用 `5,000/4,000` 次的现象；`summary_dev.json` 实时写入脚本、`common_stats.py`、开发集清单、`R5_split_verification_report.json`、冻结参数包与逐源 CSV 的完整 SHA-256。
  4. **家族多重检验控制**：第五轮阶段 4 共 2 项主假设（`M = 2`：`EXP-R5-01` 主效应 $\Delta_2$ 与 `EXP-R5-02` 主效应 $\Delta_5$），采用精确大整数格点/配对双侧符号翻转检验与 `M = 2` Holm–Bonferroni 家族校正。

---

## 实验一：`EXP-R5-01` — 接收端私有候选混淆结构下，等总比特 `1+2 = 3 bit` 主动查询对决精确子集动态规划 `3-bit` 八箱单向编码

1. **数据集与天然独立源单位**：
   - `SVHN Full Numbers`（`datasets/manifests/svhn_full_dev.json`，`N = 5,292` 张未裁剪真实街景多位数门牌原始照片，`1 行 CSV = 1 张门牌原图`）。
   - 十六状态语义目标：按左至右真实框顺序取最右侧两个数字 $(d_{-2}, d_{-1})$，定义 $A = d_{-2} \bmod 4,\ B = d_{-1} \bmod 4,\ X = 4A + B \in \{0,\dots,15\}$。
2. **可见信息、自然退化视图与感知前端（协议与代码 100% 一致）**：
   - 发送端观察真实语义状态 $X_i = (A_i, B_i)$（严格遵循盲审第 9.3 节“第一阶段令发送端知道语义真值以纯粹隔离通信机制”）。
   - 接收端私有退化视图 $O_{r,i}$：对每张原图门牌包络框向外均匀扩边 `18%` 并缩放到 `32×64` RGB 图像（不向模型输入任何框坐标或数字分割位置）：
     - **主预注册体制（`Primary_HalfPlaque_Occlusion`）**：完全独立于类别标签，按 `SHA256(source_id)` 首字节奇偶确定性地对左半幅（`x in [0, 32)`）或右半幅（`x in [32, 64)`）施加块均值灰度遮挡（加上全图轻微 `16×32` 双线性退化采样回 `32×64`），模拟路侧遮挡物随机挡住门牌一侧、而发送端在无反馈时不知道哪一侧被挡；
     - **机制对照体制（`Control_Isotropic_LowRes`）**：无单侧遮挡，整幅 `32×64` 门牌统一退化至 `6×12` 超低分辨率双线性插值回 `32×64`（检验无方向性混淆不对称时主动查询优势是否按理论预测消失）。
   - 接收端冻结感知架构与严格折内训练/校准：
     - 采用分层 5 折交叉验证（按 16 状态分层，固定种子 `20261228`）；
     - 每个外层训练折（约 `4,233` 张原图）按 `80% : 20%` 分层切分为 `fit_sub`（约 `3,386` 张）与 `cal_sub`（约 `847` 张）；
     - 在 `fit_sub` 上训练同一个 3 层卷积网络 `Plaque16CNN`（通道 `32 -> 64 -> 128`，BatchNorm + ReLU + 2×2 MaxPool + 自适应 `2×4` 空间池化 + `128` 维全连接输出 16 类对数几率，AdamW `lr=1.5e-3, weight_decay=1e-4, epochs=18, batch_size=128`）；
     - 在 `cal_sub` 上通过最小化交叉熵拟合单一标量校准温度 $T > 0$；同时用 `fit_sub` 内部 4 折 + 各自温度校准生成整个外层训练折的折外校准后验 $\pi_{\mathrm{tr}}(x)$，用于拟合单向分箱与离散聚类编码器（零测试集泄漏）。
3. **内置理论基准与严格等总比特（`3 bit`）对比阶梯**：
   - **内置玩具理论枚举自检**：启动时精确枚举 `512` 个有向随机函数与 `48` 个排列及 `65,535` 个非空消息箱，断言验证 `Fixed3_RowPair (A, B mod 2)` 在随机函数型错误率精确等于 `6.250000%`、排列型 `0.000000%`，`Query1+2` 在 $\epsilon=0$ 下精确等于 `0.000000%`。
   - **单向 `0 + 3 = 3 bit` 基线族**：
     1. **`Fixed3_ExactDP_Posterior`（核心致命基线，零近似）**：在每个外折训练集校准后验上用 $O(3^{16})$ 子集动态规划精确求解全局最优八箱划分 $\mathcal P_g^\star = \{B_1,\dots,B_8\}$，接收端按 $\arg\max_{x\in B_m} \pi_i(x)$ 理性贝叶斯解码；
     2. **`Fixed3_ExactDP_Discrete64_TrainFrozen`**：在外折训练集上对 16 维后验拟合 `K=64` K-Means 离散接收状态 $r$，用训练经验频数 $N_{\mathrm{tr}}(r,x)$ 精确子集 DP 求解八箱并冻结评估；
     3. **`Fixed3_ExactDP_Discrete64_TestOracle`（事后作弊压力上界，仅作反方诊断）**：允许单向编码直接在当前评估集经验频数 $N_{\mathrm{eval}}(r,x)$ 上事后做精确八箱子集 DP；
     4. **三种代数结构固定 `3 bit` 码**：`(A, B mod 2)`、`(A mod 2, B)`、`((A+B) mod 4, A mod 2)`。
   - **交互式 `1 + 2 = 3 bit` 协议族**：
     1. **`Query1_2_Axis_AB`（零训练主方案）**：接收端比较 $V_A(i)=\sum_a \max_b \pi_i(a,b)$ 与 $V_B(i)=\sum_b \max_a \pi_i(a,b)$，发 `1 bit` $J_i^\star = \mathbf{1}\{V_B(i)>V_A(i)\}$，发送端回 `2 bit` 对应维真值，接收端按完整混合似然贝叶斯解码；
     2. **`Query1_2_LearnedTwo4Bins`**：外折训练集交替优化两套四箱编码 $(\mathcal P_0^{(4)}, \mathcal P_1^{(4)})$，接收端发 `1 bit` 选择期望正确率更高的一套；
     3. **`Query1_2_PermutedJ`（私有信息消融负对照）**：跨样本随机置换 $J_i^\star$；
     4. **反馈误码鲁棒性扫描**：反向 `1 bit` 经 BSC($\epsilon$)，$\epsilon \in \{0.00, 0.01, 0.02, 0.05, 0.0833, 0.10\}$，接收端使用已知 $\epsilon$ 的精确贝叶斯混合似然解码。
4. **主指标与预注册生死红线（全部满足方可申请阶段 5 留出集确认）**：
   - 主指标：$\Delta_2 = P_e(\mathrm{Fixed3\_ExactDP\_Posterior}) - P_e(\mathrm{Query1\_2\_Axis\_AB})$（单位 pp，正值表示主动查询降低错误率）。
   - **晋级红线**：① $\Delta_2 \ge 2.00\text{ pp}$ 且 `10,000` 次配对 Bootstrap `95% CI` 下界 `> 0.00 pp`（且 `M=2` Holm 校正双侧 $p < 0.05$）；② 同时严格击败 `Fixed3_ExactDP_Discrete64_TrainFrozen` 及全部三种代数 `3 bit` 基线；③ `Query1_2_PermutedJ` 至少损失 `80%` 的 $\Delta_2$ 收益；④ 反馈误码率 $\epsilon = 0.01$ 时净收益 `95% CI` 下界仍 `> 0.00 pp`。违反任一条立即在 `dev` 上淘汰，保持留出集封存。

---

## 实验二：`EXP-R5-02` — 同均值时延相关性下“共享前缀 vs 投机分支 vs 全类别掩码”真实硬件截止期前沿与调度验证

1. **数据集、骨干隔离与天然独立源单位**：
   - `CIFAR-100 Purged`（已剔除全部精确重复与 `8×8` 余弦 $\ge 0.992$ 近重复样本）：
     - 先在零交集清洗后的 `clean_train_backbone_pool`（`49,986` 张训练图）上一次性训练并冻结单一分层多出口/粗类专家网络 `FrozenHierSpecNet`（含快速视觉茎干 `Stem` + 3 层共享残差干路 `SharedStage 1..3` + 各深度全 100 类平坦出口 `Flat100Head_d` + 20 个粗超类条件专家精修块 `CoarseSpecBlock_0..19`）；
     - 阶段 4 评测严格在 `cifar100_purged_dev.json`（`N = 4,787` 张独立自然图像，`1 行 CSV = 1 张自然图像`）上按 5 折交叉验证执行（外折训练份用于校准温度、测量硬件墙钟分位数并锁定两块截止期 $T_{\mathrm{deadline}}$ 与策略映射，外折测试份评估含超时违约的真实准确率）。
   - 通信任务：接收端初始仅见 `16×16` 退化预览图 $O_{r,i}$；发送端发送固定 `5 bit` 真实粗超类 $C_i \in \{0,\dots,19\}$（早到则在第一计算块末到达，晚到则在第二计算块末到达，末端仅允许 $O(1)$ 已算候选筛选/粗类掩码过滤，严禁截止期后补跑任何卷积层！）。
2. **两阶段自杀式验证流程（严格执行盲审第十节）**：
   - **第一阶段（真实单卡 A800 `batch_size=1` 墙钟收益前沿测量）**：
     - 在单张空闲 A800 GPU 上，以 `batch_size=1`、`torch.cuda.synchronize()` 精确测量各原子模块与完整候选策略 $k \in \mathcal A$ 的单样本真实墙钟耗时：
       - `Shared_Depth_1/2/3 + Late_Mask_or_Early_Spec1`（不同共享前缀深度）；
       - `Spec_TopK_Branches`（$K \in \{1, 2, 3, 4\}$ 个最高视觉粗类后验专家分支提前展开，含顺序执行与单卡并行张量批处理 `Batched_Spec_TopK` 两种实现！）；
       - `Hybrid_Shared1_SpecTop2/3`（半共享前缀 + 多分支投机）；
       - **`Flat100_FullDepth + Coarse5Bit_Mask`（最致命零投机基线：把全部两块算力投入最深全 100 类共享网络，无论粗类 `5 bit` 早到还是晚到都在末端直接掩码滤除其余 95 类！）**。
     - 在外折校准集上将单计算块时长 $T_{\mathrm{block}}$ 锁定为“第一阶段共享计算 + 第二阶段单专家精修”的 `P95` 完结时间（总截止期 $T_{\mathrm{deadline}} = 2 T_{\mathrm{block}} + T_{\mathrm{select}}$，逾期直接判错！），并同步测试 `0.90 T_deadline`、`1.00 T_deadline`、`1.10 T_deadline` 三个相邻截止期。
     - 计算真实硬件效用前沿自适应空间：
       $$\Delta_5^{\mathrm{frontier}} = \frac{1}{2} V(0.9) + \frac{1}{2} V(0.1) - V(0.5), \qquad V(h) = \max_{k\in\mathcal A}\bigl[h A_k^E + (1-h) A_k^L\bigr].$$
   - **第二阶段（三类等均值马尔可夫时延信道与视觉置信度自适应对决）**：
     - 在持续型（`0.9/0.1`）、独立型（`0.5/0.5`）、交替型（`0.1/0.9`）三条等平稳早到率（`0.5`）、等均值时延（`1.5` 块）信道上，配对比较全部 7 种策略（永远共享、永远投机、最优固定混合/全类掩码、**仅据当前图像视觉粗类熵自适应但忽略历史时延的致命基线 `Visual_Conf_Only`**、联合视觉置信度与历史早到概率 $h_t$ 的 `History_Plus_Visual`、打乱历史时延负对照 `Shuffled_History`、反用信道转移规律 `Wrong_Channel_Transition`）。
3. **主指标与预注册生死红线**：
   - 主指标：$\Delta_5 = A(\mathrm{History\_Plus\_Visual}) - \max\bigl(A(\mathrm{Best\_Fixed\_or\_Flat100}), A(\mathrm{Visual\_Conf\_Only})\bigr)$（持续型与交替型等权合并含违约准确率差，单位 pp）。
   - **晋级红线**：① 第一阶段真实硬件前沿 $\Delta_5^{\mathrm{frontier}} \ge 1.00\text{ pp}$ 且早到最优动作与晚到最优动作不相交；② 第二阶段主效应 $\Delta_5 \ge 1.50\text{ pp}$ 且 `10,000` 次配对 Bootstrap `95% CI` 下界 `> 0.00 pp`（且 `M=2` Holm 校正 $p < 0.05$）；③ 独立时延（`0.5/0.5`）下历史额外收益 $|\Delta_{5,\mathrm{iid}}| \le 0.50\text{ pp}$；④ 历史置换损失 `>= 80%` 收益，且 `{0.9, 1.0, 1.1} T_deadline` 中至少两个相邻截止期保持正收益。违反任一条立即在 `dev` 上诚实淘汰，保持留出集封存。
