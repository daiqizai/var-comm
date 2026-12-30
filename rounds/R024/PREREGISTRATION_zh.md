# `R024` 预注册实验方案（实例 `B`｜生成先验与关键事实保护 · 专项第 5 轮暨 `R021–R024` 四轮导师比较里程碑）

- **轮次与专项定位**：`R024`（实例 B“生成先验与关键事实保护”连续深耕第 5 轮；随本轮同步交付第六份四轮导师比较专报 `rounds/R024/ADVISOR_COMPARISON_R021_R024_zh.md`）
- **任务标识与唯一分支**：`autonomous-semcom-labnew-20261227` ｜ 工作树 `var-comm-autonomous-semcom-labnew` ｜ 唯一分支 `feat/autonomous-semcom-labnew`
- **预注册锁定状态**：在阶段三隔离洁净室反方盲审（`agy-codex --read-only --effort xhigh`，会话 `01a2c64c-6386-7b02-a609-7a5962360c5d`）全部致命基线、混杂修正与期望并列块风险准则接入后、两场实验首次读取各自评估集（`DS-057 dev_eval` 与 `DS-058 dev_eval`）前一次性冻结。

---

## 一、会改变去留的核心科学问题与竞争解释

`R023` 在 `DS-057` 整牌流水线上发现了“接收端零额外线比特联合 `MBR` 后验锐化在 `B=24 C1` 将隔离盲评整牌 `EM` 从 `13.60%` 拉升至 `22.60%`（$W_{\mathrm{correct}}^{\mathrm{plate}}$ `44.19% -> 74.09%`）”的强表观效应，同时四轮实证均停留在 `SVHN` 街景门牌分布内。阶段三 `--effort xhigh` 反方盲审直指两处会改变研究路线去留的根本疑问：

### 1.1 问题一（`R024-EXP1`：整牌零线比特后验锐化的决策可读性与信息恢复之辨、双因子归因与错串固化风险边界）
- **核心问题**：`R023-EXP1` 的 `+9.00 pp` 整牌像素增益究竟是恢复了额外事实信息（$U = P(R=T\mid D\neq T)$ 提升），还是纯粹把接收机已解对的离散决策排印得更易读（$W_c = P(R=D\mid D=T)$ 提升，同时在 $D\neq T$ 的约 `70%` `C1` 样本上大幅推高错串逼真复制率 $W_w = P(R=D\mid D\neq T)$）？该收益源于消除串长网格叠加、消除跨模板笔画重影、解除双占用率平方衰减（$P(L>j)^2$），还是源于联合综合征 `MBR` 替换了逐槽位边缘众数（`A-J` vs `A-M`）？零可训练渲染参数的直接解析模板排版基线（`A-P`）与无参通信–OCR 一致性乘积打分（`S_copy`）能否直接追平神经字形画布与参数化双源融合？
- **竞争解释**：
  1. **解释 A1（纯排版可读性与零参数模板拷贝充分性）**：`99%+` 增益来自 $W_c$ 而非 $U$，且直接用接收端解出的 $D_{\mathrm{MBR}}$ 解析叠加标准字形模板与粗背景色（零神经渲染参数 `A-P`）即可追平 `702,243` 参数神经字形画布；
  2. **解释 A2（边缘锐化 vs 联合综合征替换与占用率衰减）**：硬化收益可能仅由逐位边缘众数硬化（`A-M`）或解除软槽位双占用率平方衰减（`A-OccFix`）解释，无需联合综合征一致性（`A-J`），或主要由数字硬化（$\phi_G$）而非串长网格对齐（`A1-GridAlign`）驱动；
  3. **解释 A3（错串固化陷阱与确定性破平之外的双源选择性保护）**：无条件硬化（无论推理期硬化或端到端硬化训练 `T_HardMBR`）在提升 $W_c$ 的同时显著推高错串复制率 $H_{\mathrm{copy}} = P(R=D, D\neq T)$，使纯图像 OCR 打分器 `S_plate_ocr` 被锋利错字欺骗；而参数化双源融合 `S_plate_joint` 必须正面迎战**零超参乘积刺客 $S_{\mathrm{copy}} = P_{\mathrm{rx}}(D_{\mathrm{MBR}})\cdot P_{\mathrm{OCR}}(D_{\mathrm{MBR}}\mid \hat{X})$** 及**相同解码串 $D_{\mathrm{MBR}}$ 组内 OCR 置换负控制**！

### 1.2 问题二（`R024-EXP2`：跨物理采集源真实扫描零售票据金额 `DS-058` 上的圆整价格先验冲突、配分归一化先验退火与格式捷径审计）
- **核心问题**：离开 `SVHN` 街景门牌，在本地历史台账 `DS-001..DS-057` **零使用记录**的外部公开 `CC-BY-4.0` 真实物理扫描零售收据集 **`ICDAR2019-SROIE`**（按独立商家与物理收据连通分量严格隔离切分）上，零售分币天然圆整尾数结构（如 `.00 / .50` 高频定价 vs 含税/折扣非圆整尾数）是否会在低码率整串无线传输（`B=24 C3 [16+8]`）下把无先验原本可读对的非圆整金额系统性改写成同前缀圆整金额？这种冲突能否被**含显式串长配分函数 $-\log Z_L(\beta)$ 的开发集单标量先验温度退火 $F_\beta(s; Y)$** 直接化解？所观察到的跨分布保护与选择性风险收益在剥离小数点/宽高比格式线索（全擦除归一化图像 `Scrubbed`）与每张物理收据单金额去重后是否依然成立？

---

## 二、近两年文献增量更新与最强可比基线对位

在 `R020–R023` 已全文核对文献基础上，本轮新增全文核对 4 篇 2026 年语义通信与视觉文本渲染代表作：
1. **生成式语义 HARQ 潜空间重传与软质量触发**（Han, Hu & Schotten, *Generative Semantic HARQ: Latent-Space Text Retransmission and Combining*, `arXiv:2603.15068v1`，2026-03，https://arxiv.org/abs/2603.15068 ，预印本全文核对）：对比 6 种语义不确定性/自洽触发器与软合并，但依赖多轮反馈重传且未涉及无反馈固定帧长下生成像素错串固化 $W_w$ 与三读出器解耦 `AURC`。
2. **语义通信协议控制与元数据开销损益平衡点**（Lin, Li & Aijaz, *The Price of Meaning: Quantifying Semantic Communication Overheads in Practice*, `arXiv:2607.26764v1`，2026-07，https://arxiv.org/abs/2607.26764 ，预印本全文核对）：严格证明短包场景下额外元数据/反馈极易吞噬语义压缩净收益——直接支撑本轮严守**零额外前向控制头、零反馈重传**的 `24` 维固定物理帧约束。
3. **扩散变换器引导项缓存导致的静默文本改写（Silent Text Rewriting）**（Zhou et al., *Text Lives in the Guidance: Preventing Silent Text Rewriting in Cached Diffusion Transformers*, `arXiv:2611.25382v2`，2026-11，https://arxiv.org/abs/2611.25382 ，预印本全文核对）：发现特征缓存维持整体图像感知分不变却静默改写图中文字，根源在引导项外推误差；本轮将其推广到**带噪无线语义接收端：当消息层后验弥散或解码错误时，高引导/硬化字形画布同样制造高感知质量的静默数字改写（$H_{\mathrm{copy}}$）**。
4. **视觉语言模型的像素可读性税（The Pixel Tax）**（Che et al., *The Pixel Tax for Vision-Language Models*, `arXiv:2612.35654v1`，2026-12，https://arxiv.org/abs/2612.35654 ，预印本全文核对）：引入心理物理学可读尺寸曲线证明固定分辨率像素编码存在显著跨分布认识论可读性税，印证了本轮同时在 `DS-057` 街景门牌与 `DS-058` 热敏打印零售票据上独立测量像素可读性与双源风险控制的必要性。

---

## 三、数据治理、外部公开数据源法医排查与防火墙铁律

1. **外部公开多数字数据集四源法医排查（详见 `DATA_SPLITS_zh.md`）**：
   - `nliaudat/digit-meter-dataset`（Hugging Face）：官方数据卡明确声明 `"Licence: Not established. No reuse rights are granted"` → **因许可未确立直接剔除**；
   - `nrc-cnrc/NRC-GAMMA`（加拿大国家研究委员会，`CC-BY-4.0`）：核查官方 `README` 确认为单台燃气表（物理设备数 $n=1$）单日拍摄的模拟指针盘而非多数字串 → **因独立信源数 $n=1$ 且属指针盘剔除**；
   - `Zenodo 24287729`（诺维萨德大学 *Meter Digit Image Dataset*，`DOI: 10.5281/zenodo.24287729`，`CC-BY-4.0`）：已下载并通过官方 `MD5 = 4e59580b5df1ffcc70ed0fc5d9ac25c1` 与 `SHA-256` 校验，解包审计 `22,286` 张 `{digit}_{pos}_{frame}.png` 及配套论文（Nikić et al., *Future Internet* 2024）确认为**单台步进电脉冲驱动物理计数器（物理设备数 $n=1$）的连续递增帧序列** → **如实建档说明单设备局限，不作为多独立物理源主确认基准**；
   - **`DS-058` 选定源：`ICDAR2019-SROIE`（`jsdnrs/ICDAR2019-SROIE`，源自 ICDAR 2019 Robust Reading Challenge，明确 `CC-BY-4.0` 许可及法律 `NOTICE`，在历史 `DS-001..DS-057` 中零使用记录）**：共 `987` 张真实扫描零售收据原图。按 `(receipt_key, receipt_sha256, receipt_dhash <= 10, normalized_company_merchant)` 构造传递闭包连通分量（**商家+物理收据双重整群隔离**，确保同一连锁商家模板绝不跨分集泄漏！），提取十进制两位小数金额框 `([1-9]\d{0,2})\.(\d{2})`（去小数点后无前导零纯数字串长度 $L \in \{3, 4\}$，覆盖 `1.00 .. 99.99`，与 `DS-057` 共享子词表支持域），**每张物理收据内相同归一化数字串严格去重仅留 1 个确定性代表**（并附每张物理收据锁死随机单金额的辅助敏感性分析），切分为 `dev_train`、`dev_cal`、`dev_eval` 与 **`0o400` 物理密封 `holdout_locked.npz`**！
2. **双留出集物理密封与 Phase-A 校准锁铁律**：
   - `DS-057 holdout_locked.npz`（`1,000` 牌）与 `DS-058 holdout_locked.npz` 全程保持 `0o400` 密封；
   - 两场实验均在代码中强制执行 **Phase A 仅读取 `dev_train + dev_cal` 完成五折交叉拟合、功效审计（`Gate P1`）与超参锁定并落盘 `dev_cal_selection_lock.json`，Phase B 才首次读取 `dev_eval` 及隔离盲评器**！

---

## 四、共享统计规范：无序偏并列块期望 `AURC_[0.4, 1.0]`、整群自助法与多重检验控制

1. **零数据顺序泄漏的期望并列块部分风险面积（Proposition 3，彻底根除并列破平偏差）**：
   - 令像素事实错误指示量 $e_i = \mathbf{1}\{R(\hat{X}_i) \neq T_i\}$（任何空串、非法长度或不可读输出在全覆盖率下均严格计为 $e_i = 1$）。按接受置信度降序分组后，对任意大小为 $m$、含 $b$ 个错误的严格相等分数并列块（前方已有 $n$ 个更高分样本含 $a$ 个错误），再接受其中 $j \in \{1,\dots,m\}$ 个样本的期望前缀风险定义为均匀随机破平的精确解析期望：
     $$\mathbb{E}[r_{n+j}] = \frac{a + j b / m}{n + j}$$
   - 在 $c \in [0.4, 1.0]$ 的 `61` 个等距覆盖率格点（$k(c) = \mathrm{clip}(\mathrm{round}(c N), 1, N)$）上用复合梯形法则计算归一化 $\mathrm{AURC}_{[0.4, 1.0]} = \frac{1}{0.6}\int_{0.4}^{1.0} \mathbb{E}[r(c)]\,dc$、各自输出集真值最优下界 $\mathrm{AURC}^*_{[0.4, 1.0]}$ 及超额风险 $\mathrm{eAURC}_{[0.4, 1.0]} = \mathrm{AURC}_{[0.4, 1.0]} - \mathrm{AURC}^*_{[0.4, 1.0]}$（已由 `r024_theory_and_tieblock_certificate.json` 验证对任意样本重排与任意严格单调递增变换漂移严格为 `0.0`）。
2. **整群自助法（`20,000` 次重抽样）与 Holm 多重比较校正**：
   - `EXP1` 以独立物理门牌 `plate_id` 为整群抽样单位，`EXP2` 以独立商家-收据连通簇 `merchant_cluster_id`（及收据均衡权重对照）为整群抽样单位，统一执行 **`20,000` 次**配对整群自助法（每次自助抽样内部完整重排并重算期望并列块 `AURC`！）。
   - 预注册主确认假设族（`EXP1`: `H1a, H1b, H1c`；`EXP2`: `H2a, H2b, H2c`，全轮共 `6` 项主假设）统一施加 **Holm 逐步递减族错误率控制（$\alpha_{\mathrm{FWER}} = 0.05$）**，并按阶段三规范区分三态结论：**`PASS`（Holm 校正后置信界跨越预注册实用门槛）**、**`FAIL / FALSIFIED`（反向或等价区间确立）**、**`INCONCLUSIVE`（功效不足或置信区间横跨实质分歧）**。

---

## 五、`R024-EXP1` 实验设计（整牌零线比特后验锐化机制拆解、`3×3` 训测矩阵与整牌三读出器选择性风险）

- **冻结前端与工作点**：100% 只读复用 `R022` `dev_cal_selection_lock.json`（零通信前端重校准），主工作点为 **`B=24` · `C3 (16+8)` · `C1_Fading_BurstErasure`**（伴随 `B=24 C0_AWGN` 与 `B=16 W4b [8+8] C1` 一致性核查）。
- **实验模块 A（冻结软训练字形渲染器 `T_Soft` 上的双 `2×2` Shapley 归因与物理机制证伪控制）**：
  1. **零串长泄漏占用率解耦（消除双占用率平方与填充位泄密）**：记软槽位存在概率 $\mathrm{occ}_j = \sum_{d=0}^9 M_{\mathrm{rx}}[j, d]$，条件数字分布 $\tilde{M}_{\mathrm{cond}}[j, d] = M_{\mathrm{rx}}[j, d] / \max(\mathrm{occ}_j, 10^{-8})$。单独硬化数字（`Y_01 = SoftLen × HardDig`）时保持 $q_{\mathrm{len}}$ 与 $M[:, j, 10] = 1-\mathrm{occ}_j$ 完全不变，4 个槽位全部按边缘众数补齐规则填入 $\mathrm{occ}_j \cdot \mathbf{e}_{\hat{d}_j}$（并以均匀 $1/10$ 槽外补齐做敏感性核对）；单独硬化串长（`Y_10 = HardLen × SoftDig`）时置 $q_{\mathrm{len}} = \mathbf{e}_{\hat{L}}$，活跃槽位 $j<\hat{L}$ 填入条件软分布 $\tilde{M}_{\mathrm{cond}}[j, 0..9]$；联合硬化（`Y_11`）同时硬化两者。
  2. **双 `2×2` 因子表（`Factorial_M` 逐位边缘众数 `A-M` vs `Factorial_J` 联合综合征 `DEC_JOINT_MBR` `A-J`）**：完整报告四格均值、交互项 $I$、Shapley 归因 $\phi_L = L + \frac{1}{2}I$、$\phi_G = G + \frac{1}{2}I$ 及完整 **5 态配对转移矩阵**（`Gate A0`）。
  3. **四项专项机制控制**：① `A-OccFix`（保持软串长与软数字，仅消除槽位窗口与边缘质量的重复占用率相乘）；② `A-T`（`dev_cal` 选定的常值温度边缘锐化）；③ `A1-GridAlign` vs `A1-DispCtrl`（对齐 $L\in\{2,3,4\}$ 对应槽位中心 vs 等幅非对齐位移对照）；④ `A2-NearGeom` vs `A2-FarGeom`（在 `C1` 活跃槽位保持首猜数字、首猜概率与槽位熵严格不变，仅将非首猜概率置换至几何最近 vs 最远解析字形模板）。
- **实验模块 B（逐整数零参数差 $\Delta\text{params}\equiv 0$［`702,243` 参数］的 `3×3` 训测矩阵 + 零参数排版刺客 `A-P` 与无字形控制 `A-N`）**：
  - 在 `dev_train` 上以相同种子计划、批次与 `Teacher_A` 辅助损失训练 3 个字形画布渲染器：`T_Soft`（软后验输入）、`T_HardMBR`（离散 `MBR` 输入）、`T_AdaptTemp`（`dev_cal` 锁定的槽位熵自适应温度锐化与不确定槽位对比度阻尼输入），以及同参数无字形空间广播 `B1_TA_SpatialNoGlyph`（推理硬化即 `A-N`）；同台对决**零渲染器参数直接模板排版基线 `A-P`**（直接将 $D_{\mathrm{MBR}}$ 解析字形模板叠加于 `z_den_24` 回归的粗背景/墨迹色上，`0` 卷积渲染参数！）。
- **实验模块 C（固定渲染像素上整牌三读出器选择性风险与相同解码串置换检验）**：
  - 三路读出器严格职责隔离：① `CommFrontend` 仅输出通信离散分布与 `z_den`；② `WholePlate_OCR_Scorer`（`DilatedWholePlateTeacherB`，仅在 `dev_train` 训练并在 `dev_cal` 校准整串温度，**零参与上述全部 `TA` 渲染器训练**）输出渲染图像整串视觉概率 $P_{\mathrm{OCR}}(s\mid \hat{X})$；③ `IsolatedSepPyramidWholePlateReader`（`0o400` 子进程盲评判卷器，Phase A 零调用）唯一判定整牌像素事实错误 $e_i = \mathbf{1}\{R(\hat{X}_i)\neq T_i\}$。
  - 在同一批固定像素上对比 9 种打分：`S_random`、`S_marg_prod`、`S_plate_disc = P_rx(D_MBR | Y)`、`S_plate_margin`、`S_plate_ocr = max_s P_OCR(s | X)`、`S_agree`、**无参乘积刺客 `S_copy = P_rx(D_MBR) * P_OCR(D_MBR | X)`**、`dev_cal` 锁定对数线性融合 `S_plate_joint`、`S_plate_disc_cubed_NegCtrl`（验证 `|ΔAURC| == 0.0`），并执行**相同解码串 $D_{\mathrm{MBR}}$ 组内 `S_plate_ocr` 随机置换检验**！
- **预注册确认门（Holm 校正族 $\alpha_{\mathrm{FWER}}=0.05$）**：
  - **`H1a_R024`（联合综合征决策硬化超越边缘众数硬化与无字形硬化门）**：在主工作点 `B=24 C3 · C1` 上，联合硬化 `A-J` 的隔离盲评整牌 `EM` 相对逐位边缘众数硬化 `A-M` 提升 $> +1.00\text{ pp}$（Holm 校正后 `95%+` 下界 $> 0$），且匹配训练字形画布 `T_HardMBR` 整牌 `EM` 超越无字形硬化 `A-N` 与零参数直接模板排版 `A-P` 均 $> +1.00\text{ pp}$（若 `A-P` 追平神经渲染器，立即如实裁定“离散排版无需神经卷积修饰即可实现同等盲评可读性，神经渲染器价值仅在自然背景 `PSNR`”！）；
  - **`H1b_R024`（硬化错串固化双刃剑与熵自适应抑制门）**：在 `B=24 C3 · C1` 上，无条件硬化相对软输入显著推高错串复制率 $H_{\mathrm{copy}} = P(R=D, D\neq T)$（下界 $> 0$）且纯图像 `S_plate_ocr` 在 `c=0.60` 同覆盖率下接受更多错串事实错误；而 `T_AdaptTemp` 在全覆盖盲评 `EM` 非劣于 `T_HardMBR`（差值下界 $> -1.00\text{ pp}$）的前提下降低 `S_plate_ocr` 下的 $\mathrm{AURC}_{[0.4, 1.0]}$；
  - **`H1c_R024`（参数化双源融合超越最强单源及无参乘积刺客 `S_copy` 门）**：在 `dev_cal` 预锁定的主硬化渲染像素（`B=24 C3 · C1`）上，`S_plate_joint` 相对 `S_plate_disc`、`S_plate_ocr` **以及零超参刺客 `S_copy`** 均降低归一化 $\mathrm{AURC}_{[0.4, 1.0]}$ 至少 **`0.50` 个百分点风险单位**（Holm 校正上界 $< 0$，且相同解码串组内置换检验显著证实残差视觉贡献；若 `S_plate_disc` 或无参 `S_copy` 追平 `S_plate_joint`，立即判 `H1c = FAIL` 并如实归功于更简无参规则！）。

---

## 六、`R024-EXP2` 实验设计（`DS-058` `ICDAR2019-SROIE` 跨商家真实票据金额圆整先验冲突、配分退火与双源风险控制）

- **Phase-A 收据整群功效审计（`Gate P1`）与图像预处理双轨（`Native` vs `FullyScrubbed` + `LayoutOnly` 诊断）**：
  - 在触碰 `DS-058 dev_eval` 前，先在 `dev_train + dev_cal` 上量化商家簇内相关、圆整尾数集 $\mathcal{R}_2 = \{00, 50\}$ vs 配对非零税率安慰剂尾数集 $\mathcal{P}_2 = \{37, 87\}$（及高频十分位对照）比例与先验移植效应功效；
  - **两套主输入图像条件**：① `Native`（原始票据词框等比居中垫边缩放至 `32×64`）；② **`FullyScrubbed`（训练与测试同分布执行确定性无标签小数点/分隔符垂直窄带形态学擦除 + 固定边距字符带几何宽度归一化，消除小数点位置与长宽比泄密！）**；另设 `LayoutOnly`（挖空数字内部笔画仅留边框/背景/标点）作为 `Gate B2` 格式捷径上限诊断！
- **同信道观测（`B=24 C3 [16+8]`，`C1` 主信道 + `C0` 高低两档配对 SNR 与 `B=16 W4b` 对照）下的 6 种接收译码先验对决**：
  - 统一先从五折交叉拟合源识别对数几率中扣除 `dev_train` 槽位经验先验得到**纯视觉似然 $\ell(Y; s)$**（杜绝隐式先验双重计票），在完整有效数字串空间 $\mathcal{S}_3 \cup \mathcal{S}_4$（`9,900` 串穷举，零束搜索裁剪！）上对比：
    $$F_\beta(s; Y) = \ell(Y; s) + \log p_0(L) + \beta \log \pi_{\mathrm{train}}(s \mid L) - \log Z_L(\beta)$$
    1. `P0_UniformWithinLen`（$\beta = 0$）；
    2. `P1_PosIndependent`（逐位独立数字边际先验）；
    3. `P2_Suffix2Only`（仅末两位分币尾数频率先验）；
    4. `P3_FullReceiptGrammar_Beta1`（$\beta = 1$ 完整票据金额序列语法）；
    5. **`P4_TemperedGrammar_BetaCal`（阶段三头号刺客：在 `dev_cal` 网格 $\{0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0\}$ 上唯一锁定的配分归一化退火先验 $\beta^*$）**；
    6. **`P5_TransplantedSuffix_Beta1`（阶段三决定性因果干预：在每个串长与前缀内将 $\mathcal{R}_2 = \{00, 50\} \leftrightarrow \mathcal{P}_2 = \{37, 87\}$ 精确互换先验质量，保持概率多重集、熵与 $Z_L(\beta)$ 完全不变！）**。
- **跨分布编码、渲染与三读出器选择性风险检验**：
  - 对比 ① 冻结 `DS-057` 门牌前端/渲染器零微调直接迁移 vs `DS-058 dev_train` 票据域训练；② 同 `B=24` 下双 `GF(16)` 综合征 `C3` vs 单校验 `W4b` vs 无编码纯视觉 `W0`；③ 票据金额 `32×64` 像素渲染（`SpatialNoGlyph` vs `CanonicalGlyph` 软/硬 `MBR`）及三路独立票据读出器（`ReceiptCommReader` vs `ReceiptOCRScorer` vs `0o400` 隔离 `ReceiptBlindJudge`）下的 `Plate_AURC_[0.4, 1.0]`（含收据整群主分析与每张物理收据锁死随机 1 个金额的辅助分析！）。
- **预注册确认门（Holm 校正族 $\alpha_{\mathrm{FWER}}=0.05$）**：
  - **`H2a_R024`（真实票据圆整分币先验冲突与先验质量移植因果迁移门）**：在 `DS-058` `B=24 C3 · C1` 的 `FullyScrubbed`（及 `Native`）图像上，对真值 $T \notin \mathcal{R}_2 \cup \mathcal{P}_2$ 的非圆整金额，完整经济语法（$\beta=1$）相对无频率偏好（$\beta=0$）产生显著的“原本对改写成同前缀圆整尾数”净覆写率（下界 $> +1.00\text{ pp}$），且在固定同一接收物理观测 $Y$ 下将先验质量移植至安慰剂尾数（`P5_TransplantedSuffix`）使同前缀覆写显著从 $\mathcal{R}_2$ 迁移至 $\mathcal{P}_2$（方向性迁移对比下界 $> +1.00\text{ pp}$，且 `FullyScrubbed` 保留 `Native` 至少 `75%` 移植效应）；
  - **`H2b_R024`（完整序列语法超越配分退火刺客 $\beta^*$ 与纯末两位尾数先验门）**：在 `DS-058` `B=24 C3 · C1`（`FullyScrubbed`）全体收据去重金额上，完整序列语法或新方法必须在圆整与非圆整总体准确率上显著超越 **`dev_cal` 校准退火刺客 `P4_TemperedGrammar_BetaCal` 及简单尾数先验 `P2_Suffix2Only`** 至少 `+1.00\text{ pp}`（若单标量退火 $\beta^*$ 已消除非圆整覆写损失且总体不输 $\beta=1$，或 `P2_Suffix2Only` 追平完整语法，立即判 `H2b = FAIL` 并如实定性为“先验强度校准/二位尾数频率机制”！）；
  - **`H2c_R024`（非 `SVHN` 真实票据域上双 `GF(16)` 综合征 + 字形画布硬化 + 双源选择性接受跨分布复现门）**：在 `DS-058` `B=24 · C1`（`FullyScrubbed`）上，双 `GF(16)` 综合征 `C3` 解码整串 `EM` 显著优于单校验 `W4b` 与无编码 `W0`（下界 $> +1.00\text{ pp}$），硬化字形画布盲评像素 `EM` 显著优于无字形控制（下界 $> +1.00\text{ pp}$），且在固定渲染像素上双源融合（或零超参 `S_copy`）显著优于纯图像 `S_plate_ocr` 的期望并列块 $\mathrm{AURC}_{[0.4, 1.0]}$（Holm 校正上界 $< 0$，且在每张物理收据单金额分析中保持同向显著）。
