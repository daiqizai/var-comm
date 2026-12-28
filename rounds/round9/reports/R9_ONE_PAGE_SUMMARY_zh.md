# 第九轮（第三周期首轮：生成式后验采样非单调风险几何 vs 最优分布保持耦合、以及单次低时延保护撤销与 168 万软动作表零间隙对决）一页中文组会摘要

- **轮次与主题**：第 9 轮（第三周期第 1 轮全面发散 —— 主动跳出第二周期有限块查表/查询范畴，转向生成式率失真感知采样几何 $\Delta R = v^\top D v$ 与单次低时延信道改善关键事实保护撤销）
- **预注册锁定与代码锚点**：分支 `explore/semcom-scientific-loop-20261227`（阶段 1–4 初始预锁提交 `99844620b5a2600fc397c5f381930c122f2a0ba4`，首次开发集运行前双码字精确边缘守恒数值补丁最终预锁提交 `6a48acf63a8c06fd7f6d508ba34a9e2600c9594d`；阶段 5 独立只读法医审计逐字节核验 `7/7` 份核心锁定文件 `0` 字节事后修改、`8/8` 个原始官方 IDX `.gz` MD5 全匹配、`327,281,011` 对像素距离与 `32,783` 次 31-NN 查询共 `131,132` 个计数格 `0` 错误、`10/10` 项 provenance SHA-256 全匹配、全部 4 份开发 CSV 共 `6,540` 行 / `92,894` 单元格 / `1,087,461` 字节 **`0 ULP` 零字节误差**、`3,359,232` 对静态软动作表整数穷举与 `21,743,271,936` 纯策略有理数对偶零间隙认证、零留出集接触）
- **核心产物相对路径**：
  - 盲态提案（4 间物理隔离盲室，`2,635` 行，`cmd_exec=0`）：[R9_A_sender_proposals.md](../proposals/R9_A_sender_proposals.md) · [R9_B_receiver_proposals.md](../proposals/R9_B_receiver_proposals.md) · [R9_C_channel_proposals.md](../proposals/R9_C_channel_proposals.md) · [R9_D_crossdomain_proposals.md](../proposals/R9_D_crossdomain_proposals.md)
  - 跨九轮 117 项提案去重与 5 篇 2026 全文 PDF 精读矩阵：[R9_dedup_and_literature_matrix.md](../literature/R9_dedup_and_literature_matrix.md)
  - 阶段 3 匿名反方盲审（`2,346` 行，解析淘汰 `#1, #2, #3, #4`，仅严格放行 `#5 > #6`）：[R9_adversarial_review.md](../reviews/R9_adversarial_review.md)
  - 阶段 4 预注册协议与四数据集零交集证书：[R9_S4_PREREGISTERED_PROTOCOL.md](../protocols/R9_S4_PREREGISTERED_PROTOCOL.md) · [R9_split_verification_report.json](../audits/R9_split_verification_report.json)
  - 阶段 4 开发集产物：[EXP-R9-01 JSON](../experiments/EXP-R9-01/summary_dev.json) / [主CSV](../experiments/EXP-R9-01/per_source_metrics_dev.csv) / [北京CSV](../experiments/EXP-R9-01/per_source_metrics_beijing_air501_dev.csv) / [冻结参数](../experiments/EXP-R9-01/frozen_dev_params.json) · [EXP-R9-02 JSON](../experiments/EXP-R9-02/summary_dev.json) / [主CSV](../experiments/EXP-R9-02/per_source_metrics_dev.csv) / [AI4I CSV](../experiments/EXP-R9-02/per_source_metrics_ai4i601_dev.csv) / [冻结参数](../experiments/EXP-R9-02/frozen_dev_params.json)
  - 阶段 5 独立只读法医审计（`2,171` 行，签发 `0/2` 留出集解封授权并登记 `R9-F01..F08`）：[R9_S5_independent_audit_dev.md](../confirmation/R9_S5_independent_audit_dev.md)
  - 出版级四联机制诊断图：[fig_r9_diagnostic_mechanism.pdf](./fig_r9_diagnostic_mechanism.pdf)（及 `300 DPI` 位图 [fig_r9_diagnostic_mechanism.png](./fig_r9_diagnostic_mechanism.png)）

---

## 一、组会核心五问与科学故事诊断（遵循科学故事证据边界准则）

### 最强故事
主流生成式语义通信文献（如 `ADDPS`, `arXiv:2604.16796` 与生成式率失真感知理论 `arXiv:2610.34697`）普遍假设：只要接收端从精确校准的条件后验 $p(F\mid\tilde Z)$ 采样以严格保持真实输出边缘分布 $P_{\hat F}=P_F$，传输比特越多，重建语义风险就越低。第九轮首先在阶段 3 盲审中用严格数学构造淘汰了 6 项精选中 4 项看似诱人的候选（`#1` 跨环境平均边缘约束下固定策略反超 `-0.055 pp`、`#2` 零 CSI 固定调度+算术编码 `100%` 复现块长反转、`#3` 9 维 256 方向随机掩码反例 $D<0.4136<0.42298$ 击穿边缘真实性全长逆定理、`#4` 全参数紧上界 `<0.37 pp/`记录），将火力集中于两项非平凡机制并取得清晰的双向判别结果：

1. **生成式后验采样的率失真非单调性与跨簇反耦合修复（`EXP-R9-01`，缩小主张保留机制结论）**：当语义混淆矩阵 $D$ 在零和子空间 $\mathbf{1}^\perp$ 上违反 Schoenberg 负半定条件（如四类中 $A\leftrightarrow B$ 危险混淆权重 $w=5>3$）时，多传 `1 bit` 令后验分裂 $p\to p\pm v$ 的风险增量为 $\Delta R = v^\top D v > 0$。在官方 `Fashion-MNIST` 四类去重基准（`val N=2,000`，独立 `cal` 冻结部署）上，新增 `1 bit` 使 0-1 分类错误率从 `75.00%` 大幅改善至 `50.25%`，却令精确后验采样的加权语义风险**反常恶化 `+4.950 pp`**（无偏 U 统计量 `+4.967 pp`，冻结部署 `+4.976 pp`）；而同样严格保持输出边缘分布（冻结部署总变差 $\mathrm{TV}_{\mathrm{deploy}}=0.00222 \le 0.010$）的**最优分布保持传输耦合（Optimal Distribution-Preserving Coupling, `OT`）** 将风险从后验采样的 `29.96%` 压至精确有理数最优面 `20.01%`（校准有理数精确值 $\frac{28506489}{142503886}$、验证经验最优 $\frac{401}{2002}$），**冻结可部署净优势达 `+9.959 pp`（`95% CI [+9.084, +10.830] pp`）**，将未阈值化 $A\leftrightarrow B$ 危险混淆率从 **`24.904%` 压低 500 倍至 `0.0499%`**，且同时降低多数群、少数群与 $\operatorname{CVaR}_{0.90}$ 尾部风险（`0.5020 -> 0.2030`）。然而，独立审计揭示了该优势背后的关键机制代价与统计边界：为在保持全局边缘的同时规避簇内 $A\leftrightarrow B$ 高危碰撞，最优分布保持核对 `{A,B}` 簇与 `{C,D}` 簇实施**跨簇交换反耦合**（`1,001` 个 `{A,B}` 样本各获益约 `+30.0 pp`，而 `999` 个 `{C,D}` 样本各付出约 `-10.0 pp` 交叉代价），导致预锁上限 `weight_cap=100` 的加权符号翻转检验将 `3:1` 幅度不对称截断为等权中位数符号检验（$p=0.4911 > 0.025$，`G4` 未过）；且由于二元码字后验上限为 `0.5017 < 0.95`，高置信 `>0.95` 次终点无触发事件，跨季节 `168h` 保护带北京四站空气伴随集则因码字先验偏斜（$u=0.2703$）呈反向改善（`A_mech = -3.041 pp`）及季节漂移（$\mathrm{TV}_{\mathrm{deploy}}=0.2448$）。
2. **单次传输保护撤销悬崖被 `1,679,616` 对零间隙静态软输入动作表在主轨彻底吸收（`EXP-R9-02`，主轨证伪淘汰归档）**：尽管无噪 `256×1,296 = 331,776` 策略连续区间二次多项式严格证明了三段最优包络（$p_c=\frac{21-\sqrt{401}}{40}\approx 0.02438$、$p_h=\frac{\sqrt{11}-1}{10}\approx 0.23166$）与信道从 $p=0.03\to 0.02$ 改善时的 `200/9 = 22.2222` 倍关键事实错报率跃升，但在真实 `MNIST {3,5,4,9}` 主轨（`val N=1,946`）上，完整整数穷举全部 **`6^8 = 1,679,616` 对双环境软输入接收动作表**证明：`31-NN` 前端在关键事实 $A$ 上的 `2.83%` 固有不确定性将保护撤销临界点左移至 $p\in[0.010, 0.015]$，使 $p=0.02$ 与 $p=0.03$ 的单环境最优策略与跨环境最佳静态软编码完全重合于同一编码器 `[0,0,0,0,1,0,1,2,1,3,3,3]` 与动作表 `[1,4,5,3]`——**全部 `1,946` 个验证样本逐源差值精确为 $J_i = 0$**（$C = -0.077\text{ pp}$，单调安全效用税精确为 `0`）！

遵照预注册铁律，两项实验均裁决为 **`DENIED_KEEP_PERMANENTLY_SEALED`**，四份确认留出集 `100%` 保持永久封存（跨九轮 `25/26` 套外部公开留出集保持 `100% SEALED_NOT_RUN`）。

### 这个故事为什么成立
- **关键矛盾**：生成式压缩与语义通信普遍把“满足完美输出边缘分布 $P_{\hat F}=P_F$”等同于“条件独立后验采样 $F\perp\hat F\mid\tilde Z$”；而低时延自适应编码常以硬判决输入推导信道临界悬崖，忽略了软后验分箱静态联合码表对前端不确定性的吸收能力。
- **改变判断的证据**：
  1. **有理数原始—对偶精确分离（`EXP-R9-01`）**：独立法医审计用有理数顶点与对偶断点证明全部 16 个真实数据 OT 主问题对偶间隙严格为 `0`，并补齐不等概码字下 `BSC` 衰减精确公式 $\frac{A(\epsilon)}{A(0)} = (1-2\epsilon)^2\frac{u(1-u)}{u_\epsilon(1-u_\epsilon)}$，定量揭示了后验采样与分布保持最优耦合高达 **`+9.96 pp`** 的可部署风险鸿沟及跨簇反耦合机制。
  2. **335.9 万对动作表整数穷举与 217 亿纯策略拉格朗日对偶认证（`EXP-R9-02`）**：独立审计以类别样本数最小公倍数为精确公分母（`MNIST` $Q=2.154\times 10^{12}$，`AI4I` $Q=9.625\times 10^9$）穷举两轨共 `3,359,232` 对静态软动作表并验证每环境 $4^{12}\times 1,296 = 21,743,271,936$ 纯策略凸包对偶间隙为 `0`，零歧义证明前端误差如何将主轨在 $\{0.02, 0.03\}$ 上的自适应空间压缩至精确 `0`。
- **对领域的意义**：第一，证明在非负型语义代价下，生成式接收机的核心瓶颈不是后验校准不准，而是**条件独立后验采样本身违反最优传输耦合**，且修复该风险需在簇内致命混淆与跨簇精确匹配之间做出显式权衡；第二，证明单次低时延信道保护撤销临界点受**前端信源不确定性与信道噪声卷积**控制，在强静态软输入码表下不能凭无噪信道阈值预设自适应收益。

### 故事主线
1. **原有判断**：① 只要生成接收机后验完美校准且边缘分布零失真，多给 `1 bit` 绝不会恶化语义风险；② 既然双次 `BSC` 在 $p_c\approx 2.44\%$ 处存在 `22.2` 倍关键事实错报跳变，在 `MNIST` 四数字双事实任务上切换 $p=0.03\to 0.02$ 应观测到显著保护撤销悬崖与自适应净收益。
2. **意外现象**：① `EXP-R9-01` 在 `Fashion-MNIST` 上实测多传 `1 bit` 使后验采样恶化 `+4.98 pp`、可部署 `OT` 大胜 `+9.96 pp`（`TV=0.0022`），但预锁 `cap=100` 符号翻转检验却给出 $p=0.4911$，且北京空气伴随集给出反向 `-3.04 pp`；② `EXP-R9-02` 在 `MNIST` 主轨上 `1,679,616` 静态软基线与自适应软策略逐样本 `100%` 重合（$J=0$），而在 `AI4I` 伴随轨上却出现 `6.60` 倍错报跃升（`0.34% -> 2.25%`，`+1.91 pp`）与 `+0.0290` 单调安全税。
3. **竞争解释**：① `EXP-R9-01` 的 `p=0.4911` 是效应不存在，还是 `OT` 通过跨簇交换造成了 `50.05% (+30 pp)` 对 `49.95% (-10 pp)` 的非对称重分配并被 `cap=100` 截断为中位数检验？② `EXP-R9-02` 两轨反差是优化器差异，还是前端误差水平决定了有效翻转率是否仍跨越 $p_c$？
4. **判别证据**：见 [fig_r9_diagnostic_mechanism.pdf](./fig_r9_diagnostic_mechanism.pdf) 四联图——面板 (a) 对比 `Fashion-MNIST`（`+4.98 pp` 恶化 / `+9.96 pp` 修复）与北京四站空气（先验偏斜下 `-0.72 pp` / `+4.09 pp`）；面板 (b) 展示 $\epsilon\in[0,0.20]$ 精确二次衰减与可部署增益；面板 (c) 全区间扫描 $p\in[0.005, 0.25]$ 直接照出 `MNIST` 的保护撤销峰已左移至 $p=0.010$（`2.06%` vs $p=0.015$ 的 `1.38%`），故在 $\{0.02,0.03\}$ 处平坦无跳变，而 `AI4I` 恰在 $p_c\approx 0.0244$ 垂直跳变 `6.60x`；面板 (d) 展示零间隙 `1.68M` 静态软码表对 `256` 硬码表的大幅压制及安全税对比。
5. **适用边界与下一步决策**：绝不事后修改 `EXP-R9-01` 的符号翻转权重上限、绝不事后将 `EXP-R9-02` 的信道点改选为 $\{0.010, 0.015\}$ 或拿存在协议定义漂移（`R9-F03`）的 `AI4I` 伴随轨顶替主轨解封留出集！按规程将 `EXP-R9-01` **缩小主张保留探索结论**（删除 `>0.95` 高置信幻觉应用措辞）、将 `EXP-R9-02` **主轨归档**，并在第 10 轮（第三周期第 2 轮）全面转向**通信以外学科机制迁移**（共形风险控界集、因果不变性、可验证简洁证书与多步流式轨迹控制）。

---

## 二、证据地图、主表复算与阶段 5 法医发现（`R9-F01..F08` 透明披露）

| 候选 / 实验 ID | 物理独立源规模（开发集 / 永久封存留出集） | 核心对决指标（`1行 CSV = 1个去重物理源或时间块`） | 独立复算均值与 `B=10,000` 95% CI | 预锁加权符号翻转单侧 $p$ | 最终裁决与机制边界定论 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `#1..#4`（阶段 3 盲审拦截） | 纯数学解析与反例证伪（零 GPU 消耗） | `#1` 池化边缘固定反胜 `-0.055 pp`；`#2` 零 CSI 算术码完全吸收；`#3` 256 方向反例 $D<0.4136<0.42298$；`#4` 全域上界 `<0.37 pp` | 解析严格淘汰 | 不适用 | **阶段 3 盲审数学淘汰**（拒绝低效或伪自适应进入实验） |
| **`EXP-R9-01`**（`#5` `Fashion-MNIST` + `Beijing Air #501` 后验采样非单调 vs 分布保持 `OT`） | `Fashion`：`fit=12,067`、`cal=11,933`、`val=2,000`（留出 `2,000` 封存）；`Beijing`：`fit=1,274`、`cal=738`、`val=603` 个 `168h` 保护带 6h 窗口（留出 `687` 封存） | $A_{\mathrm{mech}}$（+1 bit 后验恶化）、$B_{\mathrm{deploy}} = R_{\mathrm{PS,fine}}^{\mathrm{dep}} - R_{\mathrm{OT,fine}}^{\mathrm{dep}}$ 及 $\mathrm{TV}_{\mathrm{deploy}}$ | `Fashion`：$A_{\mathrm{mech}}=\mathbf{+4.950\text{ pp}}$（泛函 `[+4.868, +4.979]`）；$B_{\mathrm{deploy}}=\mathbf{+9.959\text{ pp}}$（`[+9.084, +10.830]`，$\mathrm{TV}=0.00222$）；`Beijing`：$A_{\mathrm{mech}}=-3.041\text{ pp}$，$B_{\mathrm{deploy}}=+4.087\text{ pp}$（$\mathrm{TV}=0.2448$） | `Fashion`：**`0.49108`**（`cap=100` 截断 `+30/-10 pp` 为 `1001:999`）；`Beijing`：`8.73e-6` | **`DENIED_KEEP_PERMANENTLY_SEALED`（缩小主张）**：平均风险分离与 `500x` $A\leftrightarrow B$ 降幅确凿，但跨簇交换使中位数符号检验不过、`>0.95` 次终点为 `0` |
| **`EXP-R9-02`**（`#6` `MNIST` + `UCI AI4I #601` 单次时延保护撤销对决 `1,679,616` 静态软码表） | `MNIST`：`fit=11,789`、`cal=11,554`、`val=1,946`（留出 `1,947` 封存）；`AI4I`：`fit=48`、`cal=24`、`val=24` 刀具周期/`1,991` 条（留出 `24` 周期/`2,034` 条封存） | $J = L_{\mathrm{BestFixedSoft1.68M}} - L_{\mathrm{AdaptiveSoft1296}}$、错报跳变 $C = E_A(0.02)-E_A(0.03)$ 与单调安全税 | `MNIST`：**$J = 0.0000$（`[0, 0]`）**，$C = -0.0772\text{ pp}$（`0.948x`），安全税 `0`；`AI4I`：$J = +0.0292$（`[+0.0075, +0.0491]`），$C = \mathbf{+1.908\text{ pp}}$（**`6.60x`**），安全税 `+0.0290` | `MNIST`：**`1.0000`**；`AI4I`：`8.62e-5`（MESI `0.1065`） | **`DENIED_KEEP_PERMANENTLY_SEALED`（淘汰归档）**：`MNIST` 前端 `2.83%` 误差左移临界点，`1.68M` 静态软码表 `100%` 消除主轨收益 |

### 薄弱点与阶段 5 独立法医审计登记事项（`R9-F01..F08`）
1. **伴随轨协议—实现一致性偏差（`R9-F02, R9-F03`）**：① 北京四站空气伴随轨实际采用 `6` 小时无缺失同步窗口（与 `DATASETS.csv` 一致，且 `168` 小时空白保护带经独立核验严格成立），但阶段 4 协议正文第 2.1 节误写为“日均值向量”（`R9-F02`）；② `AI4I` 伴随轨代码实际使用 `0.72` 功率/磨损扭矩分位数定义 $A$、产品等级 `M/H` 定义 $B$ 及加噪转速/磨损（排除原始扭矩）构造 `31-NN`，与协议第 3.1 节文字描述（上四分位、高扭矩工况、五特征无噪）存在实质差异（`7,966` 条开发记录中 $B$ 标签差异 `3,966` 条），且 `UCI AI4I 2020` 官方说明为反映工业场景的校准合成集而非现场多机床实测（`R9-F03`）。两项伴随轨均仅按实际冻结实现作探索性对照披露，绝不用作主主张外推依据。
2. **统计门禁与工程校验加固项（`R9-F01, F04..F08`）**：① `validate_frozen_schema_r9` 仅深度校验了 `EXP-R9-01` 的 `0.00` 档及 `EXP-R9-02` 的两项核心软模型，未对非零噪声档、硬基线、伴随字典、概率单纯形取值域及非数值 `object` 数组做全覆盖拦截（`R9-F01`，将在第 10 轮升级为全字段强类型与单纯形域校验）；② `EXP-R9-01` 源码熔断容差 `1e-10/1e-11` 宽于协议文字 `1e-12` 且未直接输出独立对偶下界（本轮 16 个问题已由阶段 5 有理数原始—对偶精确零间隙补齐认证，`R9-F04`）；③ 二元码字不等概 $u\neq 1/2$ 时精确衰减规律含修正因子 $\frac{u(1-u)}{u_\epsilon(1-u_\epsilon)}$（`R9-F05`）；④ `AI4I` 固定重复基线在精确等风险并列时存在浮点累加导致的字典序决胜偏移（`[5,5,5,4]` vs `[5,4,4,4]`，最优风险完全相同，`R9-F06`）；⑤ 后续预注册需显式逐统计量登记偏移随机种子、激活跨实验联合 Holm 调用回执，并在任何潜在确认前先入库全部开发产物使工作树 `100%` 干净（`R9-F07, F08`）。

---

## 三、数据覆盖边界、资源消耗、可复现命令与第十轮（跨学科机制迁移）启动队列

- **数据覆盖与物理独立性边界**：① `Fashion-MNIST` 与 `MNIST` 官方四类子集均通过官方 `.gz` MD5 与 `784` 字节像素 SHA-256 精确去重（公开集无电商拍摄批次或原始 NIST 书写人主键，已在 `DATASETS.csv` 如实登记）；② `UCI Beijing Multi-Site Air-Quality #501` 四站同步 `6h` 窗口严格满足 `168` 小时（`7` 整天）空白保护带，披露季节性边缘漂移使冻结 `OT` 的 $\mathrm{TV}_{\mathrm{deploy}}=0.2448$；③ `UCI AI4I 2020 #601` 严格按 `120` 个完整磨损重置周期零交集切分（`48/24/24/24`），如实披露其校准合成属性与 `R9-F03` 标签定义差异。跨九轮 **26 套外部公开数据集中 25 套确认留出集保持 `100% SEALED_NOT_RUN`**。
- **实际资源消耗**：第 9 轮两项实验与阶段 5 全量整数/有理数审计均为纯 CPU 精确计算（`EXP-R9-01` `31.7s` + `EXP-R9-02` `102.3s`，合计 **`0.000` GPU 小时**）。当前 6.0 GPU 小时滚动窗口累计消耗仍为 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**），根分区 `/` 新增写入 `0 MB`。
- **可复现命令（仓库根目录相对路径）**：
  ```bash
  python3 scripts/prepare_and_verify_r9_datasets.py
  python3 experiments/exp_r9_01_posterior_sampling_vs_ot/run_exp_r9_01.py --mode dev
  python3 experiments/exp_r9_02_protection_withdrawal_cliff/run_exp_r9_02.py --mode dev
  python3 scripts/plot_r9_diagnostic.py
  ```
- **下轮（第十轮 —— 第三周期第 2 轮：优先从通信以外迁移新机制）已入队并启动的任务**：
  1. `R10-A..D-PROPOSE`：4 间全新物理隔离 `xhigh` 盲室并行独立发散，聚焦从**共形风险控制与集值预测、因果不变性、简洁可验证证书、随机控制与流/扩散轨迹引导**向视频、语音、结构化文档与连续多模态观测迁移可严格对齐比特预算的新机制；
  2. `R10-S2-DEDUP-LIT`：跨十轮全历史查重、2025–2026 全文 PDF 精读与本地清单外新公开权威数据源直连核验；
  3. `R10-ENG-HARDEN`：在 `experiments/r10_exact_stats.py` 中全量闭环 `R9-F01..F08`（全字段强类型与概率单纯形域预检、有理数/精确整数无容差决胜、不等概修正恒等式及显式逐终点种子表）。

---

## 四、本轮文献检索与公开数据源完整 URL 清单（`literature-search-arxiv` / `openalex` 合规披露）

- **全文 PDF 精读论文（5 篇）**：
  1. Jeon, Hwang & Lim, *Semantic Transferability of Generative Rate–Distortion–Perception Systems* (2026-10, 38p PDF): https://arxiv.org/abs/2610.34697
  2. Tang & Yang, *Generative Semantic Communication via Alternating Dual-Domain Posterior Sampling (ADDPS)* (2026-04, 6p PDF): https://arxiv.org/abs/2604.16796
  3. Stavrou & He, *Sequential Lossy Compression With Causal Conditional Perception* (2026-09, 6p PDF): https://arxiv.org/abs/2609.08611
  4. Tian, *Nested Lattice Coding for Gaussian Rate–Distortion–Perception with Limited Common Randomness* (2026-12, 22p PDF): https://arxiv.org/abs/2612.11440
  5. Haq, *EviTrack: Selection over Sampling for Delayed Disambiguation* (2026-05, 19p PDF): https://arxiv.org/abs/2605.19283
- **检索核对的近两年相关工作与经典理论先例**：
  - https://arxiv.org/abs/2612.38546 ; https://arxiv.org/abs/2612.30178 ; https://arxiv.org/abs/2612.24159 ; https://arxiv.org/abs/2612.09928 ; https://arxiv.org/abs/2612.01745 ; https://arxiv.org/abs/2611.38320 ; https://arxiv.org/abs/2611.07929 ; https://arxiv.org/abs/2611.04693 ; https://arxiv.org/abs/2610.18125 ; https://arxiv.org/abs/2610.13023 ; https://arxiv.org/abs/2609.15580 ; https://arxiv.org/abs/2609.08593 ; https://arxiv.org/abs/2608.25998 ; https://arxiv.org/abs/2607.17232 ; https://arxiv.org/abs/2606.16815 ; https://arxiv.org/abs/2605.17029 ; https://arxiv.org/abs/2605.09897 ; https://arxiv.org/abs/2604.17802 ; https://arxiv.org/abs/2604.00595 ; https://arxiv.org/abs/2502.10628
  - Blau & Michaeli (CVPR 2018 / ICML 2019): https://arxiv.org/abs/1711.06077 , https://arxiv.org/abs/1901.07821 ; Chow (IEEE TIT 1970): https://doi.org/10.1109/tit.1970.1054406
- **本轮实测与直连核验公开数据源官方 URL**：
  - `Fashion-MNIST` (MIT): https://github.com/zalandoresearch/fashion-mnist
  - `MNIST Official IDX` (CVDF / Torchvision MD5): https://storage.googleapis.com/cvdf-datasets/mnist/ , https://raw.githubusercontent.com/pytorch/vision/main/torchvision/datasets/mnist.py
  - `UCI Beijing Multi-Site Air-Quality Data #501` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data
  - `UCI AI4I 2020 Predictive Maintenance #601` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
  - `UCI Appliances Energy Prediction #374` (CC-BY-4.0, 阶段 2 核验备选): https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
