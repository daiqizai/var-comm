# 第十一轮（第三周期第三轮：专门推翻常见直觉、单调性失效与反例专场——零共享随机性完美感知下的增比特关键事实遗忘、以及等边缘广播送达率下的擦除空间相关性协同价值）一页中文组会摘要

- **轮次与主题**：第 11 轮（第三周期第 3 轮 —— 专门推翻语义通信常见单调性直觉并寻找严格反例：有限消息预算且无共享随机性下的完美感知渐进精化破裂、以及等单节点接收率下多执行器广播擦除相关性驱动的共同知识决策反转）
- **预注册锁定与代码锚点**：分支 `explore/semcom-scientific-loop-20261227`（首次运行任何 `--mode dev` 前阶段 1–4 预锁提交 `6c3233a4fb8c1a611f2bfbfb9639f632955d00cd`，树内 `rounds/round11/experiments/` 为空；阶段 5 独立只读 `xhigh` 法医审计逐字节核验 `8/8` 份冻结核心协议与求解器文件共 `211,019` 字节 `0` 字节事后修改、`24/24` 份公开原始压缩包与解压成员字节级直读通过、`13,975/13,975` 条开发记录独立重建零字段偏差、`12/12` 项溯源 SHA-256 与预锚定留出集摘要三方一致、全部 4 份开发 CSV 共 `5,638` 物理源行 / `114,070` 数据格 / `62,930` 个双精度浮点格 **`0 ULP` 零误差**且 `930,739` 字节逐位一致、精确有理数与 72 位高精度对偶校验 `C1..C7` 零间隙、`9/9` 项加权符号翻转零权重截断、零留出集接触）
- **核心产物相对路径**：
  - 盲态提案（4 间物理隔离 `xhigh` 盲室，`3,048` 行 16 项反直觉与反例提案，`cmd_exec=0`）：[R11_A_sender_anomaly_proposals.md](../proposals/R11_A_sender_anomaly_proposals.md) · [R11_B_receiver_anomaly_proposals.md](../proposals/R11_B_receiver_anomaly_proposals.md) · [R11_C_channel_anomaly_proposals.md](../proposals/R11_C_channel_anomaly_proposals.md) · [R11_D_crossdomain_anomaly_proposals.md](../proposals/R11_D_crossdomain_anomaly_proposals.md)
  - 跨十一轮 149 项提案全历史查重与 8 篇 2026 全文 PDF 精读矩阵：[R11_dedup_and_literature_matrix.md](../literature/R11_dedup_and_literature_matrix.md)
  - 阶段 3 匿名反方盲审（`4,228` 行，封闭解析淘汰 `#1, #4, #5, #6`，严格收窄放行 `#2` 与 `#3`）：[R11_adversarial_review.md](../reviews/R11_adversarial_review.md)
  - 阶段 4 预注册协议与四数据集零跨实验共享证书：[R11_S4_PREREGISTERED_PROTOCOL.md](../protocols/R11_S4_PREREGISTERED_PROTOCOL.md) · [R11_split_verification_report.json](../audits/R11_split_verification_report.json)
  - 阶段 4 开发集产物：[EXP-R11-01 汇总JSON](../experiments/exp_r11_01_dev_summary.json) / [冻结参数](../experiments/exp_r11_01_frozen_params_dev.json) / [阿拉伯语CSV](../experiments/exp_r11_01_arabic_dev_per_sample.csv) / [单车CSV](../experiments/exp_r11_01_bike_dev_per_sample.csv) · [EXP-R11-02 汇总JSON](../experiments/exp_r11_02_dev_summary.json) / [冻结参数](../experiments/exp_r11_02_frozen_params_dev.json) / [得土安电网CSV](../experiments/exp_r11_02_tetouan_dev_per_sample.csv) / [穿戴体征CSV](../experiments/exp_r11_02_mhealth_dev_per_sample.csv)
  - 阶段 5 独立只读法医审计（`1,832` 行，签发 `0/2` 留出集解封授权并登记 `R11-F01..F18`）：[R11_S5_independent_audit_dev.md](../confirmation/R11_S5_independent_audit_dev.md)
  - 出版级四联机制诊断图：[fig_r11_diagnostic_mechanism.pdf](./fig_r11_diagnostic_mechanism.pdf)（及 `300 DPI` 位图 [fig_r11_diagnostic_mechanism.png](./fig_r11_diagnostic_mechanism.png)）

---

## 一、组会核心五问与科学故事诊断（严格遵循科学故事证据边界准则）

### 最强故事
语义通信工程中有两条根深蒂固的单调性直觉：第一，“只要关键事实的失真权重更高（$\lambda>1$），给生成式编解码器更多比特（从 `1 bit` 升到 `2 bit`），关键事实就绝不会变差”；第二，“在多智能体无线广播控制中，单节点平均送达率 $p$ 决定了链路质量，同为 $p=0.80$ 的两条广播信道不应改变基站的发送门限”。第十一轮首先在阶段 3 匿名盲审中用封闭代数证明当场击穿了 6 项候选中的 4 项伪反例（`#1` 等边缘存活约束 $s_H=s_L=0.5$ 强制泄露 $v_H\le 0.20 < 0.25\le v_L$ 且两比特无反馈前向纠错直接消解追问反转；`#4` 本地确定性退化策略集包含关系推翻“粗糙前端分布式严格占优”且 `2+2 bit` 下倒挂归零；`#5` 终端私有 1-bit 线性抖动 $\alpha(y)=y/L$ 无需跨记录交替即可无偏识别均值因果效应；`#6` 单条无穷后验鞅总变差满足 $V_n=o(\sqrt{n})$ 而非 $\Theta(\sqrt{n})$，且接收端零通信迟滞死区可将翻转次数压至 $\le \frac{1}{2\delta}$），随后对仅存的两项真正经受住代数审视的反直觉机制执行了零自由度实测，同时揭示了**数学反例成立性**与**有限总体统计稳定性 / 校准漂移损耗**之间的精确边界：

1. **零共享随机性完美感知下的“增比特关键事实遗忘”在两套真实验证集上均触发约 `+20 pp` 全局最优退化，但总体簇重抽样横跨分割切换悬崖（`EXP-R11-01`，缩小主张保留有限总体反例与机制边界）**：当通信双方无共享随机种子（$R_c=0$）、输出须严格保持真实边缘分布（$D_{\mathrm{TV}}=0$）且关键二元事实权重高于四态细节（$\lambda=6/5=1.2>1$）时，穷举全部 `128` 种二分割与 `2,795` 种四分割并经透视凸性约简证实：在 `UCI Spoken Arabic Digit #195`（`34` 名独立说话人、`N=1,360` 条语音）与 `UCI Bike Sharing #275`（`201` 个保护带隔离完整日、`N=804` 个 6h 块）未打乱真实验证分布上，把速率从 `1 bit`（$K=2$）增至 `2 bit`（$K=4$）虽然降低了全局总失真，却迫使唯一全局最优分布保持编解码器彻底放弃传输关键事实、改用全部 4 个消息匹配四态细节边缘质量，导致关键事实错误率在语音集上从 **`0.00%` 暴涨至 `19.93%`（`23039/115600`，正例召回率从 `100.00%` 跌至 `18.36%`，强制保事实代价 `0.0350`）**，在单车集上从 **`0.00%` 暴涨至 `20.76%`（`932/4489`，召回率跌至 `26.14%`，保事实代价 `0.0110`）**；冻结 `fit_cal -> val` 部署（轨道 B）同样恶化 **`+20.80 pp`**（`34/34` 说话人全正，$p=5.82\times 10^{-11}$）与 **`+21.48 pp`**（`32/32` 周簇全正，$p=2.33\times 10^{-10}$），而在语音集上引入单次共享随机性（`C5`）即可将该跳变消解至 **`-0.05 pp`**（`15.26% -> 15.21%`），渐近香农率失真感知下界（`C7`）亦单调下降（`4.42% -> 0.62%`）。**关键边界在于**：两套真实数据的正事实率（`12.21%` 与 `14.05%`）恰好毗邻一阶分割相变临界点 $p_c\approx 0.118$；在每次重抽样都重新全局寻优的 `B=2,000` 簇重抽样（轨道 A）下，仅 `34.2%`（语音）与 `55.6%`（单车）的重抽样落在退化相，单侧 95% 置信下界分别为 **`-0.184 pp`** 与 **`-0.123 pp`**（`G2, G5` 未过），且阶段 5 审计（`R11-F09`）指明轨道 B 冻结码本在细节均衡簇上自带 `+13.91 / +15.02 pp` 的代数结构正下界，不能替代跨总体重新寻优稳定性。
2. **等边缘送达率 $p=0.80$ 广播信道的空间擦除相关性协同价值在两套真实物理流上均严格为正且双槽 `OR` 精确归零，但电网主轨受分箱校准漂移限制未达 `0.015` 最小有意义效应（`EXP-R11-02`，缩小主张保留机制与穿戴传感实证）**：解析层面，单节点与双节点同时到达率均占优的独立广播（`80% / 64% > 60% / 60%`）因 `32%` 单边漏收错配将净协同收益打成 **`-0.64`**（低于相关广播的 **`+0.60`**）；即便将单节点送达率严格锁死在同均值 $p=0.80$，观测空间擦除相关性（$\rho_L=0$ vs $\rho_H=0.75$）把最优广播后验门限从 `20/29 ≈ 0.6897` 压低至 `10/29 ≈ 0.3448`，对最强 10 箱校准无相关性后验基线 `B3` 及打乱相关性重校准对照 `B7`（`B7 == B3` 零泄漏）均取得一致正收益：在 `UCI MHEALTH #319` 双肢体穿戴传感伴随轨（`7` 名受试者、`1,462` 个 1s 窗口）上净赚 **`+0.01746 >= 0.015`**（`0.05340` vs `0.03594`，相对提升 **`+48.6%`**，`7/7` 受试者全正 $p=0.0078125$，与校准模型预测 Jensen 间隙 `0.01657` 仅差 `0.00088`），并在双槽重复广播 `OR` 下精确坍缩至 **`0.0000`**（`G1, G3, G5` 通过）；在 `UCI Tetouan Power #849` 三变电站负荷主轨（`2,012` 小时、`84` 日簇 / `12` 周簇）上亦取得显著正收益 **`+0.01235`**（`0.03016` vs `0.01782`，相对提升 **`+69.3%`**，日簇 $\delta=0.005$ 加权符号翻转 $p=1.29\times 10^{-5}$、周簇 `12/12` 全正 $p=0.000244$，内点惩罚 $c_{\mathrm{mis}}=1.5$ 净胜 `+0.01264`［按正文笔误门限复算仍为 `+0.00573 > 0.005`］，双槽 `OR` 同样归零而双槽两阶段提交 `2PC` 保留 `+0.00815`）。但因电网验证集第 8 校准箱发生季节性事件率回落（`cal` `70.20%` $\to$ `val` `54.84%`，校准损耗 `-0.00989`），实际绝对净收益 **`+0.01235 < 0.015`** 预注册效应线（差 `0.00265`，`G2, G4` 未过）。

遵照预注册零妥协铁律，阶段 5 独立法医审计对两项实验均签发 **`DENIED_KEEP_PERMANENTLY_SEALED`（`0/2` 解封）**，本轮全部 4 份确认留出清单继续永久封存（跨十一轮累计登记 **36 套外部公开数据集，其中 35 套确认留出集保持 `100% SEALED_NOT_RUN`**）。

### 这个故事为什么成立
- **关键矛盾**：① 最新率失真感知理论（Yang et al., `arXiv:2609.14404`）刚在无限共享随机性（$R_c=\infty$）单一伯努利源下证明强完美感知满足渐进可精化，容易诱发“提高码率在完美感知下总能单调改善高权重事实”的误判；② 最新多智能体与多机器人语义协同工作（DuoMind `arXiv:2610.02161`；Rezazadeh et al. `arXiv:2609.39477`）注意到异步动作危害或平均丢包影响，却未隔离“当单节点平均送达率 $p$ 完全相等且发送端已具备校准连续后验时，跨节点擦除空间相关性 $\rho$ 是否仍有独立决策价值，以及何时被多时槽协议抹平”。
- **改变判断的证据**：
  1. **有限分桶零共享随机性对决无限共享随机性的精确消融（`EXP-R11-01`）**：若没有同时求解全部 `2,795` 个确定性/私有随机化四分割（`C1/C2`）、单次共享随机性精确有理数线性规划（`C5`）与 72 位高精度香农率失真感知下界（`C7`），就无法看清 `+19.93 / +20.76 pp` 关键事实退化并非算法局部收敛失败，而是“有限消息数 + 零共享随机性 + 严格零 TV 边缘匹配”共同锁死的全局最优结构相变；同时，只有诚实执行每次重抽样重寻优的轨道 A，才能暴露真实数据正例率靠近 $p_c\approx 0.118$ 时的相变翻转不稳定性。
  2. **同边缘 $p=0.80$ 下 `B3/B7` 校准基线、双槽 `OR` 与 `2PC` 的双向夹击（`EXP-R11-02`）**：相关性感知策略不仅击败了拥有完全相同 10 箱校准后验的 `B3` 与打乱重校准 `B7`，还在双槽无反馈重复广播 `OR` 下精确掉回 `0.0000`、却在双槽确认提交 `2PC` 下重新保留 `+0.00815 / +0.01117`，干净地区分了“单次/确认协同对空间相关性的本质依赖”与“跨时槽累积或运算对非对称漏收的稀释”，同时如实呈现了电网时序校准漂移把理论 Jensen 预测收益 `0.02224` 削减至 `0.01235` 的工程瓶颈。
- **对领域的意义**：第一，证明了**完美感知生成式语义通信在零共享随机性下存在严格的非单调“增比特事实遗忘相变”**，若业务要求关键事实随码率单调不退化，必须显式引入共享随机种子、放松严格零 TV 容差或采用层次化事实前缀锁定；第二，阐明了**多执行器广播自适应的最小充分信道状态不是单链路边缘丢包率 $1-p$，而是单边错配概率 $2p(1-p)(1-\rho)$**，并给出了空间相关性价值在后验校准漂移与多槽重复广播下的存活边界。

### 故事主线
1. **原有判断**：① 给高权重关键事实（$\lambda=1.2$）分配翻倍的码本桶数（`K=2 -> K=4`），全局最优完美感知编解码器的事实错误率应当下降或至少持平；② 单节点边缘送达率严格同为 $p=0.80$ 时，10 箱精细校准的静态后验门限 `B3` 足以吸收绝大部分广播决策收益，而一旦机制在穿戴数据过线，在样本量更大的三变电站电网数据上理应轻松越过 `0.015`。
2. **意外现象**：① `EXP-R11-01` 在语音与单车两套未打乱真实验证集上，全局最优事实错误率双双从 `0.00%` 跳变至 `19.93%` 与 `20.76%`，但 `B=2,000` 轨道 A 簇重抽样单侧 95% 下界却停在 `-0.184 pp` 与 `-0.123 pp`，且单车集即使给足单次共享随机性 `C5` 仍残留 `+5.01 pp` 退化；② `EXP-R11-02` 在 `MHEALTH` 上稳过 `0.015`（`+0.01746`），但在 `Tetouan` 主轨上尽管相对提升达 `+69.3%`（$p=1.29\times 10^{-5}$），绝对净收益却停在 `+0.01235 < 0.015`。
3. **竞争解释**：① `EXP-R11-01` 轨道 A 下界略负究竟是因为反例本身只是数值巧合，还是因为真实正例率恰好落在非光滑分割切换临界点 $p_c\approx 0.118$ 附近导致重抽样双峰分裂？单车集 `C5` 残留退化是否违背伯努利渐进精化定理？② `EXP-R11-02` 电网主轨少 `0.00265` 究竟是空间相关性机制失效，还是分箱后验跨季校准漂移侵蚀了处于 `(0.345, 0.690)` 门限分裂区样本的理论 Jensen 间隙？
4. **判别证据**：见 [fig_r11_diagnostic_mechanism.pdf](./fig_r11_diagnostic_mechanism.pdf) 四联图与阶段 5 审计——面板 `(a)-(b)` 证实两套真实验证分布上近最优分割簇内退化恒为 `+19.93 / +20.76 pp`，轨道 A 负下界纯粹源于重抽样正例率跨越一阶切换点时的 `0 pp` 与 `+20 pp` 双峰跳变，而单车集因事实与细节存在较强耦合（$d=0.2077$，非独立伯努利源），连单次无限共享随机性 `C5` 也无法完全消除异质属性竞争（`10.59% -> 15.60%`）；面板 `(c)-(d)` 与审计表 8.3 证实电网第 8 校准箱（唯一落在分裂门限区间内的主力箱，占分裂区样本 `88%`）后验从 `cal` 的 `70.20%` 漂移至 `val` 的 `54.84%`，单独造成 `-0.00989` 校准损耗，精准解释了模型预测收益 `0.02224` 到实测 `0.01235` 的落差。
5. **适用边界与下一步决策**：四份留出集保持 `100%` 永久封存；两项实验均按**缩小主张保留机制与边界结论**归入第三周期幸存候选池；立即启动第 12 轮（**第三周期第 4 轮：集中挑战前三轮幸存者 `S1..S4`，审计数据独立性、校准漂移、切换稳定性与强基线，全量闭环 `R11-F01..F18`，并按总指令第七节交付《第 9–12 轮第三周期累计导师比较总报告》**）。

---

## 二、证据地图、主表复算与阶段 5 法医发现（`R11-F01..F18` 透明披露）

### 证据地图（核心主张 $\to$ 独立复算实证 $\to$ 严格限制条件）

| 候选 / 实验 ID | 物理独立源规模（开发集 / 永久封存留出集） | 核心对决指标（`1行 CSV = 1条开发评估记录，按说话人/保护带周簇/受试者聚类统计`） | 独立复算点估计与置信界 / 对偶证书 | 精确检验统计量 / 单侧 $p$ | 最终裁决与机制边界定论 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `#1, #4, #5, #6`（阶段 3 盲审拦截） | 纯数学封闭解析证伪（零算力浪费） | `#1` 存活率绑定泄露 $v_H<v_L$ 且 2-bit FEC 消解；`#4` 确定性退化策略集包含且 `2+2 bit` 消失；`#5` 1-bit 私有线性抖动已可识别；`#6` 单鞅 $V_n=o(\sqrt{n})$ 且迟滞死区零成本限翻 | 封闭解析严格淘汰 | 不适用 | **阶段 3 盲审数学淘汰**（拦截隐藏信息泄漏与策略空间不对称假象） |
| **`EXP-R11-01`**（`#2` `Spoken Arabic #195` + `Bike Sharing #275` 零共享随机性完美感知增比特事实遗忘） | `Arabic #195`：`fit_cal=32` 人/`1,280` 条、`val=34` 人/`1,360` 条（留出 `22` 人/`880` 条封存）；`Bike #275`：`fit_cal=248` 日/`992` 块、`val=201` 日/`804` 块/`32` 周簇（留出 `54` 日/`216` 块封存） | 轨道 A（`val` 全局重寻优 $K=2\to 4$ 事实退化 $T_{\mathrm{fact}}$ 与 `B=2,000` 簇重抽样 95% 单侧下界）、轨道 B（冻结部署退化）、`C5` 共享随机性与 `C7` 香农下界 | `Arabic`：轨道 A **`+19.930 pp`**（召回降 `81.64 pp`，保事实税 `0.0350`，**重抽样单侧 LCB `-0.184 pp`**）；轨道 B **`+20.798 pp`**（95% CI `[+17.14, +25.95] pp`）；`C5` **`-0.046 pp`**，`C7` `4.42%->0.62%`。<br>`Bike`：轨道 A **`+20.762 pp`**（**重抽样 LCB `-0.123 pp`**）；轨道 B **`+21.484 pp`**；`C5` 仍退化 **`+5.012 pp`** | 轨道 B 精确加权符号翻转（$\delta=5\text{ pp}$）：`Arabic` $p=5.82\times 10^{-11}$（Holm $p=1.16\times 10^{-10}$），`Bike` $p=2.33\times 10^{-10}$（注：含 `R11-F09` 结构正下界） | **`DENIED_KEEP_PERMANENTLY_SEALED`（缩小主张）**：`G1, G3, G4` 通过；有限总体反例与 `C5/C7` 消融确凿，但真实正例率毗邻相变点致轨道 A 重抽样稳定性 `G2, G5` 未过 |
| **`EXP-R11-02`**（`#3` `Tetouan Power #849` + `MHEALTH #319` 等边缘 $p=0.80$ 广播空间相关性价值） | `Tetouan #849`：`fit=2,012`、`cal=1,340`、`val=2,012` 小时/`84` 日簇/`12` 周簇（`168h` 空闲保护带，留出 `668` 小时封存）；`MHEALTH #319`：7 人 `fit=1,472`、`cal=1,241`、`val=1,462` 窗（未见 3 人 `1,975` 窗封存） | 相对最强无相关性 10 箱校准后验 `B3` 与重校准打乱 `B7` 的协同净收益 $\Delta U$、双槽 `OR` 坍缩值及内点 $c_{\mathrm{mis}}=1.5$ 收益 | `Tetouan`：$\Delta U=\mathbf{+0.01235 < 0.015}$（`0.03016` vs `0.01782`，`+69.3%`，95% CI `[+0.00903, +0.01587]`，`B7==B3`），双槽 `OR` **`0.0000`**（`2PC` `+0.00815`），内点代码 **`+0.01264`**（正文门限口径 **`+0.00573`**）。<br>`MHEALTH`：$\Delta U=\mathbf{+0.01746 \ge 0.015}$（`+48.6%`，CI `[+0.01619, +0.01888]`），双槽 `OR` **`0.0000`** | `Tetouan`：日簇 $\delta=0.005$ $p=1.29\times 10^{-5}$（有理数权重 $1.30\times 10^{-5}$），周簇 $\delta=0$ $p=0.000244$；`MHEALTH`：`7/7` 受试者 $p=0.0078125$ | **`DENIED_KEEP_PERMANENTLY_SEALED`（缩小主张）**：`G1, G3, G5` 通过；`MHEALTH` 全过线且双槽 `OR` 归零确凿，但 `Tetouan` 第 8 箱校准漂移（`-0.00989`）致主效应差 `0.00265` 未过 `G2, G4` |

### 薄弱点与阶段 5 独立法医审计登记事项（`R11-F01..F18`）
1. **协议正文内点门限常数笔误与随机流调用复用（`R11-F01, R11-F03, R11-F17`）**：① 协议第 4.2 节正文将内点惩罚 $c_{\mathrm{mis}}=1.5$ 的理论门限误写为 `47/48` 与 `17/38`，而冻结公式与预锁代码给出精确值 `5/6 ≈ 0.8333` 与 `25/57 ≈ 0.4386`；阶段 5 审计对双口径均完成独立复算（精确门限收益 `+0.01264`、字面门限收益 `+0.00573`，均通过 `> 0.005` 门禁且不改变主裁决，`R11-F01`）；② 随机种子 `110207` 在内点 `cal/val` 伪标签间重复初始化、`110203` 在主实验与内点 Bootstrap 间复用（因两张伪标签表均退化至 `B3`，未影响主裁决，`R11-F03`）；③ 单车数据准备局部断言写成 `>=7` 日而协议要求并实测满足 `>=8` 日（对应中间 `7` 个完整空日 / `168` 空闲小时，`R11-F17`）。第 12 轮将在预锁前通过自动化脚本执行“协议正文有理数常数 $\leftrightarrow$ 源码 $\leftrightarrow$ 单元测试”三方等值断言与调用级随机流唯一性核查。
2. **统计结构边界、校准漂移与证书加固项（`R11-F02, F04..F16, F18`）**：① 轨道 B 冻结码本在细节均衡簇上存在 `+13.91 / +15.02 pp` 确定性正下界（`R11-F09`），轨道 A 则受 $p_c\approx 0.118$ 分割切换多峰分布支配（`R11-F10`）；② 电网日簇块内一阶自相关为 `0.346`（四个 91 天宏周期样本均值为 `+0.0072, +0.0130, +0.0140, +0.0152`，`R11-F11`），第 8 箱校准后验偏移削减了近半理论 Jensen 间隙（`R11-F12`），且双槽收益归零仅对无反馈 `OR` 成立而不适用于 `2PC`（`R11-F13`）；③ 下轮公共模块将补齐 `verify_private_randomized_extremality` 机器可读等号证书（`R11-F02`）、`C5` 最优面事实极值独立对偶定价（`R11-F07`）、冻结计数—概率全守恒与分割纯净性校验（`R11-F04, F05`）、有理数簇均值取整符号翻转（`R11-F08`）、确认入口许可链与多数据集原子事务预检（`R11-F06, F18`）以及逐面板独立误差棒标注（`R11-F16`）。

### 重写目标（面向第三周期收官压力测试与论文叙事定型）
- **标题与主张校准**：① 对 `EXP-R11-01`，绝不声称“增加比特普遍恶化语义事实”，严格校准为《零共享随机性与完美输出分布约束下的有限码本事实遗忘相变：理论反例、共享随机性消融与相变邻域重寻优边界》；② 对 `EXP-R11-02`，严格校准为《等边缘送达率广播中的空间擦除相关性决策价值：单边错配理论、穿戴与电网实证及校准漂移边界》。
- **图表与论证顺序**：将“无条件理论反例 / Jensen 间隙”放在第一层，紧接“真实数据点估计与最强同校准基线（`C5/C7` 与 `B3/B7/OR/2PC`）双向消融”，最后诚实展示“相变临界点重抽样双峰分裂”与“第 8 箱后验校准漂移损耗”，使审稿人一眼看清机制真伪与工程适用条件。

---

## 三、数据覆盖边界、资源消耗、可复现命令与第十二轮（第三周期收官抗压 + 四轮导师总报告）启动队列

- **数据覆盖与物理独立性边界**：本轮主动检索、CRC32/SHA-256 校验并登记 **6 套全新外部公开权威数据集**（实测 4 套零跨实验共享集：`UCI Spoken Arabic Digit #195`［88 名独立母语说话人零重叠隔离］、`UCI Bike Sharing #275`［`>=8` 日期差/`168` 空闲小时双向保护带］、`UCI Tetouan City Power Consumption #849`［三变电站 `168` 空闲小时双向保护带］、`UCI MHEALTH #319`［7 名开发受试者段内 `2.0s` 保护带 + 3 名完全未见留出受试者］；另直连下载核验 2 套完全未触碰备选集：`Kevin Hillstrom MineThatData 64,000-Customer RCT` 与 `UCI Appliances Energy Prediction #374`；同时按总指令第 4.6 节如实记录 `>245 MB` 单连接无断点续传分块流 `ElectricityLoadDiagrams #321` 在容器代理下的流式截断限制及合法同域替代依据）。跨十一轮累计登记 **36 套外部公开数据集，其中 35 套独立确认留出集保持 `100% SEALED_NOT_RUN`**（仅第 3 轮 `Optdigits #80` 按预锁规程一次性开封退役）。
- **实际资源消耗**：第 11 轮两项实验与阶段 5 全量有理数/72 位高精度法医复算均为纯 CPU 精确计算（`EXP-R11-01` `704.0s` + `EXP-R11-02` `0.95s`，合计 **`0.000` GPU 小时**）。当前 6.0 GPU 小时滚动窗口累计消耗保持 **`5.061 / 6.00` GPU 小时**（剩余 **`0.939` GPU 小时**），根分区 `/` 新增写入 `0 MB`。
- **可复现命令（仓库根目录相对路径）**：
  ```bash
  python3 scripts/prepare_and_verify_r11_datasets.py
  python3 experiments/exp_r11_01_zero_cr_fact_forgetting/run_exp_r11_01.py --mode dev
  python3 experiments/exp_r11_02_spatial_corr_broadcast/run_exp_r11_02.py --mode dev
  python3 scripts/plot_r11_diagnostic.py
  ```
- **下轮（第十二轮 —— 第三周期第 4 轮：集中挑战本周期幸存者 `S1..S4`，审计数据、成本与强基线 + 生成 R9–R12 导师比较总报告）已入队并立即启动的任务**：
  1. `R12-A..D-PROPOSE`：4 间全新物理隔离 `xhigh` 盲室并行启动，专门围剿并压力测试第三周期（R9–R11）四大幸存机制（`S1` 完美边缘分布保持下后验采样率失真非单调性 vs 最优传输反耦合、`S2` 无共享随机性物理信道噪声保测生成核 vs 原始空间矢量量化后验重采样、`S3` 有限码本零共享随机性增比特关键事实遗忘相变与重寻优稳定性、`S4` 等边缘送达率广播空间擦除相关性价值与跨期校准漂移免疫机制）；
  2. `R12-S2-DEDUP-LIT-DATA`：跨十二轮全历史查重、最新 2025–2026 全文 PDF 核查与跨站点/跨受试者独立数据源审计；
  3. `R12-ENG-HARDEN`：在 `experiments/r12_exact_stats.py` 及预锁检查器中全量闭环 `R11-F01..F18`（协议有理数常数三方等值自动断言、调用级随机流唯一账本、私有随机化与共享随机性最优面完整对偶证书、有理数簇均值符号翻转及原子化确认预检）；
  4. `R12-SUPERVISOR-REPORT`：完成第 12 轮实测与独立审计后，生成第三周期四轮累计导师比较总报告 `rounds/round12/reports/R9_TO_R12_SUPERVISOR_REPORT_zh.md`（给出三分钟能向导师讲透的科学问题、最强质疑与决定去留的关键判别实验）。

---

## 四、本轮文献检索与公开数据源完整 URL 清单（`literature-search-arxiv` 合规披露）

- **本轮全文精读的 8 篇 2026 年论文（逐页核对定理假设与公式）**：
  1. Yang, Liu, Yuan & Zhou, *Successive Refinement Under Strong-Sense Perfect Perception* (2026-09, 15p PDF): https://arxiv.org/abs/2609.14404
  2. Di Poce, Magli, Hoydis & Fiore, *Causal Semantic Communications via Constructive Abstractions* (2026-12 v2, 5p PDF): https://arxiv.org/abs/2612.05427
  3. Saruwatari, *The Verification Gap in Networked Physical AI: A Post-Semantic Communication Framework* (2026-08, 9p PDF): https://arxiv.org/abs/2608.19593
  4. Zhou, Gao, Wang, Lynch, Zhao, Ma, Goyal & Zhang, *DuoMind: Enabling Distributed Multi-Robot Coordination with Semantic Communication* (2026-10, 19p PDF): https://arxiv.org/abs/2610.02161
  5. Rezazadeh, Chergui, Liu & Debbah, *Resource-Efficient Semantic Communication for Heterogeneous Agentic Teams* (2026-09, 13p PDF): https://arxiv.org/abs/2609.39477
  6. Salehkalaibar, Phan, Cai, Dick, Khisti, Chen & Yu, *Sequential Lossy Compression with Self-Adaptive Perception Loss Function* (2026-12 v2, 28p PDF): https://arxiv.org/abs/2502.10628
  7. Wu & Watanabe, *Distributed Hypothesis Testing Against Dependence* (2026-10 v2, 37p PDF): https://arxiv.org/abs/2608.24403
  8. Cho, Yoon, Khan & Lee, *Variational Wrapper for Predictive Resampling* (2026-12, 56p PDF): https://arxiv.org/abs/2612.26240
- **检索核对的近两年相关工作与经典理论先例**：
  - https://arxiv.org/abs/2612.41138 ; https://arxiv.org/abs/2612.36215 ; https://arxiv.org/abs/2612.35525 ; https://arxiv.org/abs/2612.30929 ; https://arxiv.org/abs/2612.28624 ; https://arxiv.org/abs/2612.05520 ; https://arxiv.org/abs/2611.04693 ; https://arxiv.org/abs/2610.36084 ; https://arxiv.org/abs/2609.35936 ; https://arxiv.org/abs/2609.08611 ; https://arxiv.org/abs/2609.06294 ; https://arxiv.org/abs/2608.12291 ; https://arxiv.org/abs/2607.25011 ; https://arxiv.org/abs/2607.15111 ; https://arxiv.org/abs/2506.01747 ; https://arxiv.org/abs/2410.15839 ; https://arxiv.org/abs/2405.07697 ; https://arxiv.org/abs/2306.14499 ; https://arxiv.org/abs/1802.07458
  - Blackwell (Ann. Math. Stat. 1953): https://doi.org/10.1214/aoms/1177729032 ; Witsenhausen (SIAM J. Control 1968): https://doi.org/10.1137/0306013 ; Equitz & Cover (IEEE TIT 1991): https://doi.org/10.1109/18.75242 ; Blau & Michaeli (ICML 2019): https://proceedings.mlr.press/v97/blau19a.html ; Rosenbaum & Rubin (Biometrika 1983): https://doi.org/10.1093/biomet/70.1.41 ; Horvitz & Thompson (JASA 1952): https://doi.org/10.1080/01621459.1952.10483446 ; Rubinstein (AER 1989): https://www.jstor.org/stable/1806861 ; Morris & Shin (AER 2002): https://doi.org/10.1257/000282802762024610 ; Fong, Holmes & Walker (JRSS-B 2023): https://doi.org/10.1093/jrsssb/qkad005 ; Falck, Wang & Holmes (ICML 2024): https://proceedings.mlr.press/v235/falck24a.html ; Chow (IEEE TIT 1970): https://doi.org/10.1109/TIT.1970.1054406 ; Wald (Ann. Math. Stat. 1945): https://doi.org/10.1214/aoms/1177731118
- **本轮实测、下载备选与核验公开数据源官方 URL**：
  - `UCI Spoken Arabic Digit #195` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/195/spoken+arabic+digit
  - `UCI Bike Sharing Dataset #275` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
  - `UCI Power Consumption of Tetouan City #849` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city
  - `UCI MHEALTH Dataset #319` (CC-BY-4.0): https://archive.ics.uci.edu/dataset/319/mhealth+dataset
  - `Kevin Hillstrom MineThatData E-Mail Analytics RCT` (阶段 2 直连下载备选，100% 未触碰): http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
  - `UCI Appliances Energy Prediction #374` (CC-BY-4.0, 阶段 2 直连下载备选，100% 未触碰): https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction
  - `UCI PAMAP2 Physical Activity Monitoring #231` & `UCI ElectricityLoadDiagrams20112014 #321` (阶段 2 `HTTP 200` 核验与体积/流长评估记录): https://archive.ics.uci.edu/dataset/231/pamap2+physical+activity+monitoring , https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
