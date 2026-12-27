# R004 第五阶段一次性独立确认加密哈希锁（STAGE5_CONFIRMATION_LOCK_zh.md）

- **锁定时间（确认推理启动前）**：`2026-12-28 03:14 (UTC+8)`
- **执行准则（总指令第三节第 5 条、第四节第 3 条、第六节共享 GPU 准则）**：
  1. 经四路独立只读法医审计员逐样本复算核验（`R004_S5_audit_exp1..4.md`，$E_{\max} \le 3.55\times 10^{-14}$），本轮**严格选取 2 个方向**进入留出集一次性终局确认（`<= 2` 上限），其余三套留出集继续保持 **100% 物理封存**：
     - **`MNIST-OOD` 留出集（`1,800` 图）**：因开发集未过预注册编码器健康门（`69.22% < 85%`，`OOD_ENCODER_COLLAPSE`），严禁开启；
     - **`R004-EXP2` 双语料语音留出集（`15` 对 / `30` 名独立说话人）**：因 `B1` 宽带准入与超额交互、`B2` 负对照、`B3` 盲自适应对固定 MDS/UEP 前沿均未过关（`all_7_holdout_unlock_gates_passed = false`），严禁开启；
     - **`R004-EXP3` `BSDS300` 官方测试留出集（`100` 图）**：遵照独立法医审计意见（冻结 64 相位扫描耗时高于预留 `0.17 GPUh` 确认配额），严禁越界开启，保持封存。
  2. 执行前检查 `nvidia-smi` 显示共享节点 `GPU 1/2/3` 均已有同组其他成员重任务运行（利用率 `94%–100%`）、`GPU 0` 亦有常驻显存占用；严格执行第六节“不抢别人的卡……无 GPU 就做 CPU 实验和离线复算”，两项一次性确认均在 `128` 核空闲 CPU（`CUDA_VISIBLE_DEVICES=""`，IEEE-754 标准 `float32`）上由独立执行会话一次性运行并独立复算核验。

---

## 一、确认项 #1：`R004-EXP1`（仅同域全新未见 `SVHN-New` 留出集 `1,800` 图 = `900` 对称数字对）

- **待一次性确认的三项预注册判断（含正向机制与负向救援/路由边界）**：
  1. **命题 1A（正向机制确认）**：在全新未见 `SVHN train_32x32` 留出样本及 `AWGN (C0)` / `8 块瑞利分块衰落+双块突发擦除 (C1)` 两类信道上，高冲突罕见事实（$L^*=2, S=3.6, X=+1$）的条件先验引导损失 $\Delta_{\mathrm{cond}} = A_{\gamma=0} - A_{\gamma=2}$ 单侧 95% 置信下界 `> +3.0 pp`（开发集实测 `+46.46 / +44.72 pp`），关闭 `CFG` 放大后的 $\gamma=1$ 与步方差匹配似然仍保持显著负惊奇度斜率 $\hat{\beta}_S < -0.50$，且严格固定观测 $Y$ 将 $S: 0 \to 3.6$ 时的因果斜率在 $\gamma=0$ 处精确为 `0`、在 $\gamma \in \{1, 2\}$ 处显著为负。
  2. **命题 1B（负向零重训救援边界确认）**：`0 / 9` 种零重训接收机可同时通过“高冲突准确率 `LCB >= 55%` + 感知收益保留率 `LCB >= 50%` + 超出随机时间共享凸包 `LCB >= +3.0 pp` + 非冲突损失 `<= 1.0 pp`”六项联合门槛。
  3. **命题 1C（负向局部 CSI 路由边界 + 等 `256` 次信道使用数字旁路对比确认）**：每帧 `4/16` 局部 CSI 计算门控相对随机路由的 Top-1 优势 95% CI 跨零或 `< +3.0 pp`；而在严格 `256` 次实信道使用、`256.0` 总能量、零位置索引开销与发送端仅用自身冻结 `Reader(x)` 的公平账本下，`64-bit` 全槽位 `(8,4)` 汉明码 BPSK 数字旁路在衰落+突发擦除信道上的罕见数字准确率显著高于 `γ=2` 扩散接收机。
- **冻结代码、权重、校准锁与留出清单 SHA-256**：
  - `confirm_svhn_only.py`: `75e297472539ab0edb14fa9929039e4c5ecca2a7f68994fe640c8860016c637c`
  - `run_exp1.py`: `e988a0cc1a4c44ce9c415c8b38c8c7a2ebe91691cf10ecfdde77d13eae279dc3`
  - `protocol.py`: `1b13d154beb524818bbbbcecd9de6235f36c8f95c2e7389127b925d25f98279c`
  - `deployment.py`: `3f032f209f576ec824c640e7972a35088053f333641d54f4c84be8572b8a92cc`
  - `report.py`: `8055b4c81c8a212bb274d109cfbf14f8afbcc21171b5f09ba51dc9da86b3a7a0`
  - `R001 receiver.py` (reference): `5c118ba073738566d3df616b7929caf43360d36b6fd69f02e61a2ad091a00cef`
  - 冻结骨干权重 `backbone.pt`: `fe98b15e2182840550b915772608795fab9b837e0f32412cca655ec4edede53a`
  - 冻结开发校准锁 `calibration_lock.json`: `f30ea5e6a7ec3369282423b6cda0ff1c1a8a1a324b5406d5f6f14e7fcf4ea8e7`
  - 留出清单 `exp1_visual_holdout_manifest.json`（仅读取 `svhn_new_holdout` `1,800` 行）: `c8be773aa1d717308037d27e1805ee2ae333e3a7029cc8199efacd638c3fe79e`
  - 随机种子与重采样：配对种子 `41704`（确认偏移 `+300` / `+800`），Bootstrap 种子 `41804`，`10,000` 次独立图像对/帧级聚类重采样。

---

## 二、确认项 #2：`R004-EXP4`（`UD-English-EWT` 官方测试留出集 `316` 篇独立文档，`25,094` 词）

- **待一次性确认的两项预注册判断（按 `R004-S3` §5.4 负向部署边界分支解锁）**：
  1. **阶段 A（统计词频方向性覆写 vs 无额外上下文放大）**：等擦除似然下 `NUM` 与 `PROPN` 存在强正向罕见→常见方向性偏好（$D_{\mathrm{text}}$ 95% 下界 `>= +5.0 pp`），但局部 5-gram 上下文相对全局词频 `Unigram` 无额外正向放大（$D_{\mathrm{ctx}} < +3.0\text{ pp}$）。
  2. **阶段 B（稠密文本罕见事实的 `1% / 2%` 发送端 UEP 容量天花板确认）**：在完整计入 `64 B` 包头、位置索引与 `GF(256)` 校验字节且保护包经历同一独立/突发擦除（`IID 5%/10%`、`GE2/GE3/GE4 5%/10%`）下，全部可部署发送端保护方案 `T1–T8` 在 `1%` 与 `2%` 预算下的罕见事实错误消除率 $Q_b = 1 - \mathrm{FER}_b/\mathrm{FER}_0$ 的 95% 置信上界均 `< 90%`（证伪“1%–2% 廉价发送端 UEP 即可消除 $\ge 90\%$ 自然文档罕见事实错误”的强刺杀假说）。
- **冻结代码、校准锁与留出清单 SHA-256**：
  - `run_exp4.py`: `29bab9e9cbaf3e218a6e22ed13b494cb6d2839c1d2e01a54be04a1fe981da754`
  - `language.py`: `901305831b0766788e538e676110306296605e5a15e77059814e095d4db8df37`
  - `wire.py`: `a34cb07723c6e81608cf83803198fbc2d6523cbe7d6dcc534a954c6581e129e6`
  - `report.py`: `3bb81324ea88d87e91e335401afe62f52db023b0a1662262c6ea481a57868575`
  - `audit.py`: `6c2de95b2a2da0061b6fed7cd152c2181eadd956761534b8ef0dbc7ac5cd03c1`（由 `calibration_lock.json` 内 `code` 字典绑定校验）
  - 冻结开发校准锁 `calibration_lock.json`: `aa18c152048bf7ea77ea0f7f908ad2832d55888edb535ea0e507b20027b3b285`
  - 留出清单 `exp4_ud_ewt_holdout_manifest.json`（`316` 篇 `en_ewt-ud-test.conllu` 文档）: `aa0a98740cf0a93bf795b1c305b98824f6e9b68351e81440636c326780f8b853`
  - 随机种子与重采样：种子 `20261228`，每块 `8` 次配对信道抽样，`10,000` 次 `doc_id` 文档聚类重采样。

---

## 三、确认尝试 #1 预评分技术中断留痕与尝试 #2 纯工程恢复哈希锁（严格遵守第四节第 3 条“所有确认尝试都要保留”与第八节“失败先诊断，修正后有限重试”）

- **确认尝试 #1 诊断记录（原始法医回执保留于本地 `R004_S5_confirm_audit.md`，SHA-256 `fed8d09258d36e10969deb740c077997c4e4f1e7ae5545f2bcdeeaefd584127b`）**：
  1. `R004-EXP1`：首次尝试仅写出无噪编码器健康读数 `confirm_D0.npz`（`Clean Top-1 = 92.17%`, `Codec Top-1 = 73.44%`），在进入任何信道抽样或方法评分前因 PyTorch OpenMP 线程池初始化后调用 `multiprocessing.get_context("fork")` 发生经典互斥锁死锁，**`0` 条信道观测、`0` 个接收方法被评分或查看**。
  2. `R004-EXP4`：首次尝试在预处理对齐阶段 `language.py:119` 因 `en_ewt-ud-test.conllu` 第 52 篇文档第 912 句含 UTF-8 不换行空格 `U+00A0`（`\xc2\xa0`）触发 `AssertionError`，在容量审计、阶段 A 与阶段 B 分包运行前即退出，**`0` 个试验、`0` 个数据包被编码或评分**。
- **确认尝试 #2 纯工程恢复锁（零参数、零权重、零阈值、零种子改动，保留尝试 #1 启动标记不删除）**：
  - `EXP1` 将 `fork` 改为干净子进程 `multiprocessing.get_context("spawn")`（`--attempt 2`），保留 `run_exp1.py / protocol.py / deployment.py / report.py / calibration_lock.json / backbone.pt` 逐字节零修改；更新后的 `confirm_svhn_only.py` SHA-256 为：`d6e7f5d300d0cbbcd95e4e2e39976c5e9ba7d8cb5cb27bdfe8a9f2cf9b2eaf0b`。
  - `EXP4` 通过外层包装器 `confirm_holdout_u00a0_safe.py` 仅在对齐空白符跳过中纳入 UTF-8 `U+00A0`（经校验在全部 `318` 篇开发文档上与原 `language.align` 输出逐字节 100% 一致），保留全部五个冻结开发源文件与 `calibration_lock.json` 逐字节零修改；`confirm_holdout_u00a0_safe.py` SHA-256 为：`e4ad555be6f82bef1fb84843f2ed86b5ccd9b92a2088fdbe115d6d94b47bf39e`。
