# R022 数据集划分、跨轮重用记录与外部公开源核查说明（DATA_SPLITS_zh.md）

## 1. 主数据集身份与物理独立单位（`DS-057`）
- **数据集名称与官方来源**：`SVHN (Street View House Numbers) full_numbers / extra` 完整街景门牌原始场景图（Stanford UFLDL 官方数据源：http://ufldl.stanford.edu/housenumbers/ ；官方 Parquet 镜像文件 SHA-256 前缀 `e53da719a7af57ac...` 已在 `R020` 完成全量校验）。
- **物理独立聚类单位**：完整原始街景照片 `plate_id`，并在切分前执行了 **`16-ID` 连拍隔离带（相邻分集最小原始序号间距 $\ge 7$）+ 同标签 `dHash <= 10` 近重复聚类合并**，从源头杜绝同一栋建筑连拍帧跨越训练、校准、开发评估或留出集。
- **与历史退役集零交集保证**：全部 `5,000` 张完整门牌及导出的单字块与 `R001`（`test_32x32` `9,032` 图）和 `R004`（`train_32x32` 开发 `2,700` 图 + 留出 `1,800` 图）经 `SHA-256` 逐字节核验交集严格为 `0`。

## 2. 四分集精确配额、用途边界与防火墙状态

| 分集名称 | 独立门牌数（`plate_id`） | 总数字槽位数 | `L in {2,3,4}` 牌数 / 槽位数 | 允许用途（`R020–R022` 严格一致） | 历史暴露与当前验证定位 |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `dev_train` | `2,400` | `6,524` | `2,399` 牌 / `6,519` 槽位（另 `1` 张 `L=5` 牌） | 唯一允许训练编解码器、扩散先验、辅助蒸馏教师、**100% 解耦独立盲评整牌读出器 `EvalIndependentWholePlateReader`**，以及通过**按牌分组 5 折样本外（5-fold OOF）**统计离散混淆转移矩阵的分集 | 开发训练池 |
| `dev_cal` | `600` | `1,631` | `600` 牌 / `1,631` 槽位（`100%`） | 唯一允许选择/冻结发送端水平模糊 $\beta^*=2.25$、接收端正交垂直模糊+噪声 $(\beta_{\mathrm{wz}}, \sigma_{\mathrm{pix}})$、数字/视觉功率与似然权重、`H4` 熵切换阈值 $\tau_{\mathrm{sw}}$ 及扩散引导参数 $(\gamma^*, \gamma_{\mathrm{CSI}}, \gamma_{\max}, H_{\mathrm{cut}})$ 的分集 | 开发校准池 |
| `dev_eval` | `1,000` | `2,718` | `1,000` 牌 / `2,718` 槽位（`100%`） | 冻结全部模型权重与 `dev_cal` 超参后，在配对信道抽样下执行整牌 `10,000` 次自助法（Cluster Bootstrap）假设检验 | **跨轮开发评估池**（已在 `R020`、`R021` 用于开发期机制证伪；本轮如实记为同开发评估集受控对比，绝不冒充全新未见确认集） |
| `holdout_locked` | `1,000` | `2,718` | `1,000` 牌 / `2,718` 槽位 | 操作系统级 `0400` 只读物理密封留出集；未通过预注册全部复合门槛前严禁打开或生成整牌衍生文件 | **`0400` 严密物理密封，迄今零读取** |

## 3. 零边界框整牌副本与双端正交模糊无旁路保证
1. **`R022-EXP1` 整牌 `32×64` 副本**：直接只读复用 `R021` 经 [wholeplate_dev_cert.json](../R021/wholeplate_dev_cert.json) 认证的 `dev_train / dev_cal / dev_eval` 未裁剪整牌数组（仅凭 `plate_sha256` 白名单匹配原始 PNG 字节流并以 `Pillow 13.0.0` `Image.Resampling.BICUBIC` 双三次插值统一缩放至 `32×64`，零读取 `digits.bbox` 或文件路径，且不为 `holdout_locked` 生成任何整牌副本）。
2. **`R022-EXP2` 同源模拟互补退化与零清晰旁路**：
   - 发送端仅观察水平运动+散焦模糊图像 $x_{\mathrm{tx}} = K_{\mathrm{horiz}}(\beta^*=2.25) * x_{\mathrm{clean}}$（`dev_eval` Top-1 准确率 `72.11%`），识别支路与 `8-D` 视觉潜变量支路均严格输入 $x_{\mathrm{tx}}$，零清晰像素进入前向链路，且沿用 `R021-EXP2` 在 `dev_cal` 锁定的源端温度 $T_{\mathrm{src}}=1.092$ 与预固定高歧义槽位掩码（`margin < 0.35`，`dev_eval` 恒为 `678` 个槽位，分母零漂移）；
   - 接收端本地辅助观测 $Z_{\mathrm{WZ}} = \mathrm{clip}(K_{\mathrm{rx}}(\beta_{\mathrm{wz}}) * x_{\mathrm{clean}} + \varepsilon_{\mathrm{pix}}, 0, 1)$ 严格定性为**同一原始裁剪图上的受控模拟互补/同轴退化接收端边信息**（不夸大为真实异步多相机采集），同时设立**正交垂直模糊（`WZ1_WeakOrtho`, `WZ2_MatchedOrtho`）**与**等准确率同轴水平模糊对照（`WZ2_MatchedSameAxisHoriz`）**，分离各向异性笔画互补增益与单纯多次独立噪声平均效应；清晰原图 $x_{\mathrm{clean}}$ 仅在解码重绘完成后用于计算 `PSNR_vs_clean` 与感知特征距离。

## 4. 外部公开数据集核查与重合风险备忘（本轮增量审计）
- **`TextOCR`（Open Images 词级场景文字数据集）**：官方地址 https://textvqa.org/textocr/ （Singh et al., CVPR 2021），标注许可为 **`CC-BY-4.0`**，包含完整自然场景原图及约 `90` 万任意形状多边形与字符转录。**重合风险审计**：`TextOCR` 复用 `TextVQA` / `Open Images` 原图，而本实验室历史台账记载早期探索曾接触过 `OpenImages` 子集；因此任何后续外部验证在启用 `TextOCR` 前必须先对 `OpenImages image_id` 与文件 `SHA-256` 做跨台账排重。
- **`IIIT 5K-Word` 与 `SVTP`（Street View Text Perspective）**：官方项目页 http://cvit.iiit.ac.in/research/projects/cvit-projects/the-iiit-5k-word-dataset ；经核查，二者多为已裁剪词块（缺失整牌周边背景干扰比例）且 `SVTP` 同样源自 Google Street View、未附标准 `CC-BY` 开源许可文本，故**放弃**采用。
