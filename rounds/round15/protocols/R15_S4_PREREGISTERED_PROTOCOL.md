# 第 15 轮（实例 A 新分工首轮）真实神经模型异常现象与机制判别预注册协议

- **所属轮次**：`round15`（实例 A 新分工生效后的第 1 轮）
- **预注册实验族**：`EXP-R15-01`（共享前缀渐进精化 vs 独立重编码的视觉事实消失机制实验）、`EXP-R15-02`（同一离散 `VQ-VAE` 压缩与信道误码下视觉主干容忍度分化与分块相位混叠实验）
- **前置数据零交集与留出集锚定证书**：[R15_split_verification_report.json](../audits/R15_split_verification_report.json)
- **执行硬件边界**：全部 4 张共享 A800 当前存在其他容器活跃作业，本轮推理严格在 32 线程 CPU（`CUDA_VISIBLE_DEVICES=""`）离线运行冻结预训练权重，零参数微调、零留出集（`confirm_holdout`）触碰。

---

## 一、`EXP-R15-01`：增加传输比特使图像更像原图，原本正确的事实是否反而消失？

### 1.1 会改变去留的核心问题与竞争解释

在真实具备共享前缀的冻结视觉神经编解码器——① 官方 10 尺度残差矢量量化器 **`VAR VQ-VAE` (`vae_ch160v4096z32.pth`)** 与 ② 官方信噪比-速率双自适应 **`SwinJSCC w/ SA&RA`**——中，当发送端在已收到粗/中层前缀的基础上**追加真实精化码字或增量通道**时：
1. 尽管全图 PSNR 上升、LPIPS-VGG 下降，是否存在非平凡比例的真实视觉事实（扫描文档字母数字字段、自然场景主导目标精确计数）**从正确变成错误（对 \(\to\) 错）**？
2. **同一比特流的共享前缀嵌套精化（Nested Shared-Prefix Refinement）**与**两套独立速率重编码/重归一化（Independent Re-Encoding）**的事实翻转结构是否不同？
3. 在 `VAR VQ-VAE` 中，对变错究竟源于**末层离散最近邻码字量化引入的局部结构失真（\(H_1\)）**，还是源于**解码器/读出器在决策边界的固有敏感性（\(H_0\)：未量化连续残差 `C` 也会产生同等比例翻转，或干净原图 \(\pm 1\text{ px}\) 微扰已能解释）**？

- **去掉通信约束后还剩什么**：去掉带宽/渐进分包约束后，接收端直接一次性获得完整码率或无损原图，不存在“接收端已持有低码率正确旧答案却被后续精化包覆写”的因果冲突，也不存在共享前缀增量功率归一化与独立整帧重编码之间的分歧。

### 1.2 数据选择、独立源单位与留出集封存

1. **轨道 A（真实扫描文档字母数字事实保真）**：
   - **新增外部公开源 `DS-EXT-FUNSD-FORMS`**（[FUNSD 官方源](https://guillaumejaume.github.io/FUNSD/dataset.zip)，原始 ZIP `SHA256 = c31735649e4f441bcbb4fd0f379574f7520b42286e80b01d80b445649d54761f`）：真实噪声扫描英文行政/科技表单，人工标注字段框与精确转写。以**单份物理表单文档（`form_id`）**为唯一独立单位，每份文档至多抽取 1 个确定性内部单行字段（4–14 位字母数字），开发验证集 `dev_val = 121` 份表单（校准集 `dev_cal = 25` 份）；官方 `testing_data` 50 份表单锁定为 `confirm_holdout`（`SHA256 = 4c57534da83b76055ee741e76ca583515ddbf1145d886e0c64ba5532eeffe145`，`100% SEALED_NOT_RUN`）。
   - **真实票据伴随源 `DS-EXT-CORD-V2`**（CC-BY-4.0）：以**单张物理扫描票据（`receipt_id`）**为唯一独立单位，每张票据至多抽取 1 个确定性内部单行字段，开发验证集 `dev_val = 66` 张票据（校准集 `dev_cal = 16` 张）；官方 `test.parquet` 锁定为 `confirm_holdout`（`SHA256 = 00534d6480453e2ed50da4a6c7e00c9a4eae56284968d74a86b01d80b445649d54761f` 见证书 `00534d64...`，`100% SEALED_NOT_RUN`）。
   - 两套文档源按各自排序后的 `dev_val` 确定性取前 `60` 份 `FUNSD` 表单与前 `40` 张 `CORD-v2` 票据，合计 **`100` 份完全独立的真实扫描文档**。发送端传输围绕该字段中心的自然 1:1 \(256\times 256\) 原比例图像块（不掩盖周围上下文、不拉伸变形）；读出阶段才提供目标字段框以匹配 `PP-OCRv4` 主读出器（`1.0x` 原尺度）与独立多尺度复核读出器（`1.25x` 双三次重采样独立推理）。
2. **轨道 B（自然场景主导目标精确计数事实保真）**：
   - **`DS-COCO2017-UNEXPOSED-R15`**：严格剔除历史已暴露的全部 `717` 个文件名（`coco256_val200`、`rng(42)[:120]` 及历史 manifest），按**原始自然场景照片（`coco_image_id`）**为唯一独立单位，取前 `48` 张排序锁定的 `dev_val` 照片（`coco_image_id` 升序前 48 张，校准集取 `dev_cal` 前 `24` 张；`confirm_holdout = 200` 张 `SHA256 = 78e5d59c...` 保持 `100% SEALED_NOT_RUN`）。
   - 真值为 `instances_val2017.json` 中非拥挤（`iscrowd == 0`）主导前景类别的精确实例个数 \(c_i \in [1, 6]\)。采用**两套架构不同的冻结目标检测器**：主读出器 `FasterRCNN-ResNet50-FPN-v2`（阈值 `0.50`）与独立复核读出器 `MaskRCNN-ResNet50-FPN-v2`（阈值 `0.50`）。

### 1.3 配对分支、可见信息与完整计费账本

- **发送端可见信息**：原图 \(x\)、冻结编码器及信道统计（目标 SNR / 码率）；**严禁在任何可部署分支读取 OCR/检测真值或测试标签**（仅离线神谕上界 `U1_sender_1bit_flag` 允许发送端本地解码并比较自身读出一致性，单列计入 `+1 bit` 与发送端解码+读出计算成本）。
- **接收端可见信息**：已收到的码流/复符号、显式计费控制头、缓存的旧前缀重建图及本地冻结读出器输出。

| 编解码器与分支 | 物理含义 | 前向有效载荷 | 头部/控制与 CRC 计费 | 总计费与可部署性 |
| :--- | :--- | :--- | :--- | :--- |
| `VAR_P8`（中层前缀） | 同次编码累加尺度 `1..8`（至 \(10\times 10\)，255 码字） | `3,060 bit` | `16 bit` 头 + `16 bit` CRC | `3,092 bit`（可部署基准前缀） |
| `VAR_P9`（高层前缀） | 同次编码累加尺度 `1..9`（至 \(13\times 13\)，424 码字） | `5,088 bit` | 2 包共 `64 bit` 头+CRC | `5,152 bit`（可部署高层前缀） |
| `VAR_Q10`（全量量化精化） | `VAR_P9` 追加末层 \(16\times 16\) 量化残差（共 680 码字；逐项断言前 424 码字与 `P9`、前 255 码字与 `P8` 100% 恒等） | `8,160 bit` | 3 包共 `96 bit` 头+CRC | `8,256 bit`（无噪 & 配对增量位 `BER=0.005`） |
| `VAR_D10`（零信令半幅阻尼） | 接收端对末层量化残差乘固定系数 `0.5`（`P8->Q10` 对 `9..10` 层乘 `0.5`） | `8,160 bit` | 同 `VAR_Q10`（`+0 bit`） | `8,256 bit`（零额外信令基线） |
| `VAR_C10`（连续残差机制对照） | 用未量化连续残差替代离散码本最近邻，经同一 `quant_resi` 卷积解码 | 连续浮点 | 仅离线机制消融 | **不可部署机制对照**（区分 \(H_1\) vs \(H_0\)） |
| `Swin_P32`（基础包） | `SwinJSCC SA&RA` 单次编码（`rate=96`）取前 32 通道按基础包自身功率归一化发送 | `4,096` 复符号 | `320 bit` 掩码 + `32 bit` 功率 + `16 bit` CRC = `368 bit` | `4,096` 复信道使用 + `368` 控制位 |
| `Swin_Nested96`（共享前缀精化） | **严格复用已接收的 `Swin_P32` 符号**，仅追加第 `33..96` 通道按增量包功率归一化发送 | 累计 `12,288` 复符号 | 2 包共 `736` 控制位 | 增量仅 `8,192` 复符号（无噪 & 配对 `8 dB` AWGN） |
| `Swin_Indep96`（独立重编码） | 独立调用 `encoder(x, snr, rate=96)` 并按 96 通道整帧联合功率归一化重新发送全帧 | 单帧 `12,288` 复符号（若继 `P32` 后重发则累计 `16,384`） | 单帧 `368` 控制位（继发累计 `736`） | 独立整帧重编码对照（共享完全相同空间-通道噪声抽样） |

### 1.4 前置门禁、主指标与去留标准（遵循 `R14-F13` 先验门禁顺序）

1. **前置门禁 `G1_unit_independence`**：全部评测样本与历史已用集合及留出集 `ID / SHA-256` 交集严格等于 `0`，每份文档/每张原图严格只计 `1` 个独立统计单位。
2. **前置门禁 `G2_clean_readout_reliability`**：在运行任何确认性推断前，先测干净原图重复推理一致性（要求 `100%` 确定性重复）及干净原图 `+1 px` 微扰稳定性（要求两读出器在原图上的双读出一致正确子集比例 \(\ge 35\%\)，且 `+1 px` 微扰在双确认干净正确样本上的翻转背景率记录为显式零假设基线 \(b_{\pm 1\mathrm{px}}\)）。
3. **主指标与判别门槛**：
   - 以各轨道完整验证集 \(N\) 为分母，完整报告 `P(对->错)`、`P(错->对)`、净准确率变化 `P(错->对) - P(对->错)`、旧答案正确条件下的条件损失率、以及**核心反常率 `R_anom`**：**双读出器共同确认“前缀对 \(\to\) 精化错”且同时满足 \(\Delta\text{PSNR} > 0\) 与 \(\Delta\text{LPIPS} < 0\)** 的样本占整集 \(N\) 的比例。
   - **`G3_phenomenon_exists`**：至少一条主链路（`VAR P8/P9 -> Q10` 或 `Swin P32 -> Nested96`）的整集对变错率 `P(对->错) >= 2.0 pp`（`1/50`），且双读出确认的感知改善伴随事实消失率 `R_anom` 严格高于干净 `+1 px` 双确认微扰背景率。
   - **`G4_budget_and_prefix_identity`**：代码内逐样本硬断言 `VAR_Q10` 的前 255/424 个码字索引与 `VAR_P8/P9` 逐位相等、`Swin_Nested96` 的前 32 通道接收符号与 `Swin_P32` 逐元素相等、且任何可部署基线零访问真值。
   - **`G5_quantization_attribution`**：在 `VAR` 对变错样本中，检验未量化连续残差 `VAR_C10` 能否恢复至少 `50%`（`1/2`）的事实损失（区分离散量化破坏 \(H_1\) 与连续残差固有限制 \(H_0\)）。
   - **`G6_survives_zero_bit_killer_baselines`**：检验零额外比特可部署接收规则（`keep_old`、`confidence_select`、`dual_reader_consensus`、`VAR_D10`）是否已消除 `\ge 80%`（`4/5`）的对变错损失并保留 `\ge 90%`（`9/10`）的错变对收益；若零训练简单规则已吞噬绝大部分空间，则诚实收窄主张，不强行训练复杂新网络！

---

## 二、`EXP-R15-02`：相同离散 `VQ-VAE` 压缩误码下，视觉模型容忍度差异是否由分块相位决定？

### 2.1 会改变去留的核心问题与竞争解释

在官方 10 尺度 `VAR VQ-VAE`（基础受保护前缀尺度 `1..9` 共 `424` 码字 = `5,088 bit`，叠加末层 \(16\times 16\) 空间精化码字晶格尺度 `10` 共 `256` 码字 \(\times 12\text{ bit} = 3,072\text{ bit}\)，合计 `8,160 bit/图`）与作用在末层 \(16\times 16\) 空间晶格上的配对信道码字比特翻转（`BER in {0.0, 0.05, 0.15}`）下，重建图像统一双三次缩放至 \(224\times 224\)（此时末层每个 VQ 码字误差块精确占据 \(14\times 14\) 像素，与 `ViT/14` 的 \(16\times 16\) patch 采样晶格 **1:1 同周期锁定**，且 `BER=0` 基础重建达 ~`29.5 dB` 避免地板坍缩）：
- **\(H_2\)（空间令牌分块相位混叠 Patch-Grid Phase Aliasing）**：仅在接收端对同一 \(224\times 224\) 重建图施加循环整数像素平移 `0 px`（网格对齐）、`+7 px`（半个 `ViT-14` patch 反相错位，令每个码字块边界横跨 4 个相邻令牌）、`+14 px`（整块平移周期恢复），严格保持**码流、像素直方图与二维傅里叶幅度谱 100% 不变**，同为 `14×14` 分块的 **`CLIP ViT-L/14`** 与 **`DINOv2-wReg-B/14`** 的容忍度或退化差距会出现“半周期偏离、整周期恢复”的周期律；而非对称周期的 **`SigLIP2-B/16`**（`16×16` patch）与纯卷积无分块的 **`ResNet-18`** 不呈现 `14 px` 周期共振。
- **\(H_1\)（频谱与纹理快捷偏置 Spectral/Texture Shortcut Bias）**：模型间容忍度排序与退化幅度对分块相位 `0 / +7 / +14 px` 基本不变，容忍度差距主要由高频块伪影谱能量或通道均值/方差漂移驱动，且独立校准的**弱高斯低通滤波**或**通道统计重对齐**可恢复弱模型大部分额外损失。

### 2.2 数据选择、独立物理单位与无泄漏原型构建

- 使用零历史视觉调参暴露的 **`DS-EXT-GTSRB-TRACKS`**（[gtsrb_flow_dev.json](../audits/R15_split_verification_report.json)，确认集 `260` 个物理路牌 `SHA256 = d9a01016...` 保持 `100% SEALED_NOT_RUN`）。
- **天然独立单位**：唯一物理路牌轨迹 `track_uid`（零跨轨迹字节重复）。
- **确定性类别子集锁定（零事后挑选）**：严格仅根据 `fit` 划分样本数筛选 `fit_count >= 24` 的全部主干交通标志类别（共 `8` 类：`[1, 2, 4, 5, 10, 12, 13, 38]`，`n_fit = 224`；校准参数 \(\sigma^*\) 仅在 `design` 划分前 `40` 个合格轨迹上选定，`val` 划分中属于该 `8` 类的全部 `109` 个独立物理路牌轨迹 **100% 全量评估，零子抽样**！）。

### 2.3 主指标、最具杀伤力基线与去留标准

- **主指标**：四套冻结视觉主干（`CLIP ViT-L/14`、`DINOv2-wReg-B/14`、`SigLIP2-B/16`、`ResNet-18`）在共享重建图像上的最近余弦原型 Top-1 准确率 \(A_m(\text{BER}, \phi)\) 及特征余弦失真 \(1 - \cos(f_m(I_{\mathrm{clean}}^{(\phi)}), f_m(\hat{I}_{\mathrm{BER}}^{(\phi)}))\)。定义相位二阶周期混叠对比度（Half-Period Phase Contrast）：
  \[
  \Delta_{\mathrm{alias}, m}(\text{BER}) = A_m(\text{BER}, +7\text{px}) - \frac{1}{2}\Big(A_m(\text{BER}, 0\text{px}) + A_m(\text{BER}, +14\text{px})\Big),
  \]
  以及 `CLIP` 对 `DINOv2` 的信道容忍度差距 \(G(\text{BER}, \phi) = L_{\mathrm{CLIP}}(\text{BER}, \phi) - L_{\mathrm{DINO}}(\text{BER}, \phi)\)，其中 \(L_m(\text{BER}, \phi) = A_m^{\mathrm{clean}}(\phi) - A_m(\text{BER}, \phi)\)。
- **最具杀伤力基线**：
  1. `KB1_gaussian_lowpass`：在 `design` 划分校准选定单一弱高斯滤波核 \(\sigma^* \in \{0.5, 0.8, 1.2\}\text{ px}\)（`0 bit` 边信息，无需测试原图）；
  2. `KB2_channel_stats_realign`：利用 `fit` 干净图像全局 RGB 均值/标准差对接收重建图做零测试泄漏通道均值方差重对齐（`0 bit` 边信息）。
- **判别门槛**：
  - `G1_track_independence`：`fit / design / val / confirm_holdout` 物理 `track_uid` 交集为 `0`，且循环平移前后 2D FFT 幅度谱最大相对误差 `< 1e-5`；
  - `G2_clean_prototype_baseline`：四套主干在干净原图 `0 px` 与 `+14 px` 上的基础准确率均显著高于随机猜测（`\ge 40%`）且干净平移自身漂移 `< 3.0 pp`；
  - `G3_inter_model_tolerance_gap`：`0 px` 对齐下 `CLIP ViT-L/14` 与 `DINOv2-wReg-B/14` 在 `VQ + BER=0.15` 下的总准确率退化差距 \(|G(0.15, 0\text{px})| \ge 5.0\text{ pp}\)（`1/20`）；
  - `G4_phase_aliasing_periodicity`：`+7 px` 半块错位使模型间退化差距变化至少 `3.0 pp`（`3/100`），且 `+14 px` 整块平移恢复至 `0 px` 差距的 `1.5 pp`（`3/200`）以内，同时物理路牌聚类配对 bootstrap 95% 置信区间排除零；
  - `G5_not_explained_by_lowpass`：弱高斯低通或通道统计重对齐未能消除 `\ge 80%`（`4/5`）的弱模型额外损失，或滤波后半块相位效应依然显著保留。

---

<!-- R15_EXECUTABLE_CONSTANTS_JSON_START -->
```json
{
  "EXP-R15-01": {
    "experiment_id": "EXP-R15-01",
    "funsd_dev_val_units": 60,
    "cord_dev_val_units": 40,
    "coco_dev_val_units": 48,
    "coco_dev_cal_units": 24,
    "var_vocab_size": 4096,
    "var_bits_per_token": 12,
    "var_p8_tokens": 255,
    "var_p9_tokens": 424,
    "var_q10_tokens": 680,
    "var_noisy_ber": "1/200",
    "swin_base_channels": 32,
    "swin_refined_channels": 96,
    "swin_awgn_snr_db": 8,
    "min_right_to_wrong_rate": "1/50",
    "min_cont_residual_recovery_share": "1/2",
    "simple_rule_loss_elimination_cap": "4/5",
    "simple_rule_gain_retention_cap": "9/10",
    "n_bootstrap": 4000,
    "alpha_one_sided": "1/40"
  },
  "EXP-R15-02": {
    "experiment_id": "EXP-R15-02",
    "min_fit_tracks_per_class": 24,
    "n_design_cal_cap": 40,
    "vq_single_scale_grid": 16,
    "vq_total_bits_per_image": 8160,
    "vq_scale10_bits_per_image": 3072,
    "vit_input_size": 224,
    "vit14_patch_size": 14,
    "shift_aligned_px": 0,
    "shift_half_patch_px": 7,
    "shift_full_patch_px": 14,
    "ber_low": "1/20",
    "ber_high": "3/20",
    "min_clean_acc": "2/5",
    "min_tolerance_gap_pp": "1/20",
    "min_half_patch_shift_delta_pp": "3/100",
    "max_full_patch_return_err_pp": "3/200",
    "lowpass_recovery_cap": "4/5",
    "n_bootstrap": 4000,
    "alpha_one_sided": "1/40"
  }
}
```
<!-- R15_EXECUTABLE_CONSTANTS_JSON_END -->
