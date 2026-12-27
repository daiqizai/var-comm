# 历史项目谱系、失败记录、数据血缘与冻结模型资产全面审计报告（R1-E）

- **审计时间**：2026-12-27 22:05 (+08:00)
- **审计范围**：`$WORKSPACE_ROOT`（个人工作区下全部历史语义通信仓库、分支与实验目录；已严格排除今日并行活跃的其他工作树与 `rounds/round1/proposals/`，确保在 A–D 盲态提案全部收卷前零泄漏）
- **原始证据日志**：`runtime/logs/audit_R1_E_history_and_data_audit_20261227_214823.log`（共执行 59 组只读脚本级 SHA-256 哈希、manifest 与结果交叉核验）

---

## 模块一：历史研究方向谱系与“已做 / 失败 / 死胡同”查重台账

| 历史方向族 | 代表目录（相对于 `$WORKSPACE_ROOT`） | 核心干预变量与研究对象 | 已验证结论、负面结果与死胡同（Stage 2 查重拦截依据） |
| :--- | :--- | :--- | :--- |
| **1. VAR 跨尺度渐进数字语义通信与重传** | `code/VAR_COMM` (`NeST-Com V1–V9`, `AdaToken`, `shared-codeword-fit`, `causal_retransmit_20261201`) | 固定符号预算 $N=1024/2048$ 下尺度级端点选择、共享码字、同尺度选块恢复、因果重传 | **负面/边界结论**：① `shared-codeword-fit` 因未超过单流 `S_FILL` 在 32 开发源门控处正式停止（`NO_GO`）；② `nextscale_selective_blocks`（220 包代理，4320 帧）判定 `NO_GO_STOP`；③ `causal_retransmit_20261201` 证明**固定无开销交织 + 固定保护**在 4 dB 下尾 P10 上反超原排列按需补发 `+1.181 dB`，叠加交织后按需补发仅余 `+0.208 dB` 且 DISTS 置信区间跨零。 |
| **2. VAR 蝴蝶令牌传播、多模态文本投毒与渐进早停保形认证** | `l1_l2_story_ideas_verify_20261226` (`pilot1..6`, `comsoc_c1..c5`) | `VAR-d16` 跨尺度令牌级联误差（蝴蝶效应）、虚拟 SNR 欺骗、真实文本摘要投毒、渐进早停多重检验幻觉膨胀、64QAM 双路径软解调、HDA 广播、突发干扰高斯化 | **已做正结果（禁止仅换皮复现）**：`pilot1/1b` 已完成 VAR 跨尺度错误扩散与非可加祖先门控验证（直接拦截本次盲态提案 `B2`）；`pilot3` 已验证多模态宽泛文本摘要在 8 dB 下的语义投毒；`pilot4/4b` 已完成渐进 HARQ 可选停止的秩-Copula 保形风险控制。<br>**严格证伪（死胡同）**：① `pilot2` 冻结 SwinJSCC 测试时虚拟 SNR 欺骗（逐图神谕较全局常数 LPIPS 仅改善 `0.00%–0.04%`）；② `pilot5` `CLIP ↔ DINOv2` 零训练相对坐标互通（COCO 64 维 `Recall@1` 仅 `11.7%`）。 |
| **3. 连续相关衰落协同传输与扩散/MIMO 路由** | `code/var-comm-l1l2-semcom-lab` (`Track A/B/C`, `ShellCSI`, `CommonFade`)、`external_l1_l2_parallel_verify_20261226` | 恒能量壳层免导频 (`ShellCSI`)、连续正相关特征同衰落 (`CommonFade`)、正交空谱路由 (`OrthoRoute`)、2-bit 谱熵嵌套 (`Matryoshka`)、空间失真-感知门控 (`Context-AdaRDP`) | **严格证伪（重要边界）**：① `ShellCSI` `0/99` 通过（无法观测复残差相位旋转，输正交导频 `1.85 dB`）；② **`CommonFade` `0/240` 通过**：连续特征虽在闭式上存在相关衰落符号反转，但**被“固定交织分集 + 利用源协方差的线性 LMMSE”在 240/240 条件全面击败**！（启示：同衰落命运绑定只有在**无统计协方差可线性插值的离散互补知识/关系绑定**中才可能战胜交织分集！） |
| **4. 接收端类别记忆、状态回退变化检测与 1-bit 共享反馈** | `analysis/prior_override_20261225`、`analysis/receiver_memory` (`20261225_video`, `gateway`, 等 20+ 子轮)、`analysis/112-两张图能共用一位反馈吗.md` | `ImageNetV2` 类别切换时历史 top-1 vs top-8 记忆位数、`Breakfast` 动作“先变后回”区间变化检测、两图共用 1-bit 反馈 | **已做与风险结论**：① 离散状态“先变后回（$0\to 1\to 0$）”与历史接收记忆冲突已在 `receiver_memory` 连续推进 5 轮以上（直接拦截提案 `A4` 与 `C-C`）；② `20261225_gateway` 发现等预算下简单“带索引峰值”网关基线与四点采样配对差跨零，且跨受试者（8 人校准 → 13 人测试）5% 误报阈值实际膨胀至 `16.9%–18.9%`。 |
| **5. 物理层重度 MIMO / OAMP / 视频漂移与历史反馈控制** | `camp_jscc_channel_adapt_20261214`、`twc_sdoamp_jscc_*`、`mimo_semvideo_driftfree_20261215`、`analysis/uap12..14` | 可学习低维发射功率/波束控制器、OAMP/Onsager、8×8 MIMO 视频状态-细节分离与记忆融合 | **负面结论（严禁重踩）**：① `camp_jscc` 证明补齐等物理信息（Equal-Information）闭式注水与解析 Ridge-MMSE 后，低维可学习发射标量控制器增益退化至 `-0.006 dB`；② `uap12` Bonn 实测信道上历史反馈控制器相对无反馈同资源系统仅 `+0.0279 pp`（区间跨零）；③ `mimo_semvideo_driftfree` 判定 `NO-GO`（相对等参数两帧降噪 B5 仅 `+0.150 dB`，前景 IoU 跨零，慢变信道倒退 `-1.51 dB`）。 |

---

## 模块二：数据集加载器、源样本 ID 血缘与跨分支污染台账

通过逐脚本提取样本文件名与 `CHW_RGB8` 字节级 SHA-256 校验，查明以下 **6 项高危样本重合与耗尽事实**：

1. **`ImageNet-Clean300` 与 `Ext400 / Ext200 / Ext100` 100% 像素级包含碰撞（本次新发现高危漏洞）**
   - 哈希比对确认：`imagenet_clean300.npz`（300 张 $256\times 256$ uint8 图像）的 **全部 300 个 `CHW_RGB8` SHA-256 摘要 100% 落在 `Ext400`（`load_ext400_with_labels()`）内部**（`CHW vs ext = 300`）！
   - 后果：历史多分支曾分别使用 `Clean300`、`Ext100`（`ext[:100]`）、`Ext200`（`ext[200:400]`）作为开发或外部测试集，二者绝非独立数据源，本轮全部归入**已暴露历史图像池**，严禁互作独立确认集。
2. **`VAR_COMM` ImageNet-val 体系（`common500` / `cal1000` / `development100` / `Fresh1000` / `historical1900_v1`）**
   - `common500` 在超过 20 个历史报告与分支中被反复用作主表评测；仓库自身的 `source_population_audit_v1.json` 已记录已暴露并集达 `24,621` 个源 ID（`20,000` 训练 parquet + `4,597` ImageNet-val + `24` Kodak），剩余未暴露 ImageNet-val 极少且与 VAR/VQ-VAE/DINOv2/CLIP 的 ImageNet-1K 类别分布同源。
3. **`public_vision_datasets` 同源与缩放衍生网（211,876 张衍生图精确溯源）**
   - `resized640_part1/2` 经前缀与 ID 核验，系以下原图的 640px 缩放副本：`coco2017/train2017`（`63,625` 张 `coco__` + `54,172` 张 `bg__`）、`openimages/pos`（`8,616` 张 `oid_pos__` + `39,384` 张 `portrait__`）、`openimages/neg`（`18,473` 张 `bg__oidneg_`）、`crowdhuman/train`（`14,981` 张 `crowd__`）。
   - `lvis_v1_train.json`（`100,170`）与 `coco_wholebody_train_v1.0.json`（`118,287`）与 `coco2017/train2017` 原图 ID **100% 重合**。
   - `COCO val2017`（共 5,000 张）中：历史 `coco256_val200.pt` 占用了按字典序排列的前 200 张（`000000000139.jpg` 起），`var-comm-l1l2-semcom-lab` 占用了 `rng(42).permutation(5000)[:120]`。若任何探索使用 `COCO val2017` 剩余图像，必须用脚本显式剔除上述已用 ID 并做 SHA-256 零交集断言。
4. **本地视频与动作序列使用记录**
   - `DAVIS`（90 段：`40 fit + 20 cal + 15 test + 15 davisdev`）、`Xiph`（26–30 段）、`HD720`（8–12 段）已在 `dir2_causal_video_binning_20261207`、`s2_plh_r1/r2`、`mimo_semvideo_driftfree` 与 `pilot6` 中多次用于分段调参与汇报。
   - `Breakfast`（按受试者切分）已在 `sem_stream4_20261213` 与 `receiver_memory` 中连续使用 5 轮。
5. **本地完全空白的数据缺口（必须引入外部公开权威数据集）**
   - 本地**零高密度票据/表单/图表文字与数字真值数据集**（无法直接诚实检验事实数字幻觉与 OCR 字符/金额错误）；
   - 本地**零结构化多跳问答与支撑证据数据集**（无法检验离散知识互补协同传输）；
   - 本地已连通 HuggingFace 官方源，已核验可按需拉取 **`naver-clova-ix/cord-v2`（CC-BY-4.0）** 与 **`xanhho/2WikiMultihopQA`（Apache-2.0）**，两者与本地历史视觉缓存 **100% 零交集**。

---

## 模块三：本地可直接零训练调用的冻结模型权重与环境清单

1. **主力 Python 环境**：`$WORKSPACE_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python`
   - 已装核心库：`torch 2.11.0+cu128`, `torchvision 0.26.0`, `timm 1.0.27`, `diffusers 0.38.0`, `open_clip 3.3.0`, `lpips 0.1.4`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `datasets`, `huggingface_hub 1.21.0`, `pandas`, `matplotlib`, `PIL`。
2. **已落盘冻结权重（无需重下大型骨干）**：
   - 生成与压缩骨干：`VAR-d16` (`var_d16.pth`, 1.24 GB) + `VQ-VAE` (`vae_ch160v4096z32.pth`, 436 MB)；`Stable Diffusion 1.5 FP16` (`sd15_fp16`)；`CovAlign-RAE DiT-B` + `DINOv2-wReg-B`；`SwinJSCC` (`SA&RA` 及 `AWGN/Rayleigh C96`)；视频 `CVST` (`cvst_0.015.pth`)。
   - 多模态与视觉评测/特征骨干：`CLIP ViT-L/14` (`clip-vit-large-patch14` / `ViT-L-14.pt`)、`SigLIP2-Base-Patch16-224` (`google/siglip2-base-patch16-224`)、`DINOv2 ViT-L/14` (1.16 GB) & `ViT-S/14` (`dino.pth`, 84 MB)、`ConvNeXt-Tiny`、`FasterRCNN / MaskRCNN / DeepLabV3`、`MViT-v2-S`、`DISTS`、`LPIPS`。

---

## 模块四：本轮反方审查与独立验证的 5 条硬性审计铁律

1. **拦截伪外部确认集**：严禁把 `Ext400/Ext200` 当作独立于 `Clean300` 的新数据，严禁把 `resized640` / `LVIS` / `COCO-WholeBody` 当作独立于 `COCO/OpenImages` 的新数据。
2. **拦截连续特征同衰落老路**：任何主张“相关信道/同块分组更优”的方案，必须正面回答为何不会被 `CommonFade` 中“交织分集 + 源协方差修复”击败。
3. **拦截等物理信息平凡基线吞噬**：自适应方案必须同时击败“开发集选出的最强固定策略”和“仅打乱（shuffle）适配条件、保持底层信道与预算逐样本完全一致”的配对对照。
4. **分母诚实铁律**：Bootstrap 与假设检验分母只能是**独立源单位**（独立原图 ID、独立票据文档、独立多跳问题、独立视频序列），严禁将多种子、多 SNR 或 $16\times 16$ 空间块展开充当独立样本量。
5. **预留未污染确认集**：所有进入 Stage 4 的问题必须提前用脚本切分互不相交的 `cal/dev` 与 `confirm_holdout` 源 ID 清单并写出 SHA-256 校验，Stage 4 初筛绝对禁止读取 `confirm_holdout`！
