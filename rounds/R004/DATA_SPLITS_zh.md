# R004 数据来源、独立信源分组与跨轮零交集说明（DATA_SPLITS_zh.md）

> **跨轮治理原则（执行总指令第四节）**：先按科学主张选择具备对应真值标注的公开数据源，再按真实物理独立信源单位（门牌数字图、说话人、原始自然图像、原始网络文档 `doc_id`）切分校准、开发评估与物理封存留出集，并用 SHA-256 逐文件校验跨集与跨轮零重合。历史污染集（`COCO`、`Kodak24`、`ImageNet` 本地子集、`DAVIS`）与 `R001` 已一次性消耗的 `SVHN test_32x32` 留出集在本轮**零复用**。

---

## 一、四项决胜实验的数据集选择依据与四套加密零交集证书

| 实验 | 公开数据源与官方链接 | 为什么选它（能验证什么 / 不能验证什么） | 物理独立统计单位 | 校准 / 训练集 | 开发评估集 (`dev_eval`) | 物理封存留出集 (`holdout_locked`) | 跨集/跨轮重合核验证书 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R004-EXP1` | 1. **Stanford SVHN `train_32x32.mat`** (http://ufldl.stanford.edu/housenumbers/)<br>2. **MNIST `t10k`** (https://storage.googleapis.com/cvdf-datasets/mnist/) | `SVHN train_32x32` 提供未参与 `R001`（仅用 `test_32x32`）的同域真实街景数字，`MNIST t10k` 提供均衡十类跨域手写数字以检验先验斜率与 OOD 编码器健康边界；不能外推至多词长文本 OCR。 | 不重叠对称数字图像对（每图至多入一对）及独立 `16` 块帧 | `SVHN`: `900` 图（`450` 对）<br>`MNIST`: `900` 图（`450` 对） | `SVHN`: `1,800` 图（`900` 对）<br>`MNIST`: `1,800` 图（`900` 对） | `SVHN`: `1,800` 图（`900` 对）<br>`MNIST`: `1,800` 图（`900` 对） | [splits_exp1_cert.json](splits_exp1_cert.json)<br>（**自动检出并剔除官方 `train_32x32` 与 `test_32x32` 间 `1` 张逐字节重复图**，与 `R001` 全部 `26,032` 图重合严格为 `0`） |
| `R004-EXP2` | 1. **OpenSLR 31 Mini-LibriSpeech** (https://www.openslr.org/31/)<br>2. **AudioMNIST `48 kHz` 60 Speakers** (https://github.com/soerenab/AudioMNIST) | 严格继承 `R003-EXP1` 不共享说话人划分，并为每名说话人新增 `7` 条**同说话人、不同内容、零文件复用**的真实录音支撑无捷径 `8AFC` 内容检索；不能声称覆盖非英语/非数字自由对话。 | 不共享说话人的独立源对 (`disjoint_speaker_pair`) | 首 `4` 对用于固定延迟与包络码本预检 | `28` 对（`56` 名独立说话人 × 每人 `8` 条不重叠候选录音） | `15` 对（`30` 名独立说话人 × 每人 `8` 条不重叠候选录音，**严守七条串联解锁死律**） | [splits_exp2_cert.json](splits_exp2_cert.json)<br>（跨对说话人共享 `0`，跨候选与跨集音频 SHA-256 重合 `0`） |
| `R004-EXP3` | **UC Berkeley BSDS300** (https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/) | 含丰富自然细结构、真实窄缝与背景掩码，可与 `R003-EXP4` 逐锚点严格配对剥离 `8×` VAE 混叠与扩散 UNet 闭合；`SD1.5` 预训练于公开网络图像，故必须配对传统形态学闭运算对照。 | 原始自然图像 (`image_id`) | `50` 张 `dev_cal` | `100` 张 `dev_eval`（`1,200` 对平衡细桥/窄缝锚点） | `100` 张官方 `test` 图像（仅在参数冻结后一次性解锁确认） | [splits_exp3_cert.json](splits_exp3_cert.json)<br>（与 `R001/R002` 图像 SHA-256 重合 `0`，开发与测试重合 `0`） |
| `R004-EXP4` | **Universal Dependencies English-EWT (`UD-English-EWT`)** (https://universaldependencies.org/treebanks/en_ewt/index.html) | **前四轮首次启用的全新外部自然语言树库**（`1,174` 篇显式 `# newdoc id` 网络文档，覆盖 5 类网络体裁并带金标准 `UPOS=NUM/PROPN` 与 `Polarity=Neg` 离线评测真值）；因公开网络文本可能重合大模型预训练，故本实验严格使用 `lm_train` 拟合的可审计 5-gram 先验而不声称大模型幻觉。 | 原始文档 (`doc_id`) | `lm_train`: `440` 篇（`182,151` 词）<br>`dev_cal`: `100` 篇（`22,427` 词） | `318` 篇官方 `dev` 文档（`25,148` 词） | `316` 篇官方 `test` 文档（`25,094` 词） | [splits_exp4_cert.json](splits_exp4_cert.json)<br>（四组 `doc_id` 交集严格为 `0`） |

---

## 二、最小可复现数据切分与证书核验命令

```bash
"$PY" rounds/R004/scripts/prepare_r004_splits.py \
  --local_dir "$LOCAL_STATE_DIR" \
  --cert_dir rounds/R004 \
  --only all
```
