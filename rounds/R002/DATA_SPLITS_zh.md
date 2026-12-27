# R002 脱敏数据来源、独立物理分组与零交集留出集核验说明（DATA_SPLITS_zh.md）

本轮严格执行第四节数据纪律：**先回答零本地缓存下的理想数据，再从官方公开源获取未污染新模态样本**。本轮三项实验**零复用**任何受历史多轮调参污染的自然图像与视频子集（`COCO`、`ImageNet`、`Kodak24`、`DAVIS`），亦**零复用** `R001` 第五阶段已一次性确认消耗的 `SVHN test_32x32.mat` 留出池。

切分脚本见 [prepare_r002_splits.py](scripts/prepare_r002_splits.py)，脱敏核验证书见 [splits_exp1_cert.json](splits_exp1_cert.json)、[splits_exp2_cert.json](splits_exp2_cert.json) 与 [splits_exp3_cert.json](splits_exp3_cert.json)。所有原始数据与物理隔离留出集清单仅存放在本地非版本控制目录 `<LOCAL_STATE_DIR>/splits/R002/holdout_locked/`。

---

## 一、三项实验的数据源、物理分组单位与零交集证书摘要

| 实验编号 | 官方公开数据源与链接 | 许可 / 模态 | 关键真值标注 | 物理独立聚类单位 | 开发探索集 (`dev_explore`) | 物理锁定确认集 (`holdout_confirm`) | 跨组交集与防泄漏核验 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R002-EXP1` | **OpenSLR 31 Mini-LibriSpeech** (`dev-clean-2`，https://www.openslr.org/31/ ) + 冻结 `EnCodec 24 kHz` | CC-BY 4.0 · 16 kHz 无损 FLAC 连续英语真实语音（重采样至 24 kHz） | 原始连续语音波形与完整说话人/章节元数据 | **`speaker_id`**（严禁同一说话人的不同语句跨校准/评估/确认集拆分） | `16` 名说话人（`6` 名校准说话人 `196` 句 + `10` 名评估说话人 `407` 句，共 `603` 句） | `10` 名独立说话人（`486` 句，物理隔离锁定） | `speaker_id` 交集 = `0`<br>`utterance_id` 交集 = `0`<br>音频 SHA-256 交集 = `0` |
| `R002-EXP2` | **Middlebury Stereo Datasets** (`2005` + `2006` 官方 `ThirdSize` 双视角集，https://vision.middlebury.edu/stereo/data/ ) | 学术公开基准 · 双目 RGB 图像对与真实视差图 | 左右相机原始无损 `view1.png` / `view5.png` 及结构光/激光亚像素真实视差 `disp1.png`（`1/3 px` 精度） | **物理场景族 `scene_family`**（将 `Baby1..3`、`Cloth1..4`、`Rocks1..2` 等共用道具场景整体绑定在同一划分内，杜绝近重复道具跨组泄漏） | `9` 个独立物理场景族、共 `15` 个立体场景（`7` 个校准场景 + `8` 个评估场景） | `8` 个独立物理场景族、共 `12` 个立体场景（物理隔离锁定） | `scene_family` 交集 = `0`<br>`scene_id` 交集 = `0`<br>图像/视差 SHA-256 交集 = `0` |
| `R002-EXP3` | **ChartQA 官方原始图表 PNG 像素图像** (`val/png` + `test/png` + `human` 问答，https://github.com/vis-nlp/ChartQA ) | GPL-3.0 · 原始 RGB 图表栅格图像 + 人工问答 | 原始图表像素图像（`1,105` 张唯一 PNG）+ 人工问题与精确答案文本 | **`table_cluster_id`**（1:1 严格继承 `R001` 底层表 `table_sha256` 隔离边界，且**清单物理剥离全部 CSV 路径**，收发端仅能接触原始 PNG 像素） | `552` 个图表簇（`300` 题校准 + `806` 题评估，共 `1,106` 题） | `551` 个未触碰图表簇（`1,102` 题，物理隔离锁定） | `table_cluster` 交集 = `0`<br>`png_sha256` 交集 = `0`<br>`csv_paths_exposed = false` |

---

## 二、本轮主动拦截并修复的跨源隐式重复风险（法医核验记录）

1. **`ChartQA` 不同 CSV 字节对应完全相同 PNG 图像的隐式跨集重合**：
   - 在 `R001` 中，`ChartQA` 按底层 CSV 文件字节 `table_sha256` 与 `table_stem` 切分时跨集交集精确为 `0`；但在本轮核对 `1,105` 张原始图表 PNG 的字节摘要 `png_sha256` 时，[prepare_r002_splits.py](scripts/prepare_r002_splits.py) 捕获到锁定留出集中的 1 张图表（对应 `val_0036`、`val_0037` 两题）与 `R001` 开发集某表的 PNG 像素摘要完全相同。
   - **修复处置**：严格遵循“凡已在开发集出现过的源图绝不留入确认集”原则，直接从 `R002` 的 `holdout_locked` 清单中剔除该碰撞图表（留出集从 `552` 簇缩减为 `551` 簇 / `1,102` 题），使跨组 `png_sha256` 交集恢复严格为 `0`。
2. **`Middlebury 2006` 同名编号道具族防近重复分组**：
   - 官方 `2006` 集包含 `Baby1/2/3`、`Bowling1/2`、`Cloth1/2/3/4`、`Lampshade1/2`、`Midd1/2`、`Rocks1/2`、`Wood1/2` 等共享背景布料或核心物体的同族场景；本轮未按单个 `scene_id` 随机切分，而是按去除末尾数字的 `scene_family`（共 `17` 个独立物理族）整体聚类切分与重采样。
