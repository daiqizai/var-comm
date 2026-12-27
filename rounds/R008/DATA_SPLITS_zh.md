# R008 数据来源、物理独立聚类单位与零交集留出集核验说明（DATA_SPLITS_zh.md）

本轮为第二组四轮循环的终审挑战轮，严格执行第四节数据纪律：**全部 4 项实验均引入此前轮次（`R001–R007`）从未触碰过的全新官方外部公开数据源（`DS-030` 至 `DS-034`），在读取任何实验指标前完成原始文件损坏排查、物理独立单位绑定与零交集哈希切分**。

确定性切分与核验脚本见 [prepare_r008_splits.py](scripts/prepare_r008_splits.py)，脱敏零重叠证书见 [splits_exp1_cert.json](splits_exp1_cert.json)、[splits_exp2_cert.json](splits_exp2_cert.json)、[splits_exp3_cert.json](splits_exp3_cert.json) 与 [splits_exp4_cert.json](splits_exp4_cert.json)。所有原始数据与 `holdout_locked` 清单仅存放在本地非版本控制隔离目录。

---

## 一、四项终审实验的数据源、物理独立单位与零重叠划分表

| 实验编号 | 零缓存理想数据需求 vs 官方公开数据源 | 许可与核验规模 | 一级物理独立聚类单位 | 开发与内部锁定验证集 (`dev_only`) | 物理封存确认集 (`holdout_locked` / 跨域盲测) | 跨组交集与防泄漏核验 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R008-EXP1`**<br>（`DS-030`，新引入） | 需真实野外固定相机背景跳变、官方跨地点划分与物种框标注 → **LILA BC Caltech Camera Traps** (https://lila.science/datasets/caltech-camera-traps ) | CDLA-Permissive-1.0 · `85` 个带有效边界框的独立野外物理相机地点（每地点每个触发序列 `seq_id` 至多取 `1` 帧唯一原图） | **物理野外相机地点 `location_id`**（同一地点全部连拍与触发序列整体归属同一分区） | `56` 个官方 `train` 地点切为：`32 dev_train` 已见地点 + **`24 dev_eval` 内部未见新地点** | **`29` 个官方 `val` 未见相机地点**（物理封存） | `location_id` 交集 = `0`<br>`seq_id` 交集 = `0`<br>JPEG SHA-256 交集 = `0` |
| **`R008-EXP2`**<br>（`DS-031` + `DS-032`，新引入双域） | 需数千名独立人类用户对共同类别的连续实数评分以消除粗整数平分并检验跨群体泛化 → **UCI Travel Review Ratings `#485`** (https://archive.ics.uci.edu/dataset/485/travel+review+ratings ) + **UCI Travel Reviews `#484`** (https://archive.ics.uci.edu/dataset/484/travel+reviews ) | CC BY 4.0 · `#485` 清洗后 `5,454` 名欧洲用户 × `24` 类地点；`#484` `980` 名东亚用户 × `10` 类目的地 | **原始独立用户 `user_id` 组成的互斥 `64` 人委员会**（严禁以重叠重采样委员会虚增自由度） | `#485`：`1,536 dev_train` 用户（`24` 个互斥委员会）+ **`1,920 dev_eval` 用户（`30` 个互斥 `64` 人委员会）** | `#485` **`1,998 holdout_locked` 用户（`31` 个互斥 `64` 人委员会，物理封存）**；另含 `#484` 东亚 `980` 用户（`15` 个委员会，零调参跨域集） | `user_id` 交集 = `0`<br>`committee_id` 交集 = `0`<br>双数据集跨地域独立 |
| **`R008-EXP3`**<br>（`DS-033`，新引入） | 需多受试者原始高采样率六轴连续惯性波形（含稳态动作与姿态切换真值） → **UCI HAPT `#341`** (https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions ) | CC BY 4.0 · `30` 名人类受试者（`user01..user30`），`61` 段 `50 Hz` 原始三轴加速度+三轴角速度连续记录及 `1,214` 段活动/转换标注 | **人类受试者 `participant_id`**（同一人的全部实验段与时间块严格绑定） | `18` 名受试者（`6 dev_train` + **`12 dev_eval`**） | **`12` 名独立受试者**（物理封存） | `participant_id` 交集 = `0`<br>原始记录文件 SHA-256 交集 = `0` |
| **`R008-EXP4`**<br>（`DS-034`，新引入三部署） | 需 `20 s` 高时间分辨率真实面对面物理接触事件流 → **SocioPatterns** 三大物理部署：`Workplace InVS` (https://sociopatterns.org/datasets/contacts-in-a-workplace/ )、`SFHH Conference` (https://sociopatterns.org/datasets/sfhh-conference-data-set/ )、`High School 2013` (https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/ ) | `Workplace` 与 `SFHH` 为 CC0 1.0；`High School` 为 CC BY-NC-SA · 分别含 `92`、`403`、`327` 个物理节点及 `9,827`、`70,261`、`188,508` 条接触记录 | **独立物理场所部署**（场所内机制检验按非重叠 `1 hour` 物理时间窗聚类，不跨场所虚报总体置信区间） | `Workplace InVS`（开发）+ **`SFHH Conference`（跨场所机制验证）** | `High School 2013`（物理封存；遵守阶段三裁决，因部署总数仅 3 个，本轮锁定为不解锁机制终审） | 物理部署、人员与时间窗交集 = `0` |

---

## 二、切分前主动发现并修复的原始数据质量与防近重复风险

1. **`UCI Travel Review Ratings #485` 原始 CSV 两行格式损坏拦截**：在切分前逐行解析官方 `google_review_ratings.csv`（共 `5,456` 名用户行）时发现，`User 1348`（空字段 `''`）与 `User 2713`（制表符粘连 `'2\t2.'` 导致列移位）存在原始 CSV 损坏。`prepare_r008_splits.py` 在哈希切分前确定性剔除这 2 行损坏记录並记录其原始行号，对剩余 `5,454` 名完整有效用户按 `1,536 / 1,920 / 1,998` 切分，杜绝静默错列解析。
2. **`Caltech Camera Traps` 连拍触发序列（`seq_id`）近重复去重**：野外红外相机每次触发会连续抓拍多帧背景完全一致的连拍图像；抽样与切分脚本首先按物理 `location` 严格对齐官方 `CaltechCameraTrapsSplits_v0.json`，其次在每个触发事件 `seq_id` 内仅保留唯一首帧代表图，确保任意两张评估图像既不共享未见相机背景（跨集），也不来自同一次动物触发连拍（集内）。
