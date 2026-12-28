# R010 数据来源、物理独立聚类单位与零交集留出集核验说明（DATA_SPLITS_zh.md）

本轮为第三组四轮主题循环第 2 轮（`R010` 跨学科机制迁移轮），严格遵循总指令第四节数据与独立验证纪律：**获批进入阶段四实证的两项正交实验全部采用此前九轮（`R001–R009`，`DS-001..DS-038`）从未触碰过的官方外部公开数据源（`DS-039` 与 `DS-040`），在运行任何训练或测试前完成官方 `SHA-256` 校验、历史同源身份排查、字节级去重与物理实体零重叠切分**。

确定性切分与零交集验证脚本见 [prepare_r010_splits.py](scripts/prepare_r010_splits.py)，脱敏数字证书见 [splits_exp1_cert.json](splits_exp1_cert.json) 与 [splits_exp2_cert.json](splits_exp2_cert.json)。所有原始 EDF/FLAC 数据与 `holdout_locked` 清单均物理隔离于本地非版本控制目录，阶段四实验进程仅被授予 `dev_only` 清单读取权限。

---

## 一、两项实验的理想数据对照、官方公开来源与零重叠划分表

| 实验编号 | 零缓存理想数据需求 vs 官方公开数据源 | 许可与核验规模 | 一级物理独立聚类单位 | 开发与校准集 (`dev_only`) | 物理封存确认集 (`holdout_locked`) | 跨组交集与历史防污染核验 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R010-EXP1`**<br>（`DS-039`，新引入） | 需数十名独立受试者长达数小时的连续同步高质量主模态与接收端本地弱模态生理监测序列，以及标准专家离散状态序列以同时评估概率预测 Brier 与未量化连续谱失真 → **PhysioNet Sleep-EDF Expanded v1.0.0 (`sleep-cassette`)** (https://physionet.org/content/sleep-edfx/1.0.0/ ，AWS S3 官方镜像 https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0/ ) | ODC-By 1.0 · `sleep-cassette` 全部 **`78` 名独立受试者**（`SC400..SC482`，每人取首个完整配对夜晚：全部 `78/78` `Hypnogram.edf` 与 `11` 个全夜 `PSG.edf` 基准文件经官方 `SHA256SUMS.txt` 逐字节校验一致，全体 `78` 人统一按 `30.0 s` 记录边界对齐提取持续主夜间入睡点前 `24` 帧起连续 `384` 帧［`3.2 h`，排除下午日间短暂小憩，每人窗内非 `W` 睡眠帧 $\ge 121$］无损原始 `100 Hz` `EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal` 夜间窗口） | **独立人类受试者 `subject_id` (`SC4ss`)**（绝不按 30 秒睡眠帧或夜晚跨集切分同一受试者） | `12 dev_train` 受试者 + `6 dev_cal` 受试者 + **`30 dev_eval` 受试者** | **`30` 名独立受试者（物理封存）** | `subject_id` 交集 = `0`<br>EDF `SHA-256` 交集 = `0`<br>与 `DS-024 EEGMMIDB` 交集 = `0` |
| **`R010-EXP2`**<br>（`DS-040`，新引入） | 需超两百名带明确性别与章节元数据的独立真实说话人连续朗读音频与真实转录，构造互不共享说话人的**同性别陌生双人组**以封死男女基频平凡分类 → **OpenSLR 12 LibriSpeech 非 `DS-010` 子集**（`test-clean` + `dev-other` + `test-other` + `train-clean-100`，https://www.openslr.org/12/ 及官方 `openslr/librispeech_asr` Parquet 镜像校验） | CC BY 4.0 · 经官方 `SPEAKERS.TXT` 逐一核验排除历史 `DS-010` 所在的 `dev-clean` 后，确定性抽取 **`240` 名独立说话人（`120` 女 + `120` 男）**，每人 `8–12` 条去重真实长语音及文本转录 | **互不共享说话人的双人组 `pair_id`**（主检验全为**同性别双人组** `FF / MM`，每名说话人全局至多进入 `1` 对） | 同性别主池：`30 dev_train` 对（`60` 人）+ `12 dev_cal` 对（`24` 人）+ **`34 dev_eval` 对（`17 FF + 17 MM`，`68` 人）**；另设互斥 `10` 对异性别 `FM` 诊断组（`20` 人） | **`34` 对同性别独立双人组（`17 FF + 17 MM`，`68` 人，物理封存）** | `speaker_id` 跨 5 池两两交集 = `0`<br>FLAC `SHA-256` 交集 = `0`<br>与 `DS-010`（`dev-clean-2` 26 人）交集 = **`0`** |

---

## 二、切分前主动发现并拦截的三项历史重合与实验污染风险

1. **拦截 `DS-010`（`OpenSLR 31 Mini-LibriSpeech dev-clean-2`）与 `OpenSLR 12 dev-clean` 的 26 名说话人完全包含关系**：Stage 1 洁净室提案曾建议合并使用 `LibriSpeech dev-clean` 与 `test-clean`；主代理在下载任何音频前先拉取官方 `SPEAKERS.TXT` 并与 `R002/R007` 历史台账 `DS-010` 的 26 个 `speaker_id` 做集合求交，发现 **`DS-010` 的 26 名说话人 `100%` 属于 `dev-clean`**，而与 `test-clean`（40 人）、`dev-other`（33 人）、`test-other`（33 人）及 `train-clean-100`（251 人）的交集严格为 **`0`**！因此本轮彻底禁用 `dev-clean`，仅从零交集四子集中抽取 `240` 名全新说话人，杜绝跨轮说话人重用。
2. **拦截 `A1` 拟用 `PhysioNet EEGMMIDB`（历史 `DS-024`）及 `B1` `Omniglot` 缺乏全局书写者身份表风险**：`A1` 在阶段三已转为精确函数压缩命题归档（不消耗数据集），`B1` 因 `Omniglot` 的 `01..20` 编号并非跨文字体系唯一自然人 ID 且存在 `0 B` 双头输出旁路在阶段三淘汰。
3. **沙盒文件属主与双端同语段泄漏前置防护**：汲取 `R009-EXP1` 上游 tar 包保留非 root UID 导致沙盒 `EACCES` 的教训，本轮流式提取脚本统一强制 `uid=0, gid=0, mode=0600`；同时在 `EXP2` 切分清单生成阶段即预先锁定每对双人组的 `16` 个双端非重叠语段试次（断言 `term1_utt != term2_utt` 且优先跨章节配对），从根源封死通过相同句子长度或同语段背景底噪作弊的可能。
