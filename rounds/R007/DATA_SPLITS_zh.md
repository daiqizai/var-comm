# R007 数据来源、物理独立单位与零交集留出集核验说明（DATA_SPLITS_zh.md）

本轮严格执行第四节数据纪律：**在确定四个反直觉科学问题后，从零本地偏见出发选择最匹配的四类异质物理信源，并在读取任何实验统计量之前一次性冻结开发集与留出集划分**。本轮完全避开上一轮 `R006` 已使用的四套数据集（`Zenodo TreeQSM`、`PhysioNet EEGMMIDB`、`CAD WALK`、`GTSRB`），亦零触碰 `R001` 与 `R004` 已一次性消耗的留出集（`SVHN test_32x32`、`SVHN train_holdout_1800`、`UD-English-EWT test_316`）。

确定性切分脚本见 [prepare_r007_splits.py](scripts/prepare_r007_splits.py)，脱敏零重叠核验证书见 [splits_exp1_cert.json](splits_exp1_cert.json)、[splits_exp2_cert.json](splits_exp2_cert.json)、[splits_exp3_cert.json](splits_exp3_cert.json) 与 [splits_exp4_cert.json](splits_exp4_cert.json)。所有原始数据文件与 `holdout_locked` 清单仅保存在本地隔离状态目录（不纳入版本控制）。

---

## 一、四项实验的数据集理想性回答、物理聚类单位与零交集核验表

| 实验编号 | 零缓存理想数据需求 vs 选定官方公开源 | 许可与规模 | 物理独立统计单位 | 开发探索集 (`dev_only`) | 物理锁定确认集 (`holdout_locked`) | 零交集与跨轮防污染核验 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R007-EXP1`**<br>（`DS-027`，新引入） | 需高时间分辨率、存在尖锐 QRS 跳变与平缓基线共存的多通道真实生理波形 → **PhysioNet MIT-BIH Arrhythmia Database v1.0.0** (https://physionet.org/content/mitdb/1.0.0/ ) | ODC-By v1.0 · `48` 条 `360 Hz` 双导联 `12-bit` 连续心电记录（每条 `650,000` 点） | **人类受试者 `subject_id`**（官方说明记录 `201` 与 `202` 来自同一名 68 岁男性患者，强制绑定为 `SUBJ_201_202`，共 `47` 名独立受试者） | `31` 名受试者（`16 dev_train` + `15 dev_eval`） | `16` 名独立受试者（物理封存） | `subject_id` 交集 = `0`<br>`record_id` 交集 = `0`<br>`.dat` SHA-256 交集 = `0` |
| **`R007-EXP2`**<br>（`DS-028`，新引入） | 需大规模真实人类对共同候选项的多维主观偏好记录以检验群体孔多塞循环 → **GroupLens MovieLens 1M** (https://grouplens.org/datasets/movielens/1m/ ) | GroupLens 科研非商业许可 · `6,040` 名用户对 `3,883` 部电影的 `1,000,209` 条真实评分 | **互不重叠的三人人类投票委员会**（按 `user_id` 严格隔离，候选电影集 $\mathcal{M}_{80}$ 仅由 `dev_train` 用户频次选定） | `3,900` 名用户（`2,400 dev_train` [`800` 委员会] + `1,500 dev_eval` [`500` 委员会]） | `2,140` 名用户（`713` 个互不重叠三人委员会，物理封存） | `user_id` 交集 = `0`<br>`committee_id` 交集 = `0`<br>电影池零测试集窥探 |
| **`R007-EXP3`**<br>（`DS-029`，新引入全集） | 需真实结构光亚像素连续浮点三维视差场（含锐利遮挡边缘与细结构） → **Middlebury Stereo 2014 官方全部 23 个 `-perfect` 浮点 `.pfm` 场景** (https://vision.middlebury.edu/stereo/data/scenes2014/ ) | 学术发表授权（Scharstein et al. GCPR 2014）· 统一采用保边缘 $4\times 4$ 有效中位数 $1/4$ 分辨率浮点 `.pfm` | **三维物理场景族 `scene_family`**（将 `Sword1` 与 `Sword2` 绑定为同一场景族 `Sword`，共 `22` 个独立 2014 场景族；彻底排除 2003/2005 场景） | `12` 个物理场景族（`4 dev_train` + `8 dev_eval`） | `10` 个独立物理场景族（物理封存） | `scene_family` 交集 = `0`<br>`.pfm` SHA-256 交集 = `0`<br>与 `R002 DS-011` (`2005–2006`) 场景族交集 = `0` |
| **`R007-EXP4`**<br>（`DS-010`，继承封存边界） | 需多说话人无损连续朗读语音流以检验因果缺口修复与计费反馈 → **OpenSLR 31 Mini-LibriSpeech `dev-clean-2`** (https://www.openslr.org/31/ ) | CC BY 4.0 · `26` 名说话人、`1,089` 条 `16 kHz` 无损 FLAC 连续语音 | **说话人 `speaker_id`**（100% 沿用 `R002-EXP1` 的说话人隔离边界，确保 `10` 名留出说话人自始至终从未被任何实验读取） | `16` 名说话人（`6 dev_train` + `10 dev_eval`，共 `603` 句） | `10` 名未触碰说话人（`486` 句，自 `R002` 起一直封存） | `speaker_id` 交集 = `0`<br>`utterance_id` 交集 = `0`<br>音频 SHA-256 交集 = `0` |

---

## 二、本轮切分前主动识别并消除的三项物理泄漏隐患

1. **`MIT-BIH` 双记录同患者陷阱（`201` 与 `202`）**：在切分前逐条核验 `48` 份 `.hea` 头部注释时确认，`201.hea` 与 `202.hea` 均为同一名 68 岁男性患者（`# 68 M ... Digoxin, Hydrochlorthiazide, Inderal, KCl`）的不同磁带段。若按文件名独立切分有约 $44\%$ 概率发生跨开发/留出集同人泄漏；`prepare_r007_splits.py` 已在哈希切分前将二者硬绑定为单一物理实体 `SUBJ_201_202`。
2. **`Middlebury` 跨年份重拍与同道具变体陷阱**：原 `DS-013`（`MiddEval3/trainingQ`）既包含 `Motorcycle/MotorcycleE`、`Piano/PianoL`、`Playtable/PlaytableP` 同场景曝光/光照/标定变体，又混入了 2005 年 `ArtL` 与 2003 年 `Teddy`（其中 `Art` 族曾存在于 `R002` 的 `DS-011` 中）。本轮直接从官方 `scenes2014` 拉取全部 `23` 个纯 `2014` `-perfect` 浮点视差场景，排除 `ArtL/Teddy`，并将 `Sword1` 与 `Sword2` 绑定为 `Sword` 族，与 `R002` `DS-011` 全部 17 个场景族交集精确为 `0`。
3. **`MovieLens 1M` 候选电影集测试窥探与平分伪循环陷阱**：候选电影子集 $\mathcal{M}_{80}$ 严格限制仅在 `2,400` 名 `dev_train` 用户内部按评分频次选出，且严禁对个人相等评分做随机打散破平局，从根源上杜绝人为制造伪孔多塞循环。
