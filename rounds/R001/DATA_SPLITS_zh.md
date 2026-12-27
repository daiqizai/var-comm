# R001 脱敏数据来源、独立分组单位与物理隔离留出集核验说明（DATA_SPLITS_zh.md）

本轮遵循“先回答零本地缓存下的理想数据，再按主张匹配或主动引入官方干净公开集”的原则，**四项验证实验全部避开了已受多轮自适应调参污染的历史自然图子集**（`COCO-Fixed22500`、`COCO180/100`、`Kodak24`、`ImageNet-Clean300/Ext400/Test500/Fresh1000` 与 `DAVIS-val30` 均已冻结为仅历史对照，本轮未用于任何新主张验证）。

---

## 一、历史污染与跨分支重叠法医核查摘要

1. **ImageNet 历史子集闭环重叠**：按母集索引与原始像素 SHA256 核实，`ImageNet-Clean300`（300 张）完全包含于 `Ext400`；`Ext400`（400/400）与 `Test500`（500/500）全部命中早期 `calibration1000`；`Fresh1000`（1,000/1,000）全部命中 `historical1900`。任何上述子集均不具备新方案独立确认集资格。
2. **同源换标排除**：`LVIS`、`COCO-WholeBody`、`GQA` 与 `COCO/Flickr` 共用底层源图，仅能检验新任务标注，不能算作独立视觉信源。

---

## 二、本轮新增外部官方公开集与零交集划分证书

所有原始数据与锁定留出集清单保存在本地非版本控制目录 `<LOCAL_STATE_DIR>/splits/R001/holdout_locked/`，第四阶段实验代码仅接收 `<LOCAL_STATE_DIR>/splits/R001/dev_only/` 清单；切分脚本见 [prepare_exp2_exp3_splits.py](scripts/prepare_exp2_exp3_splits.py) 与 [prepare_exp1_exp4_splits.py](scripts/prepare_exp1_exp4_splits.py)，脱敏核验证书见 [splits_exp2_exp3_cert.json](splits_exp2_exp3_cert.json) 与 [splits_exp1_exp4_cert.json](splits_exp1_exp4_cert.json)。

| 实验编号 | 数据源与官方链接 | 许可 / 版本 | 关键真值标注 | 独立统计单位 | 开发探索集 (`dev_explore`) | 锁定确认集 (`holdout_confirm`) | 跨组交集核验 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-1` | **SVHN** 官方街景门牌数字（https://ufldl.stanford.edu/housenumbers/ ，`test_32x32.mat`） | 学术研究公开集 | 真实街景数字 `0–9` 精确类别标签（评测执行类别对称交换防字形偏差） | 经原生 RGB 像素 SHA256 去重后的独立数字图像与反事实图像对 | `backbone_train`: `10,000` 张<br>`dev_explore`: `7,000` 张（含内部 `3,500` 校准 + `3,500` 开发评估） | `9,032` 张（物理隔离锁定） | 索引交集 = `0`<br>像素 SHA256 交集 = `0` |
| `EXP-2` | **受控双几何对象反事实属性绑定集**（送入真实冻结 `Stable Diffusion 1.5`） | 程序化确定性生成（公开脚本可逐字节复现） | 像素级对象掩码（仅离线评分器可用）、精确前景颜色对与对称灰度基包 | `scene_group_id`（同组含 `+ / -` 两张颜色对调图像、不同背景纹理种子） | `80` 组（`160` 张 `512×512` 图像） | `80` 组（`160` 张 `512×512` 图像，独立几何/纹理种子） | `scene_group_id` 交集 = `0`<br>参数哈希交集 = `0` |
| `EXP-3` | **ChartQA** 官方底层数据表与人工问答（https://github.com/vis-nlp/ChartQA ，`val_human` + `test_human` + `tables/*.csv`） | GPL-3.0 / 官方公开基准 | 底层精确 CSV 数值数据表 + 人工编写数值/比较/极值问答真值 | **底层 CSV 表格字节 `table_sha256`**（防止不同图表复用同一张底层数据表跨组泄漏） | `552` 张唯一表（`1,106` 题；程序可精确核验子集 `259` 表 / `325` 题） | `552` 张唯一表（`1,104` 题，物理隔离锁定） | `table_sha256` 交集 = `0`<br>`table_stem` 交集 = `0` |
| `EXP-4` | **MultiWOZ 2.2** 官方多轮对话与 7 大实体数据库（https://github.com/budzianowski/multiwoz ） | MIT License | 逐轮槽位状态更新 `S_{t-1} -> S_t` + 官方 `hotel/train/restaurant/attraction` 实体库精确查询结果集 | `dialogue_id`（完整多轮对话） | `1,000` 段对话（前 `500` 段拟合字典与先验，后 `500` 段评估 `683` 个多槽位更新轮次） | `1,000` 段对话（物理隔离锁定） | `dialogue_id` 交集 = `0` |

> **未入选本轮实测但已核验预置的外部干净公开源**：**Universal Dependencies English EWT**（https://universaldependencies.org/treebanks/en_ewt/index.html ，CC-BY-SA 4.0，按 `# newdoc id` 文档分组，`dev` + `test` 共 65,433 行 CoNLL-U 形态与依存真值），因对应提案 `Item-2` 在第 3 阶段反方审查中被四状态联合 MAP 软译码直接淘汰，保留在本地干净语料库供后续轮次跨模态文本事实研究使用。
