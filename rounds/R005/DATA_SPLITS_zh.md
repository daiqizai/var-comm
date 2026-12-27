# R005 外部干净数据源选择、物理分组隔离与零交集说明（DATA_SPLITS_zh.md）

- **轮次**：`R005`（第二组四轮探索循环首轮）
- **生成与校验脚本**：[scripts/prepare_r005_splits.py](scripts/prepare_r005_splits.py)
- **公开零交集数字证书**：[splits_exp1_cert.json](splits_exp1_cert.json) · [splits_exp2_cert.json](splits_exp2_cert.json) · [splits_exp3_cert.json](splits_exp3_cert.json) · [splits_exp4_cert.json](splits_exp4_cert.json)

---

## 一、“假设本地一张图/一条缓存都没有，为何选择这批公开数据源？”（总指令第四节逐项回答）

本轮彻底跳出前四轮已使用的静态单数字图像与单轮微文本场景，针对四个全新研究对象分别引入 **6 个全新官方公开外部数据源**（零复用历史污染集 `COCO / ImageNet / Kodak / DAVIS`，亦零复用前四轮已消耗留出集 `SVHN` 与 `UD-English-EWT`）：

| 实验 | 科学主张与所需理想真值 | 选定的官方公开数据源、许可与链接 | 物理独立统计单位与零交集隔离规则 | 能验证什么 / 不能验证什么 |
| :--- | :--- | :--- | :--- | :--- |
| `R005-EXP1` | 不完整规则补丁下的零错误部分程序行为认证 vs `VCDIFF/JSON-Patch + Zstd + RS` | 1. **SchemaStore 历史 Git 版本库** (https://github.com/SchemaStore/schemastore , Apache-2.0)<br>2. **JSON-Schema-Test-Suite** (https://github.com/json-schema-org/JSON-Schema-Test-Suite , MIT) | **上游工具/Schema 家族根名**（剥离版本号与 draft 后缀，保证同一生态历史提交绝不跨开发/留出集合，`family_overlap = 0`） | 能精确检验真实软件演化补丁分布、清单保护税与零错误三值/区间求值；仅覆盖可证明可靠的非递归 Draft-07 子集（复杂动态引用统一保守返回 $\bot$）。 |
| `R005-EXP2` | 连续二维测量场未知窗口连通查询的平面图对偶极小见证 vs `Min-Max 四叉树` | **USGS 3DEP 1/3 arc-second (~10m) 数字高程模型** (https://data.usgs.gov/datacatalog/data/USGS%3A3a81321b-c153-416f-98b7-cc8e5f0e17c3 , Public Domain，取自 `prd-tnm.s3.amazonaws.com` 原生 `float32` GeoTIFF) | **跨美 24 个独立 1°×1° 测绘区**（距离 `<250 km` 邻近测绘区先合并连通簇再切分 `12` 开发区 vs `12` 留出区，跨集最小大圆距离 `>= 250 km`；每区内 4 个 `128×128` 瓦片间设 `1.6 km` 内部缓冲） | 能严格检验真实复杂山地/峡谷/丘陵高程场上的零错误瓶颈高程区间证明与 1D 见证跨查询复用；代表离散高程阈值渗流数学性质，不声称等同于水动力学洪水演进模型。 |
| `R005-EXP3` | 连续运动轨迹在等均值突发擦除下的因果刷新优先级反转 vs 速度伴随包与卡尔曼调度 | 1. **PhysioNet CULM 1.0.0** 三维 `120 Hz` VICON 动捕 (https://physionet.org/content/culm/1.0.0/ , ODC-By 1.0)<br>2. **UCI UJI Pen Characters v2** 连续二维笔画轨迹 (https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2 , CC BY 4.0) | `CULM` 按 **受试者 ID**（`6` 人开发 / `4` 人封存留出，`overlap = 0`）；`UJI Pen v2` 按 **书写者 ID**（`30` 人开发 / `30` 人封存留出，`overlap = 0`） | 直接测量无视觉跟踪器混杂的真实人类三维/二维变速与转向物理轨迹；`UJI` 为等采样点序二维轨迹（主统计功效队列），`CULM` 提供带精确物理秒级时间戳的三维验证。 |
| `R005-EXP4` | 空间相关子信道下多表关联记录未知查询提取反转 vs 渐进/分层 UEP | 1. **US DOT BTS 航空准点关联记录集** (`nycflights13` 整理版美国交通部 2013 全年 `336,776` 条真实航班与尾号航段链，CC0 / Public Domain)<br>2. **CORD-v2** 真实多行商业单据 (https://huggingface.co/datasets/naver-clova-ix/cord-v2 , CC-BY-4.0) | `BTS` 采用 **日历半年（1–6 月 vs 7–12 月）× 物理飞机尾号 `tailnum` 双重零交集隔离**（`tailnum_overlap = 0` 且 `month_overlap = 0`）；`CORD-v2` 按官方 `validation` vs `test` 切分并剔除 SHA-256 重复 | `BTS` 天然具备单记录短查询与同飞机尾号跨航段关联查询且信息熵可严格核算；`CORD-v2` 作为高可压缩小单据低熵压力对照。 |

---

## 二、留出集物理封存纪律
1. 所有留出集清单均存放于服务器本地非版本控制目录 `splits/R005/holdout_locked/`（权限 `0700`）。
2. 第四阶段开发与校准期间，任何实验脚本只准读取 `splits/R005/dev_only/`，严禁读取留出清单。
3. 仅在第四阶段开发集通过预注册复合门槛（含 Bonferroni `98.75%` 置信下界与微载荷/传统刺客筛查）并经第五阶段独立只读法医复算无误后，才挑选 **至多 2 个方向** 冻结全部代码、参数与阈值 SHA-256，一次性开启留出集确认。未达门槛方向的留出集保持 100% 物理封存。
