# `R025` 数据集划分、五源外部公开数据法医排查与三留出集防火墙说明（`DATA_SPLITS_zh.md`）

## 1. 本轮新增五套外部公开文本/票据候选数据源法医排查表

严格执行第四节数据治理规范（先明确理想验证样本与标注，再主动排查本地清单 `DS-001..DS-058` 之外的公开数据源，逐一核验许可协议、底层原图历史重合风险与词级几何标注）：

| 候选公开数据源 | 官方链接 / 上游出处 | 许可协议核查 | 物理独立单位、标注结构与法医审计发现 | 本轮裁定 |
| :--- | :--- | :--- | :--- | :--- |
| `TextOCR`（Singh et al., `CVPR 2021`） | https://textvqa.org/textocr/ | 标注 `CC-BY-4.0`，图像继承 `OpenImages` | 含约 `2.8 万` 张自然场景文字图与词框，但官方说明其**底层原图全部取自 `Open Images v4`**，与本实验室历史已用集 `DS-004`（`OpenImages`）存在直接原图源重合风险 | **因 `OpenImages` 原图重合风险放弃** |
| `HierText`（Long et al., `CVPR 2022`） | https://github.com/google-research-datasets/hiertext | `CC-BY-4.0`（标注），图像继承 `OpenImages v6` | 含层级行/词多边形标注，但底层图像同样**取自 `Open Images v6`**，无法保证与历史 `OpenImages` 样本池物理独立 | **因 `OpenImages` 原图重合风险放弃** |
| `FUNSD`（Jaume et al., `ICDAR-OST 2019`） | https://guillaumejaume.github.io/FUNSD/ | **仅限非商业学术研究**（派生自 `RVL-CDIP` 烟草档案） | 仅 `199` 张扫描表单，且受上游烟草诉讼档案非商业使用条款约束 | **因许可限制与物理文档数过少放弃** |
| `katanaml-org/invoices-donut-data-v1`（`Sparrow Invoices`） | https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1 （上游 `DOI: 10.17632/tnj49gpmtz.2`） | `MIT` | `501` 份电子生成发票，核查 `Parquet` 模式确认**仅含整页图像与页面级 `JSON` 字符串，无任何词级像素边界框（`bboxes`）**，且属原生电子文档而非相机/扫描仪退化观测 | **因缺失词级像素边界框标注放弃** |
| `banhchungtuongot/hybrid-docai-receipts` | https://huggingface.co/datasets/banhchungtuongot/hybrid-docai-receipts | 卡片标 `MIT` | 法医核查其官方 `README.md` 当场查获声明 **`"Real receipts: SROIE 2019 (public)"`**——其真实收据子集直接复用 `ICDAR2019-SROIE`！若盲目引入将直接击穿并污染本实验室 `DS-058` 已 `0o400` 物理密封的 `53` 个留出商家簇 | **查获上游 `SROIE` 重合，下载前硬拦截剔除** |

---

## 2. 本轮三套实验数据集的覆盖分工与新建 `DS-059`（`SROIE` `3..5` 位扩展金额集）商家整群对齐规范

1. **`DS-057`（`SVHN` 未裁剪完整街景门牌集，`5,000` 牌）**：
   - 沿用 `R020–R024` 冻结划分（`dev_train` `2,400` 牌［`L in {2,3,4}` 为 `2,399` 牌］、`dev_cal` `600` 牌、`dev_eval` `1,000` 牌、`holdout_locked` `1,000` 牌 `0o400` 密封）。用于 `R025-EXP1` 自然街景背景外观与可读性解耦主检验（`C1` 与 `C0`）及 `R025-EXP2` `11,100` 串计费 `HARQ` 检验。诚实定位为跨轮共享开发评估集受控机制对比。
2. **`DS-058`（`ICDAR2019-SROIE` `CC-BY-4.0` 跨商家物理扫描收据 `L in {3,4}` 十进制金额集，`260` 商家簇 / `4,446` 金额）**：
   - 沿用 `R024` 冻结四分集（`dev_train` `113` 簇 `2,223` 额、`dev_cal` `41` 簇 `621` 额、`dev_eval` `53` 簇 `199` 收据 `830` 额、`holdout_locked` `53` 簇 `221` 收据 `772` 额 `0o400` 密封）。
   - **填补 `R024` 未覆盖空白一**：`R024` 仅对 `FullyScrubbed` 白底归一化图执行了像素渲染，从未对保留真实热敏纸底色、扫描阴影与原始小数点的 **`Native` 原生票据视图（`native_rgb32x64`）** 执行像素渲染；`R025-EXP1` 首次在 `DS-058 Native` 上检验前景-背景合成解耦与冻结覆印刺客的跨源表现，同时 `R025-EXP2` 在 `DS-058 FullyScrubbed`（`9,900` 串）上执行 `16` 臂计费 `HARQ` 对决。
3. **新建 `DS-059`（`ICDAR2019-SROIE-MerchantClustered-ReceiptDecimalAmounts-L3to5`，`1.00..999.99`，`99,900` 词表，[分集证书](splits_exp2_l3to5_cert.json)）**：
   - **填补 `R024` 未覆盖空白二与阶段三 `3.4` 节 `99,900` 串鸽巢碰撞检验**：提取官方 `ICDAR2019-SROIE` 全部满足 `^([1-9]\d{0,2})\.(\d{2})$`（`1.00..999.99`，$L \in \{3, 4, 5\}$，涵盖百元级大额汇总金额如 `193.00`）的收据内去重金额框；
   - **`100%` 继承 `DS-058` 商家连通簇分集映射**：在不打开 `DS-058 holdout_locked.npz` 的前提下，由上游官方 `Parquet` 内存重建传递闭包连通分量并严格绑定至 `DS-058` 既有四分集（断言跨分集商家合并数为 `0`，且与可访问 `DS-058 dev_train/dev_cal/dev_eval` 的收据 `SHA-256` 集合 `100%` 一致），确保存入 `DS-059 dev_train/dev_cal/dev_eval` 的任何一张收据或连锁商家绝不触碰 `DS-058` 密封留出簇；
   - **预密封哈希与防覆盖保护**：[stage_ds059_sroie_l3to5.py](scripts/stage_ds059_sroie_l3to5.py) 在调用 `os.chmod(..., 0o400)` **之前**计算一次 `DS-059 holdout_locked.npz` 文件级 `SHA-256` 写入 [splits_exp2_l3to5_cert.json](splits_exp2_l3to5_cert.json)，此后强制拒绝覆盖或解封。

---

## 3. 分实验防火墙与盲评子进程路径核验实现边界

- **三套物理密封留出集（`DS-057`、`DS-058`、`DS-059` `holdout_locked.npz`）**：除各自首次建库落盘前计算一次压缩归档文件级 `SHA-256` 登记分集证书外，在全部训练、校准、盲评与评估脚本中**零样本读取**。
- **各脚本实际代码检查范围（如实逐脚本区分）**：
  - `R025-EXP1`（`run_exp1.py`）与 `R025-EXP2`（`run_exp2.py`）均在启动与退出时通过 `os.stat()` 元数据同时强制核验 **`DS-057`、`DS-058`、`DS-059` 全部三套 `holdout_locked.npz` 权限恒为 `0o400`**；
  - `R025-EXP1` 将 `DS-057` 重建图像与 `DS-058 Native` 重建图像分别落盘并 `0o400` 密封后：`DS-057` 主盲评调用本轮带显式路径白名单的包装器（仅允许读取 `R025_exp1` 重建归档并调用 `R022` 冻结 `IsolatedSepPyramidWholePlateReader` 权重 `6160d6c6...`），`DS-058 Native` 主盲评调用本轮带显式路径白名单的包装器（仅允许读取 `R025_exp1` 票据重建归档并调用 `R024` 冻结 `Native` `IsolatedSepPyramidReceiptJudge` 权重 `e8f1d91d...`），两套数据集的第二独立架构盲评器 `SecondaryResNetBiGRUJudge` 亦仅在干净 `dev_train` 上训练冻结后于 Phase B 单遍评分。
