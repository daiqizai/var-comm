# 数据来源、数据处理与许可

下列两套 UCI 传感器数据与共享链路数据沿用各自发布的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 条件。这里提供派生数据，做了分段、开窗、统计、时间对齐、位面重排、链路回放和评估。原作者没有参与本研究的对照选择或结论。转发派生材料请保留署名、原链接、许可及变换说明。

## 穿戴数据

- [MHEALTH](https://doi.org/10.24432/C5TW22)，Banos、Garcia、Saez，UCI，2014。[UCI 原始包](https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip) 的 SHA-256 为 16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0。读取脚踝、手臂加速度及动作标注，另读胸部加速度作为辅助测量。每窗 20 行，步长 10 行。
- [PAMAP2 Physical Activity Monitoring](https://archive.ics.uci.edu/dataset/231/pamap2%2Bphysical%2Bactivity%2Bmonitoring)，Attila Reiss，UCI，2012。使用 [UCI 发布包](https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip) 的 Protocol 主试验文件。官方连接下载中断，利用[保留原始包的镜像说明](https://huggingface.co/datasets/AI-MED-AGH/Recruitment-Task-2B/blob/b1cd36fe7ecb9b9463469e40e70b36a0fdcc19c0/SOURCE.md)所对应的固定版本分段补齐。前 205,523,278 个字节与官方已下载部分逐字节核对。完整外包 SHA-256 为 76b3580bd5a804121f507717cb498c66a312ef5c774f4a78ac470e6558add352。内包为 6c2282b5b52775cd0588d450d10a315260c94fa3228b9fe453f48c47fda106f4，并与[独立镜像](https://huggingface.co/datasets/Synheart/pamap2_physical_activity_monitoring/tree/64288f8999825865e6e2d759270398d56a4c6802)核对。九份主试验文件与[逐文件镜像](https://huggingface.co/datasets/yonful/gem-analysis-pamap2/tree/ac1aed9bced76abbb8fe7ddad7a1b5800a3c77ab)核对。101 至 108 号文件核对镜像的 LFS SHA-256，109 号文件核对长度及 Git 对象编号 599184bdf4ebec3441eb5d0f0613483c9e2d5db2。本地九份文件的 SHA-256 保存在 pam85/evidence/input.sha256。
- PAMAP2 按文件与时间断点独立处理。原始源加速度三轴中有缺失时按位置最多向前取 10 行有效观测，仍无效则切段。胸部不插值。每窗 40 行，步长 20 行。两套数据都只从手臂和脚踝生成传输特征。动作 0 作为未知，不训练动作、不挣得真实正确数，但参与总问题计数。胸部目标为 400 毫秒内加速度模长的总体标准差。
- 本包只含派生传感器窗口。若自行核对原始数据，可把两个 extract.py 复制到独立目录的 chest84 和 pam85 子目录，保留各自 evidence/input.sha256，分别执行 python3 chest84/extract.py /path/to/mhealth.zip 和 python3 pam85/extract.py /path/to/pamap2.zip。后者需要原始布局的外层或内层压缩包。与发布包的 series.npz 和 participants.csv 比较。原始归档无需放入复现包。

## 链路

[Rust TSCH 实验与数据](https://doi.org/10.5281/zenodo.24248281)，Jeremy Dubrulle。实验背景见[论文](https://www.mdpi.com/1424-8220/26/22/7222)。late58/evidence 下的 shared、wall_shared、attempts 三份 NPZ 是前轮从事务、设备、时隙、时间戳、序号和重试链提取的共享链路证据。本包从这些证据开始重建虚拟接收截止与联合事件。follow68/evidence/coeff.csv 是前轮时点系数，兼作回归核对。未包含原始无线日志采集管线。

## 问题定位与显示

[IEEE JSAC 多目标压缩](https://ieeexplore.ieee.org/abstract/document/10960410)、[IEEE JSAC 复合源的分类与压缩](https://ieeexplore.ieee.org/abstract/document/10960320/)、[IEEE TIT 通用压缩表示](https://ieeexplore.ieee.org/document/11080131/)、[零错误编码的侧信息设计](https://www.mdpi.com/1099-4300/26/4/338)及[枚举信源编码](https://doi.org/10.1109/TIT.1973.1054929)用于背景与方法定位。

网页和简报嵌入字体子集。许可见 presentation/font-license.txt 和 presentation/symbol-license.txt。论文材料阅读和数值重算不需要排版环境。重做排版可在副本的 presentation 目录运行 render.py 与 memo.py，需要 markdown-it-py、fonttools、matplotlib 和 reportlab，设置 CN_FONT、CN_BOLD 指向支持中文的常规与粗体 TrueType 字体文件。字体度量变化可能要求调整排版。网页检查程序 check96.py 使用 Playwright 和本地 Chromium，可传入 HTML 与包根目录两个路径，截图保存在脚本旁的 tmp 目录。
