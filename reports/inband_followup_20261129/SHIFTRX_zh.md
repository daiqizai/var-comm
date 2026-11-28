# 完整 ShiftRx 的获取与比较状态

2026 年 11 月 29 日核对。目标系统为 Jian Zou 等发表于 IEEE Transactions on Wireless Communications 的 *Superimposed Pilot-Based Adaptive Semantic Communications for Wireless Image Transmission*，第 25 卷，17576–17590 页，IEEE 文档号 11534973。[出版页](https://ieeexplore.ieee.org/document/11534973/) · [DOI](https://doi.org/10.1109/TWC.2026.3694102)

**本次完整 ShiftRx 比较受阻。** 在当前可用的公开来源及项目资产中，未取得可验证的端到端实现与配套权重，也未取得能支持独立复现和训练的论文全文与配置。ShiftRx 的测试帧、模型推理和图像质量分数均为零次执行，质量差值留空。原论文的 goodput 与计算量采用其自己的比较条件，不能用于填入本项目的 PSNR 或 DISTS。

## 要评估的是哪套系统

出版商摘要将非正交叠加导频的数字语义通信系统、ShiftViT 图像编解码器、采用时频移位的 ShiftRx 接收机以及一阶元学习信道适配联系起来。可靠比较至少需要确定编码器到波形、接收机到图像的接口与权重，实际导频和数据功率、帧映射，以及测试时接收机获得哪些观测、能否更新。上一轮“非正交叠加”实验在本地冻结的图像链路上改变数据与参考的重叠关系，测得的是布局效应。此次没有把它填入作者系统一栏。[论文](https://doi.org/10.1109/TWC.2026.3694102) · [此前对照的定义与结果](../inband_image_frontiers_20261128/README_zh.md)

## 核对过的入口

| 来源 | 查到的内容 |
|---|---|
| 作者与论文身份 | 第一作者 ORCID 登记的主页仍用早期题名 *Superimposed pilots-based adaptive semantic communication in MU-MIMO OFDM systems*，链接到同一 IEEE 文档。该条目只链接出版页。作者公开 GitHub 账户下两个仓库均为个人主页。主页提供的 ICASSP 2025 海报和演示文稿属于另一项工作。[ORCID](https://orcid.org/0000-0002-4739-8613) · [作者主页](https://zoujian250.github.io/) · [此次核对的主页快照](https://github.com/zoujian250/zoujian250.github.io/tree/aaafda2a361e782527867d88207df2908b14a460) |
| 正文与开放仓储 | 通过项目桌面浏览器进入 IEEE 出版页，当前会话没有全文 PDF 访问权。OpenAlex 与 Unpaywall 均标为 closed，Semantic Scholar 无开放 PDF 地址。arXiv 检索 ShiftRx，以及按第一作者与早期题名关键词检索，均未返回对应预印本。[OpenAlex](https://openalex.org/W7162325299) · [Semantic Scholar](https://www.semanticscholar.org/paper/1468dd3fc1a7d5a41a2d1de2f9bf7f4c0652f53a) |
| 代码、模型和附件 | GitHub 按新旧题名、ShiftRx 与无线关键词及 NOSIP 与语义通信关键词检索，无可追溯至目标论文的仓库。仅按 ShiftRx 会命中同名无关项目。Hugging Face 及 ModelScope 无 ShiftRx 模型条目；Zenodo 按 ShiftRx、论文 DOI 检索均为零，DataCite 按该 DOI 搜索关联资产亦为零。[作者仓库](https://github.com/zoujian250?tab=repositories) · [Hugging Face 模型检索](https://huggingface.co/models?search=ShiftRx) · [Zenodo 检索](https://zenodo.org/search?q=ShiftRx) |
| 项目资产 | 检查已有 Git 主线 `fc38a198` 的 24,773 条跟踪路径、项目代码和文档中的相关名称、桌面工作区及下载资料。PFS 项目权重目录、分析目录、代码目录与运行区按名称检查；扫描范围见下文。授权 Google Drive 中以 ShiftRx、DOI 尾号及论文标题关键词检索也未找到相应交付。 |

PFS 名称检查覆盖 `liberai-checkpoint/liulu/var_comm` 下 708 项（最大深度 12）、`code/liulu/analysis` 下 657 项（深度 4）、`code/liulu/code` 下 9,535 项（深度 3）及 `liberai-tmp/liulu/liulu-var-comm` 下 1,468,589 项（深度 3）；跳过 Git 对象、运行环境与缓存目录。按 ShiftRx、ShiftViT、NOSIP、论文题名关键词及 DOI/IEEE 标识查找，未找到相符的文件或目录名。这是指定路径与检索词的结果，无法排除另有未公开或不同名称的资产。

## 可恢复的实验条件

完整收发机、配套权重与推理配置可以直接解除实现阻塞。另一条途径是取得合法可读的完整方法与训练规格，独立训练、验证并明确标识为本项目复现。对齐 256×256 输入和每图 12,288 个复符号，逐帧计入所有参考、开销及发射能量；如需信道适配，列明其观测来源和资源。基准的源图顺序、同一接收坐标的衰落/噪声及直接按源配对统计均可接续。此轮完整 ShiftRx 的状态为 **blocked**；双方同条件的 PSNR、DISTS 与相对排名尚待测量。
