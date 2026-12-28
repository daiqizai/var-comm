# The Cost of a Single Fallback Decision in One-Shot Source Coding

[双栏论文 · 20 页](proofs/reading.pdf) · [单栏审阅稿 · 50 页](proofs/review.pdf) · [中文速读 · 3 页](brief/note.pdf) · [定理复核](AUDIT_zh.md) · [报文回放图解](brief/replay.pdf) · [离线交互演示](brief/replay.html)

发送端必须无误传递主字段，还希望接收端当即作出判决，并尽可能完整地保留一条辅助记录。如果同一个主字段在缺档时只能使用一种默认判决，在满足相同最低留档率的条件下，最多会损失多少判决一致率？

当前研究稿给出了全留档率曲线的统一误差界，以及若干有限规模下的精确解。无缓存的八字节报文实验在三个运动数据集上比较了不同的缺档判决策略。**判决一致率**衡量接收端能否复现发送端的决定。活动识别准确率另行评估。

## 先算一个有限规模的例子

`paper/single-fallback` 有独立的 Git 历史。已有这个分支的工作区可直接从根目录执行下文命令。首次获取时只需取这个分支。

~~~bash
git clone --single-branch --branch paper/single-fallback https://github.com/daiqizai/var-comm.git
cd var-comm
~~~

[计算器](checks/exact.py) 仅依赖 Python 3.10+ 标准库。三个参数依次是等概率主字段的取值数 `m`、记录的取值数 `q` 和最低留档概率 `u`。使用分数或小数输入概率。模型假定每次有 `2m` 个码字，至少三种判决，允许独立共享随机性。输出是对信源取最坏情况的概率损失，乘以 100 得到百分点。

~~~bash
python3 checks/exact.py 2 11 1/12
python3 checks/exact.py 281474976710656 65536 1/4
python3 checks/exact.py 100 16 1/4
make smoke
~~~

| 输入 | 应看到的结果 | 依据 |
|---|---|---|
| `2 11 1/12` | `exact`，最坏损失为 `1/9`，比近似曲线高 `1/144` | 命题 10 |
| `281474976710656 65536 1/4` | `exact`，两个相邻整数中 `h = 105843869650722` 最优 | 定理 11、式 (47) 和[精确分数](checks/expected/record_16bit.json) |
| `100 16 1/4` | `bounds`，只给出上下界 | 现有充分条件尚不能确定全局最优值 |

`exact` 时以 `lower` 或 `upper` 的有理数为准。小数向外舍入，末位可能不同。`bounds` 时构造出的候选只能保证可达。`make smoke` 同时检查这三例和论文引用的四份数据表。

## 从论文找到代码和证据

| 阅读位置 | 实现与材料 |
|---|---|
| 论文主文件和参考文献 | [双栏入口](proofs/reading.tex)、[单栏入口](proofs/review.tex) 共用 [article-body.tex](proofs/article-body.tex) 和 [references.tex](proofs/references.tex) |
| 定理 8 的统一界 | [正文](proofs/fixed.tex)、[证明](proofs/curveproof.tex)、[曲线计算](replication/extension/math/curve.py)、[复核记录](AUDIT_zh.md) |
| 定理 9、命题 10、定理 11 | [有限规模结论](proofs/finite.tex)、[整本码书的证明](proofs/hardproof.tex)、[相邻整数的证明](proofs/integerproof.tex)、[独立枚举](checks/oracle.py)、[九份参考结果](checks/expected/) |
| 四比特码与三数据集回放 | [实验正文](proofs/experiments.tex)、[实验流程](replication/tools/cold.sh)、[逐项结果](replication/trial/)、[汇总表](replication/results.csv) |
| 固定时隙、无缓存的八字节报文 | [论文对应段落](proofs/uncached.tex)、[编码与回放](replication/extension/tools/transmit.py)、[C++17 解码器](replication/extension/decoder/receiver.hpp)、[六种对照的选择结果](replication/extension/tables/oracle.csv) |

[实验索引](replication/MAP.md)和[复现说明](replication/README.md)保留了第二版编号。索引里的 **Proposition 10（Exact frontier）对应当前稿命题 13**。当前稿命题 10 讨论两个主字段取值。旧版交互演示请下载 HTML 后在浏览器离线打开，用于探索近似曲线和回放结果。有限规模的精确值以当前计算器为准。

## 复现与验证

参考环境为 Linux x86-64、Python 3.10.12、Bash、GNU Make 和支持 C++17 的 g++。安装依赖后，理论计算和报文回放均可离线执行，无需 GPU。请保留 Python 断言。

~~~bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
make check
make reproduce
~~~

`make` 优先使用项目根目录的 `.venv`，也可用 `make check PYTHON=/path/to/python` 指定解释器。运行 `make` 查看所有入口。

| 命令 | 工作范围 |
|---|---|
| `make check` | 执行 `smoke`、`theory`、`validate`、`decoder`，无需重训 |
| `make theory` | 重算九份有限规模结果，逐字节比较 [checks/expected](checks/expected/) |
| `make validate` | 校验 [434 个文件](replication/SHA256SUMS)，独立解码 460 张码表的 29,440 个输入，运行早期验证和解析表检查 |
| `make decoder` | 从源代码编译接收器，运行独立的合成测试 |
| `make reproduce` | 从随附的派生输入重新训练，重建码表、时隙回放和图表，复验完整报文流 |
| `make replay` | 单独重跑固定时隙实验并比较十张结果表 |
| `make figures` | 从随附表格重绘四张图，写入 `.build/figs/`，每张均有 PDF 和 PNG |

完整回放会并行使用 12 个单线程留出折。MHEALTH、PAMAP2、DSADS 分别有 5、3、4 折。主实验逐字节比较 127 张确定性表，另对 3 张计时表核对工作量和分位数顺序。固定时隙实验再逐字节比较 10 张表。执行耗时随机器负载而变，数值库与硬件差异也可能影响重训结果。详见[验证记录](replication/VALIDATION.md)和[接收器接口](replication/extension/decoder/README.md)。

## 修改论文和复现材料

- 直接修改 [proofs/](proofs/) 下的 TeX 源码。`make paper` 使用 latexmk、pdfLaTeX 或 Tectonic 编译两种版式，结果在 `.build/paper/`。准备好 IEEEtran 1.8b、PSNFSS Times、AMS 字体及主文件列出的宏包。随附 PDF 由 Tectonic 和 TeX Live 2022 生成。
- [中文速读生成器](brief/make.py)与[演示生成器](brief/replay/generate.py)另需 Noto Sans SC 两个 TrueType 字重，文件名为 `z430.ttf` 和 `z680.ttf`。安装 `brief/requirements.txt` 后执行 `make notes FONT_DIR=/path/to/fonts`。如需检查三种浏览器宽度并打印演示 PDF，先执行 `.venv/bin/python -m playwright install chromium`，再用 `make notes-pdf FONT_DIR=/path/to/fonts`。输出都在 `.build/`。
- 在 [checks/](checks/) 和 [replication/](replication/) 中直接维护计算与实验代码。新一轮实验分别写入 `replication/reproduction.*`、`replication/extension/recompute.*` 和 `replication/extension/decoder/validation.*`。Git 忽略这些目录、编译产物和机器专用的 `config.local.mk`。
- [replication/basis/](replication/basis/) 保存前期实现和来源记录。[SHA256SUMS](replication/SHA256SUMS) 固定了复现基准，修改其中列出的脚本或输入会触发完整性检查。更新基准前先检查数值差异，再同步受影响的表、图和校验记录。构建命令保留已入库的阅读稿和参考表。

## 数据来源与研究状态

复现起点是三个数据集的派生传感器窗口和链路、重试、时钟数组。数据来源包括 [MHEALTH](https://doi.org/10.24432/C5TW22)、[PAMAP2](https://doi.org/10.24432/C5NW2H)、[DSADS](https://doi.org/10.24432/C5C59F) 和 [Dubrulle 的链路实验](https://doi.org/10.5281/zenodo.24248281)。派生数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 保留署名。原始下载包、无线日志采集流程和预训练模型未随附。见[变换与署名](replication/SOURCES.md)、[早期来源追踪](replication/basis/receiver_memory_84_96/SOURCES.md)和[字体许可](brief/replay/font-license.txt)。

本项目为作者审阅中的研究稿。数学检查覆盖代数、构造与有限网格，仍需要独立审稿。论文和[复现说明](replication/README.md)记载了 AI 辅助研究、代码、绘图与写作的范围。
