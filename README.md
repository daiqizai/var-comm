# The Cost of a Single Fallback Decision at Vanishing Record Quotas

[中文速读 · 6 页](brief/note.pdf) · [主线与证据](STORY_zh.md) · [双栏论文 · 34 页](proofs/reading.pdf) · [单栏审阅稿 · 87 页](proofs/review.pdf) · [定理复核](AUDIT_zh.md) · [报文回放图解](brief/replay.pdf) · [离线交互演示](brief/replay.html)

**留档率趋近于零，为什么仍可能多错八分之一？** 主字段必须无误送达，辅助记录可以缺档。每本码书中，同一个主字段的输入构成一行。受限接收器只要能在某行留档，该行缺档时就只能给一种默认判决。完全不留档的行可以区分多种判决。联合码则可以利用所有收到的码字做判决。

对每个 $q\ge16$，只需两个等概率主字段取值、四个码字和三种判决，就能构造一张所有输入都有正概率的信源表。把最低留档率从零提到 $1/q$，受限接收器相对联合码的最优错误率增量从零变为恰好 **12.5 个百分点**。一条少见的记录会改变同一行中大量缺档输入的判决。双方都可以重选留档记录、重分码字并使用独立共享随机性。

[![四个码字在 q=20 时的三种用法和两条最优错误率曲线](proofs/figs/four_words.png)](proofs/four_words.tex)

图中是[一张固定信源表上的精确值](checks/expected/four_words.csv)。对所有信源取最坏值后，$q=20$、$u=1/20$ 时得到约 12.745868 个百分点。[定理 23](proofs/terminal.tex)进一步说明，若每次有 $2m$ 个码字、主字段等概率、至少三种判决，在 $u=1/q$ 且 $q$ 增大时，最坏损失的极限为偶数行的 $1/8$ 和奇数行的 $(1-1/m^2)/8$。只要 $q\ge217$，三行的最坏值就严格小于两行和四行。见[证明](proofs/profileproof.tex)及[检查](checks/expected/quota_scale.csv)。

判错指接收端没有复现发送端的决定。实测四比特表上的最大差距只有 0.130 至 0.427 个百分点。八字节报文无缓存回放的首次尝试中，与为每人从六种拟合方案里事后选出的最佳对照相比，联合码每千次总查询少约 2.38 至 3.55 次分歧。活动识别准确率另行评估。详见[证据与局限](STORY_zh.md)。

## 有限规模的新结果

设 `S = m(1-u)`。在均匀主字段、`2m` 个码字、至少三种判决的模型下，当前稿的[第五节](proofs/terminal.tex)给出了以下结果。推导和边界条件见[中文复核](AUDIT_zh.md)。

- **最后一个单位的缺档量**。当 `m ≥ 2`、`q ≥ 5`、`0 ≤ S ≤ 1` 时，最坏损失与 `q` 无关。只需最大化下式，且当 `S` 趋近零时，`mW` 的首项为 `S²/16`。取等时联合码只需随机选择两本码书之一，两本码书使用同一信源。
- **两行模型**。当 `m = 2` 时，`5 ≤ q ≤ 14` 的每个整数都已覆盖全部留档率。`q = 12, 13, 14` 时，低留档率的起始直线和中间公式之间多出一段曲线，见[定理 20 的证明](proofs/lowproof.tex)。对所有 `q ≥ 15`，[定理 21](proofs/slopeproof.tex) 把精确区间的左端推到了 `1/q` 以下。因此任意 `q ≥ 5`、`u ≥ 1/q` 都有精确解。
- **两行也能达到同样的极限**。固定 `m = 2`，让 `q` 增大，`qu` 趋于有限值 `x`。推论 22 给出的极限为 `x/8`（`x ≤ 1`）和 `1/4 − 1/(8x)`（`x ≥ 1`）。例如 `u = 1/q` 时极限为 12.5 个百分点，有限 `q = 65536` 时约为 12.500095 个百分点。
- **高留档率的两个整数**。令 `d = floor((q−1)/2)`。当 `q ≥ 15`、`1/[2(1+√d)] ≤ u < 1` 时，比较两个相邻整数就足够的统一门槛由 `S ≥ 65536(1+√d)` 降至 `S ≥ 64(1+√d)`。门槛以下还可用[定理 19 的局部条件](proofs/certificate.tex)判定。下表的 100 行和 1000 行都靠这一条件得到精确解。
- **奇数行**。命题 16 给出靠近峰值的一段精确区间。命题 17 另给出一般有理配额的有限代数枚举思路。枚举可能很大，当前计算器保留未覆盖区间的上下界。

$$
 mW_1(u)=\max_{0\le r\le S}\frac{(S-r)r(1-r)}{2(2-r)}
 \qquad (0\le S\le 1).
$$

## 先算一个有限规模的例子

`paper/single-fallback` 有独立的 Git 历史。已有这个分支的工作区可直接从根目录执行下文命令。首次获取时只需取这个分支。

~~~bash
git clone --single-branch --branch paper/single-fallback https://github.com/daiqizai/var-comm.git
cd var-comm
~~~

[计算器](checks/exact.py) 仅依赖 Python 3.10+ 标准库。三个参数依次是等概率主字段的取值数 `m`、记录的取值数 `q` 和最低留档概率 `u`。使用分数或小数输入概率。模型假定每次有 `2m` 个码字，至少三种判决，允许独立共享随机性。输出是对信源取最坏情况的概率损失，乘以 100 得到百分点。

~~~bash
python3 checks/four_words.py .build/example
python3 checks/exact.py 2 20 1/20
python3 checks/exact.py 3 65536 1/65536
python3 checks/exact.py 4 65536 1/65536
python3 checks/exact.py 2 6 1/6
python3 checks/exact.py 2 5 1/2
python3 checks/exact.py 3 5 1/10
python3 checks/exact.py 2 11 1/12
python3 checks/exact.py 2 12 1/100
python3 checks/exact.py 2 13 21/338
python3 checks/exact.py 2 65536 1/65536
python3 checks/exact.py 2 15 1/100
python3 checks/exact.py 281474976710656 65536 1/4
python3 checks/exact.py 100 16 1/4
python3 checks/exact.py 1000 65536 1/4
python3 checks/exact.py 40 16 1/4
make smoke
~~~

| 输入 | 应看到的结果 | 依据 |
|---|---|---|
| `2 20 1/20` | `exact_algebraic`，约 12.745868 个百分点 | 定理 21。前一条命令生成的 `.build/example/four_words.csv` 给出图 1 的固定信源结果 |
| `3 65536 1/65536` | `bounds`，11.10805 至 11.11264 个百分点 | 定理 23，三行极限为 1/9 |
| `4 65536 1/65536` | `bounds`，12.49961 至 12.50153 个百分点 | 定理 8、23，四行极限为 1/8 |
| `2 6 1/6` | `exact_algebraic`，最坏损失为 `(13−√57)/84`，约 6.48829 个百分点 | 定理 18 |
| `2 5 1/2` | `exact_algebraic`，最坏损失为 `(5√5−11)/8` | 定理 14 |
| `3 5 1/10` | `exact`，最坏损失为 `7/190` | 命题 16 |
| `2 11 1/12` | `exact`，最坏损失为 `1/9`，比近似曲线高 `1/144` | 命题 10 |
| `2 12 1/100` | `exact_algebraic`，约 1.63197 个百分点，三次方程指定其精确值 | 定理 20 的起始直线 |
| `2 13 21/338` | `exact`，最坏损失为 `37/338`，严格高于起始直线的延长线 | 定理 20 的新增区间 |
| `2 65536 1/65536` | `exact_algebraic`，约 12.500095 个百分点 | 定理 21，二次方程的根 |
| `2 15 1/100` | `bounds`，1.94466 至 2.00021 个百分点 | 定理 21，低于精确区间 |
| `281474976710656 65536 1/4` | `exact`，两个相邻整数中 `h = 105843869650722` 最优 | 定理 11、式 (47) 和[精确分数](checks/expected/record_16bit.json) |
| `100 16 1/4` | `exact`，`h = 43`，最坏损失为 `88/775`，约 11.35484 个百分点 | 定理 19、[码书构造与对偶核验](checks/expected/medium_integer.csv) |
| `1000 65536 1/4` | `exact`，`h = 376`，最坏损失为 `1021207/5476750` | 定理 19，16 位记录 |
| `40 16 1/4` | `bounds`，约 11.3043 到 11.3686 个百分点 | 现有充分条件尚不能确定全局最优值 |

`exact` 时以 `lower` 或 `upper` 的有理数为准。`exact_algebraic` 也有精确公式，`lower` 和 `upper` 是它的有理包围。`candidate_sources` 列出仍可能最优的候选，`polynomial` 按常数项到最高次项排列，`root` 隔离唯一实根。若保留多个候选，取这些代数值的最大值。`bounds` 表示仍缺少匹配的全局上界或下界。若返回 `quota_scale`，其中的 `profile` 是定理 23 的近似值，最终区间由各项可用的界取交得到。小数显示向外舍入。

`make smoke` 检查四码字例子、奇偶行差异、精确分数、代数根、两行模型覆盖范围、未解实例和论文引用的四份数据表。

## 从论文找到代码和证据

| 阅读位置 | 实现与材料 |
|---|---|
| 论文主文件和参考文献 | [双栏入口](proofs/reading.tex)、[单栏入口](proofs/review.tex) 共用 [article-body.tex](proofs/article-body.tex) 和 [references.tex](proofs/references.tex) |
| 图 1 | [四码字证明](proofs/four_words.tex)、[独立枚举与核对](checks/four_words.py)、[结果](checks/expected/four_words.csv)、[绘图](proofs/plot_four_words.py) |
| 定理 8 的统一界 | [正文](proofs/fixed.tex)、[证明](proofs/curveproof.tex)、[曲线计算](replication/extension/math/curve.py)、[复核记录](AUDIT_zh.md) |
| 定理 9、命题 10、定理 11 | [有限规模结论](proofs/finite.tex)、[整本码书的证明](proofs/hardproof.tex)、[相邻整数的证明](proofs/integerproof.tex)、[独立枚举](checks/oracle.py)、[参考结果](checks/expected/) |
| 定理 14 至 18 | [最后一个单位的证明](proofs/terminalproof.tex)、[两行与奇数行](proofs/twoproof.tex)、[偶数记录](proofs/evenproof.tex)、[一元多项式求根](checks/finite.py)、[偶数记录算法](checks/even.py) |
| 定理 19 | [证明和局部条件](proofs/certificate.tex)、[计算器](checks/exact.py)、[独立验证](checks/verify_integer.py)、[门槛以下的算例](checks/expected/medium_integer.csv)与[统一门槛检查](checks/expected/integer_threshold.csv) |
| 定理 20 | [低留档率的证明](proofs/lowproof.tex)、[计算方法](checks/low.py)、[验证脚本](checks/verify_low.py)、[区间符号](checks/expected/low_signs.csv)、[129 组构造](checks/expected/low_sources.csv) |
| 定理 21 和推论 22 | [证明与取等构造](proofs/slopeproof.tex)、[计算方法](checks/slope.py)、[符号和码书验证](checks/verify_slope.py)、[71 组信源](checks/expected/slope_sources.csv)、[尺度检查](checks/expected/slope_scale.csv) |
| 定理 23 | [一般配额尺度的证明](proofs/profileproof.tex)、[计算](checks/quota_scale.py)、[逐价格整数比较](checks/verify_profile.py)、[320 组构造](checks/expected/quota_scale.csv) |
| 独立交叉检查 | [验证脚本](checks/verify_finite.py)、[228 个构造](checks/expected/finite_sources.csv)、[483 组代数参数](checks/expected/finite_roots.csv)、[高留档率压力测试](checks/expected/terminal_stress.csv) |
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
| `make theory` | 重算 21 份有限规模结果，逐字节比较 [checks/expected](checks/expected/) |
| `make validate` | 校验 [434 个文件](replication/SHA256SUMS)，独立解码 460 张码表的 29,440 个输入，运行早期验证和解析表检查 |
| `make decoder` | 从源代码编译接收器，运行独立的合成测试 |
| `make reproduce` | 从随附的派生输入重新训练，重建码表、时隙回放和图表，复验完整报文流 |
| `make replay` | 单独重跑固定时隙实验并比较十张结果表 |
| `make figures` | 从随附表格重绘五张图，写入 `.build/figs/`，每张均有 PDF 和 PNG |

完整回放会并行使用 12 个单线程留出折。MHEALTH、PAMAP2、DSADS 分别有 5、3、4 折。主实验逐字节比较 127 张确定性表，另对 3 张计时表核对工作量和分位数顺序。固定时隙实验再逐字节比较 10 张表。执行耗时随机器负载而变，数值库与硬件差异也可能影响重训结果。详见[验证记录](replication/VALIDATION.md)和[接收器接口](replication/extension/decoder/README.md)。

## 修改论文和复现材料

- 直接修改 [proofs/](proofs/) 下的 TeX 源码。`make paper` 使用 latexmk、pdfLaTeX 或 Tectonic 编译两种版式，结果在 `.build/paper/`。准备好 IEEEtran 1.8b、PSNFSS Times、AMS 字体及主文件列出的宏包。随附 PDF 由 Tectonic 和 TeX Live 2022 生成。
- [中文速读生成器](brief/make.py)与[演示生成器](brief/replay/generate.py)另需 Noto Sans SC 两个 TrueType 字重，文件名为 `z430.ttf` 和 `z680.ttf`。安装 `brief/requirements.txt` 后执行 `make notes FONT_DIR=/path/to/fonts`。如需检查三种浏览器宽度并打印演示 PDF，先执行 `.venv/bin/python -m playwright install chromium`，再用 `make notes-pdf FONT_DIR=/path/to/fonts`。输出都在 `.build/`。
- 在 [checks/](checks/) 和 [replication/](replication/) 中直接维护计算与实验代码。新一轮实验分别写入 `replication/reproduction.*`、`replication/extension/recompute.*` 和 `replication/extension/decoder/validation.*`。Git 忽略这些目录、编译产物和机器专用的 `config.local.mk`。
- [replication/basis/](replication/basis/) 保存前期实现和来源记录。[SHA256SUMS](replication/SHA256SUMS) 固定了复现基准，修改其中列出的脚本或输入会触发完整性检查。更新基准前先检查数值差异，再同步受影响的表、图和校验记录。构建命令保留已入库的阅读稿和参考表。

## 数据来源与研究状态

复现起点是三个数据集的派生传感器窗口和链路、重试、时钟数组。数据来源包括 [MHEALTH](https://doi.org/10.24432/C5TW22)、[PAMAP2](https://doi.org/10.24432/C5NW2H)、[DSADS](https://doi.org/10.24432/C5C59F) 和 [Dubrulle 的链路实验](https://doi.org/10.5281/zenodo.24248281)。派生数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 保留署名。原始下载包、无线日志采集流程和预训练模型未随附。见[变换与署名](replication/SOURCES.md)、[早期来源追踪](replication/basis/receiver_memory_84_96/SOURCES.md)和[字体许可](brief/replay/font-license.txt)。

本项目为作者审阅中的研究稿。数学检查覆盖代数、构造与有限网格，仍需要独立审稿。论文和[复现说明](replication/README.md)记载了 AI 辅助研究、代码、绘图与写作的范围。
