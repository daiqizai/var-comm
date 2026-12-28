# 判决与事后复核 · 第 84 至 96 轮

先看[六页简报](brief.pdf)或[离线交互稿](report.html)。[英文工作论文](paper.md)第 3 节给出最小分离门槛与精确曲线，第 4 节给出一般离散分布的计算方法，第 5 节处理指定记录集合，第 6 至 9 节介绍编码、回放、复核和限制。另有[中文静态稿](report.md)、[数据与许可](SOURCES.md)和[核查说明](CHECKS.md)。

## 如何复算

在解压后的 receiver_memory_84_96 目录运行。快速核查只用 Python 3.10 或更新版本的标准库，读取并校验包内文件。请保留断言功能。

```bash
python3 -B verify_report.py
```

单独复核三组数学结果只需 Python 标准库。以下命令会在一个新目录内生成表格并与参考表比较。

```bash
testdir="$(mktemp -d)"
for d in exact89 free94 hier96
do
  mkdir "$testdir/$d"
  cp "$d/"*.py "$testdir/$d/"
done
python3 -B "$testdir/exact89/exact.py"
python3 -B "$testdir/free94/frontier.py"
python3 -B "$testdir/hier96/cap.py"
for d in exact89 free94 hier96
do
  diff -qr "$d/tables" "$testdir/$d/tables"
done
```

完整重算使用 Linux、Bash、支持 C++17 的 g++、diff、Python 和 requirements.txt 内的依赖。测试环境为 Python 3.10.12、g++ 13.3.0。已有环境可以直接把 VAR_PY 指向相应 Python。首次安装可能需要联网。数值计算本身可以离线完成，无需 GPU。会并行启动多个人员折和多个来源的计算，建议留出足够内存和 CPU 时间。

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
VAR_PY="$PWD/.venv/bin/python" bash recompute_all.sh
```

程序创建新的 validation.XXXXXX 目录，复制必需代码与冻结输入，编译动态库，在干净目录生成 83 张 CSV 并核对内容。成功时末行输出 All tables reproduced. 不同平台或浮点库可能造成数值末位差异。重算目录保留各阶段日志和缓存。直接调用 compute.sh 会在所在目录生成缓存并写表，如需单独执行请使用副本。前轮目录只保留本包需要的依赖，旧轮完整主程序不在本包复算范围内。

## 按问题找材料

| 轮次 | 研究问题 | 入口 |
|---|---|---|
| 84 | MHEALTH 留档能否用于另一测量 | chest84/trial.py、analyze.py、tables/summary.csv |
| 85 | PAMAP2 的跨人复测 | pam85/extract.py、evidence/participants.csv、tables/summary.csv |
| 86 | 七个测量窗口和跨来源读出 | work86/moment.py、各来源 timing、contrast、transfer 表 |
| 87 | 逐行判定是否存在可留档记录 | rows87/shadow.py、rows.cpp、summary 表 |
| 88 | 双方分别优化候选动作的地址 | assign88/allocate.py、multi.cpp、results.py |
| 89 | 固定记录集合，给出最优差距 | exact89/exact.py、enumeration、robustness 表 |
| 90 | 同一部署的四次截止和交集 | cut90/link.py、replay.py、summary 表 |
| 91 | 42 种逐行切换码的同额混合 | quota91/sweep.py、match.py、mix、options、summary 表 |
| 92 | 反向迁移失败及事后校准 | shift92/shift.py、parameters、slices 表 |
| 93 | 两组都配有两个预测模型 | blend93/matched.py、summary 表 |
| 94 | 自由选择记录的完整曲线及五值门槛 | free94/frontier.py、checks、knots、separations 表 |
| 95 | 双方都估计历史特征后再加实收值 | proxy95/proxy.py、summary、people 表 |
| 96 | 缺档最多 K 种判决时的门槛与曲线 | hier96/cap.py、families、boundary 表 |

## 几个容易混淆的字段

- cut90 的 first、second、third、final 从同一方案读取。both 为首发和第四次都仍独有，early_only 为后来补齐普通片，late_only 为后来才取得独有记录。refit4 是单独优化第四次片位的方案。早期表中的 task=4 对应 refit4。
- opportunity 为缓存有效且只收到当前片的机会，z 为独有记录，scored 再要求胸部目标可用。miss 为联合码判决错配，switch_miss 为逐行切换码错配，match 为后者减前者。truth 是相对逐行切换的真值差，pair_gap 是相对专用二选一位的真值差。以上数值除逐人原始加权量外按每千个总问题计。
- cut90 的 ridge_base 与 ridge_extra 是每千问的加权平方损失总量。各自除以 scored 得到条件均方误差。ridge_rel 为 1 减损失比。两种读出只在独有且能评分的事件上比较。各表没有给出面向全部查询的相对降幅。
- quota91 的 constraints 为 1 时要求首发数量，2 时再要求第四次数量，3 时再要求相同读出下的最终复核净收益。global 为共同混合，each 为各折分别达标，pooled 为逐折混合后只要求总体达标。选择比例时使用测试汇总，因此只用作压力测试。
- shift92、blend93 和 proxy95 的文件名前缀是测试来源。blend93 的 predicted 用预测值替代第二个模型的真实特征，允许额外目标域胸部校准。proxy95 两组都先拿预测值，再给一方真实特征，迁移时没有目标域胸部校准。
- 理论例和传感器回放采用不同分布与码本。判决 D 是发送端模型的选择，真实活动标签是独立评价。完美复现 D 也可能判错真实活动。
