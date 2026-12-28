# 故事二 · 缺档时还能传递几种判决

本包合并第 84 至 97 轮。请先看[八页简报](brief.pdf)、[英文工作论文](paper.md)及[文献与审稿短评](position.md)。[交互实验](receiver_memory_84_96/report.html)展示第 84 至 96 轮的最小例、门槛、链路时点、份额与复核条件。第 97 轮的精确最坏损失写在简报第 7 至 8 页和英文稿第 3A 节。

## 复现

在解压后的 receiver_memory_84_97 目录运行下列命令。只需 Python 3.10 或更新版的标准库。程序校验包内散列和原 83 张表的统计量，然后在独立临时目录运行第 97 轮的两组数学检验，按字节核对 9 张新表。

```bash
python3 -B verify_all.py
```

重算所有传感器、编解码和链路结果另需 Linux、g++、Bash 与 Python 科学计算依赖。完整步骤见[前 13 轮复算说明](receiver_memory_84_96/README.md)。作为补充，根目录的 verify_all.py 已独立重算第 97 轮，不需再次训练传感器模型。原实验协议、主文、失效结果与检查脚本放在 receiver_memory_84_96 中，保留旧版文件散列。数据来源、许可和处理过程见[来源清单](receiver_memory_84_96/SOURCES.md)。

## 第 97 轮的新内容

- sharp97/protocol.md 和 amendment.md 记录原假设与见到三动作例后追加的二动作问题。sharp.py 检查一般动作的上界、达到上界的例子和确定码。limited.py 检查动作数不超过 K+1 时的更紧上界。frontier.py 与 cap.py 是前轮脚本的原样副本，方便单独运行。
- tables/certificate.csv 与 limited_price.csv 分别核对 92,780 和 25,420 组松弛的计数情况，用整数比较 a+b√n 的符号。groups.csv 列出一组独立按动作选择声明与缺档字的检验。local.csv 和 binary_weights.csv 各覆盖从 0 至 7 取整数的全部 32,767 个非零五元组。
- random.csv 用 320 个随机小表、3,520 组预算核对整条曲线的最大差。witness.csv 给出 32 个可以精确计算平方根的构造。deterministic.csv 穷举固定码表的例子。limited_witness.csv 的 33 项中新构造有 8 项平方根精确，24 项以有理数从下方逼近，另有一项重现第 94 轮的 1/24。无理参数的精确结论依靠证明。
- 为便于复算，第 97 轮程序将表写入自身目录的 tables。使用 verify_all.py 会自动在临时目录生成并比较。排版源在 presentation，若须重做八页简报，把 presentation 的绘图脚本与 data.py 放到前轮包的 presentation 副本中运行，字体与依赖说明见前轮来源清单。

## 阅读边界

简报第 2 页的 1/24 是给定分布的最优差距。第 7 页比较不同分布和不同最低留档量所能实现的最坏差距。第 97 轮结论专指特征取值数等于 2K+3，不能拿来约束整个 16 位传感器任务。数值验证没有替代同行对理论证明和相近工作的独立审阅。
