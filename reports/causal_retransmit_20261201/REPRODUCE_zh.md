# 因果补发实验的代码与测量入口

## 模型、数据和科学运行

沿用同仓库 `reports/pilotfree_reliability_20261201/` 中的原生盲图像收发机、模板和接收前端。父版本为 `16f9145d90ac0989edeebd33d57ad973e2d90280`。模型权重、环境及完整图像库的存放方式见该实验的 `REPRODUCE_zh.md`。`run_causal.py` 逐项校验父实现、权重及 1,000 个训练源的身份，再从冻结发射机重新生成训练波形的统计量。训练图仅用于模板及方差，无梯度更新。`protocol.json` 固定信道模型与校准规则，`physical.py` 实现衰落、在线选择、握手波形和两次观测合并。`launch.py` 在登记的 A800 环境内以单 GPU 运行 `run_causal.py`。`transport.py` 是原 PFS 文件布局的传输入口。

每个工作点使用验证集前 64 张图、每图两次信道实现，按逐源 PSNR 的第 10 百分位冻结规则及合并系数。`result/validation.csv` 与 `result/freeze.json` 记录候选与选定参数。正式测试包含原有 common500 全体，4 和 10 dB 各四次配对信道实现。`result/events.csv` 保存各事件的原生 PSNR、DISTS、能量和占用时段；`result/decisions.csv` 记录实际请求、TX 解码出的索引和 RX 解码出的回显，以及决策结束后统计的真实衰落。真实衰落量仅用于复核。完整模型状态、训练数据及展示图像缓存按原存储策略保存在 PFS。

## 从发布的逐事件测量复算

在此目录运行以下命令即可重算主要统计和展示图。绘图的 `--regular` 和 `--bold` 可指定本机已安装的中文字体。

```sh
python analyze.py --repeats 4
python draw_comparison.py
python source_tradeoffs.py result/events.csv source_tradeoffs.csv --fixed fixed --adaptive adaptive
python tail_repeat_check.py result/events.csv tail_repeat_check.csv
```

`analysis_design.json` 中预定了配对单位、重采样方法和两组案例的选择规则。图下的数字对应所显示的具体信道重复，统计表对应逐源重复均值。首次发送参照复用了本实验时间线上的首传观测，两种等预算保护方案才构成主要比较。
