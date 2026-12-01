# 复现单用户分块衰落实验

`protocol.json` 给出信道、随机种子、模型、训练与验证规则。`receiver.py` 定义信道观测、导频发送、状态特征和均衡器。`run_probe.py` 从实际模型产生复波形，训练接收端，按验证集冻结配置，然后解码测试图。研究用到的公共加载器、PSNR 和 DISTS 入口来自同仓库的 `experiments/inband-image-frontiers-20261128/study.py` 及其冻结运行时；本实验开始时的仓库版本为 `d0d81e610819c02258c76610f5fe4aa427036c5a`。

## 科学输入

- `result/identity.json` 记录 GPU、数值环境、模型与源快照的身份。`result/train1000.json`、`result/val256.json` 和 `result/common500.json` 列出源索引及预处理后的原生像素哈希。64 张验证图来自验证清单的前 64 项，测试集使用完整 500 项。
- 模型权重保存在 PFS 的 `modelTeam/liberai-checkpoint/liulu/var_comm`。盲收发前端为 `dir2_blind_csifree_v3/blind_blackbox/best_blind_v3.pt`，SwinJSCC 主网络为 `dir2_swinjscc_mismatch_v1/pretrained/SwinJSCC_w_SA_AWGN_HRimage_snr_psnr_C96.model`。
- 每张图每个工作点的原始信道实现由 `run_probe.py` 中的测试种子、批内位置和 `receiver.py::channel_draw` 确定。不同接收方法共用实际复增益和噪声张量。导频组另构造等帧长、等总能量的发送波形。全帧归一化在 TX 完成。
- 在登记的 A800 环境中，`launch_probe.py` 调用冻结 Python 运行时并记录真实进程退出码。源码、权重身份和原始测试输出应一同使用；保留的首次运行输出目录具有防覆盖检查。测试时不访问逐图发送归一化因子、源像素或隐藏信道来构造盲接收机输入。

## 从已有测量复算

在本目录执行以下命令，可从原生重建的逐事件指标复算配对结果。每个条件先在同一源的两次信道实现内平均，随后对 500 个源做联合重采样。`source_means.csv` 中的源才是统计单位。

```sh
python analyze_scores.py result/events.csv --columns snr_db source_id repeat arm --conditions 4 10 --sources 500 --repeats 2 --arms frozen_blind blind oracle estimated pilot4 shifted frame_mean --output analysis --identity-dir result --canonical-sources ../../reports/directions_20261123/evaluation/noma/common500_source_manifest.json
python fade_groups.py result/events.csv result/frames.csv fade_groups.csv --keys snr_db source_id repeat --mean-snr-db true_mean_snr_db --dispersion-db true_std_snr_db --arms blind oracle estimated
```

`shifted` 用相同的一批真状态，将其在每帧内循环错移 16 块。`frame_mean` 把每帧线性域的真 SNR 均值提供给所有块。这两项沿用同一个已训练的真状态接收器，仅在测试时改变输入。`estimated` 的训练可以使用合成信道的真值监督；实际接收只使用当前帧的带噪波形和固定训练集参数。

`draw_examples.py` 从 `result/examples_manifest.csv` 读取预先固定的三个源的首个重复。图下的数字来自对应事件的浮点重建。PNG 是展示副本。

```sh
python draw_examples.py --source-ids common500/0000 common500/0001 common500/0002 --source-identity ../../reports/directions_20261123/evaluation/noma/common500_source_manifest.json
python draw_effects.py
```

图库脚本默认使用 Windows 等线字体；其他系统可用 `--regular` 和 `--bold` 指定支持简体中文的字体文件。两张图中的 30 个图块按整幅 256×256 像素输出，并与对应显示 PNG 逐像素核对。配对图由 Matplotlib 3.11.2 读取 `analysis/paired_differences.csv` 生成，点表示测试源的平均差，横线表示同源重采样得到的逐项 95% 区间。
