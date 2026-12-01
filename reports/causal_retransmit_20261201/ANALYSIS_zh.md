# 图像低分位的分析与出图

每张测试图的 PSNR 和 DISTS 先在该信噪比的四次信道实现内取算术平均。令 \(s_{i,m}\) 为第 \(i\) 张图在方法 \(m\) 下的平均 PSNR。主比较为 \(Q_{0.10}(s_{i,\mathrm{adaptive}})-Q_{0.10}(s_{i,\mathrm{fixed}})\)，即两条画质分布各自第 10 百分位的差。区间通过成对重采样 500 个源图编号得到，每次同时带入同一源的两组数据，重新求两组分位数和差值。计算使用 10,000 次重采样，固定规则见 [analysis_design.json](analysis_design.json)。

`analysis/summary.csv` 和 `analysis/paired.csv` 还提供两种方法各自最低 50 个源的平均 PSNR。组成这 50 个源的图像可以随方法而变；在每次重采样中也按各组的当前排序重新确定。DISTS 越低越好，所以给出其第 90 百分位，反映感知距离较大的尾部。区间是每项的逐点区间，适用于本次冻结的收发配置。

`analysis/fixed_bottom_decile.csv` 保持另一种问题的样本身份固定。它先按固定组的源平均 PSNR 选出最低的 50 张，然后在这同一批图上对照两种收发配置。该子集依据测试固定组的表现筛选，其结果为描述性结果。

在本目录下，以 Python、NumPy、Pillow 和 Matplotlib 运行以下命令。图库默认使用 Windows 等线字体，其他系统可通过 `--regular`、`--bold` 指定中文字体文件。

```sh
python analyze.py --repeats 4
python draw_comparison.py
```

`figures/psnr_lower_tail.png` 和配套 PDF 展示全部 500 个源的经验分布中最差的四分之一，水平 10% 线对应预先确定的主指标。`manifest_first` 图取测试清单原顺序前三张，`fixed_tail` 图取固定组源均 PSNR 从低到高的第 10、25、40 名。图下的质量来自所展示的第一次信道实现，与决定尾部排序的四次实现的平均值是两个不同的量。

图库以 256×256 原生尺寸原样拼接同源的三个 RGB 图块。`figures/example_checks.json` 记录展示模板、像素哈希核对、原生浮点指标配对以及各轮实际请求的块。块号由 1 到 32 编号，表示发送波形中的时间块。回执通过轮数来自这些实际信道实现的控制记录。
