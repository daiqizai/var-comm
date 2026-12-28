# TCCN 改稿材料

基于 [实验目录](https://github.com/daiqizai/var-comm/tree/73cd9604f65ff4ba9a944c809aafc4100e0ba12d/experiments/tracka-swin-oma-flow-20261221)。仓库保持原样。所有结果来自该版本，未运行新模型。

- **TCCN_revision_plan.md** 是改稿建议，含主线、七图七表的取舍、两项优先实验和可选问题。配图与本文在同一目录。
- **tccn_blocks.tex** 是英文替换段落。按段首注释粘贴到原模板的相应位置。包含题目、166 词摘要、5 个关键词、引言、贡献、相关工作、实验条款、插图、结果与结论。仅使用已有实验。此文件不含文档头和作者信息，不作为完整稿件编译。合入后应在原仓库里重新生成并验证交叉引用与页数。
- **additions.bib** 包含本次段落用到的四条新增文献，hua2026icl 和 dehos2007pa 已在原参考库。若之前已合入 ring_related.bib，无需重复合并这四条。注意更新生成器的固定条目数量检查。
- **pilot_evidence.pdf** 为约 7.16 英寸宽的矢量图。按片段的相对路径放入实验目录的 figures。PNG 用于预览。
- **pilot_contrasts.csv** 每行对应一个数据集和一种工况。基线及估计量单位为 PSNR dB。pilot 表示 ICL 未扰码、Chu4 减 ZC。scramble 表示 ICL 固定 Chu4、QPSK 减未扰码。receiver 表示相同 Chu4 和 QPSK 下 WL-DA 减 ICL。bca_lo 与 bca_hi 是 95% BCa 界，t_lo 与 t_hi 是配对 t 区间，p_holm 沿用原全因子检验族。Gaussian 与匹配单环两列为均值之差。gap 为该格 4 个 ICL 组合中最高均值减去 Chu4 加 QPSK 的均值。
- **gate_activity.csv** 为 Kodak24 的门控诊断。active_frac 是 g 大于 0 的比例，sat_frac 是 g 不小于 0.999 的比例。原值在 0 到 1 内，图中显示百分比。
- **matched_controls.csv** 为 Kodak24 标准先验、四环 2D Chu 减单环 2D Chu 的 WL-DA 配对对照，p_raw 没有做多重比较校正。
- **plot_pilot_evidence.py** 为重绘与导出数据脚本。Python 3.10+ 和 ReportLab 即可。运行 python plot_pilot_evidence.py 可用随附 CSV 生成 PDF。运行 python plot_pilot_evidence.py --results <实验目录下的 results 路径> 则从两份发布 JSON 重新导出 CSV 并生成 PDF。脚本会覆盖同目录同名输出。它不加载训练权重，不访问网络。
