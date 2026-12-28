"""Render a human-readable companion directly from the public JSON."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results"


def render(s):
    yield "# R014-EXP1 开发集实证结果"
    yield ""
    yield "评测包含 177 个独立 WMO 浮标，每个浮标有 100 个压力层和 4,950 个混合查询。C1、C2 通过，C3、C4 未通过。未解封留出集。"
    yield ""
    yield "## 单包主表"
    yield ""
    yield "风险 L 越小越好。密度和混合增密 RMSE 及混合绝对误差 P95 单位均为 kg/m³。字节按帧头、结构、偏移与尺度、深度索引、数值、填充的顺序列出。"
    for b, methods in s["methods"].items():
        yield ""
        yield f"### {b} B"
        yield ""
        yield "| 方法 | L | 密度 RMSE | 混合 RMSE | P95 | 字节 |"
        yield "|---|---:|---:|---:|---:|---|"
        for name, m in methods.items():
            counts = "+".join(str(m["bytes"][k]) for k in
                              ["header", "structure", "scales_offsets", "depth_indices", "values", "pad"])
            yield (f'| {name} | {m["L"]:.8g} | {m["rmse_r"]:.7g} | {m["rmse_C"]:.7g} | '
                   f'{m["P95_abs_C"]:.7g} | {counts} |')
    yield ""
    yield "## 四项主检验"
    yield ""
    yield "区间为 10,000 次浮标级配对 Bootstrap 的 98.75% 相对收益区间。C4 的区间在每次抽样内重算总体策略包络。C4 的零阈值胜场、二项 p 值和功效只作补充。"
    yield ""
    yield "| 检验 | 相对收益 | 区间 | 胜场 | 单侧 p | 代入功效 | 判定 |"
    yield "|---|---:|---|---:|---:|---:|---|"
    for name, test in s["hypotheses"].items():
        for label, row in [(name, test)] + ([("C2 B09", test["B09"])] if name == "C2" else []):
            lo, hi = row["relative_CI98_75"]
            yield (f'| {label} | {row["relative"]:.5%} | [{lo:.4%}, {hi:.4%}] | {row["wins"]}/177 '
                   f'| {row["p_one_sided"]:.5g} | {row["plugin_power"]:.6g} | '
                   f'{"通过" if row["passed"] else "未通过"} |')
    yield ""
    yield "## 双包同边际擦除"
    channel = s["channel"]
    yield ""
    yield (f'免费 CSI 包络收益为 {channel["free_G_rel"]:.4%}。公平账本给固定策略 68 B 和 69 B，'
           f'固定包络风险为 {channel["fixed_R"]:.9f}，付费自适应风险为 {channel["adaptive_R"]:.9f}。'
           f'若只使用校准池选定的双方策略，收益为 {channel["cal_locked"]["relative"]:.4%}。')
    for b in ("128", "137"):
        yield ""
        yield f"### {b} B 固定策略族"
        yield ""
        yield "| 策略 | L00 | L10 | L01 | L11 | R(.05) | R(.25) | R(.45) |"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|"
        for name, row in channel[b]["policies"].items():
            nums = row["L00_L10_L01_L11"] + row["R"]
            yield f"| {name} | " + " | ".join(f"{x:.8g}" for x in nums) + " |"
    yield ""
    yield "## 物理干预和负对照"
    yield ""
    yield (f'- I1 最大密度漂移 {s["I1"]["max_drift"]:.4g}，两档 B01/B02 配对误差减下界的最小值 '
           f'{s["I1"]["min_slack"]:.6g}。')
    yield (f'- I2 以训练残差标定的 SNR 超过 1 的模态数范围为 {s["I2"]["rank_min_median_max"]}（最小、中位、最大）。'
           '数值取决于输入幅度和噪声协方差的支撑空间。')
    yield (f'- I3 层序置换后，混合查询值多重集最大漂移为 {s["I3"]["max_multiset_drift"]:.4g}，'
           f'原位置配对变化的 RMS 中位数为 {s["I3"]["median_C_change"]:.6g} kg/m³。')
    for kind, key in [("高", "high"), ("低", "low")]:
        a = s["cases"][key]
        yield (f'- {kind}补偿案例 WMO {a["wmo_id"]}，{a["basin"]}。'
               f'I1 两端混合差 RMS 为 {a["I1_RMS"]:.6g} kg/m³。')
    yield f'- N1 线性状态方程最大虚假混合增益为 {s["N1"]["max_spice_gain"]:.5g}。'
    yield f'- N2 高斯模拟与一阶传播混合噪声比值中位数为 {s["N2"]["median_MC_over_propagated_C"]:.5g}。'
    yield f'- N3 打乱提示后期望相对收益为 {s["N3"]["expected_G_rel"]:.4%}。'
    yield f'- N4 穷举 {s["N4"]["bits_flipped"]:,} 次单比特翻转，拒收率为 {s["N4"]["rejection_fraction"]:.6%}。'
    yield ""
    yield "## 放弃门与防火墙"
    yield ""
    yield " | ".join(f'{key} {status}' for key, status in s["gates"].items())
    yield ""
    yield "K12、K13、K15 触发。K16 尚无阶段五独立复算。结论仅涉及参考压力下的热力学查询，不能据此推断原位海洋混合率。"
    yield ""
    yield '`unlock_holdout = false`'


if __name__ == "__main__":
    summary = json.loads((OUT / "dev_summary.json").read_text())
    (OUT / "REPORT_zh.md").write_text("\n".join(render(summary)) + "\n")
