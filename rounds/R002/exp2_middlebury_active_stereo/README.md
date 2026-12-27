# R002-EXP2 · Cand-1 主动双目采集

**开发集裁决为 ARCHIVE。** 单目标高清双目联合匹配有正交互。允许等字节双视角多描述参与竞争后，8 个评估场景的 40 个决策全部选择 MD。知道真实 q 未改善 Bad2，也没有观察到最优动作从分散覆盖转为互补精查的稳定反转。

## 主结果

7 个 dev_cal 场景来自 3 个场景族。dev_eval 有 8 个场景、6 个独立场景族。以下是五个 q 等权、各场景等权的平均误差。Bad2 用百分数，MAE 用像素，均越小越好。

| dev_eval 策略 | 候选区 Bad2 | 全图 Bad2 | 候选区 MAE | 全图 MAE |
|---|---:|---:|---:|---:|
| Fixed-Dispersed (D) | 67.482 | 61.124 | 12.817 | 11.148 |
| Fixed-Complementary-Stereo (P) | 63.711 | 60.362 | 12.275 | 11.044 |
| Killer-Stereo-MultiDescription | 36.917 | 54.929 | 6.761 | 9.930 |
| Best-Correlation-Blind | 36.917 | 54.929 | 6.761 | 9.930 |
| Adaptive-True-q | 36.917 | 54.929 | 6.761 | 9.930 |
| Adaptive-Shuffled-q | 36.917 | 54.929 | 6.761 | 9.930 |
| No-Joint-Stereo-Ablation | 36.917 | 54.929 | 6.761 | 9.930 |

| 候选区 Bad2 | q=0 | 0.125 | 0.25 | 0.375 | 0.5 |
|---|---:|---:|---:|---:|---:|
| 固定 D | 67.482 | 67.482 | 67.482 | 67.482 | 67.482 |
| 固定 P | 68.330 | 66.020 | 63.711 | 61.402 | 59.093 |
| MD 及选择 MD 的策略 | 25.581 | 31.249 | 36.917 | 42.585 | 48.253 |

### 配对检验与预注册裁决

- 固定 D 取 D_LL，固定 P 取最高风险区 P_A。记状态误差为 e，收益为 e00 − e，故 Γ = e10 + e01 − e11 − e00。候选区 Γ_P 为 18.473 pp，95% CI [14.908, 24.497]。Γ_D 在舍入误差内为零，源于分区解码后两个不重叠区域的误差可加。
- q=0 时，固定 D 比固定 P 少 0.848 pp，95% CI [−0.162, 1.989]。q=0.5 时固定 P 比固定 D 少 8.389 pp，95% CI [6.981, 10.577]。前一个区间跨零。纳入全部合法动作后，q=0 时最佳 D 类比 MD 多错 41.901 pp，q=0.5 时最佳 P 类比 MD 多错 10.840 pp。
- ΔΓ 为 Γ_P − Γ_D。对所用的固定动作，反转幅度定义为两端 D 相对 P 的误差差值之变化，即 0.5 ΔΓ。用 NP_A 替换 P_A 后，候选区反转幅度由 9.237 变为 −0.650 pp，绝对值保留 7.04%，全图保留 7.50%。候选区 I_stereo = ΔΓ_joint − ΔΓ_indep 为 19.773 pp，95% CI [15.953, 25.206]。交互来自对固定动作的配对消融。第七臂沿用真实 q 策略，只在选中 P 时替换联合解码，故本轮第七臂始终执行 MD。
- 预注册要求稳定反转、Γ_P 的 95% CI 下界大于零、消融衰减超过 25%，且真实 q 相对盲选、打乱 q 和 MD 各至少改善 0.50 pp 并排除零。三项实测差值在两个区域均为 **0.000 pp，95% CI [0, 0]**。无论仅检查固定对照还是让所有动作竞争，都应归档淘汰。
- 实现将稳定反转操作化为固定 D/P 及全动作类别在两端的优势区间下界均为正。全动作类别在各次重采样的场景均值上取最小误差，未给发送端提供逐场景真值择优。主表同时列出候选区和全图的独立判据。五点等权、固定 D 的视角、窗口与字节预算、岭惩罚和上述稳定性检验细节是本实现的选择。
- 补充分析 dev_explore_lofo 覆盖 15 个场景、9 族。每次仅以其他 8 族重新拟合，所有样本都只计一次折外结果。真实 q 仍全部选 MD，候选区和全图 Bad2 分别为 32.304% 和 52.737%。该分析涉及开发评估折标签，独立于主模型，不参与冻结或选择。主评估只有 6 个重采样单位，结论限于该开发集和编码设置。

## 运行与产物

在实验目录执行。用环境变量 PY 指向指定的 frozen_visual_py310 解释器，PYDEPS 指向指定依赖目录。MANIFEST、STEREO_ROOT、OUT_DIR 分别指向开发清单、只读图像根和原始结果目录。

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PYDEPS"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
"$PY" run_exp2.py --manifest "$MANIFEST" --stereo_root "$STEREO_ROOT" \
  --out_dir "$OUT_DIR" --summary_out dev_summary.json
"$PY" verify_exp2.py --out_dir "$OUT_DIR" --summary_out dev_summary.json
"$PY" test_exp2.py --out_dir "$OUT_DIR" --summary_out dev_summary.json
```

- `dev_summary.json` 的 `tables.dev_eval` 为主表，`tables.dev_explore_lofo` 为补充表。各臂的 by_q 数组按 q 从 0 到 0.5 排列，avg 为五点均值。adaptive_reductions 按对照误差减真实 q 误差计算。action_counts_by_q 给出逐点选择次数。
- 原始结果目录包含 `calibration.json`、`dev_preflight.json`、`dev_per_sample.jsonl` 和 `dev_packets/<序号>/*.bin`。序号按 JSONL 行从零起算。每行含窗口、特征、包账本、各状态误差、动作期望、交互和策略选择。policies 的臂次序见摘要 config.arms。
- `verify_exp2.py` 不导入实验实现。它检查包体和 JPEG，使用对偶岭回归核对选择，从 JSONL 四状态误差独立积分、按族取样并插值计算分位数。此次 90 个包、6,547 个数值通过检查，最大绝对差为 2.84 × 10⁻¹⁴。回执见 `dev_verification.json`。独立统计校验以记录的状态误差为输入。图像解码和评分的可重复性另由冻结重跑检查。
- 两次推断均按 scene_family 整族有放回抽取与原族数相同的族，保留族内所有场景，所有策略和 q 共用每次抽样。采用 NumPy default_rng 种子 200602 和 2,000 次重复，报告百分位 95% CI。区间以已拟合的策略及折外预测为条件，不对每次抽样重训。

### 冻结评估

新清单为含 scenes 数组的 JSON，每项提供 scene_id、scene_family、rel_dir 和 view1_sha256、view5_sha256、disp1_sha256，使用同一 ThirdSize 刻度。评估集不得包含校准场景或其物理族。加载冻结系数并校验代码与环境签名。此模式不拟合，不运行交叉验证。输出文件前缀为 eval。

```bash
"$PY" run_exp2.py --eval_only --cal_file "$OUT_DIR/calibration.json" \
  --manifest "$EVAL_MANIFEST" --stereo_root "$STEREO_ROOT" \
  --out_dir "$EVAL_OUT" --summary_out "$EVAL_OUT/summary.json"
"$PY" verify_exp2.py --cal_file "$OUT_DIR/calibration.json" \
  --out_dir "$EVAL_OUT" --summary_out "$EVAL_OUT/summary.json"
```

本次以原清单的 8 个 dev_eval 场景按原顺序构成重跑清单，放在原始结果目录的 `tmp/eval_manifest.json`，冻结输出在 `replay`。以下命令核对 9 项单元测试、两个独立审计以及逐场景结果和完整主表的精确一致性。

```bash
"$PY" test_exp2.py --out_dir "$OUT_DIR" --replay_dir "$OUT_DIR/replay"
```

## 几何和链路实现

1. 首个校准场景是 Bowling1。清单中没有 Art 或 Books。原始灰度图用 StereoSGBM，最小视差 0，搜索 96，块宽 5。仅在 disp1 非零且 x ≥ 96 的像素评分。disp1 / 3 的中位绝对误差为 0.25 px，干净 Bad2 为 14.763%。加上 dmin / 3 后中位误差为 96.667 px。采用无偏移刻度。无效预测不会从分母中删除。Bad2 严格要求绝对误差大于 2 px。
2. 两视图各缩至四分之一宽高，以质量 40 编为灰度 JPEG，按实际字节计费，再双三次上采样。左右互检、光度残差和梯度构成风险分数。排除反向匹配不可搜索区域的伪失配后，按 16 px 步长选两个不重叠的 112 × 112 窗口。右块依预览中位视差平移，扩展到完整视差搜索范围。立体计算使用同坐标局部条带，未收到的部分用共享预览填充，只更新目标窗，失配回退到预览。
3. 每包恰好 8,192 字节，含 8 字节前缀、每块 14 字节目标和视角标记、坐标尺寸与长度描述、实际 JPEG 和零填充。按包搜索可容纳的质量。每场景前向总开销为两幅预览字节加 16,384，实测为 18,408 至 19,792 字节。MD 的两个独立包分别按 0.60 与 0.67 倍宽高携带 A、B 双视图，两包到达时先平均上采样像素再匹配。NP_A 和 NP_B 将两个高清配预览的结果按有效性和光度残差加权。
4. 对 P_A、P_B、D_LL、D_RR、D_LR、D_RL、MD 及两项消融分别计算 00、10、01、11。概率依次为 q、0.5−q、0.5−q、q。按上述顺序枚举七个合法动作，平局优先较早动作。以两窗预览风险、无效比例、梯度、残差和位移拟合标准化多输出岭回归，惩罚系数 10，截距不惩罚。预测三个非空状态相对预览的候选区 Bad2 收益。三种选择器仅在决策时分别代入 0.25、真实 q 或 0.5−q，评分始终用真实 q。
