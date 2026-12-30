# 第 61 轮摘要（最终双盲验定稿收官：`OBJECTRON-BLIND-EVAL` 一次性盲验完成、独立 `xhigh` 零误差复算与全文/图 3 回填）

- **轮次与状态**：**R61（最终双盲验定稿收官）**｜GPU 消耗：**`1.0757 / 2.0000` A800 GPU 分钟**（专款授权 `C-R61-OBJ-BLIND-01`，剩余 `0.9243` GPU 分钟未用；旧 `R1–R53` `359.9268/360.0` 与 `C-R53-VERIFY-01` 保守账 `62.6255/60.0` 保持原样封账不重置）｜所有实验已停止，未投稿或发布预印本。
- **核心问题与预注册假设（`R58-PREREG-OBJECTRON-JOINT-v1.6`）**：在非转盘真实多视角场景（`Google Objectron`, `C-UDA-1.0`, `N=100` 个全新未见官方 `test` 物理物体序列，`Objectron-L2` 退化四随机种子物体内均值）上，① 域内训练的 `LearnedAttn_OBJ` 相对 `QualityGate_OBJ` 是否复现正向三阶历史适配增益（`O1`, `O2`）；② 同参数量（`1.05M / 922K`）敏感性对照 `R2A_AllView_Matched − R2A_MVOnly` 是否在 `Holm-4` 下显著为正（`O3`, `O4`，严格受 `UNMATCHED_SENSITIVITY_ARM` 归因上限约束）；③ 零样本工作室到真实域迁移是否全部反转（`ZS1–ZS4`）；④ `R2B` 精确等单视角干预是否在盲验上保持比特级 `max|ΔAcc1|=0, max|Δu1|=0` 及 Theorem 2 恒等式。
- **预解封闭环与独立审计**：
  1. `v1.6` 零科学改动重绑定（`bundle_file_sha256` 维持 `121e828062eb3bded9c2df4449a6f3e949ae03821f94f8138b7937abdcfa0402`；`11/11` 纯 CPU 测试普通/`-O` 双通，含 `BaseException` 异常计费）。
  2. 独立只读 `--effort xhigh` 预审 **`R61-AUDIT-GO-v7`**（[R61_audit_go_v7_codex.md](../reviews/R61_audit_go_v7_codex.md)）给出 **`GO`**（`0` P0、`0` P1；9/9 摘要匹配、6/6 真实代码路径异常计费注入测试通过、90 张 Attempt-2 缓存 JPEG 哈希 `e8cfc0e2...` 一致）。
  3. 开封前完成 Plan-A 远端锁定（`6fb04d41c72179855dbeaf750af7f88cbc8a22aa`，`EXACT_MATCH`），随后一次性运行完成 `OBJECTRON-BLIND-EVAL`（`1,375.92 s` 纯 CPU/网络流式下载与 Range 断点续传 + `64.54 s` = `1.0757` GPU 分钟 CUDA 活跃推理，峰显存 `1.80 GiB`；`100/100` 物体、`0/204` 与 DEV/R57 重叠、中位最小视角差 `12.49°`、中位跨度 `92.65°`）。
  4. 独立只读 `--effort xhigh` 盲验后法证审计 **`R61-AUDIT-BLIND`**（[R61_audit_blind_codex.md](../reviews/R61_audit_blind_codex.md)）给出 **`PASS_WITH_AMENDMENTS`**（`0` P0；全部 `200` 组盲验中点数组 `20,000` 个对象值与 `5,398` 项汇总字段独立复算 **`max_abs_err = 0.0`**）。
- **已验证的主要盲验结果与最强反例**：
  - **主检验 `O1–O4`（联合 `Holm-4`）`4/4 CONFIRMED`**：`O1 = +3.664 [+1.697, +5.650] mnat`（`p=6.6e-4`, `63/37`）、`O2 = +3.648 [+2.176, +5.121] mnat`（`p=4.0e-5`, `69/31`）、`O3 = +5.494 [+1.796, +9.085] mnat`（`p=2.2e-3`, `63/37`；CI 下界 `1.796 < MME 2.00`，按预注册点估判据通过）、`O4 = +11.353 [+6.670, +15.922] mnat`（`p=4.0e-5`, `67/33`）。
  - **关键机制发现与最强反例（已全量写入正文与图 3）**：
    1. **`O4` 曲率极性翻转分解**：`O4 = +5.852 (AllView) − (−5.501) (MVOnly)`，其中 **`48.45%` 源自 `DINOv2-B R2A_MVOnly` 从 DEV $K=+0.258$ 到盲验 $K=-1.1785\text{ nat}$ 的真实负曲率极性翻转**（95% CI `[-2.154, -0.186]` 严格负值，但 $u_3=2.767 < u_1+u_2=3.877$ 仍否决全局超模性），使冻结正向位图反向触发；探索性事后对齐反事实仅剩 `+1.161 ~ +2.101 mnat`。
    2. **共同权重显著反转**：`DINOv2-B R2A` 在 $w=0.30$ 反转为 **`-11.756 [-19.763, -3.611] mnat`**（`p_2s=0.00575`），而绝对 `Full` 效用差仍为 `+0.1726 nat`；`VGGT-L R1` 在 $w=0.20$ 点估反转 `-1.411 [-5.209, +2.552] mnat`。
    3. **识别平衡与跨骨干分歧**：`R2A` 保持 `UNMATCHED_SENSITIVITY_ARM`（`VGGT-L` 为 `DIAG_TIGHT_POINT_BALANCE` `ΔAcc3=-1.50 pp`；`DINOv2-B` 为 `DIAG_CONSERVATIVE_MV_HIGHER` `ΔAcc3=-6.00 pp`, `Δu3=-0.257 nat`）；跨骨干有 **`56/100` 对象异号（$r=-0.3879$）**，而 `R1` 正相关（`52` 同正, $r=+0.3614$）。
    4. **零样本反转 `3/4` 与 `QualityGate_OBJ` 漂移**：`ZS1/ZS3/ZS4` 确认反转，`ZS2`（`DINOv2-B L2`）未反转（`+0.541 [-0.729, +1.814] mnat`）；`QualityGate_OBJ` 因中点上漂导致 `Full−Static = -8.39 / -8.37 mnat`（CI 均跨零）而 `Full−Six` 仍正（`+4.07 / +2.23 mnat`）。
    5. **`R2B` 盲验精确一致**：比特级 `max|ΔAcc1|=0, max|Δu1|=0`，Theorem 2 残差 `|dK_err|=0, |dW_err|<=3.30e-17, |dwm_err|<=1.43e-17`。
- **交付与可复算入口**：
  - 核心盲验图：[fig_R61_objectron_blind_transfer_and_matching.png](../../experiments/R59-BLIND_objectron_joint_eval/fig_R61_objectron_blind_transfer_and_matching.png) ｜ [PDF](../../paper/figures/fig_R61_objectron_blind_transfer_and_matching.pdf)
  - 定稿 IEEE 全文：[paper/main.pdf](../../paper/main.pdf) ｜ [paper/main.tex](../../paper/main.tex) ｜ [ADVISOR_FINAL_DELIVERY_R61_zh.md](ADVISOR_FINAL_DELIVERY_R61_zh.md)
  - 纯 CPU 复算命令（`0.0` GPU-min，5/5 全通）：
    ```bash
    python3 -I -B paper/reproduce_public_tables.py
    python3 -I -B experiments/R58-M12_objectron_dev_lock/plot_r61_objectron_blind_figure.py
    bash paper/build.sh
    ```
- **下轮任务**：本阶段全部实验与写作交付已完成并停工，等待用户审读并决定是否定稿润色或授权投稿。
