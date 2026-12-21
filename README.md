# When Is a Partial Video Frame Worth Sending? State-Synchronized Progressive Lattice HARQ (`S²-PLH` · R2 Workspace)

本分支保存 **`S²-PLH` (State-Synchronized Progressive Lattice HARQ)** 项目的**完整真实研发工作区**（非仅导出包），包含跨硬件状态同步编解码器、端到端擦除感知联合微调 (`DCVC-RT-Prog`) 与解码端补全适配器 (`LCA`)、方差比 Leaky-Kalman 有限码长控制器、72 序列对称无线评测流水线、上游 `DCVC-RT` / `5G NR LDPC` C/C++ 源码、以及全部 IEEE 双栏/单栏论文源码与审稿回复包。

拉取本分支后可直接继续训练、跑补充实验、重绘图表或修改编译论文。

---

## 1. 工作区目录结构

```text
.
├── codec_r2/            # 跨硬件规范熵同步 (Q4.12 + Xeon/A800)、CRC-16 双槽状态机证明、LCA 与 DCVC-RT-Prog 训练与评测
│   └── checkpoints/     # lca_r2.pt、frozen_cdf.npz 及 dcvc_prog_r2.pt 无损分片 (shards/，首次加载自动无损还原)
├── ctrl_arena_r2/       # 零静态漂移方差比 Leaky-Kalman 控制器、对称 CalibratedOLLA、72 序列语料管理与多码长 PPV 审计
├── eval_r2/             # 489,840 次 LDPC 多码长/色散 PPV 拟合、Theorem 1 连续相变边界、H.264/H.265/VVC 无线与源编码评测
├── eval_neural_r2/      # 72 序列 (>161 万神经帧) 等消耗资源匹配评测 (S²-PLH / S²-PLH-Prog / IR-F / IR-P / A2-OLLA)、Bootstrap/REML/Holm 统计与 720p 连续抽帧
├── paper_r2/            # IEEE 双栏 (16 页) / 单栏 (33 页) 论文源码、6 张矢量主图、逐条审稿回复信及离线一键编译核验脚本
├── upstream/            # 收纳进仓的上游自包含代码依赖（消除外部目录耦合）
│   ├── neural_core/src/ # DCVC-RT 模型源码与 py_rans C++ 熵编解码扩展
│   ├── r1/              # 5G NR Rank-2 MIMO + LDPC 归一化最小和 C 扩展 (nr.c) 及基础信道/传统编解码封装
│   ├── ref/data/        # DAVIS / DAVIS-dev / Xiph 冻结切分清单 JSON
│   └── pydeps/py3gpp/   # 内置 py3gpp 3GPP TS 38.212/38.214 传输块与速率匹配实现
└── scripts/
    ├── common_env.sh          # 跨机器自适应环境解析（支持自定义 Python、GPU 编号与外部数据目录）
    └── bootstrap_workspace.sh # 克隆后一键初始化：还原 186MB 权重、编译 C/C++ 扩展并运行全套独立复现校验
```

---

## 2. 克隆后快速启动（继续开发）

```bash
git clone -b codex/s2-plh-r2-flagship https://github.com/daiqizai/var-comm.git s2_plh_r2_flagship
cd s2_plh_r2_flagship

# 1) 安装 Python 依赖（若已有 PyTorch 环境，仅补齐缺失包即可）
pip install -r requirements.txt

# 2) 一键初始化工作区：无损拼装校验 codec_r2/checkpoints/dcvc_prog_r2.pt，编译 nr_ldpc.so 与 py_rans，并执行统计与状态机核验
bash scripts/bootstrap_workspace.sh
```

### 常用环境变量（按需覆盖，默认自动探测）

| 环境变量 | 说明 |
|---|---|
| `S2_PYTHON` | 指定 Python 解释器路径（默认优先 `.venv/bin/python`，其次系统 `python3`） |
| `S2_GPU` | 指定 `codec_r2/env.sh` 或 `ctrl_arena_r2/env.sh` 使用的物理 GPU 编号（如单卡机器设 `S2_GPU=0`） |
| `S2_PILOT_DIR` | 包含 `pretrained_dcvc/checkpoints/cvpr2025_{image,video}.pth.tar` 的目录（默认读取仓库根目录 `./pretrained_dcvc/`） |
| `S2_DATA_DIR` | 原始 DAVIS / HD720 `.npz`/`.npy` 数据集根目录；Xiph 序列可直接通过 `bash scripts/bootstrap_workspace.sh --download-xiph` 下载 |
| `S2_VVENC_BIN` | `vvencFFapp` 可执行文件路径（或运行 `bash scripts/bootstrap_workspace.sh --build-vvenc` 自动编译 `v1.14.0`） |

---

## 3. 各模块继续实验与论文重编译常用命令

### A. 论文表格、图表重推导与 PDF 编译（纯 CPU，无需原始视频与 GPU）
```bash
cd paper_r2
# 重新从实验 JSON 推导全部 LaTeX 表格、统计检验、状态机穷举及审稿回复，并核验 6 张矢量图哈希
PYTHON=python3 bash build_r2.sh --derive --check-figures
```
（若本机装有 `pdflatex`/`bibtex` 或离线 `compile-tex`，直接运行 `bash build_r2.sh` 即可重新生成 `manuscript_doublecolumn.pdf`、`manuscript_singlecolumn.pdf` 与 `response_to_reviewers_r2.pdf`。）

### B. 编解码器跨硬件同步、擦除感知微调与单元测试 (`codec_r2/`)
```bash
S2_GPU=0 source codec_r2/env.sh
"$PY" codec_r2/protocol_proof.py      # 78 状态 / 1,248 转移双槽 CRC-16 安全性证明
"$PY" codec_r2/test_r2.py             # 规范路径与包头回归测试（需准备 DCVC-RT 基础权重与校准集）
"$PY" codec_r2/test_prog.py           # DCVC-RT-Prog 擦除微调权重与控制器测试
"$PY" codec_r2/train_dcvc_prog.py     # 继续微调渐进编解码器
```

### C. Leaky-Kalman 控制器与多码长 PPV 物理层模型 (`ctrl_arena_r2/` & `eval_r2/`)
```bash
source eval_r2/env.sh
"$PY" eval_r2/test_r2.py              # 多码长 PPV 插值与传统基线单元测试
"$PY" eval_r2/phase_r2.py             # 重新计算 Theorem 1 连续相变边界
```

### D. 72 序列对称无线神经评测与帕累托统计 (`eval_neural_r2/`)
```bash
source eval_neural_r2/env.sh 0        # 指定 GPU 0（或 cpu）
"$PY" eval_neural_r2/test_pareto.py   # 等消耗资源匹配与分层 Bootstrap / REML / Holm 统计回归测试
bash eval_neural_r2/pareto.sh         # 运行对称匹配评测流水线
```
