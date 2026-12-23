# Track A: Swin-OMA-Flow

**Structured Pilot Probing and Controllable Latent Refinement for Impairment-Adaptive Image JSCC**
*(Targeted at IEEE Transactions on Cognitive Communications and Networking — Discrete-Time Symbol-Level Multi-Subchannel Baseband JSCC)*

## 1. Clone & Continue Immediately

```bash
# Option 1 (Fastest — skips historical main-branch folders, clones in ~5s):
git clone --filter=blob:none --sparse -b tracka/swin-oma-flow-v1 https://github.com/daiqizai/var-comm.git
cd var-comm
git sparse-checkout set configs docs scripts src tests tools experiments/tracka-swin-oma-flow-20261221
cd experiments/tracka-swin-oma-flow-20261221

# Option 2 (Full repository checkout):
git clone -b tracka/swin-oma-flow-v1 https://github.com/daiqizai/var-comm.git
cd var-comm/experiments/tracka-swin-oma-flow-20261221
```

### Scenario A — On Shared A800 Cluster (`Dev01` / `Dev02` / Any PFS Container)
All pure-Python & C++ sources (`src/swinjscc_backbone/`, `src/csrc/nr_decode.cpp`) and JSON calibration manifests (`configs/*.json`) are tracked directly in Git. Gitignored model checkpoints (`checkpoints/*.pt`), official SwinJSCC pretrained weights, and evaluation caches are archived in `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/liulu/var_comm/tracka_swin_oma_flow_20261221` and discovered automatically:

```bash
# Optional: materialize local copies (or fast symlinks via `--link`) of checkpoints & caches into this clone
bash scripts/sync_assets.sh --link    # or: bash scripts/sync_assets.sh --pull

# Run full smoke test, regenerate all 7 figures, verify 134 table rows, compile IEEE PDF, and run pytest
bash scripts/run_tracka_pipeline.sh
```

After training new checkpoints locally, archive them back to persistent PFS storage with:
```bash
bash scripts/sync_assets.sh --push-to-pfs
```

### Scenario B — On Any External Non-PFS GPU Workstation
1. Install Python dependencies (plus a C++ compiler `g++`/`clang++` for automatic `nr_decode.cpp` compilation, and optional `tectonic` or `pdflatex`+`bibtex` for PDF compilation):
   ```bash
   pip install -r requirements.txt
   ```
2. **Works immediately with zero external weights/datasets**:
   ```bash
   bash scripts/run_tracka_pipeline.sh
   ```
   This runs `pytest` (unit tests including weight-free `SwinTrackACodecV2(..., pretrained=False)` forward/Step-0 LMMSE floor equivalence, `Exp A11` frozen 4-ring & 2-ring conjugate-orthogonal $G_{12}=0$ verification, zero-pilot WL numerical stability, exhaustive `[32,10,12]` distance-12 codebook verification, and automatic `nr_decode.cpp -> nr_decode.so` C++ compilation), full gradient/CAZAC/puncturing smoke verification, `figA0`/`A1`/`A2`/`A3`/`A5`/`A6` generation, 134-row table verification, and IEEE `IEEEtran` LaTeX generation/compilation.
3. **To run full pretrained evaluation or re-train from official DIV2K SwinJSCC**:
   Run `bash scripts/sync_assets.sh` to display exact local placement paths under `weights/`, `checkpoints/`, and `data/` (or override via `TRACKA_CKPT_DIR`, `TRACKA_DATA_DIR`, `SWINJSCC_PRETRAINED_CKPT`, `BPG_TOOLS_PREFIX`).

---

## 2. Repository Layout
- `src/`:
  - `formal_common.py`: Portable benchmark engine, 8-metric evaluator, 320-ch Windowed Endpoint Flow, and 5G NR LDPC + BPG codec.
  - `oma_v2_models.py`: 4-ring pilot bank, $O(N)$ data-aided $2\times 2$ widely-linear circularity estimator, zero-residual gated LMMSE operator Transformer, distance-optimal `[32,10,12]` BCH-subcode in-band 10-bit AGC, detached error-magnitude heads, and Rank-24 $\alpha$-LoRA decoder.
  - `swinjscc_backbone/`: Bundled pure-Python SwinJSCC (`w/ SA&RA`) encoder/decoder architecture (`0` external vendor paths).
  - `csrc/nr_decode.cpp`: Bundled 39-line C++ layered min-sum 5G NR LDPC decoder (auto-compiled on first use).
- `configs/`:
  - `swinjscc_template.json`: Verified nested channel index table (`k in {32, 64, 96}`) & calibration IDs.
  - `calibration48_manifest.json`: 48 calibration IDs & pixel SHA-256 digests guaranteeing `0/200` test overlap.
  - `swin_chan_stats_train64.json`: Training-only (`train_15k[:64]`) per-channel mean/std statistics.
  - `nr5g_mcs_thresholds.json`: Calibrated 27-MCS 3GPP 5G NR LDPC SINR thresholds.
- `scripts/`:
  - `run_phase12_train_and_eval.py`: `--stage smoke | train_baselines | train_ours | train_a11_frozen4ring | train_a11_2ring_conjorth | train_a11_hua4ring | train_all | eval_all | update_diag_a9 | update_exp_a11`.
  - `build_editable_figA0_architecture.py` & `generate_trackA_phase12_figures.py`: Unified CVPR/IEEE-grade editable multi-format architecture builder (standalone TikZ `.tex`, `.drawio`, `.pptx`, editable-text `.svg`, Helvetica/Times vector `.pdf`, `600-DPI .png`) and programmatic IEEE double-column (`7.14 in`) `figures4papers` figure suite (`figA0`–`figA6`).
  - `build_ieee_latex_manuscript.py`: Programmatic `IEEEtran` LaTeX manuscript generator from `results/results_trackA_phase3_complete.json`.
  - `build_verified_guide_tables.py`, `build_chinese_report.py` & `verify_guide_numbers.py`: Verbatim 134-row Markdown table & Chinese report generators and parity auditor.
  - `sync_assets.sh`: One-command checkpoint/cache sync utility (`--pull | --link | --status | --push-to-pfs`).
  - `run_tracka_pipeline.sh`: End-to-end verification, figure build, LaTeX compile, and pytest runner.
- `tests/test_tracka_swin_oma_flow.py`: Path hygiene, C++ LDPC auto-build, CAZAC/interleaving bijection, weight-free codec forward, and JSON/table parity tests.
- `results/`, `figures/`, `paper_ieee/`, `FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`: Authoritative JSON metrics, 600-DPI PNG + vector PDF figures, `IEEEtran` manuscript & PDF (`<= 13` pages, `IEEE TCCN` format), and Chinese technical report.
