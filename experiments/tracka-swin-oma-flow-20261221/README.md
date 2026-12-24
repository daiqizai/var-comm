# Track A: Swin-OMA-Flow

**[Interpretable Dual-Domain Multi-Ring Pilot Probing, Unitary Scrambling, and Widely-Linear Equalization for Impairment-Adaptive Image JSCC](paper_ieee/swin_oma_flow_ieee_twc.pdf)** · **[Supplemental Material](paper_ieee/swin_oma_flow_ieee_tccn_supp.pdf)**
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

# Run full smoke test, refresh figures with available assets, verify 134 table rows, compile IEEE PDF, and run pytest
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
   This runs `pytest` (unit tests including weight-free `SwinTrackACodecV2(..., pretrained=False)` forward/Step-0 LMMSE floor equivalence, `Exp A11` frozen 4-ring & 2-ring conjugate-orthogonal $G_{12}=0$ verification, zero-pilot WL numerical stability, exhaustive `[32,10,12]` distance-12 codebook verification, and automatic `nr_decode.cpp -> nr_decode.so` C++ compilation), full gradient/CAZAC/puncturing smoke verification, release-only generation of figures A1, A2, A5 and A6, 134-row table verification, and IEEE `IEEEtran` LaTeX generation/compilation.
3. **To run full pretrained evaluation or re-train from official DIV2K SwinJSCC**:
   Run `bash scripts/sync_assets.sh` to display exact local placement paths under `weights/`, `checkpoints/`, and `data/` (or override via `TRACKA_CKPT_DIR`, `TRACKA_DATA_DIR`, `SWINJSCC_PRETRAINED_CKPT`, `BPG_TOOLS_PREFIX`).

---

## 2. Repository Layout
- `src/`:
  - `formal_common.py`: Portable benchmark engine, 8-metric evaluator, 320-ch Windowed Endpoint Flow, and 5G NR LDPC + BPG codec.
  - `oma_v2_models.py`: 4-ring pilot bank, $O(N)$ data-aided $2\times 2$ widely-linear circularity estimator, zero-residual gated LMMSE operator Transformer, distance-optimal `[32,10,12]` BCH-subcode in-band 10-bit AGC, detached error-magnitude heads, and Rank-24 $\alpha$-LoRA decoder.
  - `wlda_bussgang_v3.py` & `wlda_v32_ext.py`: Canonical multi-seed V3.1/V3.2 dual-domain 4-ring Chu-CO frontend, zero-parameter second-difference null-variance JS-Smooth anchor, flexible pilot/scrambling $2\times 2\times 2$ factorial arms, PA saturation-sharpness laws (Saleh, Rapp $p\in\{1,2,4\}$, SoftLimiter, HardClipAM, Bayes NL-Genie), and C1 framing telescoping audit.
  - `swinjscc_backbone/`: Bundled pure-Python SwinJSCC (`w/ SA&RA`) encoder/decoder architecture (`0` external vendor paths).
  - `csrc/nr_decode.cpp`: Bundled 39-line C++ layered min-sum 5G NR LDPC decoder (auto-compiled on first use).
- `configs/`:
  - `swinjscc_template.json`: Verified nested channel index table (`k in {32, 64, 96}`) & calibration IDs.
  - `calibration48_manifest.json`: 48 calibration IDs & pixel SHA-256 digests guaranteeing `0/200` test overlap.
  - `swin_chan_stats_train64.json`: Training-only (`train_15k[:64]`) per-channel mean/std statistics.
  - `nr5g_mcs_thresholds.json`: Calibrated 27-MCS 3GPP 5G NR LDPC SINR thresholds.
- `scripts/`:
  - `run_phase12_train_and_eval.py`: `--stage smoke | train_baselines | train_ours | train_a11_frozen4ring | train_a11_2ring_conjorth | train_a11_hua4ring | train_all | eval_all | update_diag_a9 | update_exp_a11`.
  - `build_editable_figA0_architecture.py` & `generate_v31_publication_figures.py`: Unified CVPR/IEEE-grade editable multi-format architecture builder (standalone TikZ `.tex`, `.drawio`, `.pptx`, editable-text `.svg`, Helvetica/Times vector `.pdf`, `600-DPI .png`) and programmatic IEEE double-column (`7.16 in`) `figures4papers` figure suite (`figA0`–`figA6`).
  - `build_ieee_latex_manuscript.py`: Programmatic `IEEEtran` LaTeX main manuscript & supplement generator from `results/results_v3_multiseed_complete.json`, `results/results_v32_round2_complete.json`, `scripts/ieee_v31.tex.in`, and `scripts/ieee_tccn_supp.tex.in`.
  - `run_v32_round2_suite.py`: Additive multi-seed V3.2 Round-2 extension suite (36 checkpoints across N1 $2\times 2\times 2$ factorial, N4 trained & OFDM-PA-trained pilot geometries, N6 JS-Smooth broad-IRR arm, N7 Trained Anchor-Only, plus N2 PA sharpness & Bayes NL-Genie stress tests and N5 C1 framing breakdown -> `results/results_v32_round2_complete.json` & `results/v32_round2_tables.md`).
  - `build_verified_guide_tables.py`, `build_chinese_report.py` & `verify_guide_numbers.py`: Verbatim 134-row Markdown table & Chinese report generators and parity auditor.
  - `sync_assets.sh`: One-command checkpoint/cache sync utility (`--pull | --link | --status | --push-to-pfs`).
  - `run_tracka_pipeline.sh`: End-to-end verification, figure build, LaTeX compile, and pytest runner.
- `tests/test_tracka_swin_oma_flow.py`: Path hygiene, C++ LDPC auto-build, CAZAC/interleaving bijection, weight-free codec forward, and JSON/table parity tests.
- `results/`, `figures/`, `paper_ieee/`, `FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md`: Authoritative JSON metrics, 600-DPI PNG + vector PDF figures, `IEEEtran` manuscript & PDF (`<= 13` pages, `IEEE TCCN` format), and Chinese technical report.

## 3. Step 2 V3.1 multiseed suite (Canonical Non-Legacy Entrypoint)

> **Canonical Entrypoint Note:** All V3.1 multi-seed training, evaluation, latency, and report results in the paper execute through `scripts/run_step2_multiseed_suite.py` (which instantiates `FastWLDABussgangFrontendV3(..., legacy=False)` with `2D Chu-CO-4Ring` pilots, `(1 - g_WL)`-protected subband smoothing, and the 11-feature subband-energy operator token). The helper `src/wlda_bussgang_v3.py:build()` is retained solely for historical single-seed Step-1 regression checks (`scripts/run_step1_v3_validation.py`).

Run from this directory in the Track A visual environment. The digital simulations require the cached BPG ladders and py3gpp. The reference mask check uses the original PyTorch 1.12.1 + cu116, torchvision 0.13.1, timm 0.4.12 and NumPy 1.26 environment. Set `TORCH112_SITE` to its package search path. All other steps use the current visual runtime.

The two GPU workers are pinned to physical GPUs 1 and 3. Each checks idle status and UUID before launching. GPU 3 also requires less than 25,000 MiB in use. Run both workers together for training and again for evaluation. Allow the devices to become idle between stages.

```bash
set -e
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
python -m pytest -q tests
python scripts/step2_reference.py prepare
python scripts/step2_digital.py --shard 0 & nr0=$!
python scripts/step2_digital.py --shard 1 & nr1=$!
run_v31_pair() {
    CUDA_VISIBLE_DEVICES=1 python -u scripts/run_step2_multiseed_suite.py --gpu-worker 1 --stage "$1" & worker1=$!
    CUDA_VISIBLE_DEVICES=3 python -u scripts/run_step2_multiseed_suite.py --gpu-worker 3 --stage "$1" & worker3=$!
    wait "$worker1"
    wait "$worker3"
}
run_v31_pair train
wait "$nr0"
wait "$nr1"
CUDA_VISIBLE_DEVICES=1 python scripts/run_step2_multiseed_suite.py --gpu-worker 1 --stage latency
run_v31_pair eval
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="${TORCH112_SITE:?}" python scripts/step2_reference.py reference
CUDA_VISIBLE_DEVICES=1 python scripts/step2_reference.py score
python scripts/run_step2_multiseed_suite.py --stage report
python scripts/verify_step2_results.py
```

Checkpoints are local to `checkpoints/v31_*.pt` (27 runs) and `checkpoints/v32_*.pt` (36 Round-2 extension runs via `scripts/run_v32_round2_suite.py`). Per-image scores, digital choices, reference reconstructions and Fisher coordinates remain in `cache/v31/` and `cache/v32/`. The reports require the full evaluation grids and matching source fingerprints. See [V3.1 tables](results/v3_multiseed_tables.md), [V3.1 JSON](results/results_v3_multiseed_complete.json), [V3.2 Round-2 tables](results/v32_round2_tables.md), and [V3.2 Round-2 JSON](results/results_v32_round2_complete.json).

## 4. Step 3 publication build on CPU

The publication scripts pin both Step 2 report hashes. The archived single-seed figure generator now writes to cache/historical_phase3_figures/ to keep those results separate. The previous report and its table tests remain available.

Run from this experiment directory. The full rebuild requires the Step 2 cache, checkpoints, Kodak inputs, pretrained weights including LPIPS-VGG, and the digital codec environment. Figure A0 also uses cached Tectonic assets and offline uv environments for PyMuPDF and python-pptx. Set TIKZ_SKILL_DIR to the installed tikz-diagrams skill directory. The QA interpreter needs NumPy, Pillow and PyMuPDF.

    export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
    python scripts/verify_step2_results.py
    python scripts/generate_v31_publication_figures.py
    python scripts/build_ieee_latex_manuscript.py
    (
        cd paper_ieee
        set -e
        name=swin_oma_flow_ieee_twc
        if command -v pdflatex && command -v bibtex; then
            pdflatex -halt-on-error -interaction=nonstopmode "$name.tex"
            bibtex "$name"
            pdflatex -halt-on-error -interaction=nonstopmode "$name.tex"
            pdflatex -halt-on-error -interaction=nonstopmode "$name.tex"
        else
            tectonic --only-cached --keep-logs --keep-intermediates "$name.tex"
        fi
    )
    python scripts/verify_v31_publication.py
    python -m pytest -q tests

The verifier uses pdftoppm when available and otherwise renders with PyMuPDF. Inspect all seven cache/step3/inspection-*.png previews at 200 DPI. The [QA receipt](results/step3_publication_qa.json) records the actual tools, file digests and illustrative CPU scores. To regenerate the four charts that depend only on the release, use the figure generator with --only 1 2 5 6.

The two plate examples use one CPU draw. Their full-image scores are computed before PNG quantization. BPG uses the corresponding cached EVM-CQI and clipped-LLR decision. The benchmark tables retain the original aggregate results and the archived A800 timings. The official unpiloted reference is available only at the primary AWGN point. Fixed references have no training-seed variance. The Fisher plot uses one validation fit so its coordinates have consistent axes.
