# Track A: Structured Pilot Design for Impairment-Adaptive Image JSCC

**[Structured Pilot Design for Impairment-Adaptive Image JSCC](paper_ieee/swin_oma_flow_ieee_twc.pdf)** (12-page IEEE TCCN manuscript) · **[Supplemental Material](paper_ieee/swin_oma_flow_ieee_tccn_supp.pdf)** (6-page extended tables & diagnostics)

## 1. Clone & Three Reproducibility Workflows

```bash
# Fast sparse checkout of Track A (~5 s):
git clone --filter=blob:none --sparse -b tracka/swin-oma-flow-v1 https://github.com/daiqizai/var-comm.git
cd var-comm
git sparse-checkout set configs docs scripts src tests tools experiments/tracka-swin-oma-flow-20261221
cd experiments/tracka-swin-oma-flow-20261221
```

### Workflow 1 — Zero-Asset Release-Only Verification & Regeneration Check (Works Immediately on Any Fresh Clone)
Requires **zero** gitignored model checkpoints, datasets, or local evaluation caches (`pip install -r requirements.txt` + a C++ compiler `g++`/`clang++` for auto-building `src/csrc/nr_decode.cpp`; optional `tectonic` or `pdflatex`+`bibtex`):

```bash
# Step 1a — Immutable Release Verification (run FIRST on a pristine clone before regenerating files):
# Verifies all 53 tracked publication artifacts, TeX source parity, and SHA-256 digests against step3_publication_qa.json:
python scripts/verify_v31_publication.py --release-only

# Step 1b — Local Regeneration & Pytest Suite Check:
# Rebuilds all six release-driven quantitative main figures (figA1..figA6) from pinned JSONs,
# regenerates swin_oma_flow_ieee_twc.tex and swin_oma_flow_ieee_tccn_supp.tex, compiles both PDFs
# when a TeX engine is present, and runs the 35-test pytest suite:
bash scripts/run_tracka_pipeline.sh
```

Note:
- Run `verify_v31_publication.py --release-only` **before** `run_tracka_pipeline.sh` when auditing immutable committed SHA-256 hashes: Matplotlib strips PDF/SVG timestamps, so same-stack figure rebuilds are deterministic, whereas cross-platform FreeType/TeX binaries can produce different compiled PDF/PNG bytes (run `git checkout -- figures paper_ieee` anytime to restore pristine committed binaries).
- All **six** quantitative main figures (`Fig. 2–7` $\to$ `figures/figA1_*.pdf` .. `figA6_*.pdf`) and `results/official_awgn_sweep.json` (six AWGN SNR points `1..18 dB` for unpiloted Official SwinJSCC) are tracked and rebuilt directly from the SHA-pinned releases `results/results_v3_multiseed_complete.json`, `results/results_v32_round2_complete.json`, and `results/results_v33_tccn_complete.json`.
- `Fig. 1` (`figures/figA0_system_architecture.{tex,pdf,png,svg,pptx,drawio}`) and `Fig. S1–S3` (`figures/figS1..S3_*.{pdf,png,svg}`) are tracked directly in Git and preserved automatically when local `cache/step3` / `cache/v31` assets are absent.

### Workflow 2 — Complete CPU Manuscript, TikZ `Fig. 1`, & Full QA Rebuild (With Synced Caches)
On the shared A800 cluster (where checkpoints and caches are archived at `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/liulu/var_comm/tracka_swin_oma_flow_20261221`), link or pull gitignored assets first:

```bash
bash scripts/sync_assets.sh --link    # or: bash scripts/sync_assets.sh --pull
export CUDA_VISIBLE_DEVICES="" MPLBACKEND=Agg
python scripts/verify_step2_results.py
python scripts/build_editable_figA0_architecture.py
python scripts/generate_v31_publication_figures.py --reuse-plate
python scripts/build_ieee_latex_manuscript.py
(
    cd paper_ieee
    set -e
    for name in swin_oma_flow_ieee_twc swin_oma_flow_ieee_tccn_supp; do
        if command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1; then
            pdflatex -halt-on-error -interaction=nonstopmode "$name.tex"
            bibtex "$name"
            pdflatex -halt-on-error -interaction=nonstopmode "$name.tex"
            pdflatex -halt-on-error -interaction=nonstopmode "$name.tex"
        else
            tectonic --only-cached --keep-logs --keep-intermediates "$name.tex" || \
                tectonic --keep-logs --keep-intermediates "$name.tex"
        fi
    done
)
python scripts/verify_v31_publication.py
python -m pytest -q tests
```

### Workflow 3 — Full Multi-Seed A800 GPU Training & Evaluation (`V3.1 -> V3.2 -> V3.3`)
All 69 multi-seed paper checkpoints (`27` V3.1 runs + `36` V3.2 Round-2 runs + `6` V3.3 TCCN revision runs, plus historical single-seed exploration checkpoints = `86` `.pt` files total) run on two idle NVIDIA A800 GPUs (`GPU 1` and `GPU 3`, enforcing `admission()` idle checks):

1. **V3.1 Core Multi-Seed Suite (`27` checkpoints + CPU 5G NR digital caches + isolated PyTorch 1.12.1 Official SwinJSCC reference $\to$ `results/results_v3_multiseed_complete.json`)**:
   ```bash
   # (a) CPU 5G NR LDPC + BPG digital transport caches (two parallel shards):
   CUDA_VISIBLE_DEVICES="" python -u scripts/step2_digital.py --shard 0 &
   CUDA_VISIBLE_DEVICES="" python -u scripts/step2_digital.py --shard 1 &
   wait

   # (b) Isolated legacy PyTorch 1.12.1 Official SwinJSCC dynamic-mask reference audit:
   CUDA_VISIBLE_DEVICES="" python -u scripts/step2_reference.py prepare
   CUDA_VISIBLE_DEVICES=1 PYTHONPATH="${TORCH112_SITE:?Set TORCH112_SITE to isolated PyTorch 1.12.1 site-packages}" python -u scripts/step2_reference.py reference
   CUDA_VISIBLE_DEVICES=1 python -u scripts/step2_reference.py score

   # (c) Multi-seed GPU training, synchronized A800 latency benchmark, evaluation, and V3.1 report:
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_step2_multiseed_suite.py --gpu-worker 1 --stage train &
   CUDA_VISIBLE_DEVICES=3 python -u scripts/run_step2_multiseed_suite.py --gpu-worker 3 --stage train &
   wait
   CUDA_VISIBLE_DEVICES=1 python scripts/run_step2_multiseed_suite.py --gpu-worker 1 --stage latency
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_step2_multiseed_suite.py --gpu-worker 1 --stage eval &
   CUDA_VISIBLE_DEVICES=3 python -u scripts/run_step2_multiseed_suite.py --gpu-worker 3 --stage eval &
   wait
   CUDA_VISIBLE_DEVICES="" python scripts/run_step2_multiseed_suite.py --stage report
   ```
2. **V3.2 Round-2 Factorial & Multicarrier Suite (`36` checkpoints $\to$ `results/results_v32_round2_complete.json`)**:
   ```bash
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_v32_round2_suite.py --gpu-worker 1 --shard 0 --num-shards 2 --stage train &
   CUDA_VISIBLE_DEVICES=3 python -u scripts/run_v32_round2_suite.py --gpu-worker 3 --shard 1 --num-shards 2 --stage train &
   wait
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_v32_round2_suite.py --gpu-worker 1 --shard 0 --num-shards 2 --stage eval &
   CUDA_VISIBLE_DEVICES=3 python -u scripts/run_v32_round2_suite.py --gpu-worker 3 --shard 1 --num-shards 2 --stage eval &
   wait
   CUDA_VISIBLE_DEVICES="" python scripts/run_v32_round2_suite.py --stage report
   ```
3. **V3.3 TCCN Revision Suite — Experiment A (`1/2/4-Ring 2D Chu` in Unscrambled Subband ICL + Zero-Shot `16-pt OFDM`) & Experiment B (`Frozen WL-DA Causal Gate Intervention`, `g* = 0.2100`, `10 dB` Compound `PA × RX-I/Q`) (`6` checkpoints, `1,101` fingerprinted cache cells $\to$ `results/results_v33_tccn_complete.json` & `results/v33_tccn_tables.md`)**:
   ```bash
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_tccn_v33_suite.py --gpu-worker 1 --shard 0 --num-shards 2 --stage train &
   CUDA_VISIBLE_DEVICES=3 python -u scripts/run_tccn_v33_suite.py --gpu-worker 3 --shard 1 --num-shards 2 --stage train &
   wait
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_tccn_v33_suite.py --gpu-worker 1 --stage calibrate-g
   CUDA_VISIBLE_DEVICES=1 python -u scripts/run_tccn_v33_suite.py --gpu-worker 1 --shard 0 --num-shards 2 --stage eval &
   CUDA_VISIBLE_DEVICES=3 python -u scripts/run_tccn_v33_suite.py --gpu-worker 3 --shard 1 --num-shards 2 --stage eval &
   wait
   CUDA_VISIBLE_DEVICES="" python -u scripts/run_tccn_v33_suite.py --stage report
   bash scripts/sync_assets.sh --push-to-pfs
   ```

---

## 2. Repository Layout
- `src/`:
  - `formal_common.py`, `oma_v2_models.py`, `swinjscc_backbone/`, `csrc/nr_decode.cpp`: Bundled pure-Python SwinJSCC (`w/ SA&RA`) encoder/decoder, Hua-inspired SISO subband ICL equalizer, widely-linear circularity estimator, `[32,10,12]` BCH in-band 10-bit AGC, and auto-compiled C++ 5G NR LDPC decoder.
  - `wlda_bussgang_v3.py` & `wlda_v32_ext.py`: SHA-pinned V3.1 & V3.2 dual-domain 2D Chu pilot banks, unitary QPSK payload rotation, gated WL-DA TorchScript anchor, empirical-Bayes null-variance shrinkage, PA saturation laws, and Bayes NL-Genie.
  - `tccn_v33_ext.py`: Additive V3.3 TCCN revision module (`2+2` two-ring 2D Chu `chu2` construction, breakpoint-split adaptive Bussgang quadrature & radial-PA pseudo-conjugate diagnostics, zero-retraining causal gate intervention `wl_anchor_intervene` / `forward_oma_intervene`, and synchronized `10 dB` `2×2 {TX PA} × {RX I/Q}` cascade).
- `configs/`:
  - `calibration48_manifest.json` & `swinjscc_template.json`: 48 disjoint channel-ordering calibration images (`0` overlap with `15,500` training images, `500` validation images, and all `424` held-out test images).
  - `swin_chan_stats_train64.json` & `nr5g_mcs_thresholds.json`: Training channel statistics and 27-MCS 5G NR LDPC SINR thresholds.
- `scripts/`:
  - `run_step2_multiseed_suite.py`, `run_v32_round2_suite.py`, `run_tccn_v33_suite.py`: Multi-seed V3.1, V3.2, and V3.3 training, calibration, fingerprinted evaluation, and statistical report generators.
  - `build_editable_figA0_architecture.py` & `generate_v31_publication_figures.py`: Six-format editable parallel-receiver `Fig. 1` builder (`.tex, .pdf, .png, .svg, .pptx, .drawio`) and IEEE double-column (`7.16 in`) figure suite (`Fig. 2–7` & `Fig. S1–S3`).
  - `build_ieee_latex_manuscript.py`, `ieee_v31.tex.in`, `ieee_tccn_supp.tex.in`, `verify_v31_publication.py`: Programmatic 12-page IEEE TCCN manuscript + 6-page supplement generator and 53-artifact SHA-256 verifier.
- `tests/`:
  - `test_tracka_swin_oma_flow.py`, `test_step2_multiseed.py`, `test_v32_round2.py`, `test_v33_tccn.py`: 35 automated unit, parity, statistical, and fresh-clone portability tests.
