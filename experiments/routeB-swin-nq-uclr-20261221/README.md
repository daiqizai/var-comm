# Route B (`Swin-NQ + UCLR + SC-PBA`): Prefix-Nested QAM for Digital Semantic Image Transmission

Dedicated research branch (`codex/routeB-swin-nq-uclr`) for **Route B** (`Layer 1 [Semantic Representation & RDP Trade-off] × Layer 2 [Neural Channel & Standard Digital QAM Constellation Adaptation]`).

## Recommended Paper Title & Architecture Naming
- **Title**: *Prefix-Nested QAM for Digital Semantic Image Transmission With Uncertainty-Aware Latent Refinement and Semantic Subband Routing*
- **Core Modules**:
  1. **Codebook-Free Prefix-Nested QAM Quantizer** (`{QPSK, 16-QAM, 64-QAM, 256-QAM}`, `0.0` grid error without learnable VQ codebooks)
  2. **Factorized Empirical-Bayes Demapper & Dual-Source Uncertainty Estimator** (`v_post + 1/(3L^2)`)
  3. **Two-Step Uncertainty-Conditioned Latent Refiner (`UCLR`)** (`36.654M`, validated against strictly iso-parameter `UCLR-FM` and `33.150M` no-refiner baselines across `CBR in {1/96, 1/48, 1/24, 1/16}`)
  4. **Two-Stage Semantic Subband Routing & Discrete Convex Prefix Bit Allocation (`SC-PBA`)** with short-block `RM(1, 4)` `[16, 5, d_min=8]` + `45-bit` Lehmer coded QPSK control channel and imperfect CSI (`NMSE = -25..-10 dB`) verification.

## Directory Structure
- `FINAL_REPORT.md`: Complete de-confounded technical & experimental report (machine-verified against JSON).
- `CODEX_ROUND2_AUDIT.md`: Independent Round-2 blind code/math/protocol audit (`IEEE TCCN` recommended primary venue, `8.4/10` fit).
- `src/swin_nq_routeB/`: Shared backbone, 5G NR LDPC baseline engine, foundation metric evaluator (`LPIPS`, `DISTS`, `OpenCLIP`, `DINOv2`, `ConvNeXt-Tiny`), and digital QAM transceiver models.
- `scripts/run_routeB_clean_overhaul.py`: End-to-end 4-GPU training & unified evaluation pipeline (`ImageNet-Clean300` verified `0/0/0` SHA-256 overlap against train/val/calibration).
- `scripts/export_clean_tables_md.py`: Zero-transcription-error Markdown table exporter.
- `scripts/generate_routeB_clean_figures.py`: IEEE `7.14-in` double-column `600-DPI` PNG + vector PDF figure suite.
- `tests/test_routeB_math_and_codecs_cpu.py`: Asset-free pure-CPU `pytest` suite verifying dyadic prefix nesting, 45-bit Lehmer codec, `RM(1,4)` `d_min=8` ML correction, and `Top-K == O(4GK) DP` exactness.
- `../../results/routeB_swin_nq_uclr_20261221/`: Master JSON results, disjoint test cohort metadata, auto-exported Markdown tables, and publication figures (`figB1..figB8`).
- `../../outputs/routeB_swin_nq_uclr_runtime/` *(gitignored)*: Trained `.pt` model checkpoints (`8` models) and local runtime caches.

## Quick Verification & Reproduction
```bash
# 1. Pure-CPU unit tests & PFS zero-symlink check
pytest -q experiments/routeB-swin-nq-uclr-20261221/tests/test_routeB_math_and_codecs_cpu.py
python3 experiments/routeB-swin-nq-uclr-20261221/scripts/verify_pfs_no_links.py

# 2. Full GPU evaluation / table export / figure regeneration
PY=/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
CUDA_VISIBLE_DEVICES=0 $PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/run_routeB_clean_overhaul.py --mode eval_all
$PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/export_clean_tables_md.py
CUDA_VISIBLE_DEVICES=0 $PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/generate_routeB_clean_figures.py
```
