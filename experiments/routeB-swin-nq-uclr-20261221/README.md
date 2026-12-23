# Route B (`Swin-NQ + 1-Step UCLR + 45b Spatial-Variance Routing`): IEEE TCCN Revised Package

Dedicated self-contained research branch (`codex/routeB-swin-nq-uclr`) for **Route B** (`Layer 1 [Semantic Representation & RDP Trade-off] × Layer 2 [Standard Digital QAM Constellation Nesting, 1D Soft Posterior & 3GPP Multipath Subband Routing]`).

## IEEE TCCN Major Revision Scripts & Verified Master Artifacts (2026-12-24)
- **Manuscript Title**: *Single-Checkpoint Prefix-Nested QAM for Digital Semantic Image Transmission With Soft Posterior Restoration and Spatial-Variance Subband Routing* (`paper/routeB_swin_nq_uclr_tccn/main_double.pdf`, 13 pages, 52 verified references, 0 Overfull `\hbox`)
- **Primary Revision Pipelines**:
  - `scripts/run_routeB_tccn_revision.py` -> `../../results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_revision.json` (`11` Stage-1 `6,600`-step checkpoints + Stage-2 `1,500`-step multipath checkpoint, matched $P_{\mathrm{frame}}/N_0$, Swin-backbone `DeepJSCC-Q`, de-confounded `VQ-16QAM` w/o FM, `Adaptive-Scale BPG + 5G NR LDPC`, `Iso-Bit` crossovers, 3GPP `TDL-C`/`TDL-A`/4-Tap symbol interleaving, TDD/FDD orthogonal MMSE imperfect CSI, `1,654` evaluated cells, `4,600` bootstrap CIs).
  - `scripts/run_routeB_tccn_supplement.py` -> `../../results/routeB_swin_nq_uclr_20261221/results_routeB_tccn_supplement.json` (joint `[160, 45+CRC6]` Polar `CA-SCL(L=16)` control benchmarked against `9 × RM(1,4)` on the identical `80` QPSK control slots, `3GPP TDL-C` `UCLR` component ablations, and `6,600`-step EMA-vs-uniform prior sensitivity).
  - `scripts/generate_figB0_architecture.py` & `scripts/generate_routeB_clean_figures.py` -> `paper/routeB_swin_nq_uclr_tccn/figures/` (`Fig. 1` architecture + `Fig. 2`..`Fig. 7`).
  - `../../paper/routeB_swin_nq_uclr_tccn/derive_latex_tables.py` -> `tables/tab1_*.tex` .. `tables/tab7_*.tex`.

## Legacy / Historical Baseline Notes
- **Title**: *Prefix-Nested QAM for Digital Semantic Image Transmission With Uncertainty-Aware Latent Refinement and Semantic Subband Routing*
- **Default Headline Model**: **`Swin-NQ + UCLR` (`Two-Step Uncertainty-Conditioned Latent Refiner`, `ResRefiner w/o FM`, `36.654M` params)**
- **Core Modules**:
  1. **Codebook-Free Prefix-Nested QAM Quantizer** (`{QPSK, 16-QAM, 64-QAM, 256-QAM}`, `0.0` 3GPP grid error without learnable VQ codebooks, symmetric long-term average frame power $\mathbb{E}[|s|^2] \le 1.0$)
  2. **Factorized Soft Posterior Demapper & Dual-Source Uncertainty Estimator** (`v_post + 1/(3L^2)`, invariant to Uniform $1/L$ vs. EMA prior)
  3. **Two-Step Uncertainty-Conditioned Latent Refiner (`UCLR`)** (`36.654M`, validated against strictly iso-parameter `UCLR-FM` and `33.150M` no-refiner baselines across `CBR in {1/96, 1/48, 1/24, 1/16}`, plus strict iso-order `16-QAM` and `64-QAM` comparisons)
  4. **Two-Stage Semantic Subband Routing & Discrete Convex Prefix Bit Allocation (`SC-PBA`, `Algorithm 1`)** combining `Proposition 1` (HLP routing under common order, including zero-parameter latent variance mode `E'` and learned `SemHead` mode `D'` with minimal `45-bit` `9 × RM(1,4)` header) and `Theorem 1` (exact single-pass `Top-K == O(4GK) DP` allocation) over a noisy short-block first-order Reed–Muller `RM(1, 4)` `[16, 5, d_min=8]` frequency-interleaved QPSK control channel under perfect & imperfect CSI (`NMSE = -25..-10 dB`).

## Self-Contained Directory Structure (Zero External Source Dependencies)
- `FINAL_REPORT.md`: Complete de-confounded technical & experimental report (machine-verified against JSON).
- `CODEX_ROUND2_AUDIT.md`: Independent Round-2 blind code/math/protocol audit (`IEEE TCCN` primary venue `8.4/10`, `IEEE TWC` `7.3/10`).
- `requirements-routeB.txt`: Exact Python package specification for non-PFS environments.
- `configs/`:
  - `swin_nested_template.json`: Verified PyTorch-1.12 nested channel ordering (`k in {16, 32, 64, 96}`).
  - `nr5g_mcs_thresholds.json`: Calibrated 27-MCS 3GPP 5G NR LDPC MIESM SNR thresholds.
  - `imagenet_clean300_manifest.json`: Raw pixel SHA-256 hashes & synset IDs for the `300`-image `0/0/0`-disjoint `ImageNet-Clean300` test cohort.
- `csrc/nr_decode.cpp`: Embedded C++ 20-iteration layered min-sum 5G NR LDPC decoder (auto-compiled on first run via `g++ -O3 -shared -fPIC` into `outputs/routeB_swin_nq_uclr_runtime/runtime/nr_decode.so`).
- `src/swin_nq_routeB/`:
  - `swinjscc_backbone/`: Embedded official `SwinJSCC` (`w/ SA&RA`) architecture modules (zero external `vendor/` dependency).
  - `formal_common.py`: Dual-mode dataset/checkpoint loader (PFS offline fast-path + portable `ROUTEB_ASSET_DIR` / public PyTorch Hub fallbacks), 5G NR LDPC engine, and 8-metric evaluator (`PSNR, MS-SSIM, LPIPS, DISTS, CLIP-I, DINOv2, Top-1/Top-5, CLIP-T`).
  - `trackB_models.py`: Nested QAM & multipath channel primitives.
- `scripts/`:
  - `bootstrap_workspace.py`: **One-command fresh-clone bootstrapper** (auto-compiles `nr_decode.so`, verifies `SwinJSCC` backbone, restores/syncs `.pt` checkpoints with the persistent PFS vault `/mnt/pfs/pfs-yc2F4O/modelTeam/liberai-checkpoint/liulu/var_comm/routeB_swin_nq_uclr_20261221/`, and optionally downloads public `Kodak24` PNGs via `--download-kodak`).
  - `run_routeB_clean_overhaul.py`: End-to-end training (`worker0..3`), unified evaluation (`eval_all`), and `UCLR` unification + 45-bit routing patch (`patch_uclr_unify`).
  - `export_clean_tables_md.py`: Zero-transcription-error Markdown table exporter.
  - `generate_routeB_clean_figures.py`: Generates all 8 publication figures (`figB1..figB8`, `600-DPI` PNG + vector PDF) natively from Clean-V3 JSON & checkpoints.
- `tests/test_routeB_math_and_codecs_cpu.py`: Asset-free pure-CPU `pytest` suite (`5` tests) that runs immediately after `git clone` without GPUs or weights.
- `../../results/routeB_swin_nq_uclr_20261221/`: Tracked master JSON, disjoint cohort metadata, auto-exported Markdown tables, and `figB1..figB8` (`PNG` + `PDF`).
- `../../outputs/routeB_swin_nq_uclr_runtime/` *(gitignored)*: Local `.pt` model checkpoints (`9` models), portable `imagenet_clean300.npz`, compiled `nr_decode.so`, and BPG/COCO caches.

## Fresh `git clone` -> Continue Working in 3 Commands
```bash
# 1. Clone the dedicated Route B branch anywhere (sparse checkout optional if you only want Route B):
git clone -b codex/routeB-swin-nq-uclr https://github.com/daiqizai/var-comm.git
cd var-comm

# 2. Run pure-CPU math & embedded backbone unit tests + bootstrap C++ LDPC & restore all 9 checkpoints:
PY=${PY:-/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python}
$PY -B -m pytest -q experiments/routeB-swin-nq-uclr-20261221/tests
$PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/bootstrap_workspace.py
# (On an external non-PFS machine, add `--download-kodak` and place checkpoints/datasets in `outputs/routeB_swin_nq_uclr_runtime/assets/` or set `ROUTEB_ASSET_DIR`.)

# 3. Continue training, evaluation, zero-error table export, or figure regeneration directly:
CUDA_VISIBLE_DEVICES=0 $PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/run_routeB_clean_overhaul.py --mode patch_uclr_unify
$PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/export_clean_tables_md.py
CUDA_VISIBLE_DEVICES=0 $PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/generate_routeB_clean_figures.py

# (After training new checkpoints, persist them back to the shared PFS vault with:)
$PY -B experiments/routeB-swin-nq-uclr-20261221/scripts/bootstrap_workspace.py --sync-to-vault
```
