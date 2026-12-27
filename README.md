# OrthoRoute-DiffMIMO: Source-Spectrum Routing and Receiver Power-Policy Duality for Generative MIMO Semantic Communication

Standalone research repository for **OrthoRoute-DiffMIMO**, investigating how pretrained continuous visual latents (`Stable Diffusion 1.5 VAE` and `32-channel Multi-Scale VQVAE`) interact with multi-antenna singular-value MIMO subchannels, power allocation, and few-step diffusion restoration.

- **Compiled Two-Column Paper (10 pages)**: [papers/trackA_orthoroute_diffmimo/main.pdf](papers/trackA_orthoroute_diffmimo/main.pdf) ([LaTeX source](papers/trackA_orthoroute_diffmimo/main.tex))
- **Chinese Detailed Technical Report**: [papers/trackA_orthoroute_diffmimo/REPORT_zh.md](papers/trackA_orthoroute_diffmimo/REPORT_zh.md)

---

## Core Findings

1. **Zero-Overhead Separable Spatio-Channel Routing**:
   - Directly slicing raw VAE channels across MIMO singular modes causes catastrophic chrominance/luminance collapse when weak modes fade.
   - An offline-calibrated, **zero-side-information** separable orthonormal transform (`2×2 Spatial Haar ⊗ 4-ch PCA` or `4×4 DCT ⊗ PCA`) compacts `60.29%–66.32%` of latent energy onto the dominant singular mode (matching unrestricted full covariance KLT within `0.034 dB` PSNR / `0.0012` LPIPS), gaining **`+4.17 dB`** Wiener PSNR on `SD1.5` and **`+5.71 dB`** on `32-channel VQVAE` (`DINOv2` `0.444 → 0.809`).
2. **Receiver Power-Policy Duality Law**:
   - **Linear Wiener MSE reception** favors classical MMSE power waterfilling (`20.35 dB` PSNR).
   - **Few-step Diffusion (`DDIM`) reception** exhibits the exact opposite preference: MMSE waterfilling shuts off weak modes (`2.75/4` active modes), starving the denoiser of high-frequency structural cues and inducing texture hallucinations (`0.4423` LPIPS).
   - **Symmetric Deterministic Calibration Pre-Whitening (`EqCal, β=0`, zero per-image metadata)** compresses post-equalization noise anisotropy by `8.09×`, enabling **2-step `EqCal` DDIM (`0.3335` LPIPS) to outperform 12-step MMSE waterfilling (`0.4148` LPIPS) at 1/6 the UNet compute**.
   - Validated across **1,263 audited cells** (`Kodak24-512`, `OpenImages-512`, `ImageNet-Clean300`, `COCO2017-val`), $2\times 2 / 4\times 4 / 8\times 8$ MIMO arrays, `-10 dB` imperfect MIMO CSI, and diffusion-free `32-channel VQVAE` quantization ablations (max statistical bootstrap audit discrepancy $2.84 \times 10^{-14}$).

---

## Repository Layout

- `src/trackA_orthoroute/` & `src/l1l2_core/`: Orthonormal spatio-channel transforms, physical/imperfect-CSI MIMO links, `SD1.5` & `32-ch VQVAE` wrappers, and multi-metric evaluators.
- `experiments/trackA/`:
  - `run_a1_whitening_and_basis.py`: Basis compaction & continuous whitening-exponent $\beta \in [0, 1]$ / DDIM-step sweeps (`results/trackA_a1_whitening_and_basis.json`).
  - `run_a2_robustness_and_scaling.py`: Imperfect MIMO CSI & $2\times 2 / 4\times 4 / 8\times 8$ 3-seed array scaling (`results/trackA_a2_robustness_and_scaling.json`).
  - `run_a3_vqvae.py`: Cross-backbone `32-channel VQVAE` generalization & shrinkage ablation (`results/trackA_a3_cross_backbone_vqvae.json`).
  - `verify_trackA.py` & `plot_trackA_figures.py`: Independent 2,000-resample paired bootstrap verifier and publication figure generator.
- `figures/`: Vector PDF and 300-DPI PNG figures (`trackA_fig1..4`).
- `papers/trackA_orthoroute_diffmimo/`: `main.tex`, `main.pdf`, and `REPORT_zh.md`.
- `tests/`: Unit tests for transforms, KKT waterfilling, physical MIMO link mixing, and dataset/resume invariants (`test_core.py`, `test_trackA.py`).

---

## Quick Verification & Reproduction

```bash
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"
export HF_HUB_OFFLINE=1

# 1. Run unit tests
python -m unittest discover -s tests -v

# 2. Run studies & statistical audit (on dedicated GPU, e.g. CUDA_VISIBLE_DEVICES=1)
CUDA_VISIBLE_DEVICES=1 python -u experiments/trackA/run_a1_whitening_and_basis.py --resume
CUDA_VISIBLE_DEVICES=1 python -u experiments/trackA/run_a2_robustness_and_scaling.py --resume
CUDA_VISIBLE_DEVICES=1 python -u experiments/trackA/run_a3_vqvae.py
python -u experiments/trackA/verify_trackA.py
python -u experiments/trackA/plot_trackA_figures.py
```
