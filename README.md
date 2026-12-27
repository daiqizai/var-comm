# Context-AdaRDP: Multi-Scale Spatial Distortion–Perception Steering and Phase-Induced Generative Hallucination over Fading Channels

Standalone research repository for **Context-AdaRDP-JSCC**, investigating how receiver-side multi-scale spatial gating navigates the local rate–distortion–perception (RDP) trade-off between MMSE fidelity decoding and noise-matched few-step diffusion restoration over inhomogeneous OFDM fading and imperfect CSI.

- **Compiled Two-Column Paper (9 pages)**: [papers/trackC_context_adardp/main.pdf](papers/trackC_context_adardp/main.pdf) ([LaTeX source](papers/trackC_context_adardp/main.tex))
- **Chinese Detailed Technical Report**: [papers/trackC_context_adardp/REPORT_zh.md](papers/trackC_context_adardp/REPORT_zh.md)

---

## Core Findings

1. **Closing the Spatial Patch-Oracle Gap (`73.5%–106.4%` Recovered)**:
   - Replacing global-entry diffusion and zero-context patch MLPs with **per-patch noise-matched 4-step `DDIM` endpoints** and **full-image differentiable `MSE + λ·LPIPS`-trained multi-scale spatial context U-Net gates** reduces matched-PSNR LPIPS by **`7.39%–23.88%`** over optimal global scalar blending across 6 zero-shot transfer benchmarks (`COCO2017`, `ImageNet-Clean300`, `Kodak24-512`, `OpenImages-512`).
   - Under identical endpoints and jointly matched PSNR budgets, **pixel-domain multi-scale blending outperforms single-decode latent blending in `51 / 51` conditions** (`47 / 51` strictly positive 95% paired bootstrap CIs), while single-decode latent blending still recovers `73%–81%` of the oracle gap on 5/6 transfer benchmarks.
2. **Information-Theoretic Sufficiency vs. Natural Iso-SINR Disentanglement (`KS = 0.0`)**:
   - On mixed spatially inhomogeneous OFDM channels, dual-endpoint visual discrepancy ($\mu, g, g-\mu$ and spatial gradients) already encodes ~90% of local link degradation (`ImageOnly-UNet` trails `Full-CSI` by only `0.0007` mean LPIPS), whereas `ChannelOnly-UNet` loses `0.0221` LPIPS.
   - Under exact unconditional Rayleigh **iso-SINR interventions (`KS = 0.000`, `max |ΔSINR| = 0`)**, `EffSINR-Fusion` shifts generative weights in the wrong direction in `12 / 12` pairs, while `Full-DecoupledCSI` tracks the positive oracle shift and wins `35 / 45` controlled conditions.
3. **Multiplicative I/Q Phase-Hallucination Boundary**:
   - Surgical decomposition of pilot error $h / a = \rho e^{j\phi}$ proves that pure unit-modulus **phase rotation** applies a $2\times 2$ Givens mixing across complex-packed `SD1.5-VAE` latent channels, synthesizing structured false textures that degrade generative LPIPS by **`+0.133` to `+0.148`** relative to equal-power radial amplitude error and inducing high-phase ($50^\circ$) gate overshoot when only scalar $\sigma_e^2$ is reported.

---

## Repository Layout

- `src/trackC_adardp/` & `src/l1l2_core/`: Inhomogeneous OFDM & natural `KS=0` Rayleigh channels, noise-matched DDIM & fidelity endpoints, $\lambda$-conditioned `ContextGateUNet` (`61,091` params across factorial masks), and lexicographic Pareto frontier matching.
- `experiments/trackC/`:
  - `run_c1_context_gates.py`: 3-seed training on 1,600 COCO pairs & 6-cell zero-shot transfer benchmark (`results/trackC_c1_context_gates_pareto.json`).
  - `run_c2_isosinr_hallucination.py`: Unconditional Rayleigh iso-SINR & amplitude-vs-phase dose-response suite (`results/trackC_c2_natural_isosinr_and_hallucination.json`).
  - `verify_trackC.py` & `plot_trackC_figures.py`: Exact `0.0`-discrepancy statistical + GPU phase-replay auditor and publication figure renderer.
- `figures/`: Vector PDF and 300-DPI PNG figures (`trackC_fig1..4`).
- `papers/trackC_context_adardp/`: `main.tex`, `main.pdf`, and `REPORT_zh.md`.
- `tests/`: 36 unit tests (`test_core.py` + 31 Track C tests in `test_trackC.py`).

---

## Quick Verification & Reproduction

```bash
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"
export HF_HUB_OFFLINE=1

# 1. Run unit tests
python -m unittest discover -s tests -v
python -m pytest tests/test_trackC.py -v

# 2. Run studies & exact verifier (on dedicated GPU, e.g. CUDA_VISIBLE_DEVICES=2)
CUDA_VISIBLE_DEVICES=2 python -u experiments/trackC/run_c1_context_gates.py
CUDA_VISIBLE_DEVICES=2 python -u experiments/trackC/run_c2_isosinr_hallucination.py
CUDA_VISIBLE_DEVICES=2 python -u experiments/trackC/verify_trackC.py
python -u experiments/trackC/plot_trackC_figures.py
```
