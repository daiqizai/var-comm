# Level-1 × Level-2 Generative & Channel-Adaptive Semantic Communication Lab

This clean repository branch (`feat/l1-l2-generative-channel-adaptive`) investigates **how learned and frozen generative visual representations interact with wireless channel structure, MIMO singular spectra, power allocation, and CSI uncertainty**—strictly within PyTorch-native **Level 1 (Source / Generative / Rate–Distortion–Perception)** $\times$ **Level 2 (Block Fading / Imperfect CSI / Multi-Antenna SVD-MIMO)** models, without Level-3 physical-layer non-convex optimization bloat.

Every reported statistic across all **3,188+ experimental cells** (Waves 1–3 screening + Flagship Tracks A, B, and C) is backed by automated direct-index 2,000-resample paired bootstrap audit scripts verifying $< 5 \times 10^{-14}$ maximum discrepancy.

---

## 1. Three Complete Flagship Papers & Deep-Dive Packages (`papers/`)

| Track | Flagship Study & Core Discovery | Audited Scope | Manuscript & Report |
| :--- | :--- | :--- | :--- |
| **Track A**<br>`OrthoRoute-DiffMIMO` | **Receiver Power-Policy Duality & Zero-Overhead Spatio-Channel Routing**: Separable spatio-channel routing (`2×2 Haar ⊗ 4-ch PCA` / `4×4 DCT ⊗ PCA`) matches unrestricted KLT within `0.034 dB` (`+4.17 dB` over raw SD1.5 routing; **`+5.71 dB`** on 32-ch `VQVAE`). While MMSE waterfilling maximizes linear Wiener PSNR (`20.35 dB`), shutting off weak modes causes severe diffusion texture hallucination; **zero-metadata calibration pre-whitening (`EqCal, β=0`)** compresses post-equalization noise anisotropy by `8.09×`, allowing **2-step `EqCal` DDIM (`0.3335` LPIPS) to beat 12-step MMSE (`0.4148` LPIPS)** across $2\times 2, 4\times 4, 8\times 8$ MIMO and `-10 dB` imperfect CSI. | **1,263 cells**, 154 macro tables (`SD1.5` + `32-ch VQVAE`; `Kodak512`, `OpenImages512`, `ImageNet`, `COCO`), max audit diff $2.84\times 10^{-14}$ | [main.pdf (10 pp.)](papers/trackA_orthoroute_diffmimo/main.pdf)<br>[main.tex](papers/trackA_orthoroute_diffmimo/main.tex)<br>[REPORT_zh.md](papers/trackA_orthoroute_diffmimo/REPORT_zh.md) |
| **Track B**<br>`2Bit-Kappa-Matryoshka` | **2-Bit Spectral-Entropy Conditioning for Nested MIMO-JSCC**: Adding `+0.977%` encoder-only parameters driven by a 2-bit quantized singular-spectrum entropy $\hat{h} \in [0,1]$ (zero receiver metadata) recovers **`74.8%`** of the balanced-channel successive-refinement gap (`+0.303 dB`, within `0.102 dB` of specialist `Standard-MIMO`) while retaining **`+0.908 dB`** collapsed-MIMO gain (`+1.409 dB` Keyhole), ranking #1 across all 3 training seeds, `15%` feedback BER, KKT waterfilling (`3.3×` synergy), and `CBR = 1/24, 1/12, 1/6`. | **888 cells**, 45 3-seed checkpoints, 392,507 audited quantities across 4 datasets & 11 MIMO channels, max audit diff $4.92\times 10^{-14}$ | [main.pdf (11 pp.)](papers/trackB_kappa_matryoshka_mimo/main.pdf)<br>[main.tex](papers/trackB_kappa_matryoshka_mimo/main.tex)<br>[REPORT_zh.md](papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md) |
| **Track C**<br>`Context-AdaRDP` | **Multi-Scale Spatial Distortion–Perception Steering & Phase-Induced Hallucination**: Upgrading to noise-matched DDIM endpoints and end-to-end `MSE + λ·LPIPS`-trained multi-scale spatial context gates cuts matched-PSNR LPIPS by **`7.39%–23.88%`** over global scalar blending across 6 zero-shot transfer benchmarks (recovering **`73.5%–106.4%`** of the smoothed patch-oracle gap; pixel-domain blending beats latent blending in `51/51` conditions), while isolating how pure phase rotation synthesizes structured cross-channel generative artifacts (`+0.133` to `+0.148` LPIPS penalty over amplitude error). | **51 3-seed frontier conditions** across 4 datasets (`COCO`, `ImageNet`, `Kodak512`, `OpenImages512`) + natural KS=0 Rayleigh pairs, max audit diff `0.0` | [main.pdf (9 pp.)](papers/trackC_context_adardp/main.pdf)<br>[main.tex](papers/trackC_context_adardp/main.tex)<br>[REPORT_zh.md](papers/trackC_context_adardp/REPORT_zh.md) |

---

## 2. Phase-1 Screening & Honest Falsification Benchmarks (Waves 1–3)

| Study | Scientific Question | Audited Verdict |
| :--- | :--- | :--- |
| **1 · ShellCSI** | Can constant-energy latent blocks ($\|Z_b\|^2 = LP$) replace explicit pilots? | **Falsified (`0/99` passed)**: Achieved `865×` lower power NMSE (`0.000314` vs `0.2717`), but blind shells cannot observe complex residual phase rotation, losing by `1.85 dB` to an orthogonal pilot at `-5 dB` CSI NMSE. [Results](results/exp1_shell_csi.json) |
| **2 · CommonFade** | Does co-fading positively correlated coordinates protect differential semantics? | **Falsified (`0/240` passed)**: Confirmed closed-form sign-reversal law (`+0.316 / -0.315` vs `±0.314`), but lost `240/240` settings against **interleaved diversity + source-covariance-aware LMMSE**. [Results](results/exp2_common_fade.json) |
| **3–5B · Waves 2 & 3** | Initial `AdaRDP`, `Matryoshka-MIMO`, `TeleMatryoshka`, and `OrthoRoute` screening | **599 cells audited** ($2.08\times 10^{-14}$ max diff), motivating Flagship Tracks A, B, and C. See [Wave 1](docs/wave1_empirical_summary.md), [Wave 2](docs/wave2_empirical_summary.md), [Wave 3](docs/wave3_empirical_summary.md), and [Synthesis Report (中文)](docs/FINAL_GOOD_STORY_SYNTHESIS_zh.md). |

---

## 3. Repository Structure & Verification Commands

- `src/l1l2_core/`, `src/trackA_orthoroute/`, `src/trackB_matryoshka/`, `src/trackC_adardp/`: Modular PyTorch libraries for datasets, channels, transforms, codecs, DDIM restoration, spatial gates, and paired bootstrap statistics.
- `experiments/` (`trackA/`, `trackB/`, `trackC/`, plus `run_exp1..5b.py` and `verify_*.py`): Reproducible training, evaluation, auditing, and figure-plotting scripts.
- `figures/`: 17 publication-ready multi-panel figures (`.pdf` + 300-DPI `.png`): `fig1..5`, `trackA_fig1..4`, `trackB_fig1..4`, and `trackC_fig1..4`.
- `results/`: 14 tracked aggregate JSON files (`exp1..5b`, `trackA_a1..a3`, `trackB_b1..b2`, `trackC_c1..c2`). Per-image `.npz` caches and `.pt` checkpoints reside in gitignored `results/cache/` and `results/checkpoints/`.
- `papers/`: Three compiled two-column LaTeX manuscripts (`main.tex` + `main.pdf`) and Chinese technical reports (`REPORT_zh.md`).

### Run Unit Tests & Statistical Verifiers

```bash
source experiments/wave3_env.sh
"$PY" -m unittest discover -s tests -v
"$PY" -u tests/test_trackC.py

# Statistical bootstrap audits (when local per-image caches are present):
"$PY" -u experiments/verify_wave1.py --audit-cache
"$PY" -u experiments/verify_wave2.py
"$PY" -u experiments/verify_wave3.py
"$PY" -u experiments/trackA/verify_trackA.py
"$PY" -u experiments/trackB/verify_trackB.py
"$PY" -u experiments/trackC/verify_trackC.py
```
