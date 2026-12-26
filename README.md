# Blind Pre-FFT Burst-Interference Suppression for Multipath CP-OFDM DeepJSCC

Official modular implementation and multi-dataset empirical benchmark for **Blind Pre-FFT Burst-Interference Suppression for Multipath CP-OFDM DeepJSCC via Latent Gaussianization and Complex MAD-Bayes Shrinkage** (*IEEE Transactions on Wireless Communications* target).

![Flagship Results](results/figures/fig_main.png)

## 1. Overview & Key Physical-Layer Insights

Neural joint source-channel coding (`DeepJSCC` / `SwinJSCC`) exhibits severe vulnerability to asynchronous co-channel burst interference (e.g., radar pulses, unlicensed Wi-Fi packets) in multipath CP-OFDM wireless links:

1. **Statistical Incompatibility Between Neural Semantic Latents and Impulsive Blanking**: Pretrained `SwinJSCC` latents exhibit heavy-tailed non-Gaussian kurtosis ($\kappa_1 = 6.11$ on ImageNet-Ext100; $5.73$ on Kodak24) and strong intra-patch fourth-order cross-cumulants. Direct time-domain MAD despiking misclassifies high-energy semantic edges as channel impulses, inflicting **$-5.75\text{ dB}$** (`CP-OFDM`) to **$-10.33\text{ dB}$** (`single-carrier`) clean-channel self-damage at $0\%$ interference—and **local block Hadamard without cross-patch permutation stalls at $\kappa_{256} = 5.10$**.
2. **Failure of Linear Orthogonal Precoding Alone**: Unitary orthogonal precoding without pre-FFT time-domain shrinkage (`Walsh-Hadamard Only` / `DFT-s-OFDM Only`) smears $+18\text{ dB}$ active burst power across all subcarriers and semantic patches, collapsing PSNR to **$8.89\text{ dB}$** and ImageNet Top-1 accuracy to **$0.0\%$** at $20\%$ burst occupancy.
3. **Dual Benefit on OFDM PAPR & Rapp SSPA Nonlinearity**: Raw `OFDM-SwinJSCC` suffers an extreme 4x-oversampled 99th-percentile PAPR of **$16.84\text{ dB}$**. Cross-patch permuted block-256 Walsh-Hadamard Gaussianization ($\kappa_{256} = 3.011$) reduces 99th-percentile PAPR by **$6.48\text{ dB}$** (to **$10.36\text{ dB}$**), yielding **$+2.21\text{ dB}$** gain under `IBO = 3 dB` Rapp SSPA even without interference and **$+11.95\text{ dB}$** under joint `IBO = 3 dB` SSPA + $20\%$ burst interference.

## 2. Repository Structure

```text
.
├── configs/
│   └── ofdm_burst_512.yaml          # Standard CP-OFDM, channel, receiver & Rapp SSPA parameters
├── docs/
│   ├── paper_blueprint.md           # IEEE TWC 6-section story spine, evidence map & scope boundaries
│   └── theory_and_proofs.md         # Propositions 1.1 & 1.2 with rigorous proofs & complexity analysis
├── results/
│   ├── benchmark_3datasets_3seeds.json
│   └── figures/
│       ├── fig_main.pdf
│       └── fig_main.png
├── scripts/
│   ├── evaluate.py                  # CLI evaluation & asset-free synthetic PHY verification
│   └── plot_results.py              # Publication multi-panel figure renderer
├── src/burst_jscc/
│   ├── __init__.py
│   ├── dispersion.py                # Multiplierless FWHT, cross-patch dispersion & kurtosis diagnostics
│   ├── ofdm_channel.py              # Unitary CP-OFDM, 8-tap multipath, async bursts, 4x-OS PAPR & Rapp SSPA
│   └── receiver.py                  # Pre-FFT complex exponential-median MAD-Bayes & Parseval ICI-aware FD-MMSE
├── tests/
│   └── test_burst_jscc.py           # Pytest suite verifying Propositions 1.1/1.2, Parseval ICI & energy invariants
├── pyproject.toml
└── requirements.txt
```

## 3. Main 3-Dataset × 3-Seed Benchmark Summary (`8-Tap Multipath CP-OFDM`, $\mathrm{SNR}_{\mathrm{bg}} = 12\text{ dB}$, $\mathrm{SIR}_{\mathrm{active}} = -18\text{ dB}$)

| Method | Ext100 (0% Burst) PSNR / Top-1 | Ext100 (20% Burst) PSNR / Top-1 | COCO100 (20% Burst) PSNR / CLIP-T | Kodak24 (20% Burst) PSNR / DINOv2 |
| :--- | :---: | :---: | :---: | :---: |
| `Vanilla CP-OFDM SwinJSCC` | 31.22 dB / 72.3% | 14.57 dB / 58.0% | 14.64 dB / 0.235 | 14.89 dB / 0.771 |
| `DFT-s-OFDM Only` | 32.84 dB / 72.7% | 9.51 dB / 0.3% | 8.75 dB / 0.137 | 10.05 dB / 0.038 |
| `Walsh-Hadamard Only` | 32.86 dB / 73.3% | 8.89 dB / 0.0% | 8.16 dB / 0.142 | 9.57 dB / 0.005 |
| `Pre-FFT 2.5σ Clipping` | 30.93 dB / 72.0% | 17.03 dB / 57.7% | 16.48 dB / 0.238 | 16.56 dB / 0.742 |
| `Pre-FFT MAD Only (No Disp.)` | 26.84 dB / 70.3% | 21.29 dB / 63.3% | 20.07 dB / 0.242 | 20.57 dB / 0.771 |
| **`Proposed Hadamard + MAD-Bayes`** | **32.59 dB / 73.0%** | **30.51 dB / 71.3%** | **26.80 dB / 0.251** | **26.74 dB / 0.905** |
| `Genie Oracle Mask + Hadamard` | 32.86 dB / 73.3% | 30.79 dB / 71.7% | 27.01 dB / 0.251 | 26.93 dB / 0.911 |

## 4. Quickstart & Verification

```bash
# 1. Run mathematical proposition & PHY energy invariance unit tests (CPU-only, < 3s)
PYTHONPATH=src pytest -q

# 2. Run asset-free synthetic CP-OFDM + Pre-FFT MAD-Bayes + PAPR smoke benchmark
python scripts/evaluate.py --smoke-synthetic --device cpu

# 3. Re-render quantitative 4-panel publication figures from saved benchmark JSON
python scripts/plot_results.py --results results/benchmark_3datasets_3seeds.json
```
