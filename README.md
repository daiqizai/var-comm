# 3GPP 5G NR Superposition Hybrid Digital-Analog Generative Broadcasting (HDA-GenBC)

Official modular implementation and multi-dataset empirical benchmark for **3GPP 5G NR Superposition Hybrid Digital-Analog Generative Broadcasting (`HDA-GenBC`) with CRC-Gated Safe SIC** (*IEEE Journal on Selected Areas in Communications / IEEE Transactions on Wireless Communications* target).

![Flagship Results](results/figures/fig_main.png)

## 1. Overview & Key Physical-Layer Insights

In Zero-CSIT heterogeneous wireless broadcast channels, a base station transmits **one shared waveform of $B = 2,048$ complex symbols** ($\mathrm{CBR} = 1/96$ on $256\times 256$ RGB, strict unit symbol energy $\mathbb{E}[|x|^2] = 1.0$) simultaneously to cell-edge weak receivers ($-1\dots 2\text{ dB}$) and cell-center strong receivers ($16\dots 20\text{ dB}$):

1. **Strict Pareto Dominance Over 2D-$(\tau, \rho)$-Optimized Orthogonal 5G NR HDA**: Even when Orthogonal Frequency/Time-Division 5G NR HDA is jointly optimized across **15 $(\tau, \rho)$ bandwidth-and-power configurations** ($\tau \in \{0.25, 0.375, 0.50, 0.625, 0.75\} \times \rho \in \{0.50, 0.70, 0.85\}$), dedicating $\tau B$ channel uses to the digital base layer truncates $4096\tau$ real `2D-DCT` residual modes, trapping strong receivers at an irreducible high-SNR truncation floor (Proposition 2.1). Non-orthogonal superposition (`3GPP TS 38.212 BG2` rate-$0.164$ LDPC QPSK carrying 660-bit coarse `VAR` tokens + full-dimensional 4,096-real-dim `2D-DCT` analog residual) **strictly Pareto-dominates the entire 15-point 2D Orthogonal envelope across all 3 datasets** (`ImageNet-Ext100`, `MS-COCO100`, `Kodak24`).
2. **CRC-16-Gated Safe SIC & Continuous Generative-Analog Bayesian Fusion**: At extreme cell-edge SNRs ($-1.0\dots +0.5\text{ dB}$) under realistic 4-subband correlated Rayleigh block fading, finite-blocklength LDPC block errors occur ($\mathrm{BLER} = 18.7\%\dots 39.3\%$). Gating hard SIC on the authentic 16-bit 3GPP CRC eliminates $2\alpha / 4\alpha$ QPSK re-encoding error-power doubling (Proposition 2.2), gaining **$+0.88\text{ dB}$ mean PSNR** and **$+1.61\text{ dB}$ 5th-percentile outage PSNR** over ungated superposition at $-1.0\text{ dB}$, while smoothly transitioning across 8 simultaneous receivers ($-1\dots 20\text{ dB}$) via $\lambda(\gamma_u) = \gamma_{a,u}/(\gamma_{a,u} + \beta)$.

## 2. Repository Structure

```text
.
├── configs/
│   └── hda_genbc_256.yaml           # B=2048 air-interface, 3GPP BG2 LDPC, 15-pt Orthogonal & 8-Rx configs
├── docs/
│   ├── paper_blueprint.md           # IEEE JSAC/TWC 6-section story spine & evidence map
│   └── theory_and_proofs.md         # Propositions 2.1 & 2.2 proofs, 3GPP TS 38.211/38.212 mapping & complexity
├── results/
│   ├── benchmark_3datasets_3seeds.json
│   └── figures/
│       ├── fig_main.pdf
│       └── fig_main.png
├── scripts/
│   ├── evaluate.py                  # CLI benchmark & asset-free synthetic PHY/Safe-SIC verification
│   └── plot_results.py              # Publication multi-panel figure renderer
├── src/hda_genbc/
│   ├── __init__.py
│   ├── dct_residual.py              # Orthonormal 2D-DCT radial frequency packing & coarse token bit serialization
│   ├── safe_sic.py                  # CRC-16-gated Safe-SIC, continuous fusion & QPSK MI / LMMSE bounds
│   └── waveform.py                  # Superposition & 2D-(tau,rho) Orthogonal waveforms + 4-subband Rayleigh channel
├── tests/
│   └── test_hda_genbc.py            # Pytest suite verifying unit energy, DCT roundtrip & Propositions 2.1/2.2
├── pyproject.toml
└── requirements.txt
```

## 3. Main 3-Dataset × 3-Seed Broadcast Summary ($B = 2,048$, 4-Subband Rayleigh Fading)

| Scheme | Ext100 Weak (2 dB) DINO / Strong (18 dB) PSNR & Top-1 | COCO100 Weak (2 dB) DINO & CLIP-T / Strong (18 dB) PSNR | Kodak24 Weak (2 dB) DINO / Strong (18 dB) PSNR & DINO |
| :--- | :---: | :---: | :---: |
| `Pure Analog Broadcast` | 0.391 / 17.06 dB (72.7%) | 0.405 (0.205) / 16.41 dB | 0.426 / 18.38 dB (0.823) |
| `Pure Digital 5G NR + VAR` | 0.578 / 15.62 dB (40.0%) | 0.571 (0.214) / 13.98 dB | 0.550 / 16.09 dB (0.553) |
| `Best 2D-(τ,ρ) Orthogonal 5G NR HDA` | 0.545 / 18.48 dB (51.7%) | 0.542 (0.209) / 17.08 dB | 0.526 / 18.86 dB (0.627) |
| `Classical Superposition (No VAR)` | 0.306 / 20.35 dB (72.7%) | 0.360 (0.198) / 19.05 dB | 0.347 / 20.73 dB (0.861) |
| **`Proposed HDA-GenBC (α = 0.82)`** | **0.562 / 20.17 dB (71.7%)** | **0.553 (0.211) / 18.88 dB** | **0.542 / 20.55 dB (0.847)** |
| **`Proposed HDA-GenBC (α = 0.72)`** | **0.537 / 20.35 dB (72.7%)** | **0.531 (0.209) / 19.05 dB** | **0.500 / 20.73 dB (0.861)** |

## 4. Quickstart & Verification

```bash
# 1. Run mathematical proposition, energy firewall & Safe-SIC unit tests (CPU-only, < 3s)
PYTHONPATH=src pytest -q

# 2. Run asset-free synthetic broadcast & Safe-SIC smoke benchmark
python scripts/evaluate.py --smoke-synthetic --device cpu

# 3. Re-render quantitative publication panels from saved benchmark JSON
python scripts/plot_results.py --results results/benchmark_3datasets_3seeds.json
```
