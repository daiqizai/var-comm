# 2Bit-Kappa-Matryoshka: Two-Bit Spectral-Entropy Conditioning for Rank-Resilient Nested Neural MIMO Semantic Communication

Standalone research repository for **2Bit-Kappa-Matryoshka-MIMO-JSCC**, resolving the fundamental balanced-channel vs. rank-collapse trade-off in end-to-end neural MIMO joint source-channel coding using just **two feedback bits** of quantized singular-spectrum entropy.

- **Compiled Two-Column IEEE TWC Manuscript (11 pages)**: [papers/trackB_kappa_matryoshka_mimo/main.pdf](papers/trackB_kappa_matryoshka_mimo/main.pdf) ([LaTeX source](papers/trackB_kappa_matryoshka_mimo/main.tex))
- **Chinese Detailed Technical Report**: [papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md](papers/trackB_kappa_matryoshka_mimo/REPORT_zh.md)

---

## Core Findings

1. **Closing the Successive-Refinement Gap with 2 Feedback Bits**:
   - Conventional `DeepJSCC-MIMO` suffers severe collapse (`> 1.4 dB` drop) when spatial correlation, Rician LoS, or keyhole propagation drives the MIMO matrix toward low rank, whereas zero-feedback nested prefix coding pays a material full-rank penalty (`-0.40 dB` on balanced modes).
   - Quantizing normalized singular-spectrum entropy $H_{\mathrm{spec}}(s) \in [0, 1]$ to **2 uniform bits** ($\hat{h} \in \{0.125, 0.375, 0.625, 0.875\}$) and conditioning ONLY the encoder (`+0.977%` parameter overhead; **zero receiver metadata**) recovers **`74.8%`** of the balanced-channel gap (`+0.303 dB [+0.294, +0.311]`, within `0.102 dB` of specialist `Standard-MIMO`) while maintaining **`+0.908 dB [+0.855, +0.968]`** gain over `Standard-MIMO` across collapsed MIMO channels (`+1.409 dB` Keyhole, `+1.285 dB` Rank-1).
2. **Causal Hierarchy & Practical Wireless Resilience (45 Three-Seed Checkpoints, 888 Audited Cells)**:
   - Ranks **#1 in macro PSNR across all 3 independent training seeds** (`23.068 ± 0.016 dB`), saturating at `2` bits (`+0.004 dB` vs. continuous $\infty$-bit).
   - Parameter-matched zero-information control proves **`95.7%`** of the gain originates strictly from 2-bit spectral-entropy information; `WeakOnly-RandomDropout` (`+0.196 dB`) isolates fine-grained weak-mode ordering ($2 \succ 3 \succ 4$) beyond mode-1 anchoring.
   - Retains **`91.6%`** of clean gain under `15%` Gray-coded feedback BER, delivers **`3.3×`** larger KKT waterfilling gain on collapsed channels (`23.336 dB`), and generalizes across `CBR ∈ {1/24, 1/12, 1/6}` (392,507 reported statistics audited to $4.92 \times 10^{-14}$ max discrepancy).

---

## Repository Layout

- `src/trackB_matryoshka/` & `src/l1l2_core/`: Spectral-entropy quantizers, Gray-code & temporal-aging channels, `KappaConvNeXtMIMOJSCC` Cayley/FiLM models, dataset SHA-256 verification, and chunked bootstrap statistics.
- `experiments/trackB/`:
  - `run_b1_kappa_matryoshka.py`: 6-method × 3-seed training and 11-channel × 4-dataset benchmark (`results/trackB_b1_kappa_matryoshka_3seed.json`).
  - `run_b2_practical_stress.py`: Bit-budget, feedback BER, Doppler aging, imperfect pilot CSI, KKT waterfilling, and multi-CBR suite (`results/trackB_b2_practical_stress.json`).
  - `verify_trackB.py`, `plot_trackB.py` & `run_trackB_all.sh`: Independent statistical auditor, figure renderer, and end-to-end driver.
- `figures/`: Vector PDF and 300-DPI PNG figures (`trackB_fig1..4`).
- `papers/trackB_kappa_matryoshka_mimo/`: `main.tex`, `main.pdf`, and `REPORT_zh.md`.
- `tests/`: Mathematical & architectural unit tests (`test_core.py`, `test_trackB.py`).

---

## Quick Verification & Reproduction

```bash
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"
export HF_HUB_OFFLINE=1

# 1. Run unit tests (CPU + optional GPU tests when CUDA_VISIBLE_DEVICES=3)
python -m unittest discover -s tests -v

# 2. Full reproduction & audit pipeline
bash experiments/trackB/run_trackB_all.sh
```
