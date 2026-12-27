# When Can a Frozen Neural Codec Serve as a Phase Reference?
## Ambiguity and Precision in Blind Deep JSCC Synchronization

**Standalone Paper Branch**: `paper/codec-phase-reference` (Target Venue: *IEEE Transactions on Wireless Communications* / *IEEE Journal on Selected Areas in Communications*)

This standalone branch isolates the complete theoretical diagnostics, multi-GPU experimental code, 5-part publication figure suite, and audited per-frame JSON datasets for our study on **blind and micro-pilot block-phase synchronization using a frozen neural JSCC codec**.

---

## Key Scientific Findings

1. **Hidden Pilot Template Falsified (`28×–57×` Below Fisher Threshold)**:
   - Periodic Fisher information lower bound requires $\ge 2.07\%$ (`[1.74%, 2.49%]`) deterministic template power at `4 dB`; unbiased cross-image U-statistic template power on `SwinJSCC` is only **`0.0728%`** (`COCO train3500`), **`0.0588%`** (`COCO val200`), and **`0.0359%`** (`ImageNet150`).
   - Protocol-consistent training-mean subtraction and transmit re-powering leave whole-frame `<45°` blind sync unchanged at **`99.64%`** (`26.550 vs 26.547 dB`, paired $\Delta\text{PSNR} = +0.003\text{ dB}\ [-0.018, +0.022]$), and disabling RGB `[0, 1]` clipping preserves `100.0%` (`4,488 / 4,488`) positive $\pi$-flip margins.
2. **Mechanism Separation — 2nd-Order Non-Circularity Fixes the Axis ($\bmod\ \pi$); Nonlinear Polarity Fixes the Sign ($\bmod\ 2\pi$)**:
   - A 2nd-order zero-mean improper block-Gaussian likelihood recovers **`85.47%`** (`88.88%` continuous) `<10°` modulo-$\pi$ precision, yet achieves only **`49.62%`** physical sign accuracy (`6.60%` whole-frame `<45°`).
   - Symmetrizing the cycle projector ($F_+$), injecting hidden Rademacher block signs, or training an **exact bias-free `OddSymmetric ConvNeXt-JSCC`** ($F_- \equiv 0$, `2,400 / 2,400` exact score ties) collapses physical sign accuracy to **`49.8% / 49.4% / 50.0%`** while retaining **`94.8%–97.9%`** modulo-$\pi$ `<10°` precision.
3. **Diagnosis & Rescue of Search vs Score Failures**:
   - Full $8^4 = 4,096$ grid enumeration on all 56 coarse failures shows **`54 / 56` (`96.43%`) have $\Delta > 0$** (missed due to `6.9×` step-1 vs step-4 unaligned suffix interference; antithetic $\pi$-pair variance ratio $V_p/V = 0.3318 < 0.5$).
   - The remaining **`2 / 56` (`3.57%`)** rare $\Delta < 0$ scoring misses are rescued (`54/56 -> 56/56`, `0` regressions) on truth-free top-8 shortlists by the **Tweedie–Hyvärinen divergence correction $J_{\mathrm{corr}}(a) = J(a) + \frac{2v}{n}\operatorname{div} F(u)$**.
4. **Prospective Cross-Codec Screening & Structural Boundary**:
   - Two locked `ImageNet dev150` probes $(\Pi, \kappa)$ (`SHA256: 02150cf1...`) classify **`14 / 16` (`B1`)** and **`8 / 9` (`B2`)** fixed-tile conditions across `SwinJSCC`, `Standard ConvNeXt-JSCC`, `OddSymmetric ConvNeXt-JSCC` (rescued from `6.9%` to **`99.4%` at `4–10 dB`** via 2 sign pilots/block), and `SD1.5 VAE`, while exposing multi-block unaligned search coupling under `Stride` interleaving (`B3`, `100% -> 81%` at `G=4, k=32`).
5. **5-Seed Disjoint Blind Test & Strict Equal-Resource Pilot Pareto**:
   - Across **`3,000` fresh `4–10 dB` transmissions** on pixel-disjoint `COCO-120 + OpenImages-80` (`5` channel seeds), **`RevisitFlip2` (`53` scores + `12` Adam steps)** lowers `<45°` failure from `4.57%` to **`0.33%` (`[0.10%, 0.63%]`)**, reaches **`26.867 dB`** (`-0.086 dB` from `26.954 dB` Oracle CSI), and slashes within-image across-seed PSNR SD from `2.89` to **`0.39 dB`**.
   - At fixed **`4,096` complex symbols and `4,096.0` total energy (`|\Delta E| \le 1.82 \times 10^{-12}`)** with **`6-bit` log-quantized RMS headers (`\le 0.018\text{ dB}` loss vs Float32)**:
     - **`K = 0` (Zero pilots)**: `RevisitFlip2` reaches `89.67%` fine `<10°` (`25.22 dB`, `1.56 s` median batch-1 / `246 ms` batch-16);
     - **`K = 2` (`0.20%` punctured pilots)**: `PilotInit + 12-Step Cycle` (`536 ms`, `2.9×` faster than `K=0` blind; `81.7 ms` batch-16) boosts `<10°` fine recovery from `13.89%` (`PilotOnly ML`) to **`82.22%` (`+68.33 pp`, `+0.68 dB`)**;
     - **`K = 4` (`0.39%` punctured pilots)**: Achieves highest observed non-oracle mean PSNR (**`25.429 dB`**, `0.11%` fail, `91.00%` `<10°`), balancing puncture loss (`-0.039 dB`) against residual sync loss (`-0.041 dB`).

---

## Five-Part Main Paper Figures

![Figure 1](papers/codec_phase_reference/figures/paper_fig1_phenomenon_and_order.png)
![Figure 2](papers/codec_phase_reference/figures/paper_fig2_landscape_and_divergence.png)
![Figure 3](papers/codec_phase_reference/figures/paper_fig3_mechanism_and_symmetry.png)
![Figure 4](papers/codec_phase_reference/figures/paper_fig4_predictive_generalization.png)
![Figure 5](papers/codec_phase_reference/figures/paper_fig5_blindtest_and_equal_resource_pareto.png)

---

## Repository Layout

```text
.
├── README.md
├── src/tier12_common/                         # Offline loaders (COCO, Kodak24, ImageNet300), SwinJSCC, SD1.5 VAE, LPIPS, DINOv2
├── papers/codec_phase_reference/
│   ├── README.md                              # Detailed figure-by-figure breakdown & evaluation rubric
│   ├── common_protocol.py                     # Pixel-disjoint blind-test loaders & periodic TV / K_m witnesses
│   ├── plot_flagship_paper_figures.py         # Generates paper_fig1..paper_fig5.{pdf,png}
│   ├── figures/                               # Publication-ready vector PDF + 300-DPI PNG figures
│   ├── r2a_mechanism/                         # Round-2A: template, improper Gaussian, mean removal, F_+/hidden-sign, Hyvärinen J_corr
│   ├── r2b_generalization/                    # Round-2B: locked dev150 probes across 4 codecs (incl. OddSymmetric CNN) & B2/B3 sweeps
│   └── r3_pareto_and_blindtest/               # Round-3: 5-seed COCO+OpenImages blind test, equal-4096-symbol pilot Pareto & RMS audit
├── tracks/
│   ├── track3_copulapilot/                    # Initial discrete quarter-turn & cross-image mosaic baselines
│   └── track5_codecpilot_clincher/            # Continuous phase/gain/impulse experiments & phase_analysis/ diagnostic memo + probes
└── results/
    ├── phase_ref_r2a_mechanism.json
    ├── phase_ref_r2b_generalization.json
    ├── phase_ref_r3_pareto_and_blindtest.json
    ├── track3_copulapilot.json
    └── track5_codecpilot_clincher.json
```
