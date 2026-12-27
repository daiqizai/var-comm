# Tier 1 × Tier 2 AI-Native Channel-Adaptive Semantic Communication Lab

Branch: `feat/tier12-ai-channel-lab-20261227` (clean standalone research branch on `daiqizai/var-comm`).

This repository systematically designs, implements, and empirically stress-tests **AI-native Semantic Communication (SemCom)** directions strictly anchored at the intersection of **Tier 1 (AI / Generative Priors / Representation Geometry & Symmetry / Rate–Distortion–Perception)** and **Tier 2 (AI-Native Wireless Channel Adaptation)**—with **zero Tier-3 non-convex alternating optimization, SDR relaxation, or heavy PHY algebra**.

---

## Flagship Paper Deep-Dive (Completed Round 1 → Round 3 Campaign)

- **[`papers/codec_phase_reference/`](papers/codec_phase_reference/README.md)** — ***When Can a Frozen Neural Codec Serve as a Phase Reference? Ambiguity and Precision in Blind Deep JSCC Synchronization***
  - Initiated from the [`tracks/track5_codecpilot_clincher/phase_analysis/`](tracks/track5_codecpilot_clincher/phase_analysis/README.md) research memo and completed across **fourfrozen codecs**, **pixel-SHA256-disjoint 5-seed `COCO + OpenImages` blind tests (`3,300` fresh transmissions)**, and **strict equal-`4,096`-symbol / equal-`4,096.0`-energy punctured-pilot & quantized-RMS Pareto benchmarks (`>62,000` additional receiver-frame evaluations)**:
    1. **Mechanism (`r2a_mechanism/`)**: Falsifies hidden pilot templates by **`28×–57×`** (`0.036%–0.073%` vs `2.07%` Fisher lower bound; `99.64%` `<45°` sync unchanged after protocol-consistent mean removal). Proves **2nd-order non-circularity recovers the local axis (`85.5%–88.9%` `<10° mod π`) with `49.6%` random sign**, whereas **nonlinear codec asymmetry recovers `100.0%` physical sign** (collapsing to `49.8% / 49.4%` under symmetrized $F_+$ or hidden Rademacher signs). Rescues `2 / 2` rare $\Delta < 0$ scoring misses via **Hyvärinen divergence correction $J_{\mathrm{corr}}$**.
    2. **Cross-Codec Prediction & Boundary (`r2b_generalization/`)**: Locked `ImageNet dev150` probes $(\Pi, \kappa)$ (`SHA256: 02150cf1...`) accurately classify **`14/16` (`B1`)** and **`8/9` (`B2`)** fixed-tile conditions across `SwinJSCC`, `Standard ConvNeXt-JSCC`, `OddSymmetric ConvNeXt-JSCC` (`2,400/2,400` exact score ties, `6.9%` blind $\to$ `99.4%` at `4–10 dB` with 2 sign pilots/block), and `SD1.5 VAE`, while exposing the exact multi-block unaligned search-coupling boundary under `Stride` interleaving (`B3`).
    3. **5-Seed Blind Test & Equal-Resource Pilot Pareto (`r3_pareto_and_blindtest/`)**: On `3,000` fresh `4–10 dB` transmissions, `RevisitFlip2` lowers `<45°` failure from **`4.57%` to `0.33%` (`[0.10%, 0.63%]`)**, reaches **`26.867 dB`** (`-0.086 dB` from `26.954 dB` Oracle), and cuts cross-seed within-image PSNR SD `2.89 -> 0.39 dB` (while showing same-cost `BottomFirst` alone is inconclusive at `-0.97 pp [-2.00, +0.10]`). Under strict equal `4,096` symbols & energy, **`K = 2..4` `PilotInit + 12-Step Cycle` + `6-bit Log-RMS`** (`<= 0.018 dB` vs Float32) boosts `K=2` `<10°` precision from `13.9%` (`Pilot ML`) to `82.2%` (`91.0%` and peak `25.43 dB` PSNR at `K=4`) at **`2.9×` lower latency (`536 ms`)** than zero-pilot blind search (`1,555 ms`).

![Paper Figure 1](papers/codec_phase_reference/figures/paper_fig1_phenomenon_and_order.png)
![Paper Figure 3](papers/codec_phase_reference/figures/paper_fig3_mechanism_and_symmetry.png)
![Paper Figure 5](papers/codec_phase_reference/figures/paper_fig5_blindtest_and_equal_resource_pareto.png)

---

## Broad 5-Track Exploration Verdict (>250,000 Total Evaluated Reconstructions)

| Track | Direction | Venue Fit | Reviewer Falsification Verdict | Key Quantitative Evidence |
|---|---|---|---|---|
| **Flagship Paper** | **`Codec-as-Pilot` (`papers/codec_phase_reference/`)**: Ambiguity, Precision & Equal-Resource Pareto in Blind Deep JSCC Sync | `IEEE JSAC / IEEE TWC / NeurIPS / ICLR` | **CLINCHED (3 Rounds Complete)** | Separates 2nd-order $\bmod\ \pi$ axis precision (`85.5%`) from nonlinear polarity (`100%`), prospectively screens 4 codecs (`14/16` B1), achieves **`0.33%` `[0.10%, 0.63%]`** blind failure (`-0.086 dB` vs Oracle) on 3,000 fresh 5-seed frames, and maps the exact equal-4,096-symbol `K = 0..16` pilot & `6-bit` RMS Pareto frontier. |
| **Track 1** | **`VecFlow-JSCC`**: Anisotropic Vector-Time Fading-Boundary Rectified Flow | `ICLR / NeurIPS / IEEE JSAC` | **PASSED (18/18 Wins)** | Beats Scalar Mean-Time Flow in **18/18** dataset×fading cells (`+0.58 dB` PSNR, `-0.020` LPIPS), beats Re-Noised Scalar Flow by **`+2.03 dB`** (`-0.130` LPIPS), beats Wiener by **`+1.46 dB`** (`+3.14 ~ +4.14 dB` under low-frequency fade), plus zero-retraining 2-call RDP knob $\eta \in [0,1]$. |
| **Track 2** | **`MomentMAC`**: Algebraic Difference-Moments & Spatial Sign-Graph Binding for Anonymous Collisions | Boundary / Negative Lesson | **FALSIFIED vs Scheduled `TDMA`** | Noiseless algebraic phase-retrieval + edge sign recovery holds to `5.2e-16` and halves `BindingGap` vs PIT-MAC, **but loses `2.4 ~ 3.1 dB` in 24/24 cells to `Equal-Energy TDMA`**. |
| **Track 4** | **`AliasBit`**: Wyner-Ziv Confusion-Graph MaxCut Anti-Aliasing Bits for Hybrid Analog-Token SemCom | Boundary / Negative Lesson | **FALSIFIED vs Continuous Regression** | Conditional-risk identity holds to `5.4e-15` and beats `RandomHash` on VQ MSE, **but loses `2.0 ~ 2.8 dB` RGB PSNR in 54/54 cells to `Pure Continuous Latent Regression`** at ultra-low CBR (`1/384`, `1/256`). |

---

## Repository Structure

```text
var-comm-tier12-lab/
├── README.md
├── .licenses/
│   └── literature_search_arxiv_LICENSE.txt
├── src/tier12_common/                 # Shared offline loaders, SD1.5 VAE, VQVAE, SwinJSCC, LPIPS+DINOv2
├── papers/
│   └── codec_phase_reference/         # Complete Flagship Paper Suite (Round 2A, Round 2B, Round 3 + 5 Main Figures)
│       ├── README.md
│       ├── common_protocol.py
│       ├── plot_flagship_paper_figures.py
│       ├── figures/                   # paper_fig1..paper_fig5.{pdf,png}
│       ├── r2a_mechanism/             # Mechanism attribution, Gaussian/template fits, F_+/hidden-sign, Hyvärinen J_corr
│       ├── r2b_generalization/        # Locked dev150 probes across 4 codecs (incl. OddSymmetric CNN) & B2/B3 sweeps
│       └── r3_pareto_and_blindtest/   # 5-seed COCO+OpenImages blind test, equal-4096-symbol pilot Pareto & RMS audit
├── tracks/
│   ├── track1_vecflow/                # VecFlow-JSCC + analytical & real-image noncommutativity study
│   ├── track2_momentmac/              # MomentMAC algebraic & 237-pair visual collision benchmark
│   ├── track3_copulapilot/            # CopulaPilot & discrete self-manifold sync + cross-image shuffle control
│   ├── track4_aliasbit/               # AliasBit 4096x4096 confusion-graph MaxCut & 282-cell benchmark
│   └── track5_codecpilot_clincher/    # Wave-2 continuous gain/phase, impulse noise, VecFlow cascade & phase_analysis/
├── results/                           # Audited JSON records & paired bootstrap 95% CIs
│   ├── phase_ref_r2a_mechanism.json
│   ├── phase_ref_r2b_generalization.json
│   ├── phase_ref_r3_pareto_and_blindtest.json
│   ├── track1_vecflow.json
│   ├── track2_momentmac.json
│   ├── track3_copulapilot.json
│   ├── track4_aliasbit.json
│   └── track5_codecpilot_clincher.json
├── docs/
│   └── REPORT_TIER12_GOOD_STORY_zh.md
├── scripts/
│   └── plot_tier12_flagship_figures.py
└── figures/
    ├── fig1_vecflow_fading_and_rdp.{pdf,png}
    ├── fig2_codecpilot_blind_sync_and_ood.{pdf,png}
    └── fig3_falsification_audit_mac_and_aliasbit.{pdf,png}
```
