# Tier 1 × Tier 2 AI-Native Channel-Adaptive Semantic Communication Lab

Branch: `feat/tier12-ai-channel-lab-20261227` (clean standalone research branch on `daiqizai/var-comm`).

This repository systematically designs, implements, and empirically stress-tests **four novel Semantic Communication (SemCom) candidate directions + one Wave-2 clincher suite** strictly anchored at the intersection of **Tier 1 (AI / Generative Priors / Representation Geometry / Rate–Distortion–Perception)** and **Tier 2 (AI-Native Wireless Channel Adaptation)**—with **zero Tier-3 non-convex alternating optimization, SDR relaxation, or heavy PHY algebra**.

Every candidate direction was evaluated against ruthless cynical-reviewer baselines across **`COCO val2017`**, **`Kodak24`**, and **`ImageNet-Clean300`** (>180,000 scored image reconstructions total) with paired 3,000-resample bootstrap 95% confidence intervals.

---

## Executive Empirical Verdict

| Track | Direction | Venue Fit | Reviewer Falsification Verdict | Key Quantitative Evidence |
|---|---|---|---|---|
| **Track 1** | **`VecFlow-JSCC`**: Anisotropic Vector-Time Fading-Boundary Rectified Flow | `ICLR / NeurIPS / IEEE JSAC` | **PASSED (18/18 Wins)** | Beats Scalar Mean-Time Flow in **18/18** dataset×fading cells (`+0.58 dB` PSNR, `-0.020` LPIPS), beats Re-Noised Scalar Flow by **`+2.03 dB`** (`-0.130` LPIPS), beats Wiener by **`+1.46 dB`** (`+3.14 ~ +4.14 dB` under low-frequency fade), plus zero-retraining 2-call RDP knob $\eta \in [0,1]$. Deterministic path order (`FlowOrder`) shifts PSNR by `<0.03 dB` at NFE=16. |
| **Track 3 + 5** | **`Codec-as-Pilot`**: Zero-Training Differentiable Autoencoder Manifold Self-Synchronization & OOD Repair | `ICLR / NeurIPS / IEEE TWC` | **PASSED (Breakthrough Discovery)** | Zero-training $\min_\theta \|E(D(T_\theta(r))) - T_\theta(r)\|^2$ on frozen `SwinJSCC` achieves **`98.07%`** discrete block sync (`25.89 dB`), **`98.42%`** continuous phase-drift sync (**`25.82 dB`**, **`+6.45 dB`** over `CopulaPilot`, cutting $180^\circ$ flips from `31.8% -> 0.91%`), **`+13.79 dB`** under zero-pilot joint gain+phase fading, and **`+0.82 dB`** (`90.4%` impulse detection) under OOD impulsive noise. Reveals sharp **contractive (`SwinJSCC`) vs near-surjective (`SD1.5 VAE`)** manifold boundary condition. |
| **Track 2** | **`MomentMAC`**: Algebraic Difference-Moments & Spatial Sign-Graph Binding for Anonymous Collisions | Boundary / Negative Lesson | **FALSIFIED vs Scheduled `TDMA`** | Noiseless algebraic phase-retrieval + edge sign recovery holds to `5.2e-16`; beats unstructured PIT-MAC in AWGN PSNR (`+0.26 ~ +0.45 dB`) and halves `BindingGap`, **but loses `2.4 ~ 3.1 dB` in 24/24 cells to `Equal-Energy TDMA`**. |
| **Track 4** | **`AliasBit`**: Wyner-Ziv Confusion-Graph MaxCut Anti-Aliasing Bits for Hybrid Analog-Token SemCom | Boundary / Negative Lesson | **FALSIFIED vs Continuous Regression** | Conditional-risk identity holds to `5.4e-15` and beats `RandomHash` in VQ embedding MSE across all cells, **but loses `2.0 ~ 2.8 dB` RGB PSNR in 54/54 cells to `Pure Continuous Latent Regression`** at ultra-low CBR (`1/384`, `1/256`). |

---

## Repository Structure

```text
var-comm-tier12-lab/
├── README.md
├── .licenses/
│   └── literature_search_arxiv_LICENSE.txt
├── src/tier12_common/                 # Shared offline loaders (COCO, Kodak24, ImageNet300), SD1.5 VAE, VQVAE, SwinJSCC, LPIPS+DINOv2
├── tracks/
│   ├── track1_vecflow/                # VecFlow-JSCC + analytical & real-image noncommutativity study (report.md, reproduce.sh)
│   ├── track2_momentmac/              # MomentMAC algebraic & 237-pair visual collision benchmark (report.md)
│   ├── track3_copulapilot/            # CopulaPilot & Cycle self-manifold sync + cross-image shuffle control (report.md, reproduce32.sh)
│   ├── track4_aliasbit/               # AliasBit 4096x4096 confusion-graph MaxCut & 282-cell benchmark (report.md)
│   └── track5_codecpilot_clincher/    # Wave-2 differentiable Codec-as-Pilot continuous gain/phase, impulse noise & VecFlow cascade (report.md)
├── results/                           # Verified structured JSON metrics & 3,000-resample paired bootstrap 95% CIs
│   ├── track1_vecflow.json
│   ├── track2_momentmac.json
│   ├── track3_copulapilot.json
│   ├── track4_aliasbit.json
│   └── track5_codecpilot_clincher.json
├── scripts/
│   └── plot_tier12_flagship_figures.py
└── figures/
    ├── fig1_vecflow_fading_and_rdp.{pdf,png}
    ├── fig2_codecpilot_blind_sync_and_ood.{pdf,png}
    └── fig3_falsification_audit_mac_and_aliasbit.{pdf,png}
```

## Quick Figure & Metric Regeneration

```bash
PY="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
MPLCONFIGDIR="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/code/var-comm-tier12-lab/runtime/tmp" \
  "$PY" scripts/plot_tier12_flagship_figures.py
```

---

## Full Chinese Good-Story Research Plan & Visual Summary

- **Full Report (Chinese)**: [docs/REPORT_TIER12_GOOD_STORY_zh.md](docs/REPORT_TIER12_GOOD_STORY_zh.md)

### Figure 1 — `VecFlow-JSCC` (Anisotropic Vector-Time Fading-Boundary Rectified Flow)
![VecFlow-JSCC](figures/fig1_vecflow_fading_and_rdp.png)

### Figure 2 — `Codec-as-Pilot` (Zero-Training Autoencoder Manifold Synchronization & OOD Repair)
![Codec-as-Pilot](figures/fig2_codecpilot_blind_sync_and_ood.png)

### Figure 3 — No-Mercy Falsification Audit (`MomentMAC` vs `TDMA`, `AliasBit` vs Continuous Latent JSCC)
![Falsification Audit](figures/fig3_falsification_audit_mac_and_aliasbit.png)
