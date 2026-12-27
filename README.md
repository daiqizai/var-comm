# VecFlow-JSCC: Anisotropic Vector-Time Fading-Boundary Rectified Flow for Generative Semantic Communication

**Standalone Paper Branch**: `paper/vecflow-jscc` (Target Venue: *ICLR / NeurIPS / IEEE JSAC / IEEE TWC*)

This standalone branch isolates the analytical multi-time probability-flow study, image-domain Haar-subband fading experiments (`COCO val2017`, `Kodak24`, `ImageNet-Test150`), zero-retraining Rate–Distortion–Perception (RDP) interpolation decoder, audited JSON results, and figure generator for **`VecFlow-JSCC`**.

---

## Key Scientific Findings

1. **Direct Anisotropic Fading-Boundary Transport (`18 / 18` Dataset × Channel Wins)**:
   - Maps heterogeneous per-subband wireless SNRs $\gamma_g$ directly to vector boundary times $t_{g,0} = (1 + \sqrt{\gamma_g})^{-1}$ without artificial re-noising to the worst subband or scalar mean-time collapse.
   - Across `374` held-out test images and four Rayleigh fading averages (`-2, 2, 6, 10 dB`), simultaneous `VecFlow` (`NFE = 4`) outperforms equal-budget `ScalarFlow Direct (t_mean)` by **`+0.575 dB` (`[+0.510, +0.643]`)** in PSNR, **`-0.0200` (`[-0.0234, -0.0170]`)** in LPIPS-Alex, and **`+0.0160` (`[+0.0120, +0.0201]`)** in DINOv2 cosine similarity—winning **18 / 18** dataset × fading cells in both PSNR and LPIPS.
   - Outperforms `ScalarFlow Re-Noised (t_max)` by **`+2.028 dB` (`-0.130` LPIPS)** and `Linear MMSE Wiener` by **`+1.459 dB` (`-0.157` LPIPS)**, reaching **`+3.14 ~ +4.14 dB`** gain when the low-frequency `LL` subband experiences deep fade (`Profile-LowFreqFaded`).
2. **Multi-Time Continuity Equation & Path-Order Noncommutativity (`Part 1A` & `Part 1B`)**:
   - Proves that while any smooth vector-time schedule $t(s): [0,1] \to [0,1]^G$ transports the exact joint marginal law to machine precision ($\|C_{\mathrm{out}} - C\|_F \le 7.15 \times 10^{-13}$ in Gaussian oracle DOP853 integration; max KS $0.0046\text{–}0.0061$ on 16D semantic mixtures), deterministic ODE source-to-reconstruction coupling is path-dependent whenever cross-subband correlation $\rho \neq 0$.
   - On real `SD1.5 VAE` image latents, deterministic `CleanFirst` vs `NoisyFirst` path difference shrinks to **`-0.027 dB` (`[-0.035, -0.020]`)** at `NFE = 16`, confirming simultaneous vector integration is practically order-robust.
3. **Zero-Retraining Continuous Distortion–Perception Knob ($\eta \in [0, 1]$)**:
   - Reusing the first velocity evaluation $\hat{x}_1 = z - t_0 \odot v_\theta(z, t_0)$ alongside the 4-NFE flow endpoint $\hat{x}_4$ inside a single ODE solve yields $\hat{x}_\eta = (1-\eta)\hat{x}_1 + \eta\hat{x}_4$ before VAE decoding:
     - $\eta = 0.0$ (`NFE = 1`): Peak pixel fidelity (**`18.75 dB` PSNR**, `0.393` LPIPS);
     - $\eta = 0.5$: Peak semantic alignment (**`18.55 dB` PSNR**, `0.347` LPIPS, **`0.336` DINOv2**);
     - $\eta = 0.75$: Minimum perceptual distortion (**`18.30 dB` PSNR**, **`0.338` LPIPS**).

---

## Main Summary Figure

![VecFlow-JSCC Summary](figures/fig1_vecflow_fading_and_rdp.png)

---

## Repository Layout & Reproduction

```text
.
├── README.md
├── src/tier12_common/                 # Shared offline dataset loaders, SD1.5 VAE wrapper, LPIPS + DINOv2 evaluator
├── tracks/track1_vecflow/
│   ├── report.md                      # Full analytical & image-domain experimental report
│   ├── part1a_analytical.py           # Exact Gaussian & 16D mixture multi-time ODE noncommutativity study
│   ├── data_flow.py                   # Orthonormal 4-band Haar latent preparation
│   ├── train.py                       # Matched 3.78M-param ScalarFlow & VecFlow U-Net training
│   ├── run_track1_vecflow.py          # Paired Rayleigh & heterogeneous subband evaluation
│   ├── diagnostic.py                  # NFE-64 & stochastic-commit variance interaction controls
│   ├── summarize.py                   # 3,000-resample paired bootstrap CI aggregation
│   ├── verify.py                      # Automated round-trip & schema verification
│   └── reproduce.sh                   # End-to-end reproduction script
├── results/
│   └── track1_vecflow.json            # Complete audited metrics & paired bootstrap CIs
├── scripts/
│   └── plot_vecflow_figures.py        # Standalone vector PDF + 300-DPI PNG figure generator
└── figures/
    └── fig1_vecflow_fading_and_rdp.{pdf,png}
```

```bash
PY="/mnt/pfs/pfs-yc2F4O/modelTeam/code/liulu/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python"
MPLCONFIGDIR="/tmp" "$PY" scripts/plot_vecflow_figures.py
```
