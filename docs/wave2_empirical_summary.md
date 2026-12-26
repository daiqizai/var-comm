# Wave 2 empirical results

**The clearest result was fixed subband routing.** It improved both Wiener and unanchored four-step DDIM over raw channel assignment across all 12 settings. Local precision improved a weaker anchored sampler, yet lost to unanchored routed DDIM throughout. Spectral prefix training was useful under severe correlation and Rician fading, with a substantial balanced-channel cost. AdaRDP reacted to the noise source but missed its 5% LPIPS screen.

The audit covered **426 evaluation rows** including two exploratory follow-up sweeps. The largest absolute discrepancy from recomputing the reported statistics was 1.78 × 10⁻¹⁴. Scores come from [AdaRDP](../results/exp3_ada_rdp.json), [MIMO](../results/exp4_matryoshka_mimo.json) and [subband diffusion](../results/exp5_subband_mimo_diff.json). The main arrays retain the initial experiments. The additional sweeps are under `projected` and `consistent`. Intervals below are paired 95% image bootstrap intervals.

## 3. AdaRDP-JSCC

**The full gate reacted to CSI uncertainty, with small benefits at matched PSNR.** Neither sweep reached the 5% relative LPIPS reduction screen against the best deployable comparator on mixed fading. LPIPS is a full-reference perceptual error metric here. These experiments do not establish a distributional perception bound.

**Endpoint check.** The first four-step DDIM endpoint failed the calibration premise. On patches at or below 3 dB effective SINR, COCO calibration LPIPS rose from 0.551 to 0.581. We kept the entire run. An exploratory second run retained 35% of the DDIM latent residual from LMMSE before decoding, using the same channels and fidelity network and refitting all gates. Calibration LPIPS fell to 0.478 while weak-patch MSE rose from 0.0289 to 0.0397. Held-out ImageNet weak-patch LPIPS fell from 0.561 to 0.488 and clean-patch MSE at or above 10 dB rose from 0.00996 to 0.01098. This second setting was examined after observing the initial run, so it merits an independent replication.

**Second sweep on mixed fading.** The last column gives the paired reduction in LPIPS relative to the effective-SINR gate, so positive is better. All six curves bracketed these PSNR targets.

| Dataset | PSNR (dB) | Global | Image only | Channel only | Eff. SINR | Full | Oracle | Reduction [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ImageNet | 17.733 | .4081 | .4148 | .4132 | .4124 | .4085 | .3795 | .00385 [.00264, .00507] |
| Kodak | 19.100 | .4575 | .4577 | .4617 | .4575 | .4552 | .4248 | .00227 [−.00028, .00440] |
| COCO | 17.549 | .3920 | .3944 | .3963 | .3924 | .3888 | .3622 | .00358 [.00202, .00475] |

On ImageNet at LPIPS 0.42168, the full gate reached 17.900 dB, a 0.023 dB gain [0.009, 0.038] over effective-SINR fusion. At λ = 0.15, its DINOv2 cosine was 0.408 versus 0.409 for effective-SINR fusion. The full gate's LPIPS reduction versus global interpolation at matched PSNR was −0.00041 [−0.00275, 0.00220]. In the first sweep, full versus effective-SINR reductions were −0.00094 on ImageNet, +0.00065 on Kodak and −0.00433 on COCO.

**Iso-SINR.** At 3 dB and λ = 0.15, changing error variance from 0.001 to 0.30 increased the full gate's mean α by 0.564 [0.545, 0.582] on ImageNet and 0.642 [0.601, 0.684] on Kodak in the second run. The control fixes pilot phase and underlying Gaussian draws, choosing pilot magnitude to enforce |ĥ|² = γ(N₀ + σ²). Thermal N₀ = 0.999/γ − 0.001 and CSI-dominated N₀ = 0.003. These conditional draws do not have the unconditional Rayleigh magnitude law. Pilot magnitude, noise and error variance change together. This identifies sensitivity beyond effective SINR without isolating any one input. Some conditions are outside calibration support.

**Protocol.** A 4×4 latent patch carries 32 complex symbols. Mixed blocks independently sample SNR in [1,20] dB and CSI NMSE in [−25,−4] dB. The fidelity endpoint is an MSE-trained residual CNN after latent LMMSE and VAE decoding, an approximation to the conditional mean. COCO training supplied 240 calibration images with separate channel draws for fidelity fitting and gate training. All four gates have 3,506 parameters with masked inputs. They optimize a local loss interpolated over 21 α values. The patch oracle minimizes this separable grid surrogate with ground truth. Spatial LPIPS features cross patch boundaries, so this is not a guaranteed bound on final image LPIPS.

For each resample, piecewise-linear matching uses the midpoint of overlapping nondominated ranges of the five deployable interpolation policies, admitting the same two endpoints. If ranges do not overlap, the tightest feasible budget is used and nonbinding rows are flagged. In each sweep 19/21 settings had binding PSNR targets across the five policies. The JSON contains both matching directions, α, DINOv2 and the paired iso-SINR contrasts.

## 4. Matryoshka-MIMO-JSCC

**Spectral training helped on correlated and Rician channels. The cost on balanced channels is material.** Mean PSNR in dB below gives each dataset and SNR equal weight.

| Channel | Standard | Random subset | Agnostic prefix | Spectral prefix | Spectral shuffle cost |
|---|---:|---:|---:|---:|---:|
| Balanced | 23.59 | 22.84 | 23.49 | 22.88 | 0.00 |
| Normalized near rank 2 | 23.26 | 22.79 | 23.14 | 23.28 | 3.87 |
| Normalized near rank 1 | 20.98 | 22.13 | 22.30 | 22.64 | 5.74 |
| Fixed strongest mode, near rank 1 | 20.50 | 21.49 | 21.73 | 21.88 | 5.35 |
| Rayleigh | 23.90 | 22.99 | 23.30 | 23.34 | 1.59 |
| Kronecker ρ = 0.70 | 23.45 | 22.70 | 22.89 | 23.28 | 2.81 |
| Kronecker ρ = 0.92 | 22.17 | 22.12 | 22.30 | 22.86 | 4.45 |
| Rician K = 10 dB | 23.04 | 22.51 | 22.64 | 23.26 | 3.51 |
| Keyhole | 20.49 | 22.18 | 22.37 | 22.31 | 5.87 |

On ImageNet at 12 dB, ρ = 0.92, spectral prefix gained 0.945 dB [0.874, 1.015] over dropout and 0.775 dB [0.708, 0.837] over agnostic prefix. It beat agnostic prefix with positive paired intervals in 8/9 cells at ρ = 0.92 and 9/9 Rician cells. On keyhole the average advantage over agnostic prefix reversed to −0.063 dB [−0.092, −0.036].

**Original screen.** Relative to dropout, normalized near rank 1 gained 0.510 dB [0.475, 0.547] on average and balanced channels gained 0.041 dB. This narrowly meets the 0.5 dB and 0.2 dB criteria on pooled means, but only 3/9 normalized near-rank-1 cells cleared 0.5 dB with a positive interval. With the strongest gain fixed, the average advantage fell to 0.387 dB [0.358, 0.417]. Against standard MIMO the balanced loss was 0.708 dB. Waterfilling improved spectral prefix by 0.182 dB at normalized near rank 1 and 0.618 dB at fixed near rank 1.

**Causality.** We permuted gains per image while retaining packet identity, noise and true reliability. The standard learned codec also lost 5.08 dB when shuffled at normalized near rank 1. The order effect alone cannot establish that the mechanism is unique to prefix training. Training spectral exponents also changes the training channel distribution. A concentration-matched random-dropout control would isolate this factor.

All four models had 304,544 parameters, the same initialization, 4,000 COCO training images, 2,500 steps, batch 24, one encoder and four decoder passes per sample. Standard used four noise draws on the full channel. Dropout used a random permutation of the four prefix masks. Agnostic prefix used unit gains. Spectral prefix raised Rayleigh singular values to powers sampled from [0.35, 4.5] and normalized total squared gain to four. Each prefix had equal loss weight. Stream powers sum to four. Physical channels use H/2, retaining realization-to-realization gain. Training at 120² gives exact 1/12 CBR. At 256², deterministic puncturing leaves 4 × 1,365 symbols, or 0.08331 per pixel.

## 5. SubbandPrecision-MIMO-Diff

**Advance the routing hypothesis. Drop the claim that local precision is the best receiver.** A fixed Haar × channel-PCA transform calibrated on 240 COCO images sorted 16 coefficients into four bands with 60.3%, 20.4%, 12.4% and 6.9% of calibration energy. It required no online mapping bits. All methods used the same energy budget and SVD gains. Routing changed per-mode energy as well as basis and coefficient order. The comparison does not isolate those components.

| Receiver | PSNR (dB) ↑ | LPIPS ↓ | DINOv2 ↑ |
|---|---:|---:|---:|
| Raw Wiener | 16.23 | .569 | .206 |
| Routed Wiener | **19.28** | .489 | .321 |
| Raw unanchored DDIM | 16.75 | .468 | .432 |
| Routed unanchored DDIM | 18.22 | **.386** | **.530** |
| Isotropic DDIM after Wiener shrinkage | 17.43 | .484 | .419 |
| Raw channel precision | 14.08 | .609 | .336 |
| Routed channel precision | 15.84 | .571 | .422 |
| Routed local precision | 15.88 | .542 | .435 |
| Routed permuted precision | 16.10 | .554 | .441 |

Means give equal weight to both datasets, both channels and 0, 6 and 12 dB. The table and figure use the second sweep, which recomputes the deterministic DDIM noise direction after each projection and adds routed unanchored and isotropic controls. In the first sweep, keeping the original noise direction produced LPIPS .733 for raw channel precision, .724 for routed channel precision, .707 for routed local precision and .719 for permuted precision.

- Routing gained **3.057 dB** and reduced LPIPS by **.0800** with Wiener. With unanchored DDIM it gained **1.471 dB** and reduced LPIPS by **.0820**. Paired intervals favored routing for PSNR, LPIPS and DINOv2 in all 12 cells for both comparisons. At 6 dB, ρ = 0.85 on ImageNet, Wiener LPIPS fell from .6070 to .4902, a reduction of .1168 [.0988, .1352].
- The revised local update beat routed channel-only LPIPS with positive improvement intervals in 12/12 cells and beat spatially permuted precision in 11/12. It lost on LPIPS to routed unanchored DDIM in 12/12. Permutation also had better average PSNR and DINOv2 than the local update.
- Routed unanchored DDIM had the lowest LPIPS in all six Kodak cells and two ImageNet cells. On ImageNet the isotropic baseline won two Rayleigh cells and routed Wiener won two correlated cells. The visual plate uses the first Kodak crop at correlated 6 dB. Fine details synthesized by DDIM can differ from the reference.

The frozen SD1.5 UNet used an empty prompt and a single noise-matched time per image, with four deterministic updates on the local scheduler's alpha grid. For the normalized-input methods, each mode first used α = 1/(1 + v) with per-real-coordinate equalized variance v. The UNet received the time nearest their mean α. The isotropic control instead applied one reliability to the Wiener output. The channel-only update used τ² = (1 − αₜ)/αₜ. Local precision multiplied it by a clipped relative 3×3 coefficient second moment. This is a variance proxy, with a within-band spatial permutation control. These comparisons do not implement a trained DM-MIMO sampler, prove Bayesian optimality, or establish publication novelty.

## Scope and reproducibility

- **Data.** ImageNet uses only the last 150 of Clean300. COCO validation uses 120 images. Kodak uses all 24 lossless center crops, 512² for diffusion and 256² for the learned MIMO codec. ImageNet and COCO are 256². The VAE uses scaled posterior means, packs two real coordinates per complex symbol, and sends 1/32 complex symbols per pixel. Receiver scale is estimated on COCO training data, with no per-image gain metadata.
- **Uncertainty.** Each cell uses one paired draw per image. Each interval uses 2,000 paired bootstrap resamples. The MIMO macro intervals resample images within each dataset after averaging the three SNRs for each image. All methods share images and channel draws. These pointwise intervals omit training-seed variation and multiplicity adjustments. A favorable cell or a secondary control is exploratory.
- **Audit.** [The verifier](../experiments/verify_wave2.py) checks the full grids, finite scores, mean and difference intervals, repeated comparisons, iso-SINR contrasts, interpolated budgets, order and routing effects. It independently sorts Pareto points and directly resamples the cached image scores. Count-based evaluation uses integer multiplicities before division to preserve exact ties. Gate parameters and codec training configurations are single-seed results.
- **Execution.** [The offline driver](../experiments/run_wave2.sh) runs training, both restoration variants, comparisons, audit and figures on GPU 2. The largest recorded PyTorch reservation was 10.97 GB. The revised diffusion run resumed interrupted batches from completed cells. The verifier checks the reused controls for equality. Weights and per-image caches stay in the ignored results directories.

[Wave 1 figure](../figures/fig1_wave1_falsification_laws.pdf) · [AdaRDP figure](../figures/fig2_exp3_adardp_pareto_and_isosinr.pdf) · [MIMO figure](../figures/fig3_exp4_matryoshka_mimo_collapse.pdf) · [Subband figure and visual comparison](../figures/fig4_exp5_subband_mimo_diff_and_visuals.pdf)
