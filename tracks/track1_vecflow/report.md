# VecFlow-JSCC under four-band fading

**Main result.** Averaged over four Rayleigh SNRs, simultaneous VecFlow at four evaluations changed PSNR by +0.575 [+0.510, +0.643] dB, LPIPS by -0.0200 [-0.0234, -0.0170] and DINO cosine by +0.0160 [+0.0120, +0.0201] versus direct scalar mean-time decoding at the same cost. Across all 18 dataset and channel combinations, VecFlow had the better point estimate in 18 for PSNR, 18 for LPIPS and 17 for DINO.

**Decoder choice.** Across Rayleigh conditions, the one-step estimate gave 18.75 dB and LPIPS 0.3927. Interpolating halfway toward the four-evaluation solution gave 18.55 dB and LPIPS 0.3473. The latter can reuse the first velocity from the same solver.

**Order.** The oracle experiment separates matching a distribution from reconstructing a particular source. Deterministic probability flows preserve the target distribution but can give different reconstruction errors. Exact posterior draws in either order agree in law. An order effect arises when the second stage uses a different decoder or the posterior is approximated. The image results quantify the latter case.

## 1A · What changes with order?

For each block, $y=x+\gamma^{-1/2}\epsilon$, $t_0=(1+\sqrt{\gamma})^{-1}$, and $z=(1-t_0)y$. The oracle field is $v_g=E[\epsilon_g-x_g\mid z,t]$. Differentiating the interpolant against a smooth test function gives $\partial_{t_g}p=-\nabla_g\cdot(pv_g)$. Along any smooth path the chain rule therefore yields the joint continuity equation for $dz_g=v_g\,dt_g$. This fixes the transported marginal. It leaves room for different couplings with the source. An invertible ODE retains the information in the boundary observation, while the terminal output itself need not minimize squared error.

**Gaussian oracle.** Each of eight independent coordinate pairs has unit variance and correlation ρ. Let $T=\mathrm{diag}(t)$, $A=I-T$, and $C$ be the pair covariance. Then $V=ACA+T^2$ and $v=(T-CA)V^{-1}z$. We integrated the 2 × 2 fundamental matrix in float64 with DOP853 and computed MSE and covariance analytically from the resulting linear map. The table gives per-coordinate reconstruction MSE. Maximum terminal $\|C_{out}-C\|_F$ across all cases was 7.15e-13. JSON also gives accuracy for the sign of the sum, a binary diagnostic since this source has no class label.

| dB | ρ | Clean | Linear | Noisy | Seq C | Seq N | Both | Hybrid C | Hybrid N |
|---|---|---|---|---|---|---|---|---|---|
| (6, -6) | 0.0 | 0.65794 | 0.65794 | 0.65794 | 0.65794 | 0.65794 | 1.00000 | 0.75270 | 0.90524 |
| (6, -6) | 0.5 | 0.57044 | 0.57317 | 0.57660 | 0.56984 | 0.57769 | 0.86492 | 0.67519 | 0.77276 |
| (6, -6) | 0.85 | 0.36336 | 0.37265 | 0.38976 | 0.36195 | 0.39570 | 0.57615 | 0.49847 | 0.49459 |
| (12, -6) | 0.0 | 0.58207 | 0.58207 | 0.58207 | 0.58207 | 0.58207 | 0.85859 | 0.61129 | 0.82937 |
| (12, -6) | 0.5 | 0.48547 | 0.48643 | 0.48751 | 0.48525 | 0.48784 | 0.70074 | 0.51804 | 0.67176 |
| (12, -6) | 0.85 | 0.25219 | 0.25563 | 0.26112 | 0.25161 | 0.26300 | 0.35528 | 0.29498 | 0.32740 |

Clean and Noisy use powers (4, ½) and (½, 4) in $t_g=t_{g,0}(1-s)^{a_g}$. Linear uses (1, 1). A shared reparameterization removes the square-root endpoint singularity. Sequential paths move one coordinate to zero at a time. C and N denote the cleaner and noisier block going first. With ρ = 0 the ODEs agree. Correlation makes the paired maps and risks order-sensitive even at oracle precision.

**Stochastic controls.** The “Both” decoder samples the first block from its exact posterior given all observations, then the second from its conditional posterior given those observations and the sampled first block. Either factorization gives $p(x_1,x_2\mid z)$ by the chain rule. With independent channel noise the first observation is redundant given the committed clean block. Shared random numbers indexed by block can still give different individual draws. Hybrid samples the first block in exactly the same way, then uses the conditional probability flow on the second. This is conditional Gaussian rescaling or, for a mixture, conditional CDF transport in the class direction. Hybrid preserves the unconditional prior but can change reconstruction risk with order, even at ρ = 0 because the two blocks receive different estimators. The favored order can reverse, as at ρ = 0.85 and (6, −6).

**Semantic mixture.** The shared sign $c$ is equiprobable. Each 8D block is $0.4c\mathbf{1}+0.8\xi_g$ with independent standard normal coordinates. We used 65,536 paired draws (seed 39801). Write $q_g=0.8^2(1-t_g)^2+t_g^2$, $w_g=\sum_i z_{gi}/\sqrt{8q_g}$ and $\lambda_g=0.4\sqrt{8}(1-t_g)/\sqrt{q_g}$. The conditional mode mean is $\tanh(\lambda^\top w)$. Whitened orthogonal coordinates are constant and $dw_g=\tanh(\lambda^\top w)\,d\lambda_g$. RK4 used 128 steps per segment. Doubling steps on 2,048 draws changed any coordinate by at most 1.16e-07. Sampling uses exact conditional mixture weights and within-class Gaussian posteriors.

| Decoder | 6/−6 MSE | Acc. | Max KS | 12/−6 MSE | Acc. | Max KS |
|---|---|---|---|---|---|---|
| CleanFirst | 0.51898 | 90.00% | 0.00608 | 0.44617 | 91.90% | 0.00596 |
| Linear | 0.51964 | 89.75% | 0.00594 | 0.44640 | 91.87% | 0.00602 |
| NoisyFirst | 0.52034 | 89.52% | 0.00609 | 0.44660 | 91.76% | 0.00597 |
| CleanSequential | 0.51880 | 90.06% | 0.00609 | 0.44610 | 91.91% | 0.00592 |
| NoisySequential | 0.52056 | 89.47% | 0.00600 | 0.44665 | 91.74% | 0.00594 |
| SampleBothClean | 0.76799 | 86.67% | 0.00541 | 0.63463 | 89.73% | 0.00549 |
| SampleThenFlowClean | 0.60702 | 88.14% | 0.00505 | 0.47537 | 91.36% | 0.00504 |
| SampleBothNoisy | 0.76769 | 86.68% | 0.00455 | 0.63413 | 89.80% | 0.00542 |
| SampleThenFlowNoisy | 0.68301 | 87.17% | 0.00485 | 0.60585 | 89.92% | 0.00551 |

Accuracy uses the sign of the reconstructed coordinate sum against the generating class. Max KS compares empirical projections with their known population CDF over 16 directions, including both block means and the global mean. Across decoded outputs it ranges from 0.00455 to 0.00609, versus 0.00507 on the original sample. This finite diagnostic complements the continuity argument. For (6, −6), clean-minus-noisy MSE was −0.00136 (paired SE 0.00004) on power paths, +0.00030 (0.00038) with both blocks sampled and −0.07599 (0.00123) for the hybrid. The hybrid comparison changes which block receives the stochastic estimator, so it cannot isolate a pure sampling-order effect.

## 1B · Image experiment

**Source and channel.** We reused the frozen SD1.5 VAE posterior-mean cache from 4,000 COCO train2017 crops (seed 42, offset 0) and 374 held-out images at 256 × 256. The split order was COCO val2017 (200, seed 101), Kodak24 (24), then ImageNet300 test (150). All reference pixels matched a fresh loader pass. Four 16-image VAE spot checks agreed within 9.54e-07. After standardizing the four latent channels, a separable orthonormal Haar transform yields LL, LH, HL and HH at 16 × 16 per channel. Each band has training variance one. Both sets of training moments are stored in the JSON. The maximum absolute full round-trip error was 9.54e-07. Transmission uses 4,096 real channel symbols per image, or 1/16 per spatial pixel, with average training power normalization and known receiver SNR.

Rayleigh gains are independent Exp(1) powers per band and image, scaled by the linear average SNR. Fixed profiles use (12, 4, 0, −6) and (−6, 0, 4, 12) dB in Haar order. The CPU generator seed is 820000 plus global image index. Noise and gains are paired across methods and reused across operating points. All vector methods start at the physical boundary with zero added input noise. Wiener assumes independent unit-variance symbols. The direct scalar baseline uses the arithmetic mean of the four times. The re-noised baseline uses $k_g=(1-t_{max})/(1-t_g)$ and adds independent Gaussian noise with variance $t_{max}^2-k_g^2t_g^2$ to $k_g z_g$.

**Training.** Both residual U-Nets have 3,777,424 parameters, seven adaptive LayerNorm blocks at widths 128 and 192, and Fourier time features. They share initialization seed 27182, sampling with replacement, 4,000 updates of 64 samples, velocity MSE, bf16 autocast, AdamW (β = 0.9, 0.99, decay 0.01), gradient norm cap 1, 120-step warmup and cosine decay from 0.0003 to 0.00003. We evaluate the 0.99 EMA. ScalarFlow repeats one uniform time. VecFlow draws four independent uniform times with probability 0.75 and repeats a scalar otherwise. Training took 40.4 and 52.6 seconds respectively on the shared A800. Peak PyTorch evaluation reservation was 6.65 GiB.

**Solvers and costs.** Explicit midpoint takes two network evaluations (NFE) per interval. Both NFE 4 and four full steps (NFE 8) are shown for scalar baselines. Deterministic paths use midpoint on straight chords between equally spaced schedule knots. CleanFirst assigns powers (4, 2, 1, ½) in increasing order of boundary time. NoisyFirst reverses the ranking. Finite-step path differences include discretization error. The one-step estimate $z-tv_\theta$ targets the conditional mean in latent space. The label MMSE is approximate for a learned model.

**Stochastic commits.** At each stage all remaining channel observations stay visible. We replace the active band by its one-step mean plus isotropic Gaussian innovation and set its time to zero. Per-band innovation variance is the empirical prediction residual second moment at that vector time on 16 fixed training images with synthetic noise (seed 89128), using true clean histories during calibration. Innovations are shared by physical band across orders. This costs four online model calls plus 64 calibration examples per image and order in this implementation. It approximates the posterior and ignores spatial covariance. Committed samples can differ from calibration histories.

**Uncertainty.** Means are over images. Rayleigh averages weight the four SNR points equally within each image before pooling. Intervals are percentile 95% paired image bootstraps (3,000 resamples, seed 42), without multiplicity adjustment. They condition on one training seed and one channel draw per image. Small Kodak estimates are particularly uncertain. Higher is better for PSNR, SSIM, MS-SSIM and DINOv2 cosine. Lower is better for LPIPS-Alex and MSE.

## Image results

### Rayleigh fading across 374 test images

| Method | NFE | PSNR | SSIM | MS-SSIM | LPIPS | DINO | Latent MSE |
|---|---|---|---|---|---|---|---|
| Wiener | 0 | 16.5027 | 0.3856 | 0.5423 | 0.4951 | 0.2154 | 0.4316 |
| Scalar ReNoise tmax | 4 | 15.9337 | 0.3874 | 0.5058 | 0.4680 | 0.1653 | 0.6757 |
| Scalar Direct tmean | 4 | 17.3870 | 0.4398 | 0.6185 | 0.3583 | 0.3012 | 0.4474 |
| Scalar ReNoise tmax (4 steps) | 8 | 15.6974 | 0.3743 | 0.4956 | 0.4643 | 0.1629 | 0.7204 |
| Scalar Direct tmean (4 steps) | 8 | 17.3012 | 0.4354 | 0.6142 | 0.3610 | 0.2994 | 0.4583 |
| MMSE 1Step | 1 | 18.7503 | 0.4937 | 0.6552 | 0.3927 | 0.3342 | 0.3234 |
| Simultaneous 2 | 2 | 18.2106 | 0.4731 | 0.6509 | 0.3390 | 0.3226 | 0.3735 |
| Simultaneous 4 | 4 | 17.9616 | 0.4620 | 0.6423 | 0.3383 | 0.3172 | 0.4003 |
| Simultaneous 16 | 16 | 17.8312 | 0.4557 | 0.6362 | 0.3409 | 0.3137 | 0.4143 |
| CleanFirst 4 | 4 | 17.9943 | 0.4634 | 0.6431 | 0.3399 | 0.3157 | 0.3959 |
| CleanFirst 16 | 16 | 17.8164 | 0.4544 | 0.6345 | 0.3434 | 0.3109 | 0.4150 |
| NoisyFirst 4 | 4 | 18.0898 | 0.4673 | 0.6465 | 0.3380 | 0.3196 | 0.3852 |
| NoisyFirst 16 | 16 | 17.8438 | 0.4560 | 0.6362 | 0.3415 | 0.3139 | 0.4118 |
| StochasticCommit CleanFirst | 4 | 16.1004 | 0.3477 | 0.4898 | 0.4704 | 0.1620 | 0.6406 |
| StochasticCommit NoisyFirst | 4 | 16.1129 | 0.3476 | 0.4902 | 0.4700 | 0.1627 | 0.6378 |
| RDP Knob eta0.5 | 4 | 18.5537 | 0.4854 | 0.6610 | 0.3473 | 0.3355 | 0.3419 |
| RDP Knob eta0.75 | 4 | 18.3048 | 0.4755 | 0.6545 | 0.3379 | 0.3269 | 0.3661 |

Here NFE counts model calls on the received sample. Calibration overhead for stochastic methods is additional. The following paired differences use simultaneous VecFlow NFE 4 minus the named comparator.

| Comparator | ΔPSNR (dB) | ΔLPIPS | ΔDINO |
|---|---|---|---|
| Wiener | +1.459 [+1.321, +1.595] | -0.1569 [-0.1644, -0.1494] | +0.1018 [+0.0943, +0.1093] |
| Scalar ReNoise tmax | +2.028 [+1.863, +2.197] | -0.1297 [-0.1387, -0.1209] | +0.1519 [+0.1410, +0.1631] |
| Scalar Direct tmean | +0.575 [+0.510, +0.643] | -0.0200 [-0.0234, -0.0170] | +0.0160 [+0.0120, +0.0201] |
| MMSE 1Step | -0.789 [-0.832, -0.748] | -0.0545 [-0.0589, -0.0500] | -0.0170 [-0.0242, -0.0102] |
| Simultaneous 2 | -0.249 [-0.264, -0.234] | -0.0008 [-0.0019, +0.0004] | -0.0054 [-0.0073, -0.0036] |
| Simultaneous 16 | +0.130 [+0.122, +0.139] | -0.0027 [-0.0032, -0.0021] | +0.0035 [+0.0027, +0.0042] |

Direct mean-time decoding is the stronger scalar baseline here. Re-noising discards information from cleaner bands. More evaluations give no monotone improvement. Two evaluations increase Rayleigh PSNR by 0.249 dB over four. The LPIPS difference between those solvers has an interval spanning zero. Increasing to 16 moves latent power closer to the training average of one, while PSNR and DINO agreement decline.

### Heterogeneity by dataset and channel

The four absolute columns are PSNR in dB. Direct is scalar mean-time NFE 4, One is the vector one-step estimate and Sim 4 is simultaneous VecFlow NFE 4. Differences use Sim 4 minus Direct. LF Clean and LF Faded refer to the controlled profiles.

| Profile | Test set | Wiener | Direct | One | Sim 4 | ΔLPIPS | ΔDINO |
|---|---|---|---|---|---|---|---|
| -2 dB | COCO-val200 | 13.93 | 15.10 | 16.59 | 15.68 | -0.017 [-0.023, -0.013] | +0.006 [+0.000, +0.012] |
| -2 dB | Kodak24 | 15.07 | 15.23 | 17.26 | 15.74 | -0.016 [-0.027, -0.008] | +0.023 [-0.018, +0.077] |
| -2 dB | ImageNet-Test150 | 14.19 | 15.37 | 17.02 | 15.94 | -0.017 [-0.023, -0.013] | +0.005 [-0.001, +0.011] |
| 2 dB | COCO-val200 | 15.34 | 16.49 | 17.92 | 17.10 | -0.022 [-0.027, -0.017] | +0.019 [+0.013, +0.026] |
| 2 dB | Kodak24 | 15.83 | 16.51 | 18.43 | 17.16 | -0.021 [-0.032, -0.011] | +0.000 [-0.018, +0.020] |
| 2 dB | ImageNet-Test150 | 15.68 | 16.76 | 18.32 | 17.39 | -0.021 [-0.027, -0.016] | +0.004 [-0.006, +0.014] |
| 6 dB | COCO-val200 | 17.10 | 18.00 | 19.25 | 18.57 | -0.022 [-0.028, -0.017] | +0.022 [+0.012, +0.032] |
| 6 dB | Kodak24 | 17.12 | 17.95 | 19.61 | 18.63 | -0.021 [-0.032, -0.011] | -0.002 [-0.021, +0.017] |
| 6 dB | ImageNet-Test150 | 17.49 | 18.25 | 19.60 | 18.85 | -0.022 [-0.027, -0.016] | +0.030 [+0.019, +0.042] |
| 10 dB | COCO-val200 | 19.00 | 19.55 | 20.54 | 20.04 | -0.020 [-0.025, -0.015] | +0.023 [+0.014, +0.033] |
| 10 dB | Kodak24 | 18.80 | 19.51 | 20.85 | 20.09 | -0.019 [-0.029, -0.009] | +0.021 [+0.004, +0.043] |
| 10 dB | ImageNet-Test150 | 19.36 | 19.77 | 20.82 | 20.29 | -0.019 [-0.025, -0.014] | +0.021 [+0.012, +0.031] |
| LF Clean | COCO-val200 | 19.70 | 18.52 | 20.41 | 19.62 | -0.042 [-0.045, -0.039] | +0.055 [+0.041, +0.069] |
| LF Clean | Kodak24 | 20.41 | 19.16 | 21.26 | 20.18 | -0.040 [-0.047, -0.032] | +0.027 [-0.007, +0.058] |
| LF Clean | ImageNet-Test150 | 20.00 | 18.68 | 20.76 | 19.93 | -0.034 [-0.038, -0.030] | +0.041 [+0.023, +0.059] |
| LF Faded | COCO-val200 | 12.93 | 14.29 | 17.03 | 16.24 | -0.073 [-0.079, -0.069] | +0.071 [+0.059, +0.084] |
| LF Faded | Kodak24 | 14.33 | 14.81 | 17.87 | 16.65 | -0.073 [-0.091, -0.057] | +0.094 [+0.052, +0.149] |
| LF Faded | ImageNet-Test150 | 13.13 | 14.47 | 17.42 | 16.51 | -0.082 [-0.088, -0.076] | +0.085 [+0.066, +0.106] |

Reversing the same set of four SNRs changes the pooled Sim 4 PSNR from 19.78 to 16.37 dB. With LL clean, Wiener scores 19.87 dB and slightly exceeds Sim 4, though its LPIPS is worse (0.371 versus 0.285). With LL faded, Wiener drops to 13.10 dB, Direct reaches 14.40 dB and the vector one-step estimate reaches 17.24 dB. Re-noising produces similar PSNR across the two profiles (15.19 and 15.18 dB), consistent with reducing all bands to the same worst SNR.

### Interpolation at fixed rate

The same four calls provide the first velocity and the midpoint solution. Before VAE decoding the receiver computes $\hat x_\eta=(1-\eta)\hat x_1+\eta\hat x_4$, where subscripts 1 and 4 on the right denote NFE. The endpoints reuse the original scores exactly.

| η | PSNR | RGB MSE | LPIPS | DINO | Latent power |
|---|---|---|---|---|---|
| 0.0 | 18.75030 | 0.01703 | 0.39273 | 0.33423 | 0.66637 |
| 0.5 | 18.55373 | 0.01794 | 0.34731 | 0.33553 | 0.78863 |
| 0.75 | 18.30484 | 0.01912 | 0.33789 | 0.32694 | 0.86472 |
| 1.0 | 17.96159 | 0.02083 | 0.33826 | 0.31720 | 0.95079 |

Among these four settings, η = 0 maximizes PSNR, η = 0.5 gives the highest DINO point estimate and η = 0.75 gives the lowest LPIPS point estimate. The LPIPS curve flattens near its minimum. LPIPS is a paired perceptual distance. DINO cosine measures feature agreement. These measurements describe an empirical decoder trade-off at fixed bandwidth. Neither metric establishes unconditional perceptual realism or an optimal rate–distortion–perception frontier.

### Order, numerical error and stochasticity

The following Rayleigh averages use CleanFirst minus NoisyFirst. Output distance is the mean squared difference between paired normalized latent reconstructions. It can be positive even when the reconstruction risks match.

| Order test | Output distance | Δlatent MSE | ΔPSNR | ΔLPIPS |
|---|---|---|---|---|
| NFE4 | 0.003308 | +0.0107 [+0.0097, +0.0117] | -0.0955 [-0.1051, -0.0868] | +0.0019 [+0.0013, +0.0025] |
| NFE16 | 0.003669 | +0.0032 [+0.0026, +0.0037] | -0.0274 [-0.0354, -0.0195] | +0.0019 [+0.0014, +0.0024] |
| Stochastic | 0.025834 | +0.0028 [+0.0022, +0.0034] | -0.0126 [-0.0348, +0.0077] | +0.0004 [-0.0004, +0.0012] |

NoisyFirst gives higher Rayleigh PSNR on both deterministic grids, with a smaller advantage at 16 evaluations. Stochastic commits change individual outputs much more than these deterministic paths do. Yet their PSNR and LPIPS intervals include zero, and their absolute image quality trails simultaneous VecFlow. Large paired output differences alone cannot establish a risk advantage or unequal marginal laws.

To check numerical sensitivity we refined each deterministic power path to 64 NFE in latent space. We also compared sequential commits with zero innovation to eight paired stochastic repetitions holding the observations fixed. Below, each estimate is the clean-minus-noisy latent MSE difference. Interaction subtracts the zero-innovation difference from the eight-draw average.

| Profile | ODE 64 | Mean commits | Stochastic ×8 | Interaction |
|---|---|---|---|---|
| -2 dB | -0.0021 [-0.0032, -0.0010] | -0.0112 [-0.0129, -0.0092] | +0.0000 [-0.0010, +0.0011] | +0.0112 [+0.0089, +0.0132] |
| 2 dB | +0.0015 [+0.0008, +0.0022] | -0.0025 [-0.0034, -0.0015] | +0.0026 [+0.0019, +0.0032] | +0.0050 [+0.0038, +0.0062] |
| 6 dB | +0.0026 [+0.0021, +0.0030] | +0.0007 [+0.0002, +0.0012] | +0.0039 [+0.0033, +0.0043] | +0.0032 [+0.0025, +0.0038] |
| 10 dB | +0.0024 [+0.0021, +0.0028] | +0.0013 [+0.0011, +0.0016] | +0.0034 [+0.0030, +0.0037] | +0.0020 [+0.0017, +0.0023] |
| LF Clean | +0.0030 [+0.0027, +0.0034] | +0.0002 [-0.0001, +0.0006] | +0.0057 [+0.0054, +0.0060] | +0.0055 [+0.0052, +0.0058] |
| LF Faded | +0.0034 [+0.0032, +0.0036] | +0.0019 [+0.0016, +0.0023] | +0.0047 [+0.0043, +0.0051] | +0.0028 [+0.0024, +0.0031] |

At 2 dB, mean commits favor clean-first in latent MSE, while stochastic commits favor noisy-first. At −2 dB, stochastic commits erase the clean-first advantage within uncertainty. Rayleigh output distance at NFE 64 was 0.003882. The eight-draw stochastic distance averaged 0.025824. An estimate of the squared conditional-mean distance, using inner products between independent paired order differences, was +0.009760 [+0.009221, +0.010346]. The stochastic-minus-zero-innovation interaction was +0.00535 [+0.00428, +0.00629]. These tests concern the fitted Gaussian approximation and a particular coupling of the random numbers. The exact posterior chain rule still applies.

## Reproduction and data

Run `bash tracks/track1_vecflow/reproduce.sh` from the workspace root. It reuses `encoded.pt` when available. A fresh run builds that cache with `data_flow.py`. All training and measurement scripts are local to this track. The result in [track1_vecflow.json](../../results/track1_vecflow.json) contains oracle maps, numerical checks, training summaries and hashes, channel powers as effective linear SNRs, times, all individual scores and paired intervals. In `part1b`, consult `metadata.aliases` for interpolation endpoints, `summary[profile][dataset]` for comparisons and `diagnostic` for latent controls. Intervals use the subtraction order written in the JSON keys.
