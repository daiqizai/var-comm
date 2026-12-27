# Track 5 · Can the codec recover its own channel?

**Frozen SwinJSCC cleared 25 dB under continuous drift.** It achieved **25.82 dB**, a paired **+6.45 dB [5.68, 7.23]** over refined CopulaPilot and **0.84 dB below oracle**. Half-turn errors fell from 31.80% to 0.91% (41 of 4,488 blocks still failed this way). The same frozen codec helped with unknown gain and impulsive interference.

All images are 256 × 256. Tables show per-image means from the shared ImageEvaluator. LPIPS-Alex is lower-is-better and DINO is DINOv2 cosine. Brackets give paired 95% percentile intervals from 3,000 image resamples (seed 42), averaging SNRs within each image first. One channel draw per image and SNR limits inference about repeat fades. No receiver was retrained.

## 5A · Continuous phase on four spatial quadrants

We replayed Track 3 Regime B on COCO-val200, ImageNet-Test150 and Kodak24 at 4, 7 and 10 dB, checking every phase against the original cache. The four baseline rows reuse Track 3's per-image evaluations. Its published 19.24 and 19.52 dB include a second Kodak crop at 512 px. The matched 256 px comparison uses 1,122 transmissions.

| Receiver | PSNR dB | SSIM | MS-SSIM | LPIPS | DINO | Half-turn |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 10.62 | .343 | .252 | .605 | .184 | 25.04% |
| Supervised 4-way | 19.01 | .604 | .711 | .368 | .563 | 12.63% |
| CopulaPilot Full refined | 19.37 | .538 | .617 | .383 | .576 | 31.80% |
| Cycle, 8-PSK sweep | 25.29 | .748 | .917 | .263 | .749 | 0.96% |
| **CodecPilot continuous** | **25.82** | .763 | .925 | .248 | .770 | **0.91%** |
| Oracle phase | 26.65 | .774 | .940 | .236 | .780 | 0% |

For corrected latent u, the receiver minimizes mean squared coordinate error between E(D(u)) and u. It starts at zero, tests eight angles per quadrant in raster order (29 full-frame scores), then takes 12 Adam steps through the frozen layers. SwinJSCC retains Track 3's nominal SNR and original per-image codec RMS metadata. No phase or fading pilots, true channel values or clean RGB enter blind estimation.

The sweep resolved most sign ambiguities. Refinement added **0.53 dB [0.49, 0.56]** and raised the fraction within 10° from 43.05% to 96.41%. Block success within 45° stayed at 98.42%, with all four correct on 94.92% of transmissions. A half-turn means wrapped error ≥135°. PSNR was **24.63 / 26.06 / 26.76 dB** at 4 / 7 / 10 dB, so the 25 dB threshold holds on average and at the two higher SNRs. This supports a sign-sensitive cycle score. It does not establish an exact manifold projection.

## 5B · Unknown gain and phase

The first 100 COCO images and Kodak24 reuse 5A's phases and noise at 4 and 10 dB. Each quadrant has an additional independent uniform gain in [0.5, 1.8]. AGC subtracts known noise power from packet power before taking the square root. We sweep phase after AGC, then jointly optimize four phases and four log gains.

| Receiver | PSNR dB | SSIM | MS-SSIM | LPIPS | DINO |
|---|---:|---:|---:|---:|---:|
| Uncorrected | 10.60 | .337 | .239 | .608 | .181 |
| AGC | 10.78 | .350 | .246 | .610 | .186 |
| AGC + fourth moment | 10.75 | .354 | .264 | .608 | .201 |
| AGC + 8-PSK sweep | 24.00 | .725 | .879 | .282 | .686 |
| Refined phase with initial AGC | 24.38 | .737 | .886 | .271 | .707 |
| **CodecPilot joint** | **24.54** | .737 | .886 | .275 | .709 |
| Oracle gain and phase | 26.52 | .775 | .934 | .234 | .749 |

Joint recovery gained **13.79 dB [12.95, 14.60]** over AGC + fourth moment. Block accuracy was 95.56%. Most improvement came from synchronization. Holding the final phases fixed, using the refined gains reduced amplitude MAE from 0.131 to 0.118 and added **0.15 dB [0.10, 0.21]**. LPIPS worsened by 0.0041 [0.0028, 0.0052]. The PSNR gain from changing gains was concentrated at 10 dB.

## 5C · Impulsive interference

On the 5B splits and SNRs, we added independent circular complex impulses of power 25 with probability 0.08 per complex symbol, without gain or phase drift. Both physical controls use a radius of three background component standard deviations, including unit signal power. The proposed receiver starts from radial clipping. Twice it projects, measures the original observation's residual magnitude e, and mixes the observation with the projection using observation weight 1/(1 + (e/τ)⁴). Each image uses τ = 2.25 times its median residual magnitude. The mask oracle zeros affected symbols.

| Receiver | PSNR dB | SSIM | MS-SSIM | LPIPS | DINO |
|---|---:|---:|---:|---:|---:|
| Standard SwinJSCC | 16.59 | .478 | .622 | .530 | .211 |
| Hard blanking | 20.69 | .659 | .820 | .375 | .542 |
| Radial clipping | 23.28 | .687 | .870 | .323 | .586 |
| **CodecPilot two-pass shrinkage** | **24.10** | .729 | .897 | .275 | .664 |
| Oracle mask | 25.59 | .746 | .921 | .266 | .720 |

Clipping alone recovered 6.70 dB. Shrinkage added **0.82 dB [0.72, 0.92]**, reduced LPIPS by 0.0476 [0.0455, 0.0497] and increased DINO cosine by 0.0779 [0.0669, 0.0891]. The final weight fell below 0.5 for 90.4% of impulses and 7.8% of unaffected symbols. These controls use one fixed threshold, without an optimality claim.

## 5D · Blind SD1.5 VAE synchronization and frozen VecFlow

We used Track 1's first 100 COCO test rows (seed 101) and Kodak24 with its exact 6 dB Rayleigh gains and noise. The receiver knows band powers. Each band pairs adjacent standardized Haar channels as I/Q. One coordinate sweep scores VAE decode–reencode error on Wiener estimates in standardized Haar space. It costs 13 cycles for quarter turns and 29 for continuous slips on an eight-angle grid. We apply the estimated angles to the original flow boundary.

The η = 0.75 blend interpolates from the Euler estimate toward explicit midpoint. Sharing the first velocity gives two VecFlow evaluations, excluding synchronization. Track 1 used four for that blend. A matched unsynchronized η control isolates the effect of phase recovery.

| Slip | Receiver | PSNR dB | SSIM | MS-SSIM | LPIPS | DINO |
|---|---|---:|---:|---:|---:|---:|
| Quarter | Unsynced midpoint | 10.01 | .199 | .157 | .646 | .046 |
| Quarter | Unsynced η | 10.16 | .209 | .162 | .649 | .048 |
| Quarter | Blind + Wiener | 12.87 | .236 | .287 | .591 | .058 |
| Quarter | **Blind + VecFlow η** | **13.21** | .295 | .344 | .530 | .091 |
| Quarter | Oracle + VecFlow η | 18.89 | .509 | .706 | .292 | .398 |
| Continuous | Unsynced midpoint | 10.03 | .195 | .171 | .650 | .044 |
| Continuous | Unsynced η | 10.18 | .205 | .178 | .653 | .044 |
| Continuous | Blind + Wiener | 12.44 | .212 | .256 | .618 | .045 |
| Continuous | **Blind + VecFlow η** | **12.65** | .267 | .318 | .566 | .073 |
| Continuous | Oracle + VecFlow η | 18.89 | .509 | .706 | .292 | .398 |

Synchronization added **3.04 dB [1.91, 4.19]** on quarter turns and **2.47 dB [1.45, 3.44]** on continuous slips versus matched unsynced η. With the same blind angles, VecFlow gained 0.33 and 0.22 dB over Wiener and lowered LPIPS by 0.061 and 0.052. **Transfer was partial.** Only 39.5% and 36.5% of bands fell within 45°. The low-frequency LL band reached 62.1% and 50.8%, while HH reached 24.2% and 28.2% (chance 25%). The oracle gaps of 5.68 and 6.23 dB leave synchronization as the main limitation in this cascade.

## Reproduction

Run `bash tracks/track5_codecpilot_clincher/reproduce.sh` from the repository root. It reads the existing Wave 1 caches and checkpoint, resumes local results from `cache/`, and verifies the [JSON](../../results/track5_codecpilot_clincher.json) against per-image data. Use an empty Track 5 cache for a fresh run. The JSON contains seeds, channel diagnostics, per-image metrics, dataset and SNR breakdowns, and paired intervals for all five image metrics.

On A800 GPU 3, 5A search and refinement took 196 s across three SNRs. Peak per-process PyTorch reservation was 5.46 GiB. On four Kodak examples the FP16 projection's phase and log-gain gradients each had cosine above 0.99999 with the FP32 reference. Final SwinJSCC decoding used the shared FP32 implementation with TF32 enabled.
