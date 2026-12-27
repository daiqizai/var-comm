# AliasBit at 4 and 6 real symbols per token

## Main findings

**Use direct continuous regression for RGB quality under these conditions.** It beats one-bit joint AliasBit with posterior-mean decoding on all five image metrics in each of the 54 dataset, SNR and channel combinations. The table shows pooled scores. Each contrast is joint AliasBit minus the comparator. PSNR is in dB.

| Setting | Continuous PSNR | Joint PSNR | Δ PSNR vs continuous [95% CI] | Δ PSNR vs all-analog posterior [95% CI] | Continuous LPIPS | Joint LPIPS |
|---|---|---|---|---|---|---|
| B=4 AWGN | 15.290 | 12.965 | −2.325 [−2.458, −2.190] | +0.010 [−0.008, +0.028] | 0.672 | 0.992 |
| B=6 AWGN | 15.771 | 12.982 | −2.789 [−2.932, −2.646] | +0.009 [−0.0001, +0.019] | 0.594 | 0.983 |
| B=4 Rayleigh | 14.841 | 12.879 | −1.963 [−2.092, −1.834] | +0.008 [−0.010, +0.027] | 0.701 | 0.996 |

**Gains within the token family depend on the metric.** With the same frozen link, the cut beats RandomHash on LPIPS in every cell. The mean AWGN reductions are small at 0.00229 and 0.00089. The corresponding PSNR intervals include zero. Against the full-bandwidth analog posterior, joint AliasBit gives a small positive mean PSNR difference in each sweep, also with intervals spanning zero. The all-analog posterior has better mean SSIM in all three sweeps. At B=4 it also has better LPIPS on both channels. At B=6 the one-bit joint model has a small LPIPS advantage of 0.00115. Two bits give higher token accuracy and lower embedding error than one, with little PSNR change.

**Embedding distortion improves.** Averaging the six AWGN conditions over all 374 held-out images, the one-bit joint model reduces per-coordinate codeword MSE versus the all-analog posterior by 0.000205 at B=4 and 0.000281 at B=6. The baseline values are 0.021016 and 0.020536, so these gains are about 1.0% and 1.4%. At B=6 two jointly tuned bits reduce MSE further to 0.020043. On B=4 Rayleigh the one-bit reduction is 0.000177. These comparisons concern the discrete codeword target. The continuous model is trained for a different target and its codeword error does not directly measure its RGB fidelity.

**The bit choice matters even with the same frozen link.** Against RandomHash, the frozen cut reduces embedding MSE by 0.000414 at B=4 and 0.000381 at B=6 in AWGN. Against this reduction, improvements from joint tuning are small, about 0.000014 and 0.000019. The semantic bit is competitive in MSE despite separating very few top pairs. Its expected reduction in the conditional-risk check is much larger than that of RandomHash. A count of crossing edges alone does not measure expected distortion.

**The proposed specificity mechanism remains unproven.** Each alternate network receives a fixed random orthogonal input rotation and trains from an independent initialization. The learned encoder can compensate for the rotation. The new graphs have upper-triangle cosine similarities of 0.965 and 0.963 with their source graphs and share 71.3% and 66.6% of the top edges. On the alternate B=4 encoder the transferred partition retains a 0.000396 AWGN MSE advantage over its own RandomHash control. Recomputing the cut changes MSE by +0.000006, with a paired interval spanning zero. At B=6 the transferred cut separates only 46.3% of top pairs yet retains a 0.000322 MSE advantage over RandomHash. Recomputing the cut saves a further 0.000037. The transferred label therefore retains most of its advantage over the random control. Even without analog side information, a noiseless original cut explains about 2.1–2.3% of training codeword variance, versus 0.28% for this hash, by the between-group variance of the two bit-conditioned centroids. General source information may help explain transfer. Isolating a projection-specific effect would require more independent encoders and controls matched for marginal source information.

**MAP improves RGB quality for both token models.** In AWGN, changing joint AliasBit from posterior mean to MAP raises pooled PSNR from 12.965 to 14.041 dB at B=4 and from 12.982 to 14.029 dB at B=6. LPIPS falls to 0.888 and 0.904, respectively. Temperature 0.5 gives intermediate results. MAP increases codeword MSE, which illustrates the difference between estimating an embedding and minimizing distortion after the nonlinear decoder. All-analog MAP still leads joint AliasBit MAP by 0.119 dB at B=4, 0.093 dB at B=6 and 0.100 dB under fading. Its pooled LPIPS is lower in each comparison.

**The continuous baseline leads four image metrics in every cell.** Including all alternate encoders and decoding variants, continuous regression has the highest PSNR, SSIM and MS-SSIM and lowest LPIPS in all 54 cells. It leads DINO cosine in 50. The four exceptions occur at B=4 and −4 dB. Joint AliasBit MAP leads on Kodak and ImageNet under AWGN. All-analog MAP leads on COCO under AWGN and ImageNet under fading. Absolute DINO scores in these exceptions are only 0.017–0.031. These sample rankings provide little evidence of practical semantic fidelity.

**Uncoded PAM shows a steep token-accuracy curve.** At B=6, accuracy rises from 0.52% at −4 dB to 70.82% at 12 dB under AWGN. B=4 rises from 0.26% to 19.40%. Even at 70.82% accuracy the B=6 reconstruction averages only 12.67 dB PSNR.

**The single-grid representation already loses substantial image information without a channel.** As a separate diagnostic on the same 374 images, direct frozen decoding of the continuous latent gives 21.40 dB PSNR, 0.143 LPIPS and 0.870 DINO cosine. Substituting the exact nearest codeword at every position gives 13.17 dB, 0.947 and 0.014, respectively. Mean per-image latent RMS falls from 0.784 to 0.156. This check illustrates how far single-grid inputs depart from the decoder’s continuous input. It neither isolates amplitude as the cause nor bounds PSNR from above. A learned, spatially smoother or biased estimate can score better than exact lookup after decoding. The result is specific to the requested single-grid use of this frozen model.

**Coverage and numerical checks.** The evaluation comprises 282 method, channel and SNR combinations, each with 374 images, or 105,468 scored reconstructions. The largest per-image power error was 2.98 × 10⁻⁷. Peak PyTorch reserved memory during the full evaluation was 6,780 MiB. The audit checked every reported paired mean against the corresponding metric difference and recomputed pooled means from per-dataset results.


## What the risk identity says

Fix the analog observation and the receiver's posterior $p$. Write $m=E_p[b]$, $\mu=E_p[e]$ and $c=E_p[eb]-\mu m$. Given a binary observation $s$ with likelihood $(1+s\kappa b)/2$, its probability is $(1+s\kappa m)/2$ and the posterior mean changes by $s\kappa c/(1+s\kappa m)$. The law of total variance gives the squared-error risk reduction

$$
\Delta=\sum_{s=\pm1}\frac{1+s\kappa m}{2}\left\|\frac{s\kappa c}{1+s\kappa m}\right\|^2
=\frac{\kappa^2\|c\|^2}{1-\kappa^2m^2}.
$$

For soft BPSK we condition on the magnitude of the observation $u$, which is independent of the bit. The sign then has $\kappa=\tanh(\sqrt{P_b}|u|/\sigma^2)$. The formula averages over signs, and a further magnitude average gives the pre-observation gain. A constant bit has zero gain, including the perfect-channel limit. The experiment uses the complete soft likelihood by adding $u\sqrt{P_b}b_i/\sigma^2$ to logit $i$ for each bit.

The calculation below uses the first eight COCO training images, the three-symbol analog model at 0 dB, 2,048 posterior rows, one sampled magnitude per row and 128 categorical token/sign draws per row. Exact enumeration subtracts the sign-averaged posterior variances from the prior variance in float64. Monte Carlo standard errors condition on these rows and magnitudes. Units are squared norms, hence 32 times the per-coordinate convention used in the channel tables. This checks the algebra under the learned distribution. Calibration against the true source is a separate question.

| Label | Formula | Enumerated | Monte Carlo | MC SE | Max absolute discrepancy |
| --- | --- | --- | --- | --- | --- |
| IndexMSB | 0.00179166 | 0.00179166 | 0.00175989 | 0.00003737 | 5.33e-15 |
| SemanticKMeans | 0.01061703 | 0.01061703 | 0.01057038 | 0.00007470 | 3.36e-15 |
| RandomHash | 0.00189058 | 0.00189058 | 0.00182431 | 0.00003847 | 3.99e-15 |
| AliasBit_MaxCut | 0.01161407 | 0.01161407 | 0.01166460 | 0.00006075 | 4.66e-15 |

## What the graph measures

Each graph uses all 1,024,000 training positions, with one noisy observation per position and a uniform SNR draw in [−4,12] dB per image. The analog-only softmax matrix gives the full 4,096 × 4,096 second moment $P^T P/N$. Multiplication by squared codeword distances gives $W$ with zero diagonal. The code uses 240 power iterations on the normalized Laplacian followed by greedy improving sign flips. This is a heuristic for the weighted cut. In particular, separating pairwise distances ignores cancellation in the conditional covariance and the bit-balance denominator. The graph objective does not guarantee a Bayes-optimal label.

CutRatio counts opposite signs among the 83,866 heaviest **unordered** pairs, with no further weighting. Weighted cut divides crossing weight by all weight. The figures describe the analog graph used to construct the labels before fine-tuning. MSB splits the index at 2,048. Balanced two-means uses a principal-axis initialization and equal-count Lloyd updates. RandomHash uses one balanced, seeded partition. MaxCut can be imbalanced. The second bit starts on the residual within-bin graph and flips sign pairs drawn from the 32 strongest candidates on each side of the orthogonality constraint. This preserves $b_1^T b_2=0$ over codewords. It does not imply independence under the source distribution.

| Graph | MSB | Semantic | Random | Own cut | Transferred cut | Own weighted cut |
| --- | --- | --- | --- | --- | --- | --- |
| B=4, 3+1 | 49.95% | 6.95% | 50.17% | 52.88% | — | 51.53% |
| B=6, 5+1 | 49.87% | 8.10% | 50.09% | 52.89% | — | 51.45% |
| B=6, 4+2 | 50.09% | 7.69% | 50.05% | 52.96% | — | 51.46% |
| Alternate 3+1 | 50.10% | 6.86% | 50.02% | 52.62% | 51.48% | 51.43% |
| Alternate 5+1 | 50.04% | 8.28% | 50.12% | 52.63% | 46.26% | 51.42% |

On 4+2 the second bit alone separates 52.15% of the top pairs. Either bit separates 77.99%. The measured dot product is 0.

## Experimental protocol

- All shared loaders use 256 × 256 RGB. COCO train2017 and val2017 use the default seed 42 with 4,000 and 200 images. The first and last 150 ImageNet-Clean300 images are development and test, respectively. Kodak24 uses center crops. All 4,524 cached images were compared with the loader outputs. CPU distance minimization reproduced all cached indices.
- The frozen VAR VQVAE produces $f$ from quant_conv applied to encoder output on inputs scaled to [−1,1]. Extraction used FP16 autocast and stored float32 latents. The cache stores the 16 × 16 grid channels last. Targets are Euclidean nearest neighbors in the original float32 4,096 × 32 table. The frozen FP16 decoder applies post_quant_conv and decoder, clamps to [−1,1] and remaps to [0,1]. No multiscale residual quantization is used.
- All neural encoders observe $f$. Each has two width-64 ConvNeXt-style blocks. Decoders use three width-96 blocks and condition on inverse received RMS and relative noise scale. Blocks use depthwise 3 × 3 convolution, LayerNorm, a twofold GELU MLP and residual scaling. The continuous decoder regresses $f$ directly. The token decoders minimize index cross entropy plus 40 times posterior-mean embedding MSE. Their transmitted analog branch has no access to the bit observations. Joint tuning updates both neural ends through the fused loss while keeping the labels fixed.
- Base training uses AdamW for 1,600 random minibatches with replacement, OneCycle peak 0.002, gradient norm limit 1, BF16 autocast and uniform SNR in dB on [−4,12]. Batch size is 24 for continuous regression and 12 for token prediction. Joint tuning adds 700 steps at peak 0.00045. The two base objectives therefore differ in examples processed, and fine-tuned models have extra optimization. The frozen comparisons isolate the bit choice most directly.
- The real channel has variance $10^{-\mathrm{SNR}/10}$ per dimension. Four real symbols per position give 1,024 reals or 512 complex uses, CBR 1/384. Six give 1,536 reals or 768 complex uses, CBR 1/256. CBR divides complex uses by 256 × 256 × 3. Each image has mean energy one per real symbol, so average energy per position is $B$. Individual positions can differ. The receiver knows SNR. All methods share the noise at a given budget and SNR. The B=4 transfer grid uses four independent unit-second-moment Rayleigh amplitudes per image, one per contiguous group of 64 positions, coherent equalization, perfect receiver CSI and local effective noise. There is no fading retraining or pilot budget.
- The dev sweep minimizes mean embedding MSE over all six SNRs using a single global split per architecture. $P_a=(B-nP_b)/(B-n)$ for $n$ bits. Candidates for $P_b$ are 0.25, 0.5, 1, 1.5, 2, 2.5 and 3, excluding 3 for two bits. All three searches picked $P_a=P_b=1$. Controls use the same split. No held-out test score enters power selection.
- Digital indexing uses a public fixed XOR mask per spatial position for scrambling and Gray-coded 8-PAM at B=4 or 4-PAM at B=6. Each image is normalized to exact RMS one. The hard nearest-level receiver uses nominal uniform-PAM spacing, with no transmitted scale. This is symbolwise ML for nominal levels and approximate for the normalized block. There is no channel code. The digital curve only characterizes this uncoded scheme.
- Embedding MSE measures deviation from the true codeword, including for direct regression, whose natural target is $f$. Token accuracy uses MAP for posterior methods, nearest codeword for regression and the received index for PAM. T05 and MAP alter reconstruction, leaving top-1 decisions unchanged. Primary neural token reconstructions use full posterior means. ImageEvaluator supplies PSNR, SSIM, MS-SSIM, LPIPS-Alex and DINOv2 cosine against original RGB.
- Each cell has one channel draw per image. Pooled means weight images equally and average SNRs equally, so Kodak contributes 24/374. Paired 95% percentile intervals use 3,000 image resamples with seed 42. For a sweep we first average SNRs within each image. Differences use first minus second, so negative favors the first method for LPIPS and MSE. Intervals condition on trained models, the random hash and simulated draws. They omit training-seed uncertainty and have no multiplicity correction. A tiny interval excluding zero across many comparisons warrants caution.


## Pooled results across six SNRs

Continuous denotes direct latent regression. Posterior uses all B symbols for analog transmission. FrozenAnalog and JointFT use one graph bit unless marked 2bit. Alt denotes the independent encoder and receiver. In those rows, Mismatched uses the partition learned on the original encoder and MaxCut uses the alternate encoder’s own partition.

### B=4 AWGN

| Method | PSNR | SSIM | MS-SSIM | LPIPS ↓ | DINO | MSE ↓ | Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PAM | 11.778 | 0.3076 | 0.1847 | 1.0199 | 0.0032 | 0.041879 | 4.84% |
| Continuous | 15.290 | 0.3946 | 0.4302 | 0.6723 | 0.0548 | 0.090115 | 5.33% |
| Posterior | 12.955 | 0.3346 | 0.2269 | 0.9880 | 0.0068 | 0.021016 | 6.41% |
| IndexMSB | 12.941 | 0.3313 | 0.2253 | 0.9937 | 0.0068 | 0.021238 | 6.90% |
| SemanticKMeans | 12.960 | 0.3315 | 0.2257 | 0.9960 | 0.0064 | 0.020964 | 6.34% |
| RandomHash | 12.938 | 0.3312 | 0.2252 | 0.9937 | 0.0067 | 0.021240 | 6.99% |
| FrozenAnalog | 12.942 | 0.3313 | 0.2254 | 0.9914 | 0.0065 | 0.020825 | 7.08% |
| JointFT | 12.965 | 0.3322 | 0.2267 | 0.9916 | 0.0067 | 0.020811 | 7.11% |
| Posterior_T05 | 13.737 | 0.3522 | 0.2654 | 0.9434 | 0.0121 | 0.022526 | 6.41% |
| Posterior_MAP | 14.160 | 0.3612 | 0.3053 | 0.8843 | 0.0219 | 0.038980 | 6.41% |
| JointFT_T05 | 13.694 | 0.3490 | 0.2616 | 0.9536 | 0.0118 | 0.022357 | 7.11% |
| JointFT_MAP | 14.041 | 0.3571 | 0.2973 | 0.8881 | 0.0219 | 0.038963 | 7.11% |
| Alt / RandomHash | 12.953 | 0.3323 | 0.2265 | 0.9968 | 0.0061 | 0.021233 | 7.00% |
| Alt / Mismatched | 12.954 | 0.3324 | 0.2268 | 0.9944 | 0.0061 | 0.020837 | 6.98% |
| Alt / MaxCut | 12.953 | 0.3328 | 0.2273 | 0.9938 | 0.0057 | 0.020843 | 7.15% |

| Paired comparison | Δ PSNR [95% CI] | Δ LPIPS [95% CI] | Δ MSE [95% CI] |
| --- | --- | --- | --- |
| FrozenAnalog − RandomHash | +0.004 [-0.000, +0.008] | -0.0023 [-0.0028, -0.0018] | -0.000414 [-0.000423, -0.000407] |
| FrozenAnalog − SemanticKMeans | -0.018 [-0.025, -0.010] | -0.0046 [-0.0053, -0.0040] | -0.000138 [-0.000150, -0.000128] |
| JointFT − FrozenAnalog | +0.023 [+0.020, +0.026] | +0.0002 [-0.0000, +0.0005] | -0.000015 [-0.000018, -0.000012] |
| JointFT − Continuous | -2.325 [-2.458, -2.190] | +0.3192 [+0.3106, +0.3279] | -0.069304 [-0.070872, -0.067792] |
| JointFT − Posterior | +0.010 [-0.008, +0.028] | +0.0036 [+0.0023, +0.0049] | -0.000205 [-0.000223, -0.000187] |
| JointFT_T05 − Posterior_T05 | -0.043 [-0.070, -0.016] | +0.0102 [+0.0084, +0.0122] | -0.000169 [-0.000219, -0.000114] |
| JointFT_MAP − Posterior_MAP | -0.119 [-0.154, -0.085] | +0.0038 [+0.0013, +0.0062] | -0.000017 [-0.000087, +0.000057] |
| Alt / Mismatched − Alt / RandomHash | +0.001 [-0.003, +0.005] | -0.0024 [-0.0030, -0.0019] | -0.000396 [-0.000404, -0.000387] |
| Alt / MaxCut − Alt / Mismatched | -0.001 [-0.005, +0.002] | -0.0007 [-0.0012, -0.0001] | +0.000006 [-0.000001, +0.000012] |

### B=6 AWGN

| Method | PSNR | SSIM | MS-SSIM | LPIPS ↓ | DINO | MSE ↓ | Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PAM | 11.964 | 0.3136 | 0.1964 | 1.0111 | 0.0040 | 0.035737 | 18.81% |
| Continuous | 15.771 | 0.4067 | 0.4698 | 0.5938 | 0.1009 | 0.114352 | 6.36% |
| Posterior | 12.972 | 0.3356 | 0.2304 | 0.9838 | 0.0072 | 0.020536 | 7.41% |
| IndexMSB | 12.988 | 0.3355 | 0.2320 | 0.9834 | 0.0075 | 0.020651 | 8.38% |
| SemanticKMeans | 13.005 | 0.3359 | 0.2325 | 0.9855 | 0.0072 | 0.020407 | 7.51% |
| RandomHash | 12.986 | 0.3355 | 0.2316 | 0.9835 | 0.0075 | 0.020655 | 8.47% |
| FrozenAnalog | 12.982 | 0.3354 | 0.2303 | 0.9826 | 0.0065 | 0.020274 | 8.47% |
| JointFT | 12.982 | 0.3352 | 0.2301 | 0.9827 | 0.0065 | 0.020255 | 8.51% |
| FrozenAnalog_2bit | 12.973 | 0.3348 | 0.2292 | 0.9854 | 0.0060 | 0.020058 | 9.34% |
| JointFT_2bit | 12.980 | 0.3350 | 0.2291 | 0.9849 | 0.0061 | 0.020043 | 9.37% |
| Posterior_T05 | 13.702 | 0.3516 | 0.2654 | 0.9460 | 0.0128 | 0.022134 | 7.41% |
| Posterior_MAP | 14.122 | 0.3589 | 0.2952 | 0.9018 | 0.0214 | 0.037366 | 7.41% |
| JointFT_T05 | 13.641 | 0.3499 | 0.2610 | 0.9487 | 0.0116 | 0.021855 | 8.51% |
| JointFT_MAP | 14.029 | 0.3564 | 0.2897 | 0.9038 | 0.0206 | 0.037077 | 8.51% |
| Alt / RandomHash | 12.977 | 0.3351 | 0.2280 | 0.9828 | 0.0068 | 0.020648 | 8.47% |
| Alt / Mismatched | 12.974 | 0.3349 | 0.2271 | 0.9823 | 0.0063 | 0.020326 | 8.42% |
| Alt / MaxCut | 12.979 | 0.3350 | 0.2292 | 0.9811 | 0.0067 | 0.020289 | 8.53% |

| Paired comparison | Δ PSNR [95% CI] | Δ LPIPS [95% CI] | Δ MSE [95% CI] |
| --- | --- | --- | --- |
| FrozenAnalog − RandomHash | -0.004 [-0.010, +0.001] | -0.0009 [-0.0015, -0.0003] | -0.000381 [-0.000390, -0.000373] |
| FrozenAnalog − SemanticKMeans | -0.023 [-0.029, -0.016] | -0.0029 [-0.0036, -0.0022] | -0.000133 [-0.000144, -0.000122] |
| JointFT − FrozenAnalog | -0.000 [-0.002, +0.002] | +0.0001 [-0.0001, +0.0002] | -0.000019 [-0.000021, -0.000017] |
| JointFT − Continuous | -2.789 [-2.932, -2.646] | +0.3889 [+0.3793, +0.3983] | -0.094097 [-0.096443, -0.091770] |
| JointFT − Posterior | +0.009 [-0.000, +0.019] | -0.0011 [-0.0022, -0.0001] | -0.000281 [-0.000294, -0.000268] |
| JointFT_T05 − Posterior_T05 | -0.061 [-0.079, -0.044] | +0.0027 [+0.0013, +0.0042] | -0.000279 [-0.000310, -0.000248] |
| JointFT_MAP − Posterior_MAP | -0.093 [-0.116, -0.071] | +0.0020 [+0.0002, +0.0038] | -0.000289 [-0.000335, -0.000242] |
| Alt / Mismatched − Alt / RandomHash | -0.002 [-0.008, +0.003] | -0.0005 [-0.0010, +0.0000] | -0.000322 [-0.000330, -0.000315] |
| Alt / MaxCut − Alt / Mismatched | +0.005 [+0.001, +0.009] | -0.0012 [-0.0017, -0.0006] | -0.000037 [-0.000043, -0.000031] |
| JointFT − JointFT_2bit | +0.001 [-0.014, +0.016] | -0.0022 [-0.0034, -0.0009] | +0.000212 [+0.000193, +0.000230] |

### B=4 Rayleigh

| Method | PSNR | SSIM | MS-SSIM | LPIPS ↓ | DINO | MSE ↓ | Top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PAM | 11.787 | 0.3079 | 0.1856 | 1.0198 | 0.0023 | 0.041802 | 4.99% |
| Continuous | 14.841 | 0.3863 | 0.4011 | 0.7007 | 0.0475 | 0.082186 | 4.76% |
| Posterior | 12.871 | 0.3332 | 0.2238 | 0.9930 | 0.0062 | 0.021413 | 5.99% |
| IndexMSB | 12.850 | 0.3297 | 0.2213 | 0.9978 | 0.0065 | 0.021599 | 6.44% |
| SemanticKMeans | 12.870 | 0.3300 | 0.2218 | 0.9999 | 0.0062 | 0.021352 | 5.97% |
| RandomHash | 12.848 | 0.3297 | 0.2211 | 0.9978 | 0.0064 | 0.021600 | 6.50% |
| FrozenAnalog | 12.851 | 0.3297 | 0.2214 | 0.9955 | 0.0062 | 0.021250 | 6.57% |
| JointFT | 12.879 | 0.3307 | 0.2228 | 0.9960 | 0.0063 | 0.021237 | 6.60% |
| Posterior_T05 | 13.628 | 0.3521 | 0.2656 | 0.9431 | 0.0123 | 0.023595 | 5.99% |
| Posterior_MAP | 13.763 | 0.3603 | 0.3008 | 0.8733 | 0.0222 | 0.040381 | 5.99% |
| JointFT_T05 | 13.593 | 0.3496 | 0.2609 | 0.9516 | 0.0120 | 0.023436 | 6.60% |
| JointFT_MAP | 13.663 | 0.3568 | 0.2939 | 0.8773 | 0.0217 | 0.040343 | 6.60% |
| Alt / RandomHash | 12.863 | 0.3312 | 0.2230 | 1.0004 | 0.0061 | 0.021601 | 6.52% |
| Alt / Mismatched | 12.865 | 0.3312 | 0.2230 | 0.9983 | 0.0060 | 0.021266 | 6.48% |
| Alt / MaxCut | 12.864 | 0.3315 | 0.2235 | 0.9976 | 0.0054 | 0.021271 | 6.64% |

| Paired comparison | Δ PSNR [95% CI] | Δ LPIPS [95% CI] | Δ MSE [95% CI] |
| --- | --- | --- | --- |
| FrozenAnalog − RandomHash | +0.003 [-0.000, +0.006] | -0.0022 [-0.0027, -0.0018] | -0.000350 [-0.000357, -0.000342] |
| FrozenAnalog − SemanticKMeans | -0.019 [-0.025, -0.013] | -0.0043 [-0.0049, -0.0038] | -0.000102 [-0.000111, -0.000092] |
| JointFT − FrozenAnalog | +0.027 [+0.024, +0.031] | +0.0005 [+0.0003, +0.0007] | -0.000013 [-0.000017, -0.000010] |
| JointFT − Continuous | -1.963 [-2.092, -1.834] | +0.2954 [+0.2872, +0.3033] | -0.060949 [-0.062345, -0.059639] |
| JointFT − Posterior | +0.008 [-0.010, +0.027] | +0.0031 [+0.0018, +0.0043] | -0.000177 [-0.000195, -0.000158] |
| JointFT_T05 − Posterior_T05 | -0.035 [-0.066, -0.002] | +0.0085 [+0.0066, +0.0105] | -0.000158 [-0.000221, -0.000094] |
| JointFT_MAP − Posterior_MAP | -0.100 [-0.146, -0.053] | +0.0040 [+0.0017, +0.0064] | -0.000038 [-0.000112, +0.000038] |
| Alt / Mismatched − Alt / RandomHash | +0.002 [-0.001, +0.005] | -0.0021 [-0.0026, -0.0016] | -0.000335 [-0.000342, -0.000327] |
| Alt / MaxCut − Alt / Mismatched | -0.002 [-0.005, +0.001] | -0.0007 [-0.0011, -0.0002] | +0.000005 [-0.000000, +0.000010] |

## Per-SNR results by dataset

Numbers in the five method columns are PSNR in dB. Winners consider every evaluated variant, including the alternate encoder. They rank sample means without testing for significance. Full per-cell metrics and paired intervals are in the JSON.

| Budget / channel | Set | dB | Continuous | Posterior | Frozen | Joint | Joint 2-bit | Best PSNR | Best LPIPS | Best DINO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B=4 AWGN | coco | -4 | 13.86 | 12.55 | 12.47 | 12.50 | — | Continuous | Continuous | Posterior_MAP |
| B=4 AWGN | kodak | -4 | 15.50 | 14.46 | 14.45 | 14.51 | — | Continuous | Continuous | JointFT_MAP |
| B=4 AWGN | imagenet | -4 | 14.59 | 12.85 | 12.82 | 12.86 | — | Continuous | Continuous | JointFT_MAP |
| B=4 AWGN | coco | -1 | 14.34 | 12.64 | 12.61 | 12.63 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | kodak | -1 | 16.05 | 14.54 | 14.53 | 14.57 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | imagenet | -1 | 15.12 | 12.99 | 12.97 | 13.00 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | coco | 2 | 14.85 | 12.71 | 12.69 | 12.71 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | kodak | 2 | 17.03 | 14.65 | 14.65 | 14.69 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | imagenet | 2 | 15.57 | 13.09 | 13.04 | 13.07 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | coco | 5 | 15.16 | 12.74 | 12.73 | 12.74 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | kodak | 5 | 17.11 | 14.62 | 14.73 | 14.75 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | imagenet | 5 | 15.84 | 13.11 | 13.12 | 13.14 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | coco | 8 | 15.44 | 12.74 | 12.75 | 12.76 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | kodak | 8 | 17.45 | 14.69 | 14.71 | 14.72 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | imagenet | 8 | 16.13 | 13.13 | 13.13 | 13.15 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | coco | 12 | 15.62 | 12.73 | 12.75 | 12.76 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | kodak | 12 | 17.56 | 14.68 | 14.72 | 14.73 | — | Continuous | Continuous | Continuous |
| B=4 AWGN | imagenet | 12 | 16.33 | 13.12 | 13.15 | 13.17 | — | Continuous | Continuous | Continuous |
| B=6 AWGN | coco | -4 | 14.03 | 12.52 | 12.56 | 12.56 | 12.55 | Continuous | Continuous | Continuous |
| B=6 AWGN | kodak | -4 | 16.22 | 14.55 | 14.53 | 14.52 | 14.59 | Continuous | Continuous | Continuous |
| B=6 AWGN | imagenet | -4 | 14.79 | 12.86 | 12.88 | 12.88 | 12.87 | Continuous | Continuous | Continuous |
| B=6 AWGN | coco | -1 | 14.61 | 12.65 | 12.66 | 12.66 | 12.66 | Continuous | Continuous | Continuous |
| B=6 AWGN | kodak | -1 | 16.91 | 14.60 | 14.65 | 14.65 | 14.58 | Continuous | Continuous | Continuous |
| B=6 AWGN | imagenet | -1 | 15.40 | 12.98 | 13.00 | 13.00 | 13.00 | Continuous | Continuous | Continuous |
| B=6 AWGN | coco | 2 | 15.16 | 12.73 | 12.72 | 12.72 | 12.72 | Continuous | Continuous | Continuous |
| B=6 AWGN | kodak | 2 | 17.26 | 14.68 | 14.70 | 14.70 | 14.70 | Continuous | Continuous | Continuous |
| B=6 AWGN | imagenet | 2 | 15.99 | 13.08 | 13.09 | 13.09 | 13.09 | Continuous | Continuous | Continuous |
| B=6 AWGN | coco | 5 | 15.67 | 12.76 | 12.77 | 12.77 | 12.77 | Continuous | Continuous | Continuous |
| B=6 AWGN | kodak | 5 | 17.93 | 14.73 | 14.72 | 14.73 | 14.70 | Continuous | Continuous | Continuous |
| B=6 AWGN | imagenet | 5 | 16.42 | 13.12 | 13.14 | 13.14 | 13.15 | Continuous | Continuous | Continuous |
| B=6 AWGN | coco | 8 | 16.03 | 12.77 | 12.78 | 12.78 | 12.78 | Continuous | Continuous | Continuous |
| B=6 AWGN | kodak | 8 | 18.05 | 14.72 | 14.72 | 14.73 | 14.72 | Continuous | Continuous | Continuous |
| B=6 AWGN | imagenet | 8 | 16.88 | 13.15 | 13.15 | 13.15 | 13.15 | Continuous | Continuous | Continuous |
| B=6 AWGN | coco | 12 | 16.36 | 12.78 | 12.79 | 12.79 | 12.78 | Continuous | Continuous | Continuous |
| B=6 AWGN | kodak | 12 | 18.42 | 14.73 | 14.73 | 14.73 | 14.73 | Continuous | Continuous | Continuous |
| B=6 AWGN | imagenet | 12 | 17.19 | 13.16 | 13.15 | 13.16 | 13.16 | Continuous | Continuous | Continuous |
| B=4 Rayleigh | coco | -4 | 13.34 | 12.42 | 12.35 | 12.38 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | kodak | -4 | 14.87 | 14.37 | 14.35 | 14.41 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | imagenet | -4 | 14.07 | 12.73 | 12.73 | 12.76 | — | Continuous | Continuous | Posterior_MAP |
| B=4 Rayleigh | coco | -1 | 13.84 | 12.52 | 12.50 | 12.53 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | kodak | -1 | 15.21 | 14.24 | 14.27 | 14.31 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | imagenet | -1 | 14.50 | 12.82 | 12.81 | 12.84 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | coco | 2 | 14.42 | 12.63 | 12.61 | 12.64 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | kodak | 2 | 16.43 | 14.56 | 14.59 | 14.63 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | imagenet | 2 | 15.08 | 12.98 | 12.89 | 12.92 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | coco | 5 | 14.75 | 12.69 | 12.64 | 12.66 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | kodak | 5 | 16.57 | 14.49 | 14.66 | 14.69 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | imagenet | 5 | 15.32 | 13.02 | 13.02 | 13.05 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | coco | 8 | 15.05 | 12.69 | 12.69 | 12.71 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | kodak | 8 | 17.03 | 14.63 | 14.62 | 14.66 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | imagenet | 8 | 15.77 | 13.09 | 13.08 | 13.10 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | coco | 12 | 15.32 | 12.71 | 12.73 | 12.74 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | kodak | 12 | 17.31 | 14.65 | 14.70 | 14.72 | — | Continuous | Continuous | Continuous |
| B=4 Rayleigh | imagenet | 12 | 16.07 | 13.10 | 13.11 | 13.13 | — | Continuous | Continuous | Continuous |

## Reproduction and files

From `tracks/track4_aliasbit`, use the supplied wrapper for every Python invocation. It sets the requested offline environment, GPU 0 and the frozen visual interpreter. In a clean Track 4 directory run the following commands in order.

```bash
bash run.sh data.py
bash run.sh validate.py
bash run.sh networks.py
bash run.sh part4a_theory_and_cut.py
bash run.sh diagnostics.py
bash run.sh tune.py
bash run.sh tests.py
bash run.sh run_track4_aliasbit.py
bash run.sh source_check.py
bash run.sh summarize.py
bash run.sh audit.py
bash run.sh report_tables.py
```

The cache, model checkpoints, full graphs, cut labels, dev sweep and per-image observations are local to Track 4. Existing extraction shards, base checkpoints and complete raw evaluation cells are reused. To change seeds or methods, use a clean copy to avoid mixing runs. The network seed sequence starts at 73, graph sampling uses 916, tuning noise uses 928 plus B, and evaluation noise uses 16000 + 100B + SNR. cuDNN algorithm selection and mixed precision may introduce small run-to-run differences. The report generator combines the protocol, human interpretation in findings.md and tables computed from the JSON. The interpretation describes this run.

The JSON at `../../results/track4_aliasbit.json` contains graph and power diagnostics, per-dataset/SNR cells, sweep averages and paired comparisons. The files in `raw/` contain eight arrays in COCO, Kodak and ImageNet order, with one value per image for seven metrics and transmitted power. Latent-only copies are in `latent/`. Case tags use the variable names in run_track4_aliasbit.py.

