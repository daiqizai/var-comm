# When can a frozen neural codec serve as a phase reference?

## Round 3 · Blind generalization and equal-resource pilots

**The strongest evidence for a frozen codec as a phase reference comes from revisiting early decisions.** On 3,000 fresh transmissions, RevisitFlip2 failed on 10 frames (0.33%, source-cluster 95% CI 0.10–0.63%) and came within 0.086 dB of oracle mean PSNR. The equal-cost scan-order change alone was inconclusive. Under strict quadrant energy constraints, four known symbols per quadrant plus joint refinement gave the highest observed mean PSNR among the tested receivers without oracle access. Conventional pilot ML was much faster. The choice depends on the required angle precision and receiver budget.

[Audited JSON with frame records](../../../results/phase_ref_r3_pareto_and_blindtest.json) · [Frozen plan](preregistration.md) · [Vector figure](pareto.svg) · [Verification log](verify.log)

## What the blind test established

- **The primary comparison did not establish a same-cost improvement.** Changing 0123 to 2301 reduced failures from 137 to 108, or 4.57% to 3.60%. The paired change was −0.97 percentage points (95% CI −2.00 to +0.10). The new order rescued 75 frames and harmed 46. The COCO and OpenImages point estimates both favored BottomFirst, with both intervals crossing zero.
- **A small extra search paid off.** Three sign checks reduced SingleSweep failures to 82 (2.73%). At 50 and 53 scores, Revisit and RevisitFlip2 had 12 and 10 failures respectively. Their fine success rates were 93.70% and 93.67%. The extra flips produced only a small difference after revisiting. Of 12,000 blocks, two still had ≥135° errors under RevisitFlip2. All ten failed frames occurred at 4 dB, spread across seven source images.
- **The alarm transferred imperfectly.** It fired 202 times (6.73%), including 56 of the 108 frames that BottomFirst alone failed. Its rate was 9.2%, 5.7% and 5.3% at 4, 7 and 10 dB. At 30.62 average coarse scores it failed on 54 frames (1.80%), a paired −1.80 points relative to BottomFirst (95% CI −2.73 to −1.07). The same alarm fired on 165/900 C2 frames (18.33%, 33.40 scores). Recalibration on C2 would invalidate this transfer check.
- **Fading and source difficulty differ.** SingleSweep's within-source PSNR SD was 2.894 dB, falling to 0.385 dB with RevisitFlip2. Between-source SDs of the repeat means were 4.044 and 3.641 dB. Their P5 values were 18.757 and 20.693 dB. The mean RevisitFlip2 gap to oracle was −0.086 dB (paired 95% CI −0.104 to −0.072).
- **The low-SNR boundary is substantial.** At 1 dB RevisitFlip2 failed on 68/300 frames (22.67%). P5 was 9.49 dB versus 17.36 dB for the oracle. The main 4–10 dB result should not be extrapolated to this regime.

## What pilots bought at fixed resources

![Equal-resource comparison. Pilot ML is fastest. Joint refinement improves fine recovery, with the highest observed tail PSNR at eight pilots per quadrant and highest fine accuracy at sixteen.](pareto.png)

Each exact-RMS point uses 100 sources × 3 seeds × 3 SNRs. Vertical lines in panels a and b are 95% source-cluster bootstrap intervals. Horizontal offsets separate overlapping markers at the labeled pilot counts. Connections guide the eye across tested K values. Panel d uses a log scale and 7 dB timings. Oracle points are controls. All numerical values appear below.

**Concentrating on the 45° threshold alone would miss a material difference.** At K = 2, pilot ML had 23 failures and pure blind RevisitFlip2 had 24, but their all-four <10° rates were 13.89% and 89.67%. With the same eight pilot symbols per frame, PilotInit plus Adam reduced ML failures to 10, a paired change of −1.44 points (95% CI −2.33 to −0.56). Fine success rose by 68.33 points (64.11 to 72.22) to **82.22%**, and mean PSNR rose by 0.678 dB (0.615 to 0.741). Fine success was 67.33%, 85.00% and 94.33% at 4, 7 and 10 dB. The hypothesized >95% result at K = 2 was not observed.

**The operating point depends on the objective.**

| Priority | Observed operating point | Trade-off |
|---|---|---|
| No known symbols | K = 0 RevisitFlip2 | 89.67% fine, 2.67% failure, 25.218 dB mean, 1,555 ms median |
| Smallest observed ML pilot count with zero failures | K = 8 ML | 59.78% fine, 25.264 dB mean, 8.99 ms median |
| Highest observed non-oracle mean PSNR | K = 4 PilotInit + Adam | 25.429 dB, 91.00% fine, one failure, 543 ms median |
| Highest observed non-oracle P5 PSNR | K = 8 PilotInit + Adam | 20.037 dB P5, 94.56% fine, zero failures, 556 ms median |
| Highest observed non-oracle fine success | K = 16 PilotInit + Adam | 97.11% fine (95% CI 94.11–99.22%), 25.326 dB mean, 559 ms median |

These are descriptive rankings on the tested grid. Small PSNR differences do not establish unique optima. At K = 16 even the pooled fine-success interval crosses 95%. At K = 1 the hybrid recovered 88.00% fine accuracy versus 72.78% for PilotInit, but cost 1,506 ms versus 542 ms. At K = 4 the hybrid had 15 failures versus one for PilotInit. At K = 2 PilotInit was 2.90 times faster than C2 RevisitFlip2 by median latency and about 60 times slower than ML. The standalone decoder path took about 9 ms here, with about 2.2 ms amortized per frame at batch 16.

**Puncturing and synchronization have different costs.** Oracle mean PSNR declined from 25.509 dB at K = 0 to 25.340 dB at K = 16. At K = 4 the mean losses for PilotInit were 0.039 dB from puncture and rescaling and 0.041 dB from residual synchronization error. At K = 16 they were 0.169 and 0.014 dB. This explains why the best measured mean quality preceded the best angle precision. The 24 C2 blind RevisitFlip2 failures clustered in just six sources. Independent per-transmission intervals would ignore that clustering.

**Metadata matters for reconstruction.** Six- and eight-bit log RMS changed mean PSNR by at most 0.018 dB across the audited methods. Fixed training means lost 1.10–1.46 dB. For the same fixed phase estimates, selecting scale by the smallest cycle residual lost 3.25–3.38 dB relative to exact RMS. The failure of this specific zero-bit scale estimator limits claims that cycle consistency suffices for amplitude recovery. Pilot ML angle estimates were identical in all five regimes by construction and verification.

**Resource audit.** Every C2 transmitted tensor contained four blocks of 1,024 complex symbols at 1,024 units of energy each. The worst absolute frame, quadrant and retained-payload energy errors were 1.82 × 10⁻¹², 5.68 × 10⁻¹³ and 5.68 × 10⁻¹³. All 46 cached experiment groups passed waveform and metric checks. Peak PyTorch reserved memory across evaluation and latency was 7.24 GiB. Aggregate counts cover 26,400 C1 receiver-frame results and 29,700 C2 results. These are repeated evaluations of shared draws.

## Experimental design

**Lock and sampling.** The [local analysis plan](preregistration.md) was written before loading blind images. This is an operational lock in the workspace, with no claim of an external registry. Wave 1 had already informed the receiver choices. The thresholds in [the calibration record](cache/lock.json) were frozen before blind encoding. No blind image, estimated error, or pilot result was used to tune the receivers.

The common loaders returned COCO val2017 positions 1000–1119 under permutation seed 42 and 80 OpenImages photos under seed 20261227. The 200 resulting 256 × 256 RGB arrays had distinct SHA-256 values and zero exact matches to the 374 old COCO, ImageNet and Kodak crops. This checks exact pixel duplication only. It cannot rule out similar scenes or overlap with pretraining corpora. C1 uses 200 sources × 5 seeds × 3 SNRs, plus a separate 1 dB stress test with the first 60 COCO and first 40 OpenImages sources × 3 seeds. C2 reuses those 100 blind sources with fresh channel draws, three seeds and three SNRs per configuration. It is paired across pilot counts and methods. It supplies no additional independent source cohort.

The frozen official SwinJSCC model encodes 32 selected real channels, pairing adjacent channels as I/Q and mapping four spatial quadrants in raster order to four distinct coherence blocks. Each frame sees four independent continuous uniform phases and circular complex AWGN with variance 1/ρ per complex sample, ρ = 10^(SNR/10). Nominal SNR and unit gain are known. Timing, frequency and multipath are outside this experiment. Integer seeds, phase and noise hashes, and received waveform hashes accompany the raw records. Receivers see only the received signal, SNR, public model, public mask and stated header. Only oracle controls receive true phase. RGB is reserved for evaluation.

**Blind search.** The same clipped decode–encode projection and half precision search path as Wave 1 score the mean squared difference over 8,192 real coordinates. All final decodes use the FP32 model with TF32 enabled. Starting at zero, the search reuses the incumbent and evaluates seven alternatives per coordinate on the eight-angle grid. SingleSweep uses 0123 and BottomFirst uses 2301. Flip2 scores three extra sign patterns on blocks 0 and 1, Revisit rechecks 210, and RevisitFlip2 applies the flips before 210. AdaptiveAlarm checks the final 2301 sweep loss **before** any gradient step. Only on a strict exceedance does it check flips on 2 and 3 and revisit 032, the corresponding reverse order for this sweep. That costs 29 or 53 scores. Every search method then runs the original 12 Adam steps with the cosine learning-rate schedule and no true-angle selection. Uncorrected uses zero angles. Evaluation shares identical intermediate search states and identical refinements within a frame. Timings run each receiver independently.

For each SNR we replayed the old 200 cached COCO codewords with their original continuous draw and computed the linear 95th percentile of the **last pre-refinement score**. This is the loss observable at the requested decision point. Thresholds at 1, 4, 7 and 10 dB were 0.36415404, 0.17974588, 0.09752478 and 0.05527538. The same thresholds carry over to C2.

**Equal resources.** C1 uses the original frame normalization. C2 scales each quadrant independently, even at K = 0. There is no receiver-side restoration of quadrant powers or additional gain header. Absolute quality differences between C1 and C2 include normalization and sampling differences. The proper baseline for each C2 row is inside C2.

For zero-based pilot index j < K the complex channel is 14 + (j mod 2) and the flattened spatial offset in that 8 × 8 channel is (7 + 29j) mod 64. These nested masks remove only pairs from the last four selected real channels. Each block keeps 1,024 − K payload samples, scaled by $\sqrt{(1024-K) / \sum_{i\in D_b}|X_{bi}|^2}$. Each missing coordinate carries a real +1 pilot. Scaling, insertion, energy sums and phase rotation use complex128. Received data are cast to complex64 after adding common noise. The decoder uses zero at missing coordinates and the data score omits these residuals. A change in K affects both erasure and rescaling. The oracle contrast measures their combined payload effect at fixed noise.

| K per quadrant | Payload count and energy | Pilot count and energy | Pilot share |
|---:|---:|---:|---:|
| 0 | 4096 | 0 | 0% |
| 1 | 4092 | 4 | 0.0977% |
| 2 | 4088 | 8 | 0.1953% |
| 4 | 4080 | 16 | 0.3906% |
| 8 | 4064 | 32 | 0.7813% |
| 16 | 4032 | 64 | 1.5625% |

**Pilot receivers.** Pilot ML uses the angle of each block's pilot sum. PilotInit starts at those four angles and immediately refines. Hybrid uses 0123 and 210 on masked payload scores, then picks the more likely of q and q + π independently per block using the pilot sum, then refines. Both Adam receivers use the objective

$$
J(a)=\frac{1}{8192}\left(\sum_{i\in D}|F_S(u)_i-u_i|^2+\sum_{b,m}|e^{-j a_b}Y_{b,m}^{\rm pilot}-1|^2\right).
$$

Here D is the retained set and complex squared magnitude includes both real coordinates. With common AWGN the negative log likelihood of a known sample is proportional to ρ times its squared residual. Treating the cycle prediction as a plug-in payload reference gives equal per-complex-sample coefficients (λ = 1), with common scaling removed for Adam. The pilot term is a physical likelihood. The cycle residual is correlated with the observation and contains model error, so this joint criterion is a surrogate. There is no established exact ML weight for this codec residual.

**RMS metadata.** All primary rows use one 32-bit pre-normalization latent RMS. At K = 0 for RevisitFlip2 and K = 2 for Pilot ML and PilotInit, both search and final decode were also evaluated with nearest-level clipped log quantization (6 and 8 bits), the fixed training arithmetic mean (0 bits), and conditional self-calibration (0 bits). The last method first estimates phase with the training mean, freezes it and selects the lowest cycle loss across that mean and nine log-spaced training-range levels. This costs ten extra forward scores even for ML. Normalization removes the original latent RMS from received power, so noise-subtracted frame power alone cannot recover that variable. All ranges and constants come solely from 3,500 COCO training images separately at each SNR. Header bits are uncoded, error-free and external to the 4,096 complex uses. No protection, signaling or retransmission cost is included. A protected in-band implementation would have to budget that overhead. The oracle CSI is a diagnostic gift with no claimed physical implementation.

**Endpoints and uncertainty.** Wrap phase errors to the principal interval. Failure is any absolute block error ≥45°, fine success requires all four <10°, and a half-turn counts one block ≥135°. Denominators are transmissions for the first two and four times as many blocks for the third. PSNR is averaged in dB, with P5 computed across transmissions. LPIPS uses AlexNet and DINOv2 uses the normalized register-base model CLS feature after the common 224-pixel preprocessing. Within SD is the square root of mean unbiased across-seed PSNR variance at fixed source and SNR. Between SD is the square root of the mean across SNRs of the sample variance of source-specific seed means. The latter includes finite-repeat noise. The JSON also provides its variance correction, subtracting within variance divided by seed count with a floor at zero.

The primary contrast is BottomFirst minus SingleSweep failure rate on the 3,000 main transmissions. We sampled source IDs with replacement within each dataset 5,000 times (seed 415029), keeping all seeds and SNRs together and sharing multiplicities across paired methods. Intervals use percentiles 2.5 and 97.5. Secondary contrasts are descriptive without multiplicity correction. A zero-event bootstrap interval can collapse to zero and cannot establish zero population risk. TV is the plug-in lower bound 2 Pr(|e| < 90°) − 1. K₂ is 4 mean(cos 2e)² / [2ρ mean(sin² 2e)] using block moments per SNR. These finite-sample witnesses can be biased, with TV occasionally negative. Neither is a count of saved pilots. Pilot-assisted witnesses include pilot information. We exclude oracle estimates from these bounds.

**Runtime.** A single A800-SXM4-80GB on physical GPU 2 hosted the frozen receiver. Timing spans GPU-resident observations and a formatted header through phase recovery, missing-data handling, any scale search and final RGB decode. It excludes encoding, channel generation, transfers and quality metrics. At 7 dB every profile uses two warm-ups per batch size then 40 individual frames and six batches of 16, with CUDA synchronization immediately before and after each timed call. Batch-16 throughput divides total frames by total wall time. The latency sample is small, particularly for the adaptive tail, and the reported P95 is descriptive. Batch 1 processes coarse candidates serially. Timing covers this implementation and hardware. Scores count full forward projections, with one further forward and backward per Adam step and one final decoder. No joule estimates are inferred.

## Reading the tables

C1 differences and rescue/harm counts compare the row with SingleSweep. C2 compares with its own K = 0 RevisitFlip2. A rescue changes a failed frame to success, and harm does the reverse. For C2 the number preceding each name is K per quadrant. Half-turn entries are block percentages. TV and K₂ cells give those two estimates in order. Peak pairs are PyTorch allocated memory for batch 1 and 16 including the resident codec models. All timing tables refer to 7 dB. The PSNR decomposition uses signed mean differences. Puncture equals matched oracle minus K = 0 oracle, synchronization equals the row minus matched oracle, and total is their sum.
## C1 main phase recovery

| Receiver | Failures | Fail % [95% CI] | Δ pp [95% CI] | Fine % | Half-turn % | Rescued ∕ harmed |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 2988 | 99.60 [99.37, 99.80] | 95.03 [93.40, 96.57] | 0.00 | 25.38 | 0 / 2851 |
| SingleSweep | 137 | 4.57 [3.03, 6.17] | 0.00 [0.00, 0.00] | 89.43 | 0.76 | 0 / 0 |
| BottomFirst | 108 | 3.60 [2.37, 5.00] | -0.97 [-2.00, 0.10] | 90.53 | 0.56 | 75 / 46 |
| Flip2 | 82 | 2.73 [1.63, 4.00] | -1.83 [-2.67, -1.13] | 90.87 | 0.22 | 57 / 2 |
| Revisit | 12 | 0.40 [0.13, 0.70] | -4.17 [-5.73, -2.70] | 93.70 | 0.04 | 127 / 2 |
| RevisitFlip2 | 10 | 0.33 [0.10, 0.63] | -4.23 [-5.83, -2.73] | 93.67 | 0.02 | 129 / 2 |
| AdaptiveAlarm | 54 | 1.80 [0.97, 2.77] | -2.77 [-4.23, -1.40] | 92.13 | 0.27 | 108 / 25 |
| Oracle CSI | 0 | 0.00 [0.00, 0.00] | -4.57 [-6.17, -3.03] | 100.00 | 0.00 | 137 / 0 |

## C1 main image quality

| Receiver | Mean dB | P5 dB | LPIPS ↓ | DINO ↑ | Within SD | Between SD |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 10.262 | 5.574 | 0.585 | 0.198 | 2.803 | 2.031 |
| SingleSweep | 26.160 | 18.757 | 0.215 | 0.770 | 2.894 | 4.044 |
| BottomFirst | 26.351 | 19.643 | 0.212 | 0.771 | 2.645 | 3.958 |
| Flip2 | 26.529 | 20.036 | 0.210 | 0.774 | 1.976 | 3.779 |
| Revisit | 26.853 | 20.692 | 0.206 | 0.777 | 0.673 | 3.648 |
| RevisitFlip2 | 26.867 | 20.693 | 0.206 | 0.777 | 0.385 | 3.641 |
| AdaptiveAlarm | 26.661 | 20.288 | 0.209 | 0.774 | 1.578 | 3.853 |
| Oracle CSI | 26.954 | 20.753 | 0.205 | 0.779 | 0.142 | 3.605 |

## C1 main failure rates (%)

| Receiver | COCO | OpenImages | 4 dB | 7 dB | 10 dB |
|---|---:|---:|---:|---:|---:|
| Uncorrected | 99.50 | 99.75 | 99.70 | 99.80 | 99.30 |
| SingleSweep | 4.83 | 4.17 | 7.00 | 4.30 | 2.40 |
| BottomFirst | 4.06 | 2.92 | 5.20 | 3.30 | 2.30 |
| Flip2 | 2.78 | 2.67 | 4.20 | 2.30 | 1.70 |
| Revisit | 0.61 | 0.08 | 1.00 | 0.20 | 0.00 |
| RevisitFlip2 | 0.50 | 0.08 | 1.00 | 0.00 | 0.00 |
| AdaptiveAlarm | 2.22 | 1.17 | 3.20 | 1.60 | 0.60 |
| Oracle CSI | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## C1 main all blocks within 10° (%)

| Receiver | COCO | OpenImages | 4 dB | 7 dB | 10 dB |
|---|---:|---:|---:|---:|---:|
| Uncorrected | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| SingleSweep | 88.28 | 91.17 | 83.70 | 90.60 | 94.00 |
| BottomFirst | 89.50 | 92.08 | 85.50 | 92.10 | 94.00 |
| Flip2 | 90.00 | 92.17 | 85.50 | 92.40 | 94.70 |
| Revisit | 93.11 | 94.58 | 89.30 | 95.00 | 96.80 |
| RevisitFlip2 | 93.11 | 94.50 | 89.30 | 95.10 | 96.60 |
| AdaptiveAlarm | 91.22 | 93.50 | 87.40 | 93.20 | 95.80 |
| Oracle CSI | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

## C1 main TV lower bound and K₂

| Receiver | 4 dB | 7 dB | 10 dB |
|---|---:|---:|---:|
| Uncorrected | -0.0430 / 0.00 | 0.0145 / 0.00 | -0.0060 / 0.00 |
| SingleSweep | 0.9640 / 22.24 | 0.9790 / 15.43 | 0.9905 / 8.96 |
| BottomFirst | 0.9755 / 24.13 | 0.9850 / 16.23 | 0.9905 / 9.30 |
| Flip2 | 0.9825 / 23.65 | 0.9910 / 16.22 | 0.9950 / 9.29 |
| Revisit | 0.9955 / 29.16 | 0.9985 / 19.60 | 1.0000 / 10.21 |
| RevisitFlip2 | 0.9960 / 29.13 | 1.0000 / 19.76 | 1.0000 / 10.19 |
| AdaptiveAlarm | 0.9850 / 26.19 | 0.9925 / 17.95 | 0.9975 / 9.93 |

## C1 main receiver cost

| Receiver | Scores | Steps | P50 ms | P95 ms | B16 ms per frame | B16 fps | Peak GiB 1 ∕ 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uncorrected | 0.00 | 0 | 8.78 | 8.88 | 2.18 | 458.85 | 0.36 / 2.13 |
| SingleSweep | 29.00 | 12 | 1053.14 | 1077.03 | 171.29 | 5.84 | 0.58 / 5.44 |
| BottomFirst | 29.00 | 12 | 1076.86 | 1131.46 | 171.31 | 5.84 | 0.58 / 5.44 |
| Flip2 | 32.00 | 12 | 1161.83 | 1206.77 | 180.65 | 5.54 | 0.58 / 5.44 |
| Revisit | 50.00 | 12 | 1468.35 | 1509.01 | 236.26 | 4.23 | 0.58 / 5.44 |
| RevisitFlip2 | 53.00 | 12 | 1527.81 | 1565.19 | 245.57 | 4.07 | 0.58 / 5.44 |
| AdaptiveAlarm | 30.62 | 12 | 1082.01 | 1148.12 | 190.44 | 5.25 | 0.58 / 5.44 |
| Oracle CSI | 0.00 | 0 | 8.74 | 9.42 | 2.18 | 457.80 | 0.37 / 2.13 |

## C1 stress at 1 dB phase recovery

| Receiver | Failures | Fail % [95% CI] | Δ pp [95% CI] | Fine % | Half-turn % | Rescued ∕ harmed |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 299 | 99.67 [99.00, 100.00] | 72.00 [65.33, 78.33] | 0.00 | 24.75 | 0 / 216 |
| SingleSweep | 83 | 27.67 [21.33, 34.33] | 0.00 [0.00, 0.00] | 50.67 | 3.42 | 0 / 0 |
| BottomFirst | 74 | 24.67 [18.33, 31.67] | -3.00 [-7.67, 1.67] | 50.33 | 3.25 | 26 / 17 |
| Flip2 | 80 | 26.67 [20.33, 33.33] | -1.00 [-2.67, 0.67] | 50.67 | 3.17 | 5 / 2 |
| Revisit | 68 | 22.67 [16.67, 29.33] | -5.00 [-8.01, -2.00] | 52.00 | 2.50 | 20 / 5 |
| RevisitFlip2 | 68 | 22.67 [16.67, 29.33] | -5.00 [-8.33, -1.67] | 52.33 | 2.50 | 20 / 5 |
| AdaptiveAlarm | 69 | 23.00 [16.33, 30.00] | -4.67 [-9.00, -0.33] | 52.00 | 2.83 | 28 / 14 |
| Oracle CSI | 0 | 0.00 [0.00, 0.00] | -27.67 [-34.33, -21.33] | 100.00 | 0.00 | 83 / 0 |

## C1 stress at 1 dB image quality

| Receiver | Mean dB | P5 dB | LPIPS ↓ | DINO ↑ | Within SD | Between SD |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 10.415 | 5.909 | 0.628 | 0.112 | 2.423 | 2.050 |
| SingleSweep | 21.325 | 9.084 | 0.352 | 0.515 | 3.587 | 5.739 |
| BottomFirst | 21.470 | 9.469 | 0.347 | 0.520 | 2.948 | 5.811 |
| Flip2 | 21.493 | 9.419 | 0.349 | 0.518 | 3.316 | 5.756 |
| Revisit | 21.796 | 9.491 | 0.344 | 0.527 | 3.015 | 5.617 |
| RevisitFlip2 | 21.831 | 9.491 | 0.344 | 0.527 | 2.887 | 5.642 |
| AdaptiveAlarm | 21.705 | 9.469 | 0.344 | 0.522 | 2.673 | 5.867 |
| Oracle CSI | 23.568 | 17.361 | 0.296 | 0.594 | 0.443 | 3.791 |

## C1 stress at 1 dB TV lower bound and K₂

| Receiver | 1 dB |
|---|---:|
| Uncorrected | 0.0033 / 0.00 |
| SingleSweep | 0.8250 / 10.37 |
| BottomFirst | 0.8283 / 10.63 |
| Flip2 | 0.8317 / 10.69 |
| Revisit | 0.8500 / 11.44 |
| RevisitFlip2 | 0.8500 / 11.45 |
| AdaptiveAlarm | 0.8383 / 10.75 |

## C2 equal resources phase recovery

| Receiver | Failures | Fail % [95% CI] | Δ pp [95% CI] | Fine % | Half-turn % | Rescued ∕ harmed |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Puncture oracle | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 100.00 | 0.00 | 24 / 0 |
| 0 · AdaptiveAlarm | 27 | 3.00 [0.78, 6.11] | 0.33 [0.00, 0.78] | 88.89 | 0.39 | 0 / 3 |
| 0 · RevisitFlip2 | 24 | 2.67 [0.44, 5.78] | 0.00 [0.00, 0.00] | 89.67 | 0.28 | 0 / 0 |
| 1 · Puncture oracle | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 100.00 | 0.00 | 24 / 0 |
| 1 · Pilot ML | 135 | 15.00 [12.89, 17.11] | 12.33 [8.22, 15.67] | 4.89 | 0.14 | 20 / 131 |
| 1 · PilotInit + Adam | 59 | 6.56 [5.11, 8.22] | 3.89 [0.56, 6.67] | 72.78 | 0.22 | 21 / 56 |
| 1 · Hybrid sign | 30 | 3.33 [1.56, 5.89] | 0.67 [-1.33, 2.22] | 88.00 | 0.39 | 10 / 16 |
| 2 · Puncture oracle | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 100.00 | 0.00 | 24 / 0 |
| 2 · Pilot ML | 23 | 2.56 [1.67, 3.56] | -0.11 [-3.33, 2.44] | 13.89 | 0.03 | 24 / 23 |
| 2 · PilotInit + Adam | 10 | 1.11 [0.56, 1.78] | -1.56 [-4.44, 0.56] | 82.22 | 0.03 | 22 / 8 |
| 2 · Hybrid sign | 17 | 1.89 [0.33, 4.44] | -0.78 [-2.78, 0.56] | 89.22 | 0.08 | 11 / 4 |
| 4 · Puncture oracle | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 100.00 | 0.00 | 24 / 0 |
| 4 · Pilot ML | 4 | 0.44 [0.11, 0.89] | -2.22 [-5.44, 0.11] | 34.00 | 0.00 | 24 / 4 |
| 4 · PilotInit + Adam | 1 | 0.11 [0.00, 0.33] | -2.56 [-5.67, -0.22] | 91.00 | 0.00 | 24 / 1 |
| 4 · Hybrid sign | 15 | 1.67 [0.22, 4.22] | -1.00 [-3.00, 0.22] | 89.11 | 0.03 | 11 / 2 |
| 8 · Puncture oracle | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 100.00 | 0.00 | 24 / 0 |
| 8 · Pilot ML | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 59.78 | 0.00 | 24 / 0 |
| 8 · PilotInit + Adam | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 94.56 | 0.00 | 24 / 0 |
| 16 · Puncture oracle | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 100.00 | 0.00 | 24 / 0 |
| 16 · Pilot ML | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 83.22 | 0.00 | 24 / 0 |
| 16 · PilotInit + Adam | 0 | 0.00 [0.00, 0.00] | -2.67 [-5.78, -0.44] | 97.11 | 0.00 | 24 / 0 |

## C2 equal resources image quality

| Receiver | Mean dB | P5 dB | LPIPS ↓ | DINO ↑ | Within SD | Between SD |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Puncture oracle | 25.509 | 20.105 | 0.224 | 0.749 | 0.184 | 3.291 |
| 0 · AdaptiveAlarm | 25.175 | 19.505 | 0.231 | 0.743 | 1.072 | 3.776 |
| 0 · RevisitFlip2 | 25.218 | 19.569 | 0.230 | 0.744 | 0.696 | 3.751 |
| 1 · Puncture oracle | 25.499 | 20.094 | 0.225 | 0.749 | 0.183 | 3.288 |
| 1 · Pilot ML | 23.406 | 15.169 | 0.264 | 0.679 | 2.619 | 3.231 |
| 1 · PilotInit + Adam | 24.750 | 16.481 | 0.235 | 0.730 | 2.492 | 3.421 |
| 1 · Hybrid sign | 25.100 | 19.319 | 0.231 | 0.742 | 1.671 | 3.680 |
| 2 · Puncture oracle | 25.490 | 20.086 | 0.225 | 0.749 | 0.183 | 3.285 |
| 2 · Pilot ML | 24.612 | 18.667 | 0.243 | 0.718 | 1.479 | 3.264 |
| 2 · PilotInit + Adam | 25.290 | 19.571 | 0.228 | 0.744 | 1.342 | 3.269 |
| 2 · Hybrid sign | 25.257 | 19.620 | 0.230 | 0.744 | 0.926 | 3.586 |
| 4 · Puncture oracle | 25.470 | 20.079 | 0.225 | 0.748 | 0.187 | 3.285 |
| 4 · Pilot ML | 25.082 | 19.504 | 0.234 | 0.734 | 0.791 | 3.272 |
| 4 · PilotInit + Adam | 25.429 | 19.995 | 0.226 | 0.746 | 0.309 | 3.300 |
| 4 · Hybrid sign | 25.262 | 19.716 | 0.230 | 0.744 | 0.645 | 3.623 |
| 8 · Puncture oracle | 25.427 | 20.036 | 0.227 | 0.747 | 0.199 | 3.281 |
| 8 · Pilot ML | 25.264 | 19.831 | 0.231 | 0.741 | 0.276 | 3.277 |
| 8 · PilotInit + Adam | 25.410 | 20.037 | 0.227 | 0.746 | 0.217 | 3.291 |
| 16 · Puncture oracle | 25.340 | 20.003 | 0.229 | 0.744 | 0.239 | 3.272 |
| 16 · Pilot ML | 25.252 | 19.947 | 0.231 | 0.740 | 0.350 | 3.273 |
| 16 · PilotInit + Adam | 25.326 | 19.985 | 0.230 | 0.743 | 0.228 | 3.281 |

## C2 equal resources failure rates (%)

| Receiver | COCO | OpenImages | 4 dB | 7 dB | 10 dB |
|---|---:|---:|---:|---:|---:|
| 0 · Puncture oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0 · AdaptiveAlarm | 4.44 | 0.83 | 5.33 | 1.67 | 2.00 |
| 0 · RevisitFlip2 | 4.26 | 0.28 | 4.33 | 1.67 | 2.00 |
| 1 · Puncture oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 · Pilot ML | 15.19 | 14.72 | 32.67 | 12.33 | 0.00 |
| 1 · PilotInit + Adam | 6.30 | 6.94 | 17.00 | 2.67 | 0.00 |
| 1 · Hybrid sign | 4.26 | 1.94 | 6.67 | 2.33 | 1.00 |
| 2 · Puncture oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 · Pilot ML | 1.85 | 3.61 | 7.67 | 0.00 | 0.00 |
| 2 · PilotInit + Adam | 0.74 | 1.67 | 3.33 | 0.00 | 0.00 |
| 2 · Hybrid sign | 2.96 | 0.28 | 3.67 | 1.00 | 1.00 |
| 4 · Puncture oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 4 · Pilot ML | 0.56 | 0.28 | 1.33 | 0.00 | 0.00 |
| 4 · PilotInit + Adam | 0.19 | 0.00 | 0.33 | 0.00 | 0.00 |
| 4 · Hybrid sign | 2.78 | 0.00 | 3.00 | 1.00 | 1.00 |
| 8 · Puncture oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8 · Pilot ML | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 8 · PilotInit + Adam | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 16 · Puncture oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 16 · Pilot ML | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 16 · PilotInit + Adam | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## C2 equal resources all blocks within 10° (%)

| Receiver | COCO | OpenImages | 4 dB | 7 dB | 10 dB |
|---|---:|---:|---:|---:|---:|
| 0 · Puncture oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 0 · AdaptiveAlarm | 86.11 | 93.06 | 83.00 | 92.00 | 91.67 |
| 0 · RevisitFlip2 | 86.67 | 94.17 | 84.00 | 92.67 | 92.33 |
| 1 · Puncture oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 1 · Pilot ML | 5.19 | 4.44 | 1.33 | 1.67 | 11.67 |
| 1 · PilotInit + Adam | 70.74 | 75.83 | 51.00 | 78.33 | 89.00 |
| 1 · Hybrid sign | 85.37 | 91.94 | 81.00 | 91.67 | 91.33 |
| 2 · Puncture oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 2 · Pilot ML | 14.26 | 13.33 | 3.33 | 9.00 | 29.33 |
| 2 · PilotInit + Adam | 80.00 | 85.56 | 67.33 | 85.00 | 94.33 |
| 2 · Hybrid sign | 86.48 | 93.33 | 83.33 | 92.33 | 92.00 |
| 4 · Puncture oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 4 · Pilot ML | 34.26 | 33.61 | 11.67 | 28.67 | 61.67 |
| 4 · PilotInit + Adam | 88.70 | 94.44 | 80.00 | 96.00 | 97.00 |
| 4 · Hybrid sign | 85.74 | 94.17 | 83.00 | 92.33 | 92.00 |
| 8 · Puncture oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 8 · Pilot ML | 57.78 | 62.78 | 28.33 | 63.00 | 88.00 |
| 8 · PilotInit + Adam | 92.78 | 97.22 | 88.33 | 97.67 | 97.67 |
| 16 · Puncture oracle | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| 16 · Pilot ML | 83.70 | 82.50 | 60.00 | 91.33 | 98.33 |
| 16 · PilotInit + Adam | 95.93 | 98.89 | 95.00 | 98.33 | 98.00 |

## C2 equal resources TV lower bound and K₂

| Receiver | 4 dB | 7 dB | 10 dB |
|---|---:|---:|---:|
| 0 · AdaptiveAlarm | 0.9700 / 22.77 | 0.9900 / 16.75 | 0.9900 / 8.66 |
| 0 · RevisitFlip2 | 0.9767 / 24.29 | 0.9917 / 17.57 | 0.9900 / 8.77 |
| 1 · Pilot ML | 0.9833 / 0.88 | 0.9967 / 0.90 | 1.0000 / 1.01 |
| 1 · PilotInit + Adam | 0.9633 / 8.79 | 0.9933 / 10.04 | 1.0000 / 8.50 |
| 1 · Hybrid sign | 0.9733 / 23.99 | 0.9917 / 18.22 | 0.9967 / 9.34 |
| 2 · Pilot ML | 0.9967 / 1.89 | 1.0000 / 1.84 | 1.0000 / 2.07 |
| 2 · PilotInit + Adam | 0.9950 / 16.94 | 1.0000 / 16.18 | 1.0000 / 14.84 |
| 2 · Hybrid sign | 0.9883 / 25.89 | 0.9983 / 19.04 | 0.9983 / 9.36 |
| 4 · Pilot ML | 1.0000 / 3.94 | 1.0000 / 3.95 | 1.0000 / 4.16 |
| 4 · PilotInit + Adam | 1.0000 / 26.55 | 1.0000 / 29.54 | 1.0000 / 22.08 |
| 4 · Hybrid sign | 0.9917 / 25.59 | 0.9967 / 18.97 | 0.9983 / 9.41 |
| 8 · Pilot ML | 1.0000 / 7.88 | 1.0000 / 8.32 | 1.0000 / 8.33 |
| 8 · PilotInit + Adam | 1.0000 / 40.07 | 1.0000 / 42.84 | 1.0000 / 25.49 |
| 16 · Pilot ML | 1.0000 / 15.74 | 1.0000 / 16.27 | 1.0000 / 15.53 |
| 16 · PilotInit + Adam | 1.0000 / 52.05 | 1.0000 / 46.41 | 1.0000 / 26.11 |

## C2 equal resources receiver cost

| Receiver | Scores | Steps | P50 ms | P95 ms | B16 ms per frame | B16 fps | Peak GiB 1 ∕ 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 · Puncture oracle | 0.00 | 0 | 8.70 | 8.87 | 2.18 | 458.39 | 0.35 / 2.11 |
| 0 · AdaptiveAlarm | 33.40 | 12 | 1075.54 | 1529.61 | 199.67 | 5.01 | 0.56 / 5.42 |
| 0 · RevisitFlip2 | 53.00 | 12 | 1555.17 | 1606.86 | 245.50 | 4.07 | 0.56 / 5.42 |
| 1 · Puncture oracle | 0.00 | 0 | 8.87 | 9.50 | 2.20 | 454.77 | 0.35 / 2.11 |
| 1 · Pilot ML | 0.00 | 0 | 8.86 | 8.99 | 2.21 | 451.98 | 0.35 / 2.11 |
| 1 · PilotInit + Adam | 0.00 | 12 | 541.91 | 593.95 | 81.70 | 12.24 | 0.56 / 5.42 |
| 1 · Hybrid sign | 50.00 | 12 | 1505.82 | 1548.03 | 236.44 | 4.23 | 0.56 / 5.42 |
| 2 · Puncture oracle | 0.00 | 0 | 8.94 | 13.81 | 2.20 | 454.29 | 0.35 / 2.11 |
| 2 · Pilot ML | 0.00 | 0 | 8.97 | 9.57 | 2.20 | 454.73 | 0.35 / 2.11 |
| 2 · PilotInit + Adam | 0.00 | 12 | 535.82 | 549.23 | 81.68 | 12.24 | 0.56 / 5.42 |
| 2 · Hybrid sign | 50.00 | 12 | 1482.91 | 1505.31 | 236.41 | 4.23 | 0.56 / 5.42 |
| 4 · Puncture oracle | 0.00 | 0 | 9.05 | 10.18 | 2.20 | 454.69 | 0.35 / 2.11 |
| 4 · Pilot ML | 0.00 | 0 | 9.17 | 10.11 | 2.21 | 453.21 | 0.35 / 2.11 |
| 4 · PilotInit + Adam | 0.00 | 12 | 543.30 | 583.75 | 81.69 | 12.24 | 0.56 / 5.42 |
| 4 · Hybrid sign | 50.00 | 12 | 1497.22 | 1511.27 | 236.41 | 4.23 | 0.56 / 5.42 |
| 8 · Puncture oracle | 0.00 | 0 | 9.00 | 9.18 | 2.19 | 456.57 | 0.35 / 2.11 |
| 8 · Pilot ML | 0.00 | 0 | 8.99 | 9.14 | 2.20 | 454.22 | 0.35 / 2.11 |
| 8 · PilotInit + Adam | 0.00 | 12 | 556.13 | 568.34 | 81.69 | 12.24 | 0.56 / 5.42 |
| 16 · Puncture oracle | 0.00 | 0 | 9.11 | 12.68 | 2.20 | 454.01 | 0.35 / 2.11 |
| 16 · Pilot ML | 0.00 | 0 | 9.16 | 10.31 | 2.20 | 455.39 | 0.35 / 2.11 |
| 16 · PilotInit + Adam | 0.00 | 12 | 559.34 | 574.95 | 81.75 | 12.23 | 0.56 / 5.42 |

## C2 paired PSNR decomposition (dB)

| Receiver | Puncture | Synchronization | Sync 95% CI | Total |
|---|---:|---:|---:|---:|
| 0 · Puncture oracle | 0.000 | 0.000 | [0.0000, 0.0000] | 0.000 |
| 0 · AdaptiveAlarm | 0.000 | -0.334 | [-0.6643, -0.1080] | -0.334 |
| 0 · RevisitFlip2 | 0.000 | -0.291 | [-0.6217, -0.0736] | -0.291 |
| 1 · Puncture oracle | -0.010 | 0.000 | [0.0000, 0.0000] | -0.010 |
| 1 · Pilot ML | -0.010 | -2.093 | [-2.2996, -1.9023] | -2.103 |
| 1 · PilotInit + Adam | -0.010 | -0.749 | [-0.9349, -0.5833] | -0.759 |
| 1 · Hybrid sign | -0.010 | -0.399 | [-0.7043, -0.2072] | -0.409 |
| 2 · Puncture oracle | -0.019 | 0.000 | [0.0000, 0.0000] | -0.019 |
| 2 · Pilot ML | -0.019 | -0.878 | [-0.9724, -0.7904] | -0.897 |
| 2 · PilotInit + Adam | -0.019 | -0.201 | [-0.2895, -0.1233] | -0.220 |
| 2 · Hybrid sign | -0.019 | -0.233 | [-0.5206, -0.0755] | -0.252 |
| 4 · Puncture oracle | -0.039 | 0.000 | [0.0000, 0.0000] | -0.039 |
| 4 · Pilot ML | -0.039 | -0.389 | [-0.4472, -0.3360] | -0.428 |
| 4 · PilotInit + Adam | -0.039 | -0.041 | [-0.0609, -0.0254] | -0.080 |
| 4 · Hybrid sign | -0.039 | -0.209 | [-0.4861, -0.0589] | -0.247 |
| 8 · Puncture oracle | -0.082 | 0.000 | [0.0000, 0.0000] | -0.082 |
| 8 · Pilot ML | -0.082 | -0.163 | [-0.1807, -0.1469] | -0.245 |
| 8 · PilotInit + Adam | -0.082 | -0.018 | [-0.0277, -0.0070] | -0.100 |
| 16 · Puncture oracle | -0.169 | 0.000 | [0.0000, 0.0000] | -0.169 |
| 16 · Pilot ML | -0.169 | -0.088 | [-0.1064, -0.0743] | -0.257 |
| 16 · PilotInit + Adam | -0.169 | -0.014 | [-0.0244, -0.0016] | -0.183 |

## C2 RMS audit

| Receiver | RMS | Bits | Fail % | Fine % | Mean dB | P5 dB | Δ dB vs float [95% CI] | RMS MAE | P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 · RevisitFlip2 | Float32 | 32 | 2.67 | 89.67 | 25.218 | 19.569 | 0.000 [0.0000, 0.0000] | 0.0000 | 1555.17 |
| 0 · RevisitFlip2 | Log 6 | 6 | 2.78 | 90.00 | 25.201 | 19.528 | -0.017 [-0.0478, -0.0005] | 0.0145 | 1560.66 |
| 0 · RevisitFlip2 | Log 8 | 8 | 2.78 | 89.33 | 25.203 | 19.530 | -0.015 [-0.0457, 0.0003] | 0.0034 | 1547.14 |
| 0 · RevisitFlip2 | Train mean | 0 | 4.44 | 85.78 | 23.757 | 16.358 | -1.462 [-2.0057, -0.9998] | 0.3427 | 1564.45 |
| 0 · RevisitFlip2 | Self-calibrated | 0 | 4.44 | 85.78 | 21.834 | 16.183 | -3.384 [-4.0064, -2.8306] | 0.7994 | 1767.16 |
| 2 · Pilot ML | Float32 | 32 | 2.56 | 13.89 | 24.612 | 18.667 | 0.000 [0.0000, 0.0000] | 0.0000 | 8.97 |
| 2 · Pilot ML | Log 6 | 6 | 2.56 | 13.89 | 24.608 | 18.670 | -0.004 [-0.0073, 0.0001] | 0.0145 | 9.28 |
| 2 · Pilot ML | Log 8 | 8 | 2.56 | 13.89 | 24.612 | 18.667 | -0.000 [-0.0009, 0.0008] | 0.0034 | 9.09 |
| 2 · Pilot ML | Train mean | 0 | 2.56 | 13.89 | 23.508 | 16.638 | -1.104 [-1.4591, -0.7909] | 0.3427 | 8.99 |
| 2 · Pilot ML | Self-calibrated | 0 | 2.56 | 13.89 | 21.316 | 16.406 | -3.296 [-3.8284, -2.7952] | 0.9099 | 202.68 |
| 2 · PilotInit + Adam | Float32 | 32 | 1.11 | 82.22 | 25.290 | 19.571 | 0.000 [0.0000, 0.0000] | 0.0000 | 535.82 |
| 2 · PilotInit + Adam | Log 6 | 6 | 1.00 | 82.78 | 25.298 | 19.596 | 0.008 [-0.0019, 0.0235] | 0.0145 | 536.78 |
| 2 · PilotInit + Adam | Log 8 | 8 | 1.22 | 82.44 | 25.286 | 19.569 | -0.003 [-0.0133, 0.0028] | 0.0034 | 537.20 |
| 2 · PilotInit + Adam | Train mean | 0 | 1.22 | 79.00 | 24.088 | 17.699 | -1.201 [-1.5715, -0.8675] | 0.3427 | 537.05 |
| 2 · PilotInit + Adam | Self-calibrated | 0 | 1.22 | 79.00 | 22.035 | 17.423 | -3.254 [-3.7784, -2.7629] | 0.8109 | 731.46 |

## Reproduction and audit trail

Run `bash reproduce.sh` from this directory on the designated GPU 2 host with the original read-only model and dataset assets. The launcher pins CUDA visibility, the specified interpreter and offline mode. The pipeline reuses completed local cache entries. For an independent run, use a fresh copy of the scripts and plan under the same repository layout with an empty local cache. GPU kernels and timing may differ across software or hardware revisions. The paper tables above record the completed run. The table generator writes a new copy to `cache/tables.md`.

- [Calibration](calibrate.py), [data and power accounting](data.py), [search primitives](base.py) and [receivers](receiver.py) implement the frozen plan.
- [Evaluation](evaluate.py) and [latency](latency.py) separate paired quality measurements from standalone wall-clock trials.
- [Aggregation](summarize.py), [verification](verify.py) and [figure and tables](exhibit.py) produce the numerical and visual outputs. Verification regenerates the waveforms, checks masks, oracle and pilot estimates, validates RMS regime constraints, and recomputes frame counts, image metrics and timing percentiles from exported records.
- The JSON sections `C1`, `stress` and `C2` include paired contrasts, per-SNR and per-dataset results. The `raw` section holds truth, receiver estimates, RMS, source indices and per-frame metrics in seed-major order. The `timings` section contains the individual measurements and sampled row indices. The `diagnostic` section provides all calibration losses and per-SNR training ranges. The provenance hashes allow checking the exact input and code versions.
