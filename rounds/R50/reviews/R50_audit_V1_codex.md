# R50-AUDIT-V1 — Independent hostile audit

## 1. Verdict

**`PASS_WITH_AMENDMENTS`**

The submitted Stage 2 numerical results are reproducible. I found no holdout leakage, receiver oracle access, incorrect channel billing, PCA indexing inversion, or defective SCL partial-sum propagation.

Four findings require substantive amendments before scientific acceptance.

- **Every observed Regime A Polar CRC pass at −2 dB was an undetected payload error.**
- The conditional entropy experiment measures empirical model cross-entropy and ideal coding lengths. It does not demonstrate an implemented lossless arithmetic codec.
- The two 64-image cohorts use materially different selection criteria.
- Regime A lacks a robust overall semantic winner. Regime B demonstrates substantial semantic gains from protecting the coarse prefix.

The audit was read-only, using the specified frozen Python environment and **0.0 GPU-min**. No files were modified, committed, or pushed.

---

## 2. Dataset hygiene and holdout isolation

| Independent verification | Result |
|---|---:|
| Dataset rows | 128 |
| Unique image IDs | 128 |
| Unique filenames | 128 |
| Unique SHA-256 values | 128 |
| R45_DEV64 | 64 |
| FRESH64 | 64 |
| Historical overlap | **0/3,057** |
| Reserved confirmation filename overlap | **0/128** |
| FRESH64 overlap with R25 FIT+DEV | 0/80 |
| Selected image SHA-256 matches | **128/128** |
| MCQ target and distractor metadata checks | 128/128 |

I independently reconstructed the historical exclusion set from COCO annotation identifiers and the historical permutation rules. I checked the reserved-name intersection before accessing any selected image.

**Isolation attestation:** No reserved COCO confirmation image or prohibited ALOI confirmation artifact was opened, listed, inspected, or hashed.

### Dataset qualification requiring amendment

`R50_RESEARCH_DESIGN.md:32–33` describes the additional images as following the same selection rules. The implementation differs.

- `run_r50_v1.py:154–171` inherits the R25 DEV cohort.
- `run_r50_v1.py:173–230` selects fresh images using single-object crop visibility.
- `experiments/R25-P1_var_causal_spillover/run_r25_p1.py:546–590` requires two distinct, sufficiently separated objects and spatial exclusion conditions.

Independent metadata checks found:

| Property | R45_DEV64 | FRESH64 |
|---|---:|---:|
| Images containing fewer than two annotated categories | 0 | 18 |
| Meet the historical necessary two-object size/gap condition with the selected target | 64 | 0 |
| Median largest target bounding-box crop fraction | 16.54% | 21.25% |

This is a **cohort-selection discrepancy**. The within-image arm comparisons remain interpretable, but the pooled dataset cannot be characterized as 128 identically selected examples.

---

## 3. Independent raw-CSV recomputation and codec verification

### 3.1 Numerical integrity

I reconstructed the results directly from `r50_v1_per_image.csv`, keyed by image ID, SNR and arm, using independent bootstrap indexing and exact binomial-tail enumeration.

The CSV contains exactly **5,376 records**, with complete, duplicate-free coverage of all 42 image-condition groups.

| Recomputed quantity | Coverage | Maximum absolute error |
|---|---:|---:|
| Arm statistics and confidence intervals | 42 groups, 840 numeric fields | **0** |
| Paired contrasts | 36 contrasts, 360 numeric fields | **5.551115123125783 × 10⁻¹⁷** |
| Polar CRC statistics | 36 numeric fields | **0** |
| Conditional entropy CSV against JSON | 80 numeric fields | **0** |
| All submitted bootstrap endpoints | 648 endpoints | **0** |

**Overall recomputation `max_abs_err = 5.551115123125783e-17`.**

The three nonzero discrepancies are negligible floating-point differences in McNemar probabilities. Every transition count, mean, net change and submitted confidence interval reproduced.

The bootstrap used PCG64 seed 5002, 10,000 draws, 128 paired images and linear percentile interpolation. I additionally evaluated all 129 within-regime pairwise comparisons, including comparisons absent from the submitted contrast list.

### 3.2 Polar codec

**Algebraic and empirical verification passed.**

| Configuration | Mother length | Transmitted | Payload + CRC | Effective coded rate |
|---|---:|---:|---:|---:|
| A6/A7 | 512 | 432 | 288 + 8 | 0.685185 |
| B5 | 1,024 | 1,092 | 660 + 16 | 0.619048 |
| B6 | 1,024 | 1,092 | 360 + 16 | 0.344322 |

For shortening, the implemented transform satisfies

\[
x_j=\bigoplus_{i:(i\mathbin{\&}j)=j}u_i.
\]

Every contributing \(i\) satisfies \(i\ge j\). Freezing all \(u_i\) with \(i\ge432\) therefore guarantees \(x_{432:512}=0\) for arbitrary payloads.

I independently verified the complete generator-matrix basis for both mother lengths, CRC polynomial division, noiseless recovery and repeated-symbol combining.

For repetition, the first 68 coded symbols are transmitted twice, and their corresponding channel LLRs are summed exactly.

**SCL verification**

- Independently reconstructed the decoder LLR descent and partial sums at all 2,560 leaf positions across the three configurations.
- Verified final path metrics against independently re-encoded candidate codewords.
- Demonstrated that identical received hard signs with different reliability magnitudes can select different correct payloads in all three configurations.
- Independently verified CRC candidate selection on 192 noisy decodes, including 26 selections beyond the minimum-metric unrestricted candidate and two lists containing multiple CRC-valid candidates.

No oracle access was identified.

### 3.3 False CRC passes — critical finding

I performed 1,024 independent random-payload AWGN trials per registered configuration and low-SNR operating point.

| Codec | SNR | Correct payloads | False CRC passes | Undetected error rate |
|---|---:|---:|---:|---:|
| 288 + CRC8 | −2 | 1 | **72** | **7.0313%** |
| 288 + CRC8 | 0 | 725 | **15** | **1.4648%** |
| 660 + CRC16 | −2 | 0 | 0 | 0/1,024 |
| 660 + CRC16 | 0 | 976 | 0 | 0/1,024 |
| 360 + CRC16 | −2 | 1,024 | 0 | 0/1,024 |
| 360 + CRC16 | 0 | 1,024 | 0 | 0/1,024 |

Zero observed errors still permits an approximately 0.292% one-sided 95% upper bound with 1,024 trials.

#### Replay of the actual selected images

I loaded the frozen VAE and VAR weights on CPU, independently obtained the selected-image payloads, and replayed seed 5010 channel noise.

With explicit token-ID tie ordering for the FP16 rank table, the independent replay matched **all 1,536 submitted Polar CRC flags**.

Entries below are **CRC passes / incorrect accepted payloads**, each out of 128 images.

| Arm | −2 dB | 0 dB | +2 dB |
|---|---:|---:|---:|
| A6 Top256Rank | **3 / 3** | **94 / 1** | 128 / 0 |
| A7 Subset24 | **7 / 7** | **98 / 2** | 128 / 0 |
| B5 UEP s1–5 | 0 / 0 | 123 / 0 | 128 / 0 |
| B6 UEP s1–4 | 128 / 0 | 128 / 0 | 128 / 0 |

The raw CSV independently corroborates the 13 incorrect accepted Regime A frames through discrepancies against their corresponding +2 dB reconstructions.

**At −2 dB, A6 and A7 delivered zero correctly decoded payloads.** A7's three additional YN successes over Prior Only arose entirely from incorrectly accepted packets.

This invalidates any interpretation of A7's nominal −2 dB readability lead as successful digital information recovery.

---

## 4. Code, channel-accounting and methodological findings

### 4.1 Findings that passed

| Check | Source | Assessment |
|---|---|---|
| Natural-order Polar shortening | `polar_scl_codec.py:81–90,135–175` | PASS |
| Repetition and exact LLR combining | `polar_scl_codec.py:185–192` | PASS |
| Soft min-sum SCL and partial sums | `polar_scl_codec.py:211–285` | PASS |
| Minimum-metric CRC-valid selection | `polar_scl_codec.py:287–298` | PASS |
| PCA bijection and inverse | `run_r50_v1.py:248–315,349–352` | PASS |
| Noisy sequential prefix MMSE | `run_r50_v1.py:493–541` | PASS |
| Qwen padding and final-token selection | `run_r50_v1.py:577–593` | PASS |
| Paired channel noise and SNR | `run_r50_v1.py:614–618,685–689` | PASS |
| Regime A billing and fallback | `run_r50_v1.py:658–740` | PASS with qualifications |
| Regime B billing and fallback | `run_r50_v1.py:742–816` | PASS |
| Statistical aggregation | `run_r50_v1.py:836–909` | PASS |

The implemented channel satisfies

\[
\sigma=\frac{1}{\sqrt{2\,10^{\mathrm{SNR}_{dB}/10}}}.
\]

The independently checked standard deviations were 0.89019470, 0.70710678 and 0.56167488.

Regime A receives the explicitly assumed clean prefix and uses the last 432 noise samples. Regime B consumes all 1,092 channel uses, including noisy coarse scales. B5 and B6 CRC failures use unconditional reconstruction without access to the clean prefix.

No unbilled per-image selector, header or hidden target dependency was identified.

### 4.2 PCA-2opt

Independent reconstruction from the frozen embedding weights produced:

- Native \(d_1^2=1.2487086475\).
- PCA-2opt \(d_1^2=\mathbf{1.0197555724}\).
- Exact inverse and round-trip consistency for all 4,096 vocabulary entries.

The direction is correct throughout.

\[
\text{TX label}=\texttt{pca\_inv\_perm[token]},\qquad
\text{RX token}=\texttt{pca\_perm[label]}.
\]

Both hard and soft receivers use the corresponding consistent indexing.

### 4.3 Mandatory code and reporting corrections

**F1 — CRC acceptance is being conflated with successful delivery. High severity.**

`run_r50_v1.py:720–740,771–801,804–825,925`

The experiment records CRC acceptance without an independent payload-equality field. Future receipts must distinguish CRC pass, correct payload, undetected error and fallback. Payload equality must remain evaluation-only.

Uncoded arms also receive `crc_pass=1`. Their CRC metric should be reported as not applicable.

**F2 — Conditional entropy terminology overstates the evidence. High severity.**

`run_r50_v1.py:403–414,428–442,918–924`

The CPU replay independently reproduced the ten reported cross-entropies to their displayed precision.

| Scale-6 quantity | Independent result |
|---|---:|
| Checkpoint EMA marginal entropy | 11.803631 bits/token |
| Teacher-forced model cross-entropy | 10.465738 bits/token |
| Ideal conditional information length | 376.76658 bits/image |
| Ideal length ≤288 bits | 1/128 |
| Ideal length ≤324 bits | 2/128 |
| FP32 top-256 coverage | 2,081/4,608 = 45.1606% |

The marginal distribution comes from checkpoint EMA vocabulary counts. The conditional quantity is empirical negative log-likelihood on the selected images.

No arithmetic encoder, decoder, finite-precision probability quantization, termination overhead or actual bitstream is implemented.

The defensible finding is **12.79% ideal model-based saving relative to fixed 12-bit indices**. A lossless 288-bit scale-6 representation is unsupported.

**F3 — FP16 rank ties create a reproducibility dependency. High severity.**

`run_r50_v1.py:408–412,659–669,723–738`

Stage 1 ranks FP32 logits. Stage 2 uses FP16-rounded logits and an unspecified equal-score ordering.

My CPU replay found 561 tied ground-truth scores among included top-256 positions. Changing the tie rule altered 311 relevant token ranks. The default CPU ordering produced 31 A6 CRC-flag discrepancies across the low-SNR conditions. Explicit token-ID ordering reproduced the recorded flags.

The shared ranking assumption is feasible, but the implementation needs a canonical tie-break, frozen numerical specification and independent TX/RX agreement tests.

**F4 — A6 is explicitly lossy.**

`run_r50_v1.py:666–668`

Ranks outside the top 256 alias to rank zero. Approximately 54.84% of Stage 1 ground-truth tokens fall outside the top 256.

CRC success therefore establishes delivery of the rank representation only. It cannot establish faithful recovery of all 36 source tokens.

**F5 — The Polar implementation is custom.**

`polar_scl_codec.py:3–15,61–78,135–151,162–175`

The introductory bit-reversal description conflicts with the actual natural-order shortening implementation. The codec uses Gaussian-approximation construction and direct shortening/repetition without the prescribed NR sub-block interleaving.

Retain the demonstrated CRC-aided Polar-SCL description and remove claims of exact 5G-NR compliance. The relevant specification is [3GPP TS 38.212, sections 5.3.1 and 5.4.1](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/18.05.00_60/ts_138212v180500p.pdf).

**F6 — Dataset discovery needs tightening.**

`run_r50_v1.py:129–134,221–230`

The absent primary manifest path triggers broad recursive manifest discovery. The dataset builder also hashes eligible fresh candidates before selecting the final 64.

Use the explicitly authorized manifest path and defer image hashing until after selection. My audit avoided both behaviors.

**F7 — B6 requires an exploratory designation.**

`R50_RESEARCH_DESIGN.md:29–36`; `run_r50_v1.py:355–357,786–801`

The written design specifies s1–5 protection. B6 introduces s1–4 protection with a distinct −2 dB design SNR. Its result is compelling, but its exploratory status and different construction parameters must be disclosed.

---

## 5. Calibrated scientific conclusions

### 5.1 Exact observed winners

All semantic counts below use 128 images. LPIPS is minimized and DINOv2 cosine similarity is maximized.

| Regime | SNR | YN_pair winner | MCQ winner | LPIPS winner | DINO winner |
|---|---:|---|---|---|---|
| A | −2 | A7 **83** | A2 **112** | A3 **0.392797** | A3 **0.426060** |
| A | 0 | A3 **89** | A2/A3 **117** | A5 **0.375844** | A7 **0.450034** |
| A | +2 | A4 **90** | A4 **119** | A5 **0.358859** | A5 **0.476326** |
| B | −2 | B6 **58** | B6 **102** | B6 **0.493280** | B6 **0.268642** |
| B | 0 | B5 **77** | B5 **106** | B5 **0.434523** | B5 **0.364604** |
| B | +2 | B5 **80** | B5 **110** | B5 **0.412598** | B5 **0.384978** |

For context, Clean GT achieved 120/128 YN pairs, NoiseFree s1–6 achieved 94/128, and Prior Only achieved 80/128.

These are observed rankings. Statistical superiority requires a paired comparison.

### 5.2 Regime A — conditional scale 6

| Comparison | SNR | Fixed / broken | ΔYN, pp | 95% CI, pp | Exact p | ΔLPIPS |
|---|---:|---:|---:|---:|---:|---:|
| A5 − A1 | −2 | 18 / 13 | +3.91 | [−4.69, 12.50] | .47313 | −.04255 |
| A5 − A1 | 0 | 10 / 6 | +3.13 | [−3.13, 9.38] | .45450 | −.03748 |
| A5 − A1 | +2 | 17 / 11 | +4.69 | [−3.13, 12.50] | .34493 | −.02348 |
| A7 − A1 | −2 | 22 / 11 | +8.59 | [0, 17.19] | .08014 | −.02412 |
| A3 − A1 | 0 | 17 / 4 | **+10.16** | **[3.91, 17.19]** | **.00720** | −.03167 |
| A5 − Prior | +2 | 15 / 6 | +7.03 | [0, 14.06] | .07835 | −.05374 |

**PCA-2opt + Joint-MMSE demonstrates a perceptual improvement.** Its LPIPS reductions against A1 and A4 have confidence intervals excluding zero at all three SNRs. Its YN gains against A1 fail the specified semantic criterion throughout.

No submitted Regime A key contrast satisfies both semantic thresholds.

There is one important additional result. **Native Joint-MAP beats native hard decoding at 0 dB** by 10.16 pp, with exact \(p=0.00719738\). MCQ also improves by ten images, \(p=0.02127\). This comparison was omitted from `run_r50_v1.py:897–902` and should be reported as exploratory.

Neither Polar arm establishes a robust semantic advantage over A5.

### 5.3 Regime B — fully billed end-to-end transmission

| Comparison | SNR | Fixed / broken | ΔYN, pp | 95% CI, pp | Exact p | ΔLPIPS |
|---|---:|---:|---:|---:|---:|---:|
| B4 − B1 | −2 | 5 / 10 | −3.91 | [−10.16, 1.56] | .30176 | +.03444 |
| B4 − B1 | 0 | 14 / 17 | −2.34 | [−10.94, 6.25] | .72010 | −.03022 |
| B4 − B1 | +2 | 35 / 17 | **+14.06** | [3.13, 24.22] | **.01753** | −.09090 |
| B6 − B4 | −2 | 54 / 1 | **+41.41** | [32.81, 50.00] | **3.11×10⁻¹⁵** | −.21848 |
| B5 − B4 | 0 | 61 / 5 | **+43.75** | [33.59, 53.13] | **2.63×10⁻¹³** | −.17066 |
| B5 − B4 | +2 | 30 / 8 | **+17.19** | [8.59, 25.78] | **.000472** | −.04370 |

The three winning coarse-prefix comparisons also survive Holm correction across all 36 submitted contrasts.

B4 versus B1 at +2 dB meets the written unadjusted threshold, although its Holm-adjusted \(p=0.4734\). B4 versus native sequential MMSE B3 does not establish an independent PCA semantic benefit at any tested SNR.

The strongest supported finding is that **coarse-prefix protection produces genuine semantic readability gains under equal end-to-end channel budgets**.

B5 also exhibits a severe digital cliff at −2 dB. It recovers zero payloads and achieves zero YN pairs.

### 5.4 Subgroup stability

Net changes below are numbers of additional YN-pair successes within each 64-image cohort.

| Comparison | SNR | R45_DEV64 | FRESH64 |
|---|---:|---:|---:|
| A5 − A1 | −2 | +4 | +1 |
| A5 − A1 | 0 | +3 | +1 |
| A5 − A1 | +2 | +4 | +2 |
| A3 − A1 | 0 | +6 | +7 |
| B4 − B1 | +2 | +10 | +8 |
| B6 − B4 | −2 | **+25** | **+28** |
| B5 − B4 | 0 | **+24** | **+32** |
| B5 − B4 | +2 | **+9** | **+13** |

The principal Regime B effects have consistent directions across both cohorts. The +2 dB B5−B4 comparison reaches \(p=0.06357\) in R45_DEV64 and \(p=0.00443\) in FRESH64. Separate significance in every subgroup should not be claimed.

### 5.5 Qwen padding and threshold sensitivity

`run_r50_v1.py:547–553,577–610`

The frozen processor uses left padding. Independent processor tests confirmed zero padding tokens for the homogeneous 3- and 13-image prompt batches. The six answer strings each encode to a single token.

Across the raw CSV, I found 80 positive-prompt ties and 17 negative-prompt ties at exactly 0.5.

Changing the Yes decision from `>= 0.5` to `> 0.5` changes 84 YN-pair outcomes.

| Regime | SNR | Original winner | Strict-Yes winner |
|---|---:|---|---|
| A | −2 | A7 83 | A7 83 |
| A | 0 | A3 89 | A3 88 |
| A | +2 | A4 90 | **A4/A5 87** |
| B | −2 | B6 58 | B6 56 |
| B | 0 | B5 77 | B5 76 |
| B | +2 | B5 80 | B5 79 |

All ten positive submitted contrasts that meet the original semantic criterion continue to meet it under the stricter rule.

The exploratory A7−A1 comparison at −2 dB changes from \(p=0.08014\) to \(p=0.02431\). This threshold sensitivity, coupled with its complete absence of correctly recovered payloads, prevents a robust semantic superiority claim.

---

## 6. Mandatory Round 50 amendments

1. **Publish the actual CRC error decomposition**, including the 13 undetected Regime A errors identified by replay.
2. Rename conditional entropy measurements as empirical teacher-forced cross-entropy and ideal NLL coding lengths.
3. Specify canonical FP16 ranking, tie handling and independent receiver reproducibility.
4. Describe the codec as a custom rate-matched CRC-aided min-sum Polar-SCL implementation.
5. Disclose mixed cohort eligibility and report both subgroup analyses.
6. Identify B6 and the additional MAP comparisons as exploratory. Report multiplicity sensitivity.
7. Preserve the separation between conditional and fully billed experiments. Any future adaptive selection between B5 and B6 must specify how the operating mode is shared.

### Final scientific assessment

**Regime A:** PCA-2opt + MMSE provides credible perceptual improvements. Native MAP has an exploratory semantic gain at 0 dB. A general semantic advantage for PCA or Polar is unsupported.

**Regime B:** Coarse-prefix Polar protection wins decisively at the evaluated operating points. The observed best configuration protects s1–4 at −2 dB and s1–5 at 0 and +2 dB.

The CPU audit reproduced the statistical evidence, frozen-weight entropy measurements, PCA geometry and Polar receipts. Full Qwen, LPIPS and DINO neural forward-pass reevaluation remains **NOT_RUN**. Their submitted per-image measurements were independently checked for internal consistency and statistical correctness.

**Final disposition — `PASS_WITH_AMENDMENTS`.** Preserve the measured results and correct the scientific interpretation before publication.