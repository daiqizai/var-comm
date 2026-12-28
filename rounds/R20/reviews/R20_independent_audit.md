# R20-AUDIT — Independent adversarial audit

**Verdict: UPHOLD `KILL_STOP at S2`.**

The pilot’s principal numerical results reproduce exactly. The preregistered two-stage degradation threshold fails. Independent GPU diagnostics also establish an interesting secondary finding — **P improves decoded waveform SI-SDR over G at both official bitrates, for all 16 speakers**, without additional transmitted indices.

This exploratory finding does not rescue the original hypothesis.

## 1. Data integrity and exact CSV replay

| Verification | Result | Status |
|---|---:|---|
| DEV utterances | 96 | PASS |
| Unique DEV speakers | 16 | PASS |
| Utterances per speaker | 6 | PASS |
| Encoded frames | 37,688 | PASS |
| FIT speakers | 8 | PASS |
| Locked confirmation speakers, metadata only | 16 | PASS |
| Pairwise speaker intersections | 0 | PASS |
| DEV audio SHA-256 matches | 96/96 | PASS |
| Manifest payload SHA-256 | Exact match | PASS |
| Predetermined geometry subset | 512/512 | PASS |
| Predetermined direct-validation frames | 32/32 | PASS |

I independently recomputed frame-weighted speaker MSEs and flip rates, utterance-averaged speaker SI-SDR, speaker-relative distortion changes, and equally weighted speaker macros using the specified frozen Python environment.

### Exact numerical agreement

| Comparison | Values checked | `max_abs_diff` |
|---|---:|---:|
| `pilot_per_speaker.csv` | 1,232 | **0.0** |
| `pilot_summary.json` — S2 metrics | 26 | **0.0** |
| Diagnostic final metrics | 60 | **0.0** |
| Diagnostic audible metrics | 36 | **0.0** |
| S1 greedy macro MSE | 3 | **0.0** |
| Geometry S2 metrics | 26 | **0.0** |

### Recomputed speaker-macro latent metrics

All changes and flip rates are percentages.

| Arm | MSE₁ | MSE₂ | MSE₄ | F | H | H1 | q1 flip | Pair flip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G | .8447512 | .6486620 | .4354913 | 0 | 0 | 0 | 0 | 0 |
| J | .8983233 | .6588545 | .3951532 | +9.5740 | +1.6243 | +6.5632 | 46.1167 | 69.0700 |
| J_safe | .8982516 | .6588908 | .3951396 | +9.5772 | +1.6308 | +6.5540 | 46.0257 | 68.9598 |
| P | .8910591 | .6317165 | .4031822 | +7.6671 | −2.7278 | +5.7042 | 41.9920 | 49.9244 |
| L | .8447512 | .6486620 | .4247876 | +2.5648 | 0 | 0 | 0 | 0 |
| E | .8971235 | .6269152 | .4234873 | +2.8382 | −3.4936 | +6.4984 | 42.3756 | 42.3756 |

The frame-pooled J flip rates independently reproduce **17,428/37,688 = 46.2428%** and **26,062/37,688 = 69.1520%**. Their small differences from the table follow from speaker weighting.

The original utterance CSV contains waveform SI-SDR only for G and J. I independently decoded the remaining four arms during the GPU audit.

## 2. Speaker-cluster bootstrap

Paired percentile bootstrap with 10,000 resamples of 16 speakers, NumPy `default_rng(200501)`. Each resampled speaker retains all six utterances.

| Metric | Estimate | 95% CI |
|---|---:|---:|
| F_J (%) | +9.5740 | [9.0678, 9.9467] |
| **H_J (%)** | **+1.6243** | **[1.4759, 1.7716]** |
| H1_J (%) | +6.5632 | [6.1796, 6.9075] |
| F_P (%) | +7.6671 | [7.2532, 7.9753] |
| H_P (%) | −2.7278 | [−2.8819, −2.5342] |
| J−G SI-SDR, K=4 (dB) | +0.45827 | [0.40805, 0.51998] |
| J−G SI-SDR, k=2 (dB) | +0.09847 | [−0.00292, 0.19107] |
| J−G SI-SDR, k=1 (dB) | −0.63045 | [−0.78789, −0.47425] |

The entire bootstrap interval for H_J falls below the preregistered 2% threshold. Only **1/16** speakers individually reached that threshold.

## 3. Independent GPU reproduction

Executed on the allocated NVIDIA A800-SXM4-80GB, physical GPU 1 mapped to `cuda:0`, using the specified offline models.

I implemented an independent FP64 beam search with packed token paths and compared its outputs against the pilot search functions evaluated in memory.

| Check | Discrepancies |
|---|---:|
| Native G, k=2 versus K=4 prefix | 0/75,376 |
| Native G versus pilot greedy search | 0/150,752 |
| Independent J versus pilot search | 0/150,752 |
| Independent P versus pilot search | 0/150,752 |
| L_native versus G prefix | 0/75,376 |
| All six arms’ utterance MSEs | 0/1,728 |
| All six arms’ utterance flip rates | 0/1,728 |

**Evidence limitation:** `pilot_per_utterance.csv` contains aggregate token counts, flip rates and MSEs, without individual token IDs or token-stream hashes. Historical token-by-token identity against that CSV cannot be certified. Every available MSE and flip-rate value matched exactly, and the independent and pilot implementations agreed on every G/J/P token.

### Decoded waveform SI-SDR at 24 kHz

Complete utterances were decoded with the frozen FP32 EnCodec decoder, cropped only to reference length, with no alignment optimization. SI-SDR reductions used FP64.

| Rate | Arm | SI-SDR dB [95% CI] | Δ vs G dB [95% CI] | Wins vs G |
|---|---|---:|---:|---:|
| 3.0 kbps | G | 3.38988 [2.22743, 4.47054] | — | — |
| | J | 3.84815 [2.70603, 4.91541] | +0.45827 [0.40805, 0.51998] | 16/16 |
| | **P** | **3.76857 [2.61108, 4.83633]** | **+0.37869 [0.32494, 0.43324]** | **16/16** |
| 1.5 kbps | G | 0.16494 [−1.15340, 1.37542] | — | — |
| | J | 0.26341 [−1.02942, 1.45432] | +0.09847 [−0.00292, 0.19107] | 13/16 |
| | **P** | **0.55644 [−0.72737, 1.74234]** | **+0.39150 [0.31515, 0.46928]** | **16/16** |
| 0.75 kbps | G | −3.44658 [−4.98479, −2.06406] | — | — |
| | J | −4.07703 [−5.55225, −2.73820] | −0.63045 [−0.78789, −0.47425] | 0/16 |
| | P | −3.98965 [−5.42913, −2.68864] | −0.54307 [−0.68769, −0.38436] | 1/16 |

Maximum absolute utterance-level SI-SDR difference from the original G/J CSV was **8.933 × 10⁻⁶ dB**, consistent with batched decoding and higher-precision metric reductions.

Additional independently decoded controls:

| Arm | K=4 | k=2 | k=1 |
|---|---:|---:|---:|
| J_safe | 3.84689 | 0.26074 | −4.07677 |
| L | 3.47710 | 0.16494 | −3.44658 |
| E | 3.53080 | 0.55250 | −4.10581 |

**P wins simultaneously at both official depths for 16/16 speakers.** E is a particularly important competing baseline because its two-stage SI-SDR nearly matches P.

## 4. Frozen Whisper-small.en WER

All **960/960 transcriptions** completed.

I used the frozen English-only model, temperature zero, beam width five, deterministic decoding, no previous-token conditioning, no stochastic fallback, and Whisper’s English text normalizer. The English-only Transformers implementation rejects an explicit multilingual language argument, so English was enforced through the `.en` model configuration.

For the bounded diagnostic, Whisper inference used FP16 and reused identical encoder cross-attention caches across beams. The pilot’s unexecuted S4 implementation specifies FP32. This precision difference should be retained when interpreting the diagnostic.

The English normalizer produced 1,427 reference words from the manifest’s 1,416 raw words. WER was pooled within speaker and averaged equally across speakers.

| Input | Speaker-macro WER | 95% CI | Total edits |
|---|---:|---:|---:|
| Clean 16 kHz | 2.4682% | [1.5473, 3.5418] | 36 |
| G4 | 4.3239% | [2.7475, 6.0448] | 63 |
| J4 | 3.0658% | [1.9823, 4.2937] | 45 |
| P4 | 3.6765% | [2.4283, 5.0084] | 54 |
| G2 | 8.3910% | [5.7677, 11.2126] | 121 |
| J2 | 9.9725% | [7.6273, 12.3427] | 142 |
| P2 | 8.7925% | [6.3147, 11.4341] | 127 |
| G1 | 42.0807% | [34.9502, 49.7583] | 602 |
| J1 | 91.6413% | [57.1895, 139.7711] | 1,285 |
| P1 | 75.7100% | [51.5266, 117.0157] | 1,079 |

Two k=1 batches reached the model’s generation-length ceiling. Their extreme WERs warrant caution because long insertion sequences can dominate recognition error.

### Paired recognition effects

Positive differences indicate worse recognition.

| Comparison | WER change, pp | 95% CI | Speakers worse |
|---|---:|---:|---:|
| J4−G4 | −1.2581 | [−2.3386, −0.3198] | 4/16 |
| J2−G2 | +1.5815 | [−0.8560, 3.9503] | 9/16 |
| J1−G1 | +49.5606 | [17.5902, 97.1349] | 15/16 |
| P4−G4 | −0.6474 | [−1.4827, 0.1636] | 5/16 |
| P2−G2 | +0.4016 | [−1.3508, 2.1435] | 8/16 |
| P1−G1 | +33.6294 | [9.9342, 73.8462] | 14/16 |

J’s official-prefix WER increase is 18.85% relative, with minimum leave-one-speaker-out increase of 1.0128 percentage points. It nevertheless misses the preregistered absolute 2-point threshold and 12/16 adverse-speaker requirement.

P’s waveform Pareto improvement therefore remains **metric-specific**. Its recognition results do not establish simultaneous WER improvement.

## 5. Code and protocol integrity

### Verified implementation

- No evidence of target leakage, confirmation-data use, reference-dependent alignment, favorable cropping or receiver access to unsent latent information.
- G uses native FP32 greedy quantization with TF32 disabled.
- J uses beam width 16.
- P uses width 16 and the prescribed equal weighting of D₂ and subsequent distortion.
- L locks both greedy prefix stages and uses suffix width 46.
- E uses first-stage width 46, followed by the best pair and greedy suffix.
- Deterministic lexical beam tie handling is implemented.
- J_safe replaces precisely **42/37,688** losing frames.
- Complete ten-frame packet payloads reproduce 25 B and 50 B.
- Exact-search diagnostic hit counts reproduce 428/512, 505/512 and 512/512 for widths 4, 16 and 64.

### Material audit qualifications

**1. Attempt 1 had two S1 failures.** Its maximum FP32 Gram discrepancy was 8.504913 × 10⁻⁵, with seven exceedances across six speakers. Locked-speaker disjointness was also recorded as `UNVERIFIED`. Attempt 2 resolved both checks and reached a maximum numerical discrepancy of 6.017633 × 10⁻¹³.

**2. Literal R20-REV execution compliance is incomplete.** The review requires stopping immediately after a failed gate. The implementation performs a separately labeled diagnostic addendum after S2 failure. It also loads the CPU EnCodec model before starting the recorded allocation timer. The reported clocks therefore establish the recorded allocation charge, with CPU model-loading time excluded. S3–S6 remain correctly marked `NOT_RUN`.

**3. The L discrepancy is genuine and reproducible.** My independent execution reproduced exactly one changed prefix frame in the batched layout:

- Utterance `2078-142845-0040`
- Zero-based local frame `392`
- Changed codebook `Q1`

Native per-utterance execution eliminated the discrepancy. The recovery records 288 exact greedy MSE checks and 75,376 verified prefix tokens. The rejected execution remains charged.

The current source asserts L equality before storing its metrics, while its recovery routine expects previously stored rejected L metrics. Consequently, the supplied current revision cannot independently recreate that historical interrupted state from scratch. The numerical explanation itself is supported by the independent reproduction.

**4. Packet accounting requires a distinction.** The reported 188,440 B is correct for contiguous depth-four packing. Separately byte-aligning base and refinement streams, including final partial packets, would require 188,498 B. This 58-byte distinction matters for any subsequent packetized experiment and does not change S2.

## 6. GPU accounting

### Historical pilot

| Charge | GPU seconds |
|---|---:|
| Attempt 1, raw summary | 27.620525244 |
| Attempt 1, booked | 27.621000000 |
| Attempt 2, first allocation | 47.537623208 |
| Attempt 2, continuation | 4.197455810 |
| Attempt 2, total | 51.735079018 |
| **Combined booked charge** | **79.356079018** |
| **GPU-minutes** | **1.322601317 / 12.00** |

The requested rounded arithmetic is correct.

All **20/20** current `gpu_charge.jsonl` entries exactly equal Attempt 2’s embedded phase records. Their wall times sum to 51.701764069 seconds, with 0.033314950 seconds of intervening overhead included in the elapsed allocation.

The current JSONL contains Attempt 2 only. Attempt 1 is independently accounted for through its archived summary and six embedded phase records. Thus the combined charge is verified across both artifacts, with no claim that the current JSONL alone contains both attempts.

### Independent audit diagnostic

| Allocation | Wall-clock GPU seconds |
|---|---:|
| Initial search verification, interrupted by audit variable-scope error | 6.382152897 |
| Corrected complete diagnostic, including all six waveform arms and 960 ASR jobs | 71.603505069 |
| **Total charged audit time** | **77.985657967** |
| Hard cap | 90.000000000 |
| Remaining | 12.014342033 |

**GPU budget PASS.** Both allocations are charged. Peak allocated GPU memory in the completed diagnostic was 17.882 GiB.

## 7. Final adjudication

| Preregistered S2 condition | Observed | Decision |
|---|---:|---|
| F ≥ 2% | 9.5740% | PASS |
| H ≥ 2% | 1.6243% | **FAIL** |
| Jointly positive speakers ≥ 12 | 16/16 | PASS |
| Pair flips ≥ 5% | 69.1520% | PASS |

**R19-Blind-2 official-prefix degradation claim — KILL_STOP upheld.** A measurable latent conflict exists, but its magnitude misses the preregistered materiality threshold. Independent waveform and recognition diagnostics provide insufficient support for the stronger official-prefix damage claim.

**k=1 — diagnostic only.** Greedy first-stage nearest-neighbor optimality already implies nonnegative latent degradation under alternative assignments, apart from ties and numerical effects. The observed waveform and recognition deterioration is interesting, especially given the unsupported operating point and ASR generation instability.

**P — exploratory positive finding.** P delivers simultaneous DEV waveform improvements of **+0.37869 dB at 3.0 kbps** and **+0.39150 dB at 1.5 kbps**, with both improvements present in every speaker. It preserves nominal transmitted index counts while requiring 12.25× greedy candidate evaluations. Recognition superiority, packet-loss robustness, methodological novelty and confirmation-set generalization remain unestablished.

### Final compliance declaration

| Constraint | Verified |
|---|---:|
| Existing locked holdouts accessed | **0/17** |
| Locked LibriSpeech confirmation speakers accessed | **0/16** |
| FIT audio accessed during audit | **0** |
| Git commands executed | **0** |
| Repository or cache files created, modified or deleted | **0** |
| Audit disk writes | **0** |
| Audit diagnostic GPU charge | **77.985658 / 90 s** |

Filesystem writes were blocked during Python verification and model execution. All computations and generated diagnostic results remained in memory.

**R20-AUDIT FINAL — UPHOLD `KILL_STOP at S2`. Preserve P as a separate exploratory finding.**