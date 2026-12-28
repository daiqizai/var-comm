# R26-P1 — Independent Forensic Audit

**Verdict: UPHOLD `KILL_STOP-S2_GENERALIST_DOMINATED`. REQUEST REVISIONS before archival.**

The S2 kill is numerically robust. The claimed physical holdout firewall is violated, the exported logs are insufficient for complete independent reproduction, and the report overstates adaptive dominance, soft specialization and pretrained-model mechanism identification.

Audit executed read-only using the specified Python runtime, CPU-only, `OMP_NUM_THREADS=1`. No Git commands, file modifications, dataset access, checkpoint access or confirmation-filename inspection.

References below use `R` for `run_r26_p1.py`, `P` for `PILOT_REPORT.md`, `S2–S5` for their respective CSVs, `J` for `pilot_summary.json`, and `REV` for `R26_adversarial_review.md`. Line numbers are one-based.

## 1. Integrity, compute and firewall

### SHA-256 — PASS

Independently recomputed every listed hash and byte count.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `run_r26_p1.py` | 144697 | PASS |
| `compute_parity_table.csv` | 4492 | PASS |
| `s2_capacity_sweep.csv` | 3352 | PASS |
| `s3_channel_showdown.csv` | 18816 | PASS |
| `s4_soft_and_protocol.csv` | 26606 | PASS |
| `s5_dinov2_coco_tokens.csv` | 2072 | PASS |
| `per_sample_eval.csv.gz` | 171002 | PASS |
| `pilot_summary.json` | 30769 | PASS |
| `compute_charge.jsonl` | 1127 | PASS |
| `PILOT_REPORT.md` | 19935 | PASS |

**10/10 match, 422868 bytes.** The ledger covers every artifact except itself. No additional files or symlinks found. (`sha256_ledger.json:1–58`)

CIFAR manifest SHA-256 independently computed as `08fb0e04c6aefb66528a63de52bfde48549095c256a2ac52dd8c4bcc11e108a3`. Its archive SHA-256 agrees with R:1021–1028 and J:37–38. The archive itself was deliberately not accessed.

### Compute — PASS on recorded charges

| Stage | Cumulative seconds | Cap | Remaining |
|---|---:|---:|---:|
| S1 | 21.636900 | 120 | 98.363100 |
| S2 | 374.070100 | 420 | 45.929900 |
| S3 | 491.307100 | 580 | 88.692900 |
| S4 | 676.608900 | 700 | 23.391100 |
| S5 | 768.899500 | 840 | 71.100500 |
| TOTAL | 768.900200 | 840 | 71.099800 |

Total **12.815003 GPU-min** by wall charge. GPU timer reports 670.246100 s. JSONL and summary agree exactly. All 226 S3–S5 rows carry `POST_KILL_DIAGNOSTIC_ONLY`. Stage caps are recorded rather than universally enforced as hard interruptions. (`compute_charge.jsonl:1–6`, R:114–117,994–1012,2811–2831)

### Firewall — FAIL

| Finding | Evidence |
|---|---|
| **CIFAR RESERVED-CONFIRM physically accessed** | R:1031–1040 unpickles the complete official test array. R:1056–1070 hashes every test image's pixels and fine label, including all 5,000 subsequently reserved images. |
| Filtering occurs after access | SHA-256 of `fine_label\|pixel_bytes`, sorted within each class, first 50 test examples per class retained. R:1074–1084 seals the remaining indices and copies DEV only. |
| Reserved COCO filenames read | R:2409–2416 explicitly loads the reserved-filename list into a set. R:2450,2509 checks exclusion before JPEG access. This contradicts literal zero filename inspection. |
| Historical COCO exclusion unverified | R:2412–2450 uses an existing unlocked manifest. No explicit 3,057-ID exclusion check appears. R:2772–2773 assigns zero overlap as a constant. |
| Locked holdouts | No explicit access to the 18 locked datasets identified. R:982–985 initializes all four access counters to zero. These are declarations, not access instrumentation. |
| TRAIN–DEV contamination | Two native exact pixel duplicates retained. R:1086–1094 checks only TRAIN–CAL and CAL–DEV. J:46–50 confirms two TRAIN–DEV overlaps. |

**Retract physical-unopened certification** in P:6,33,109. The manifest explicitly requires sealed, unopened confirmation images (`cifar100_r26_manifest.json:12–16`, REV:34–35).

I found no reserved-image model evaluation, deliberate DEV training, DEV-based early stopping or DEV-based soft-\(\alpha^*\) selection. Training uses TRAIN, fusion calibration uses CAL, and S5 regularization/fusion uses FIT. However, strongest-generalist architecture selection uses DEV itself, including independently per seed in S3. (R:1123–1148,1335–1392,1514–1518,1980–1981,2261–2272,2649–2667)

## 2. Compute parity and architecture fairness

**All 36 analytical parameter and Conv/Linear MAC counts independently reproduced exactly.** Maximum absolute discrepancy against the specialist reference:

- Parameters **1.526653%**
- MACs **1.751011%**

Both satisfy the specified reference-relative 2% tolerance. Maximum pairwise spread reaches **3.237876%** in 60K MACs. (`compute_parity_table.csv:2–37`, R:180–305,1150–1216)

| Model | Actual construction | Audit |
|---|---|---|
| Spec_A/B | Separate RGB 50-way networks | Valid reference |
| Gen_split | Two independently trained half-budget 50-way networks | Important strong baseline |
| Gen_shared / Soft_M | Shared 100-way network, two forwards, domain-specific output slicing | Matched compute, substantial early bottleneck |
| ParM_M | Six-channel concatenated image pair, 50-dimensional parity output | Restricted nonlinear parity design |
| Spec_U | RGB, 50 classes plus OOD, OOD training weight 0.5 | Different task/loss from Gen_U |
| Gen_U / Soft_U | RGB, 100-way output | Appropriate full-class baseline |
| ParM_U | RGB, 50 folded classes plus domain logit | Restricted domain-gated parity design |

### Shared-generalist handicap

| Tier | Specialist widths | Shared widths | First-stage width retained |
|---|---|---|---:|
| 20K | 8–16–32 | 3–7–38 | 37.500000% |
| 60K | 16–32–56 | 7–12–72 | 43.750000% |
| 180K | 24–56–88 | 8–24–116 | 33.333333% |
| 540K | 48–96–160 | 16–40–216 | 33.333333% |

The two-pass MAC constraint mechanically pushes capacity into late low-resolution layers. The solver additionally favors channel divisibility and width ratios. This creates a plausible representational handicap. Its causal magnitude is unidentified. Shared actually beats split at three of four mean tiers, so deliberate baseline sabotage is unsupported. (R:271–305,1159–1188,1364–1371; S2:8,16,24,32)

### ParM fairness — qualified failure

- **M:** independently shuffled augmented A/B pairs, six-channel joint convolution, standardized clean specialist teachers, signed sum/difference residual cross-entropy, CAL-fitted scalar linear decoders. (R:456–554,1683–1696,1718–1773)
- **U:** folded 50-dimensional signed parity plus domain BCE weighted 0.5, followed by CAL-fitted reconstruction and domain fusion. (R:557–661,752–803,1698–1710,1775–1827)
- ParM receives **12 versus 20 epochs in M**, **8 versus 14 in U**, and lower default peak learning rate. Its parity-pair reconstruction is not directly optimized jointly across all survival masks. Additional survivors are frequently ignored by ordered decoder branches. (R:1325–1327,1674–1676,1748–1772,1801–1826)

Equal worker inference cost is established. Equal optimization opportunity and dominance over nonlinear parity generally are not established. Restrict the claimed ParM victory to these implementations.

## 3. Linear MDS and channel mathematics

### Linear MDS — algebra PASS

The six determinants, in registered pair order, are \(1,1,1,-1,2,-1\). Every decoding matrix is invertible. Independent FP64 matrix reconstruction gives maximum identity error **0.000000**.

Recorded classifier reconstruction error is \(8.326672684688674\times10^{-17}\), all six pair accuracies **20.640000%**, regime gap **0.000000 pp**. The classifier outputs themselves are unavailable for independent replay. (R:1218–1284; J:53–65)

Two qualifications:

- PCA covariance/eigendecomposition occurs before conversion to FP64.
- Parity workers are assembled from precomputed specialist outputs. Equal independent linear-worker execution cost is not demonstrated.

Retract P:14's universal conclusion that adaptation is strictly nonlinear. This establishes the specified recoverable linear null.

### Channel PMFs — PASS

Independent enumeration of all 16 masks gives \(p_i=0.500000\) for every worker in every regime, \(E|S|=2.000000\), and both requested MIs mathematically zero.

| Channel | \(P(|S|=0,1,2,3,4)\) |
|---|---|
| CH1 | (0,0,1,0,0) |
| CH2 | (0,0,1,0,0) |
| CH3 | (0.139433792, 0.189081522, 0.342969372, 0.189081522, 0.139433792) |

Maximum floating-point count MI \(7.615449880210427\times10^{-17}\) nats. (R:851–929; J:67–109)

Independent multinomial enumeration under uniform regime priors gives the following MAP **regime classification** accuracies.

| Channel | H=4 | H=8 | H=16 |
|---|---:|---:|---:|
| CH1 | 84.214688% | 92.541252% | 98.014411% |
| CH2 | 93.440000% | 98.959360% | 99.969346% |
| CH3 | 73.708236% | 86.560107% | 95.994618% |

CH1 agrees with the registered rational calculation. CH2/CH3 classification accuracy differs conceptually from assignment utility because multiple actions can avoid the dominant matching. (R:931–955,1870–1902)

## 4. Independent raw-log reconstruction

`per_sample_eval.csv.gz` contains **30,000 data rows**, 30,001 lines including header. Each tier has 2,500 M pairs and 5,000 U images with contiguous unique unit IDs.

Exact schema:

```text
protocol,tier,unit_id,spec_pair_3s,spec_coll_3s,gen_primary_3s,gen_strongest_3s,parm_ch1_exp_3s,soft85_pair_3s,soft85_coll_3s
```

**Critical reproducibility defect:** R:2350–2387 exports four-decimal three-seed averages. `gen_strongest_3s` actually stores `Gen_shared` in M. ParM stores CH1 regime-X expectation only. Only soft \(\alpha=0.85\) is exported. No S5 units are exported.

I recovered discrete correctness fractions from their known scoring grids and regenerated the registered channel draws and bootstrap indices independently.

| Verification | Maximum absolute discrepancy |
|---|---:|
| S2, 80 aggregate point fields directly from rounded raw values | 0.000532000 pp |
| S2, same fields after discrete-score recovery | 0.000046667 pp |
| S2, 32 CI endpoints after recovery | 0.000050000 pp |
| S2, 144 per-seed internal arithmetic checks | 0.000040000 pp |
| S3, 72 primary Gen scores | 0.000033333 pp |
| S3, 63 recoverable strongest Gen scores | 0.000033333 pp |
| S3, 42 recoverable exact-two Hybrid scores | 0.000033333 pp |
| S3, 432 aggregate contrast checks | 0.000100000 pp |
| S4, 144 Gen scores and 48 \(\alpha=.5\) endpoint scores | 0.000033333 pp |
| S4 hard endpoint versus S3 H=16, 48 scores | 0.000000000 pp |
| S4, 432 aggregate contrast checks | 0.000100000 pp |
| S4, 288 collision-threshold checks | 0.000047486 |
| S4, 288 implemented ACK-gain checks | 0.000048043 pp |
| S5, 110 recoverable aggregate arithmetic checks | 0.000050000 pp |

These discrepancies are consistent with serialization precision. **Full S3–S5 raw-log reproduction is impossible from this archive.** Missing seed-specific actions, directional outcomes, calibration utilities and S5 predictions prevent certifying all fields to \(10^{-6}\). (R:1945–2095,2231–2333,2350–2395,2631–2775)

### S2 — kill independently confirmed

Strongest-generalist oracle-channel margin \(0.9a_1+0.1a_{\rm coll}-g_{\rm strongest}\), in pp. Paired percentile bootstrap uses 10,000 replicates, seed 26001, resampling M pairs or U images with all seeds retained together.

| Protocol | Tier | Margin | Independent 95% CI | Passing seeds |
|---|---|---:|---|---:|
| M | 20K | 2.816333 | [2.060992,3.572050] | 3/3 |
| M | 60K | 3.520667 | [2.795325,4.240675] | 3/3 |
| M | 180K | 1.506667 | [0.768300,2.263358] | **1/3** |
| M | 540K | −0.653333 | [−1.350017,0.037700] | 0/3 |
| U | 20K | −2.217407 | [−2.933208,−1.478845] | 0/3 |
| U | 60K | −2.684300 | [−3.449508,−1.916397] | 0/3 |
| U | 180K | −3.669080 | [−4.377800,−2.942675] | 0/3 |
| U | 540K | −3.992133 | [−4.676687,−3.288379] | 0/3 |

P:52 incorrectly reports 2/3 passing at M180K. The three margins are **0.845000, 2.200000, 1.475000 pp**. Only one exceeds 1.5. M540K's CI includes zero, so decisive generalist superiority is unsupported. (S2:18–24,26–33; R:1512–1542,1612–1644)

**Final gate counts remain M split 3/4, M strongest 2/4, U 0/4.** REV:36 requires at least one U tier. Kill mandatory.

## 5. Critical audit #1 — Static Hybrid-ABGG

### Implementation defect

R:2020–2042 assigns **W0=A, W1=B, W2=G, W3=G** permanently. No causal history or regime adaptation occurs.

However, whenever just one specialist and a generalist survive, R:2031,2033 uses

\[
\frac12(\texttt{spec\_pair}+\texttt{gen\_strongest}).
\]

This accesses the joint two-specialist correctness score even when one specialist is absent. In M it can reproduce a symmetry-averaged expectation, while individual realized scores use unavailable outcomes. In U it assumes the unavailable fused two-specialist result. Consequently this is a **static scoring proxy**, not a demonstrated deployable Hybrid decoder.

Additionally S3 chooses the strongest Gen separately by DEV seed. M540K consequently reports 61.386667% versus S2's architecture-level 61.300000%. (R:1518,1981; S2:26–32; S3:13,37)

### All 24 H=16 contrasts

The first two numeric columns reconstruct realized aggregate contrasts using the discrete score grids. Negative values favor Hybrid.

**The original realized-episode paired bootstrap CIs are irrecoverable.** For example, raw row 7510 contains M60K `spec_pair=0.5000`, `spec_coll=0.2600`, which cannot distinguish A-only from B-only correctness. That distinction determines the realized collision score.

To provide independently calculable paired intervals, the last two columns report **channel-integrated** 95% CIs. I integrated the exact H=16 multinomial history and survival PMFs, used balanced hard assignments and architecture-level strongest Gen, then resampled the paired raw image units 10,000 times. These intervals measure image uncertainty under the channel expectation. They must not be attached to the realized point estimates as their original CIs.

| Channel | Protocol | Tier | Bayes−Hyb | Oracle−Hyb | Integrated Bayes 95% CI | Integrated Oracle 95% CI |
|---|---|---|---:|---:|---|---|
| 1 | M | 20K | 0.041600 | 0.254000 | [−0.122869,0.615627] | [0.018658,0.758008] |
| 1 | M | 60K | 0.288000 | 0.507333 | [−0.049996,0.659795] | [0.125992,0.837358] |
| 1 | M | 180K | −1.081733 | −0.816000 | [−1.240771,−0.500630] | [−1.042017,−0.301642] |
| 1 | M | 540K | −2.218400 | −1.972667 | [−2.430179,−1.746799] | [−2.215675,−1.532308] |
| 1 | U | 20K | −2.244267 | −2.131200 | [−2.252006,−1.543487] | [−2.156404,−1.445135] |
| 1 | U | 60K | −2.853600 | −2.667867 | [−2.809015,−2.064589] | [−2.677387,−1.930658] |
| 1 | U | 180K | −3.434933 | −3.251200 | [−3.464943,−2.763229] | [−3.309272,−2.606721] |
| 1 | U | 540K | −3.604000 | −3.398933 | [−3.776691,−3.102157] | [−3.601141,−2.922629] |
| 2 | M | 20K | 0.451867 | 0.358667 | [0.018528,0.757878] | [0.018658,0.758008] |
| 2 | M | 60K | 0.678133 | 0.718667 | [0.125832,0.837196] | [0.125992,0.837358] |
| 2 | M | 180K | −0.641467 | −0.625600 | [−1.042199,−0.301821] | [−1.042017,−0.301642] |
| 2 | M | 540K | −1.914933 | −1.761067 | [−2.215873,−1.532505] | [−2.215675,−1.532308] |
| 2 | U | 20K | −1.814267 | −1.872267 | [−2.156488,−1.445222] | [−2.156404,−1.445135] |
| 2 | U | 60K | −2.142533 | −2.140933 | [−2.677507,−1.930781] | [−2.677387,−1.930658] |
| 2 | U | 180K | −2.597067 | −2.674267 | [−3.309420,−2.606866] | [−3.309272,−2.606721] |
| 2 | U | 540K | −3.019067 | −3.117600 | [−3.601305,−2.922790] | [−3.601141,−2.922629] |
| 3 | M | 20K | −1.235867 | −1.272933 | [−1.325898,−0.873891] | [−1.290491,−0.837396] |
| 3 | M | 60K | −1.574000 | −1.451467 | [−1.597990,−1.159516] | [−1.552790,−1.114650] |
| 3 | M | 180K | −2.687867 | −2.512933 | [−2.529868,−2.068134] | [−2.479032,−2.017640] |
| 3 | M | 540K | −3.340533 | −3.330800 | [−3.416771,−2.986834] | [−3.362271,−2.932400] |
| 3 | U | 20K | −2.272933 | −2.255333 | [−2.264323,−1.831161] | [−2.239994,−1.806413] |
| 3 | U | 60K | −2.613600 | −2.574400 | [−2.935524,−2.477962] | [−2.901056,−2.443934] |
| 3 | U | 180K | −3.256533 | −3.229733 | [−3.552120,−3.119306] | [−3.512227,−3.079592] |
| 3 | U | 540K | −4.040133 | −3.807600 | [−3.923990,−3.502877] | [−3.878597,−3.458197] |

Sources: S3:10–13,22–25,34–37,46–49,58–61,70–73; R:1831–1927,2002–2042,2350–2387.

**Hybrid proxy beats both Bayes and Oracle in 20/24 cells.** No exact ties. The maximum realized Bayes advantage is only **0.678133 pp**. CH1 M20K/M60K are especially weak evidence for incremental adaptation.

The M60K gains against fixed specialists remain **4.020400/5.769300 pp** on CH1/CH2. Against strongest Gen they remain **3.251300/3.591500 pp**. These narrower comparisons survive. (S3:11,35)

## 6. Critical audit #2 — S4 anchor substitution

R:2237–2246 explicitly anchors M to `gen_shared`. R:2261–2272 selects \(\alpha^*\) via CAL **oracle-regime expected utility**, then evaluates causal H=16. All 24 selected soft flags agree with the saved CAL rankings.

The following table corrects the anchor to the stronger architecture-level generalist under the same realized masks. Values are Soft_Adapt minus strongest Gen, pp.

| Channel | Protocol | 20K | 60K | 180K | 540K |
|---|---|---:|---:|---:|---:|
| CH1 | M | 1.280000 | **−0.566667** | 1.126667 | 0.720000 |
| CH2 | M | 1.226667 | **−0.506667** | 0.913333 | 0.640000 |
| CH3 | M | 0.800000 | **−0.813333** | 0.720000 | 0.426667 |
| CH1 | U | 1.533333 | 1.546667 | 1.053333 | 0.986667 |
| CH2 | U | 1.706667 | 1.413333 | 1.120000 | 0.973333 |
| CH3 | U | 1.146667 | 1.053333 | 0.666667 | 0.686667 |

Sources: S4:5,12,17,22,29,36,41,46,53,60,65,70,78,84,90,95,102,108,114,119,125,130,138,143; S3 corresponding H=16 rows.

At M60K CH1, **46.540000%** beats shared **45.653333%** but loses to split **47.106667%**. P:93,103 therefore misstates the strongest-baseline result.

- Beats report anchor **24/24**.
- Beats strongest Gen **21/24**.
- Beats \(\max(\text{strongest Gen},\text{Soft_Fixed})\) **20/24**.
- Clears registered +1 pp against that maximum **0/24**.
- Largest advantage over that maximum **0.473333 pp**, CH2 U180K.

The finite sweep cannot establish a positive derivative at 0.5. Soft branches also receive asymmetric fine-tuning, fresh optimizer state, distinct seeds and fusion calibration. Retract universal Theorem 3 confirmation. (R:2127–2207,2300–2307; REV:38)

### Additional ACK arithmetic defect

R:2280–2294 substitutes oracle collision probabilities for causal H=16 and miscomputes CH3 fixed collision probability.

| Channel | Fixed collision | Oracle collision | H=16 Bayes collision | Causal ACK gap closed |
|---|---:|---:|---:|---:|
| CH1 | 0.275000000 | 0.100000000 | 0.106949561 | 61.109250% |
| CH2 | 0.333333333 | 0.100000000 | 0.100006360 | 69.998092% |
| CH3 | 0.114323124 | 0.032050895 | 0.033818056 | 70.418884% |

CH3 fixed collision equals \(P(|S|=2)/3\). The runner uses **0.073186995**, producing the erroneous 56.21% claim. The correct oracle closure is **71.964644%**.

The AWGN threshold is a collision-rate algebraic proxy. No soft-AWGN decoder experiment appears. (R:2274–2298; P:23)

## 7. Critical audit #3 — S5 pretrained packing confound

### Actual forward path

| Budget | Specialist | Packed Gen |
|---|---|---|
| 64 | 112×112, 8×8 patches | Two 84×84 crops, each 6×6→32 patches |
| 256 | 224×224, 16×16 patches | Two 168×168 crops, each 12×12→128 patches |

- Bicubic resizing forces bounding boxes into square grids. Original aspect ratios are distorted for both methods. Gen additionally discards **11.111111%** of each embedded patch grid by center-distance selection.
- `dino.embeddings` is called independently for each crop. Each receives its own local positional coordinates. Equal-size Gen crops reuse corresponding positional locations, with no object-ID embeddings or spatial offset. Exact interpolation internals are outside the permitted evidence.
- The first five embeddings are averaged, giving one CLS and four register tokens. Both patch sets share one encoder sequence and unrestricted attention.
- Classification uses normalized mean patch features **separately per object**. CLS pooling is absent.
- Separate 80-way ridge probes train on 960 train2017 crops, paired by permutation. Regularization and fusion weights use 32 FIT images. DEV uses 128 same-image object pairs with distinct categories. Random training pairs do not eliminate this distribution difference.

(R:2419–2464,2482–2552,2577–2626,2631–2699; J:574–578)

### MAC accounting — exact equality false

R:2554–2560 charges only retained patch embeddings. R:2597–2602 embeds complete grids before trimming.

| Budget | Reported MACs | Actual Gen embedding + encoder MACs | Extra |
|---|---:|---:|---:|
| 64 | 5,977,147,392 | 5,980,760,064 | 0.060441% |
| 256 | 23,539,156,992 | 23,553,607,680 | 0.061390% |

Encoder sequence lengths match exactly. The claimed zero full-backbone MAC difference does not. This small discrepancy favors Gen in compute allocation.

### Accuracy and causal interpretation

| Quantity | 64 tokens | 256 tokens |
|---|---:|---:|
| Spec pair | 62.500000% | 66.406250% |
| Gen pair | 48.046875% | 47.265625% |
| Gen collision | 47.851563% | 49.023438% |
| Reported CH1 Spec adaptive | 59.437500% | 63.148438% |
| Actual H=16 expectation | 59.224670% | 62.922034% |
| Reported oracle Spec−Gen | 11.390625 pp | 15.882813 pp |
| Static ABGG scoring proxy | 55.273438% | 56.835938% |
| Oracle−ABGG proxy | 4.164063 pp | 6.312500 pp |

Sources: S5:2–11; R:2661–2752.

The reported CH1 adaptive values are **oracle expectations**, directly computed as \(0.9a_{\rm pair}+0.1a_{\rm coll}\). S5 samples no causal history. The static ABGG proxy follows the S3 mixed-score convention and equals \((a_{\rm spec}+g_{\rm pair})/2\) under either exact-two channel. An actually executed Hybrid decoder and its image-clustered CI cannot be recovered.

The apparent Gen deterioration is **−0.781250 pp**, equivalent to **two fewer correct classifications out of 256**. Its collision score actually improves by 1.171875 pp. These aggregates cannot establish a degradation mechanism.

The specialist advantage is genuine **for the tested packing implementation**. Its attribution to cross-object attention interference is unidentified because resolution allocation, trimming, repeated local positional coordinates, shared register/CLS context, probe fitting and attention all vary together. No matched isolated-attention or alternative-position control exists.

Finally, `sign_agreement` compares two algebraically equivalent expressions constructed from the same DEV scores. It supplies no independent predictive validation. (R:2702–2715,2748–2751)

**Retract** the mechanistic attribution in P:27,140. Preserve the conditional packed-model observation.

## 8. Final disposition

| Claim | Disposition |
|---|---|
| S2 `KILL_STOP-S2_GENERALIST_DOMINATED` | **UPHOLD** |
| SHA-256 ledger and recorded compute compliance | **UPHOLD** |
| Physical confirmation firewall | **FAIL** |
| Linear-MDS algebra and channel MI/Bayes mathematics | **UPHOLD** |
| M20K/M60K advantage over tested pure generalists | **UPHOLD, conditional** |
| General adaptive dominance over static heterogeneous deployment | **RETRACT** |
| Universal 24/24 soft advantage against strongest Gen | **RETRACT — 21/24** |
| Registered Theorem 3 +1 pp gate | **FAIL — 0/24** |
| Exact causal ACK breakevens | **RETRACT** |
| S5 causal validation and identified attention mechanism | **RETRACT** |
| Complete independent raw-log reproducibility | **FAIL** |

**Archive as a failed pilot with retained conditional diagnostics after corrections.** The defensible scientific boundary is a modest specialization benefit for known dual-input tasks under constrained worker budgets and exact-two correlated survival, relative to the tested homogeneous baselines. Unknown-domain hard specialization fails unequivocally in this experiment. Incremental causal value over feasible static heterogeneous deployment remains unresolved.

**No advancement recommendation. No confirmation evaluation authorized or performed.**