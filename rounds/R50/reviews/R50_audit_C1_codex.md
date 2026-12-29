# R50-AUDIT-C1 — Independent hostile audit

## 1. Verdict

**`INVALID_BUG_FOUND`**

The submitted numerical results are reproducible, but the mandatory exact-rational policy qualification fails. I also identified a latent invalid-midpoint aggregation bug and several material scientific confounders.

| Audit component | Result |
|---|---|
| ALOI-CALIB isolation and image integrity | **PASS** |
| L2 degradation parameters | **PASS** |
| Exact R46 realization and seed parity | **FAIL** |
| Pixel-identical backbone inputs | **FAIL** |
| Exact policy likelihood enumeration | **PASS** |
| Rational-input preservation and embedded self-test | **FAIL** |
| Freeze-then-consume and fold ordering | **PASS** |
| All 18 receivers’ NPZ recomputation | **PASS** |
| All 162 CSV rows against JSON | **PASS** |
| Independent frozen-policy and bootstrap replay | **PASS**, conditional on persisted calibration roots |
| Unqualified scientific conclusions | **FAIL** |

The failures do **not** establish that any published numerical row was calculated incorrectly. They prevent unconditional acceptance of the implementation and its strongest scientific claims.

**Isolation compliance:** Read-only audit, frozen Python 3.10 with `-I -B`, requested overlay, `CUDA_VISIBLE_DEVICES=""`, **0.0 GPU-min**. No confirmation manifest or confirmation data was accessed. No files were modified.

---

## 2. Independent numerical recomputation

### 2.1 All 18 receivers

I independently loaded all 36 float64 NPZ arrays, verified their dimensions and finite values, and recomputed cardinality-specific accuracy, utility, incremental curvature and switching roots.

For the registered `110` action pair, the independent root calculation used

\[
t=u_{011}+u_{101}-u_{010}-u_{100},
\]

\[
w_E=\frac{u_{001}+3t+9(u_{111}-u_{110})}{16u_{001}},
\qquad
w_O=\frac{3u_{001}+t+11(u_{111}-u_{110})}{16u_{001}}.
\]

I evaluated these expressions with exact rational arithmetic over the canonical binary64 means, independently of the submitted policy functions.

Abbreviations are FA for feature averaging, CP for common pose, SR for `strong_rx`, Attn for LearnedAttn and Dual for LearnedDualStream.

| Receiver | Acc1/2/3 (%) | u1/u2/u3 (nat) | g2/g3/κ3 | w_lo/w_hi/w_mid | max_abs_err |
|---|---|---|---|---|---:|
| DINO-B FA | 16.729/16.854/17.229 | .80495/.89586/.92789 | .11294/.03979/.81391 | .12809/.22983/.17896 | 0 |
| DINO-B CP | 12.729/15.479/16.062 | .72573/.89863/.95821 | .23825/.08209/.60560 | .19097/.26667/.22882 | 0 |
| DINO-B SR | 16.729/16.826/16.062 | .80495/.88206/.95821 | .09579/.09461/.90302 | .14562/.25850/.20206 | 0 |
| DINO-B Attn | 1.979/1.903/2.000 | −9.89434/−11.93626/−13.46697 | undefined | invalid | 0 |
| DINO-B Dual | 3.104/2.924/4.271 | −10.44344/−10.67548/−9.44444 | undefined | invalid | 0 |
| VGGT-L FA | 4.208/4.007/3.875 | .19135/.19380/.19463 | .01282/.00433/.97869 | .06985/.19219/.13102 | 0 |
| VGGT-L CP | 4.146/3.667/3.729 | .19145/.20093/.20309 | .04955/.01130/.91220 | .08434/.19837/.14135 | 0 |
| VGGT-L SR | 4.667/3.806/3.771 | .18590/.19322/.19281 | .03938/−.00217/.91907 | .08841/.20330/.14586 | 0 |
| VGGT-L Attn | 8.625/10.285/10.854 | 1.01025/1.28665/1.37277 | .27359/.08524/.53806 | .21533/.28259/.24896 | 0 |
| VGGT-L Dual | 8.625/10.285/10.854 | 1.01025/1.28665/1.37277 | .27359/.08524/.53806 | .21533/.28259/.24896 | 0 |
| VGGT Frame | 1.187/.771/.729 | .01449/.00972/.01000 | −.32913/.01916/1.67742 | −.03163/.17805/.07321 | 0 |
| VGGT Global | .271/.951/1.083 | .01519/.00762/.00974 | −.49819/.13928/2.13565 | −.05745/.20950/.07603 | 0 |
| VGGT Concat | .771/1.049/1.042 | .01607/.00916/.01057 | −.43027/.08768/1.94821 | −.04762/.19591/.07414 | 0 |
| Qwen FA | 4.146/2.861/2.292 | .12202/.12655/.12817 | .03712/.01327/.93903 | .08435/.20173/.14304 | 0 |
| Qwen CP | 7.000/7.542/4.833 | .15003/.19457/.19276 | .29683/−.01207/.39426 | .15004/.19932/.17468 | 0 |
| Qwen SR | 7.000/7.542/4.833 | .15003/.19457/.19276 | .29683/−.01207/.39426 | .15004/.19932/.17468 | 0 |
| Qwen Attn | 1.458/1.653/1.646 | −2.71817/−5.64056/−5.64015 | undefined | invalid | 0 |
| Qwen Dual | 1.604/1.667/1.646 | −2.52173/−4.95468/−5.64015 | undefined | invalid | 0 |

All errors refer to unrounded values. The four negative-utility receivers correctly trigger the submitted validity guards.

For completeness, their formal algebraic roots still exist, although their negative slopes invalidate the registered interpretation.

| Receiver | Formal w_lo/w_hi/w_mid |
|---|---|
| DINO-B Attn | .22428/.31703/.27066 |
| DINO-B Dual | .00308/.10779/.05543 |
| Qwen Attn | .31583/.45963/.38773 |
| Qwen Dual | .65380/.73602/.69491 |

These should remain excluded from the primary switching-law analysis.

### 2.2 Artifact reconciliation

| Verification | Coverage | max_abs_err |
|---|---:|---:|
| NPZ → JSON mean mask utilities | 144 values | 0 |
| NPZ → JSON accuracy and cardinality utilities | 108 values | 0 |
| NPZ → JSON incremental metrics | 54 fields, including nulls | 0 |
| NPZ → JSON pooled and individual-fold roots | All 18 receivers, 36 folds | 0 |
| NPZ → CSV directly recoverable metrics | 2,106 fields | 0 |
| CSV → JSON | **162 rows × 29 columns** | **0** |
| Independent policy replay, mean differences | 792 | 2.22×10⁻¹⁶ |
| Independent policy replay, CI endpoints | 1,584 | 3.33×10⁻¹⁶ |
| Independent policy replay, defined D retention ratios | 57 | 1.37×10⁻¹³ |
| Replay using submitted floating-point evaluation order | All policy metrics and CIs | **0** |

No missing rows, duplicate row keys, incorrectly populated null fields or inconsistent positivity flags were detected.

### 2.3 Exact-tie counterexamples

I independently constructed the likelihood distributions by integer convolution of ordered observations. This avoids relying on the submitted stars-and-bars enumeration.

| H | Full likelihood buckets | Six states | D states |
|---:|---:|---:|---:|
| 4 | 25 | 329 | 9 |
| 8 | 81 | 6,105 | 17 |
| 16 | 289 | 194,769 | 33 |

All integer distributions matched exactly, including the Six and D decision digests for the tested inputs.

| Counterexample | Expected static | Observed | Maximum rate error |
|---|---|---|---:|
| `[-1, 1]` | AAA | AAA | 0 |
| `[-1, 1/3]` | AAB | AAB | 0 |
| `[-1, 1/9]` | AAB | AAB | 0 |
| `[-1, 1−2⁻⁶⁰]` | AAB | AAB | 0 |
| `[-1, 3]`, `[-9, 1]`, `[-1, 33]`, `[-1, 1/33]` | Registered rule | Correct | 0 |
| Original R49 binary64 utility and binary64 weight | AAA | AAA | 0 |
| Exact rational utility containing `11/20`, weight `1/5` | Exact tie | **Inexact positive sum** | 0 for this decision |
| Additional exact rational tie described below | AAA | **AAB** | **0.0747571 on D** |

### P0-01 — Actual rational-preservation bug

**Evidence:** `exact_policy_core.py:143–157,169–183,374–385`.

Both action differences and root calculations use

```python
u_f = [Fraction(float(x)) for x in u8]
```

This silently discards exact rational inputs.

For the requested exact utility vector, the independent result is

\[
(dc_E,dc_O,K)=(-1/160,\;1/160,\;1/5).
\]

The submitted implementation instead produces

\[
dc_E+dc_O=\frac{1}{180143985094819840}.
\]

I executed the embedded self-test. It fails with

```text
AssertionError: Expected exact zero sum, got 1/180143985094819840
```

The original R49 binary64 case does pass when both `.55` and `.20` retain their binary64 representations. The R50 self-test mixes binary64 `.55` with rational `1/5`, which changes the mathematical input.

**Additional adversarial counterexample:** Replace the two utility entries `11/20` and `1/4` at indices 3 and 5 with `9/20` and `7/20`. Their exact sum remains unchanged.

The true action differences remain `(-1/160,1/160)`. The submitted implementation now produces

\[
dc_E+dc_O=-\frac1{720575940379279360},
\]

reversing the static decision from AAA to AAB.

At H=16 this changes the Full, Six and D conditional action rates by approximately **0.016951, 0.032982 and 0.074757**, respectively.

This is a genuine qualification failure. The submitted production utilities are binary64 arrays, and I found no evidence of this failure changing their reported decisions.

---

## 3. Code, methodology and confounder findings

### 3.1 Data isolation — PASS

**Evidence:** `run_r50_c1.py:67–75,555–580`.

The dataset-reading execution path uses the CALIB manifest and its CALIB image records. Confirmation references occur in comments, metadata and the exclusion check. I found no executable confirmation loading path in the runner.

I independently verified:

- 100 unique object IDs and 7,200 distinct object/view records.
- All 72 angular positions per object.
- All 7,200 image lengths, dimensions and SHA-256 values.
- All expected CALIB-relative filenames using no-follow file opens.
- The CALIB manifest SHA-256 matches R46’s registered digest.
- The gallery/calibration/evaluation splits are disjoint `0::3`, `1::3`, `2::3`.

**Qualification:** Static inspection and CALIB integrity checks cannot certify the complete historical process-access history. The runner also lacks R46’s explicit manifest-digest enforcement. Its prefix assertions should become non-optional path-containment checks.

### 3.2 R46 degradation parity — material protocol deviation

**Evidence:** `run_r50_c1.py:7–8,74–75,99–118,577–594`; `run_r46_c1.py:89–102,354–356,373–376,666–680`; `R50_RESEARCH_DESIGN.md:16–18`.

The executed degradation parameters are correct.

| Parameter | R46 | R50 |
|---|---:|---:|
| Gaussian sigma | 1.40 | 1.40 |
| Cutout | 32 | 32 |
| Noise sigma | .15 | .15 |
| Optical seeds | 5 | **2** |
| Realizations per seed | 3 | **1** |
| Calibration RNG | `100s+21` | **`100s+2`** |
| Evaluation RNG | `100s+22` | **`100s+1002`** |
| Episodes per split | 36,000 | **4,800** |

R46 also rolls the degradation-realization dimension between views. R50 rolls only the pose dimension within each seed.

The R50 docstring and progress messages incorrectly report three seeds and 7,200 episodes per split. The degradation docstring at line 100 incorrectly states `2.0/48/.35`.

The JSON correctly records two seeds. The design’s same-seed requirement remains unmet.

### 3.3 Backbone fairness — substantial confounding

**Evidence:** `run_r50_c1.py:121–124,583–591,638–645,679–705,746–758,837–852`.

| Backbone | Actual input treatment | Descriptor |
|---|---|---|
| DINOv2-B | Shared FP16 buffer → FP32 normalization/inference | CLS |
| VGGT-DINOv2-L | FP16 → BF16 input, normalization and inference | CLS |
| VGGT-1B | FP16 → BF16, internal normalization | Mean final patch tokens |
| Qwen2VL-Vis | FP16 → rounded uint8 RGB → native processor → BF16 | Mean merged visual tokens |

The shared degradation buffer is real. The claim of pixel-identical effective backbone inputs is too strong.

**VGGT normalization and alignment**

I checked the locally installed VGGT implementation, including `aggregator.py:52–71,128–142,187–212,241–259`.

- The single-view patch encoder normalization is consistent with the aggregator’s own constants.
- No double normalization was detected.
- The frame/global stream ordering is correct.
- The 224×224 input yields 256 patches, compared with 1,369 patches at 518×518.
- Positional interpolation is implemented.
- The aggregator uses alternating frame and global attention blocks. The final frame stream has already received information from earlier global blocks.

The single-view accuracy comparison mixes checkpoint provenance, descriptor choice, resolution and numerical precision. The gallery consists of independently encoded views, while multiview queries receive joint processing.

**View-roll alignment passes.** The `011` pair is correctly obtained by rolling the `110` output by −4. The `101` and `111` cases also use the correct shifts. All three VGGT receivers exhibit exact per-object singleton and equivalent-pair symmetry in the saved arrays.

**Qwen preprocessing**

The installed processor’s patch size 14 and merge size 2 are compatible with 224×224. The resulting 64 merged visual tokens per image make the reshape and mean pooling structurally valid. No cross-image pooling error was found.

Mean pooling remains an unvalidated identity-recognition readout. The extra uint8 conversion and BF16 execution are additional uncontrolled differences.

### 3.4 Learned fusion — no discovered evaluation-label leakage, serious calibration reuse

**Evidence:** `run_r50_c1.py:239–265,267–307,309–337,383–403`.

The head’s gradient updates use only 50 training objects, local labels and the corresponding 50 gallery prototypes. The label flattening and fold indexing are correct.

However:

1. The same training-object calibration observations are reused for head optimization, inverse-temperature fitting, blend selection and policy calibration.
2. Calibration scoring uses all 100 gallery identities as candidate classes, including held-out gallery prototypes.
3. The claimed completely unseen-object description therefore needs qualification. This is object-disjoint query training with a shared closed-set gallery.
4. The blend is described as standardized at lines 309–310, but lines 325–334 directly interpolate raw scores.
5. **41 of 108 fitted inverse temperatures hit the upper bound of 100.** All six VGGT-L Attn temperatures hit that bound.

The evaluation-label isolation is sound under the stated closed-set protocol. The learned receiver’s downstream calibration is strongly in-sample.

### 3.5 Freeze-then-consume — PASS with a persistence gap

**Evidence:** `run_r50_c1.py:377–442,444–503,506–515,596–602`.

I executed the isolated CPU evaluation function with synthetic 100-object scores and instrumented its policy calls.

- Six final temperature fits and 18 policy freezes occurred per receiver.
- Changing evaluation scores left all six fitted temperatures and all 18 freeze inputs unchanged.
- Injected sentinel action rates were consumed directly by the intended fold.
- All nine weight modes matched direct bootstrap indexing.
- Independently scored object utilities matched within `4.44×10⁻¹⁶`.
- Accuracy matched exactly.

The ordering is correct:

- Fold 0 evaluates objects 50–99 and writes to those global indices.
- Fold 1 evaluates objects 0–49 and writes to those global indices.
- Bootstrap columns refer to that global ordering.

The evaluation roots computed at line 410 are diagnostic and do not enter the policy decisions.

**Persistence gap:** `run_r50_c1.py:371,405,435–442,880`.

The runner collects `u_cal_fold_8` but never serializes it. The exact midpoint fractions, frozen rate fractions and decision hashes are also omitted from the published artifacts.

Nevertheless, all 324 submitted fold policies could be reconstructed conditionally from the saved calibration roots:

- All 288 fixed-weight decisions were invariant under ±1 ULP perturbations of both persisted roots.
- All 36 calibration midpoints had `E_lt_O` ordering, implying the exact normalized decision input `(-1,+1)`.

This independently reproduces the downstream policy outputs. It cannot establish that the original calibration vectors, beta fits or frozen-policy lineage were generated correctly.

### P1-01 — Invalid calibration midpoints silently become zero gains

**Evidence:** `run_r50_c1.py:375,424–433,475–488`.

When a calibration root is invalid, the corresponding midpoint arrays retain their zero initialization. The subsequent aggregation still consumes them.

I reproduced this with a constant-score calibration fixture. Both midpoint weights were null, yet the reported gain and CI were `0 [0,0]`.

A single invalid fold would similarly contaminate the pooled estimate.

All 36 submitted calibration roots are valid, so this bug does not affect the present tables.

---

## 4. Scientific diagnosis

### A. DINOv2-B parity with R46 — partial support

I independently reconstructed R46’s corresponding first50/last50 evaluation from its CALIB per-object archive.

| Receiver | R46 κ3 | R50 κ3 | R46 Full−Static at .20 | R50 Full−Static at .20 |
|---|---:|---:|---:|---:|
| FA | .81454 | .81391 | +.004109 | +.004128 |
| CP | .55598 | .60560 | −.004737 | **+.006850** |
| SR | .92031 | .90302 | +.010158 | +.009466 |

FA and SR show good descriptive agreement. Both SR routing strings also reproduce the historical split choices.

The CP difference is **+0.011586 nat**, with independently recomputed paired object-bootstrap CI **[+.002076,+.021276]**. This exceeds the design’s `.002 nat` meaningful-difference threshold.

**Conclusion:** R50 broadly reproduces the DINO-B anchor and strong-receiver behavior. Exact R46 parity across all three receivers is rejected.

### B. VGGT-1B collapse — observed, causal attribution unsupported

**Evidence:** `r50_c1_summary.json:5274–5295,5796–5815,6317–6337`.

The observed singleton accuracies are correct:

- Frame stream — 1.1875%
- Global stream — 0.2708%
- Concat stream — 0.7708%

All satisfy the preregistered failure condition in `R50_RESEARCH_DESIGN.md:23`.

The uniform-chance reference is 1%. The independently bootstrapped singleton utility intervals cross zero for all three streams. Between 3,708 and 4,752 of 20,000 draws have nonpositive singleton utility, depending on the stream.

Consequently, their large normalized curvature values are unstable.

The defensible finding is that **these frozen VGGT descriptors, under the tested low-resolution degradation and gallery-matching protocol, fail to provide reliable object-identity recognition**.

The experiment cannot isolate whether the cause is 3D pretraining, cross-view attention, aggressive resolution reduction, pooling, floating-point precision or gallery/query mismatch. Singleton performance alone cannot establish a harmful effect of interaction between multiple views.

VGGT-DINOv2-L should also be identified as the VGGT-checkpoint patch encoder. Its 4.21% result does not establish that a generic pretrained DINOv2-L is inferior to DINOv2-B.

### C. Qwen2VL-Vis — genuine point estimates, weak generalization evidence

**Evidence:** `r50_c1_summary.json:6839–6875,7359–7396,7411–7475,7885–7888`.

The reported changes reproduce:

| Metric | FA | CP |
|---|---:|---:|
| Acc1 | 4.146% | 7.000% |
| Acc3 | 2.292% | 4.833% |
| κ3 | .93903 | .39426 |
| g3 | .01327 | **−.01207** |
| calMid Full−Static | +.001486 | +.001187 |

The paired Acc1 improvement is **+2.854 percentage points**, with a 95% CI of **[−.062,+6.083] pp**.

Other important qualifications:

- CP accuracy falls from 7.542% at two views to 4.833% at three views.
- Its held-out fold midpoints are `.11271` and `.48101`.
- The second held-out fold reverses the E/O root order.
- Its calMid Full−Static CI is **[−.005122,+.007768]**.
- Qwen SR selects `CCCCCCC` in both folds and is exactly identical to Qwen CP.

The curvature change is a legitimate exploratory observation. A robust improvement in operational adaptation or a universally superior multimodal fusion mechanism has not been established.

### D. Learned-MV-Attn — calibration-overfit diagnosis strongly supported

#### DINO-B and Qwen

| Receiver | Calibration u1, fold 0/1 | Evaluated u1 | calMid Full−Static | Absolute Full utility |
|---|---|---:|---:|---:|
| DINO-B Attn | 4.6047/4.5696 | −9.8943 | +.25954 | −8.04213 |
| DINO-B Dual | 4.6047/4.5759 | −10.4434 | −.29119 | −7.20237 |
| Qwen Attn | 4.5121/4.2888 | −2.7182 | +.20855 | −3.12126 |
| Qwen Dual | 4.5150/4.2957 | −2.5217 | +.36828 | −2.79609 |

The calibration-to-evaluation gap is extreme. The positive differences are mathematically real relative to their frozen baselines, but all four absolute Full utilities are below uniform prediction.

DINO-B Attn additionally loses **0.09344 nat against shuffled Full** and **0.02306 nat against Six** at calMid.

These gains cannot support a useful semantic-communication improvement claim.

#### VGGT-DINOv2-L LearnedAttn

**Evidence:** `r50_c1_summary.json:4220–4249,4265–4328,4340–4375,4422–4454`.

The learned receiver genuinely improves the observed recognition metrics:

| Metric | FA | LearnedAttn |
|---|---:|---:|
| Acc1 | 4.208% | 8.625% |
| Acc3 | 3.875% | 10.854% |
| u3 | .19463 | 1.37277 |
| κ3 | .97869 | .53806 |

The like-for-like Acc3 improvement is **+6.979 pp**, CI **[+.750,+13.250] pp**.

The policy-transfer failure also reproduces.

| Fold | Calibration interval | Evaluation interval |
|---|---|---|
| 0 | [.08546,.19983] | [.19974,.27654] |
| 1 | [.09159,.20308] | [.23604,.29062] |
| Pooled evaluation | — | [.21533,.28259] |

At fold-specific calibration midpoints:

\[
\mathrm{Full-Static}=-0.018977
\quad[-0.029572,-0.008547].
\]

**The `+0.03123` at `w=0.15` is indeed a wrong-static-baseline artifact for the claim of superiority over the best fixed action.**

My independent counterfactual reconstruction gives:

| Policy at w=.15 | Expected utility (nat) |
|---|---:|
| Frozen static AAB | .8096725 |
| Shuffled Full | .8339875 |
| Six | .8370425 |
| Full | .8409024 |
| Always AAA | **.8596587** |

| Contrast | Mean | 95% CI |
|---|---:|---:|
| Full − frozen AAB | +.031230 | [+.024433,+.038076] |
| Full − always AAA | **−.018756** | **[−.029907,−.007832]** |
| Full − shuffled Full | +.006915 | [+.002932,+.010949] |
| Full − Six | +.003860 | [+.002755,+.004948] |

Both evaluation folds favor AAA in both environments at this weight. Calibration selected AAB as their static policy.

The information-dependent component remains detectable against shuffled Full and Six. Its magnitude is insufficient to overcome the transferred decision error against always-AAA.

Always-AAA here is a retrospective diagnostic. It must not be selected using evaluation data in a deployable policy.

VGGT-L Dual is also numerically identical to Attn because every blend coefficient equals 1 (`r50_c1_summary.json:4740–4758`).

### E. Universal D retention — descriptive range confirmed, universality rejected

The eight distinct non-collapsed frozen outputs reproduce the claimed range.

| Receiver | calMid Full−Static | 95% CI | D retention |
|---|---:|---|---:|
| DINO-B FA | .007771 | [.004421,.011112] | 97.73% |
| DINO-B CP | .005576 | [−.003077,.014525] | 97.50% |
| DINO-B SR | .006503 | [.000939,.012215] | 98.91% |
| VGGT-L FA | .002451 | [.001202,.003672] | 97.39% |
| VGGT-L CP | .002087 | [−.000505,.004759] | 97.71% |
| VGGT-L SR | .001529 | [−.000415,.003476] | 98.91% |
| Qwen FA | .001486 | [.000194,.002685] | 97.43% |
| Qwen CP | .001187 | [−.005122,.007768] | 96.26% |

**Four of eight** Full−Static CIs cross zero. For Qwen CP, 7,433 of 20,000 bootstrap draws yield a nonpositive Full−Static denominator.

There is also a structural reason for the narrow retention range. All 36 calibration midpoints induce exactly the same normalized policy difference `(-1,+1)`.

The resulting H=16 conditional AAA rates are:

| Policy | P(AAA given E) | P(AAA given O) |
|---|---:|---:|
| Full | .101154 | .915797 |
| D | .140295 | .934462 |

The ratio of their conditional-rate separations is **97.48647%**. At a correctly centered evaluation tie, this is the implied gross-gain retention independently of receiver architecture.

The empirical concentration around 97.5% therefore has a substantial channel-mechanism explanation.

Fixed-weight counterexamples also exist:

- VGGT-L SR at `.10` — 88.19%.
- DINO-B CP at `.25` — 90.33%.
- DINO-B SR at `.15` — 141.18%.

**Required claim:** Across eight distinct selected frozen receiver outputs, the fold-calibration-midpoint point estimates retain 96.26%–98.91% under this specific H=16 channel experiment. Universal sufficiency and a uniform statistical lower bound are unsupported.

---

## 5. Mandatory amendments for Round 50

| Priority | Required amendment |
|---|---|
| **P0** | Preserve exact rational inputs in both action and root calculations. Separate exact-rational fixtures from binary64 fixtures. Make the embedded self-test assert all decision rates and hashes. |
| **P0** | Correct the retrospective claim that all R49 numerical qualifications already pass. Include the newly demonstrated rational tie reversal. |
| **P1** | Persist each fold’s `u_cal_8`, object indices, exact midpoint fraction, frozen action-rate fractions and decision digests. Preserve sufficient calibration scores for independent beta refitting. |
| **P1** | Reject or explicitly return null midpoint statistics when any required calibration root is invalid. |
| **P1** | Correct the seed count, RNG derivation, realization count, episode count, L2 docstring and effective input-precision descriptions. Disclose the R46 protocol deviation. |
| **P1** | Restrict VGGT conclusions to the tested checkpoint, resolution, normalization, descriptor and gallery-matching protocol. |
| **P1** | Identify the shared 100-class gallery and calibration reuse. Require separate inner object-disjoint calibration before interpreting trained-head policy transfer as reliable. |
| **P1** | Report absolute utility, both fixed-action diagnostics, Full−shuffle and Full−Six alongside Full−Static for learned receivers. |
| **P1** | Report paired architecture contrasts and denominator-validity counts. Remove unconditional universal-retention language. |
| **P2** | Label `w=.40` as an exploratory addition. The registered grid in `R50_RESEARCH_DESIGN.md:21` ends at `.30`. |
| **P2** | Distinguish pooled evaluation midpoint from the average of two separately applied calibration midpoints in the CSV. |
| **P2** | Correct the cost accounting. `run_r50_c1.py:688–708,806,818,945–948` charges the joint single-view VGGT timing to its standalone patch encoder. Peak VRAM is global, and learned-head inference cost is missing despite the design’s per-receiver requirement. |

## Final assessment

The archived R50-C1 results remain useful as **CALIB-only exploratory evidence**. Their strongest contribution is the demonstrated separation between improved recognition utility and degraded policy transfer, particularly for the learned VGGT-L receiver.

The exact-rational qualification, exact R46 parity, architecture-causal attribution and universal-retention claims require correction before scientific acceptance.

**Final verdict: `INVALID_BUG_FOUND`.** No holdout consumption or GPU expenditure is required to repair the identified numerical qualification and reporting defects.