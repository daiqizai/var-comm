# R3-AUDIT — Independent Phase-5 Scientific Audit

**Verdict: Both experiments are numerically reproducible. Both original KILL decisions are justified. Confirmation remains blocked.**

I executed independent, read-only Python verification scripts using the registered Python environment. I recomputed the results from raw CSVs, reconstructed decision rules from JSON tables, and independently evaluated the analytical formulas. Neither experiment's existing verification script was used as the basis for acceptance.

| Audit item | R3-P1 | R3-P2 |
|---|---:|---:|
| Raw CSV rows verified | 717,600 | 3,158,400 |
| Frozen artifact hashes matched | 32/32 | 18/18 |
| Analytical verification | PASS | PASS |
| Raw numerical recomputation | PASS | PASS |
| Recorded holdout accesses | 0 | 0 |
| Scientific advancement | **KILL** | **KILL** |

P2 CSV parsing took **0.65 seconds**, with the main recomputation and bootstrap verification completing in **1.88 seconds**.

---

## 1. R3-P1 — Posterior Blackwell

### 1.1 Exact six-state operator verification

I constructed the six-state conditional-expectation matrices using exact rational arithmetic and obtained their symbolic eigenvalues at \(p=3/4\).

| Operator | Independently computed eigenvalues |
|---|---|
| \(K_w\) | \(0^{\times4}, 0.75, 1\) |
| \(K_s\) | \(0^{\times3}, 0.211324865405, 0.788675134595, 1\) |
| \(K_s-K_w\) | \(0^{\times5}, 0.25\) |
| \(K_s^2-K_w^2\) | **−0.026560775367**, \(0^{\times4}, 0.130727442034\) |

The two nonzero eigenvalues of the square increment are exactly

\[
\lambda_\pm=\frac{5\pm\sqrt{57}}{96}.
\]

The claimed positive-semidefinite increment and indefinite square increment are correct.

| Metric | Weak | Strong | Strong − Weak |
|---|---:|---:|---:|
| Agreement | 0.541666667 | 0.555555556 | +0.013888889 |
| Brier | 0.234375000 | 0.236111111 | +0.001736111 |
| Log loss, bits | 0.954434003 | 0.959344449 | +0.004910446 |
| Classification error | 0.375000000 | 0.388888889 | +0.013888889 |

**All four witness scores reproduce.**

### 1.2 Exact inversion intervals

Symbolic simplification gives

\[
\Delta B=\frac{(1-p)(5p-3)}{108}.
\]

Independent high-precision root solving of the log-loss difference gives

\[
p_0=0.606016000243801533315085830772\ldots
\]

| Loss | Verified open inversion interval |
|---|---|
| Brier | \((0.6,1)\) |
| Log loss | \((0.606016000243801533\ldots,1)\) |
| Classification error | \((3/7,1)\) |

At \(p=0.6\), the log-loss difference is −0.000324228448748 bits. The distinction between the Brier and log-loss boundaries is genuine.

### 1.3 Minimum partial provenance

I recomputed all **606 rows** of `provenance_curve.csv`, including the shared-tag log-loss tangent optimization and curvature checks.

Minimum information rates at \(p=0.75\), in bits:

| Comparison | Brier | Log loss | Error |
|---|---:|---:|---:|
| `strong_only` | 0.075861707486 | 0.073493860577 | 0.115065864334 |
| `both_tagged` | 0.123018006132 | 0.121185235337 | 0.115065864334 |

Maximum absolute rate discrepancy across the entire curve was **6.6058269965196814e−15**.

**PASS.** All six requested thresholds reproduce.

### 1.4 CLINC150 empirical recomputation

I reconstructed the fitted decoder tables, checked all 392 cross-fitting tables, replayed the per-unit expectations, and independently repeated the 2,000-draw bootstrap and Holm correction at the primary operating point.

| At \(p=0.75\) | Binary | Quartile |
|---|---:|---:|
| Prespecified families | 36 | 36 |
| Agreement improved | 36 | 36 |
| Negative alignment | 4 | 1 |
| Brier worsened | 2 | 1 |
| Log loss worsened | 2 | 1 |
| All three directional conditions | **2/36** | **1/36** |
| All magnitude thresholds | 0/36 | 0/36 |
| Holm-adjusted passes | **0/36** | **0/36** |

The three directional inversions are:

| Bins | Target / view | ΔAgreement | ΔBrier | ΔLog |
|---|---|---:|---:|---:|
| 2 | group09 / specialist | +0.000206374 | +0.000011599 | +0.000016004 |
| 2 | in_scope / specialist | +0.000004094 | +0.000000647 | +0.000017467 |
| 4 | in_scope / specialist | +0.000008916 | +0.000005636 | +0.000128511 |

All 216 primary adjusted p-values reproduced exactly. Every directional inversion already fails the minimum effect-size requirements before multiplicity correction.

**Scientific verdict:** The mathematical counterexample is valid. The prespecified natural-data prevalence hypothesis failed.

### 1.5 FSDD cross-speaker distribution shift

The four-bin speech results require an important distinction. Only `lt5` and `high4` exhibit positive differences for both losses.

| Target | \(\langle u,v\rangle\) | Pooled-law ΔB | Held-out ΔB | Pooled-law ΔL | Held-out ΔL |
|---|---:|---:|---:|---:|---:|
| lt5 | +0.003942 | −0.005461 | **+0.001440** | −0.016473 | **+0.070654** |
| even | +0.036614 | −0.016744 | −0.013322 | −0.058501 | +0.002406 |
| low4 | +0.002220 | −0.001736 | −0.000564 | −0.005987 | +0.040608 |
| high4 | +0.009479 | −0.006255 | **+0.004221** | −0.020458 | **+0.059576** |

I independently compared each fitted three-speaker \((Y,S,T)\) table against its held-out speaker distribution.

| Target | Mean total variation distance | Mean fitted-law ΔB | Actual held-out ΔB |
|---|---:|---:|---:|
| lt5 | 0.546667 | −0.028274 | +0.001440 |
| even | 0.356333 | −0.044159 | −0.013322 |
| low4 | 0.487833 | −0.022171 | −0.000564 |
| high4 | 0.522000 | −0.027890 | +0.004221 |

For example, `high4` on Lucas has total variation distance 0.674667, fitted-law ΔB of −0.031422, and held-out ΔB of +0.036447.

The alignment identity assumes a common distribution for fitting and evaluation. Leave-one-speaker-out evaluation violates that premise through substantial empirical distribution shift.

**The speech reversals are consistent with cross-speaker decoder mismatch. They cannot independently establish the proposed same-law inversion mechanism.**

---

## 2. R3-P2 — Credible Disagreement

### 2.1 Exact Part A verification

I independently enumerated the transmitted bit, local observation, source label and every received word using rational probabilities.

For received word \(r\), let \(m_y=P(Y=y,L=l,R=r)\). The unverified contribution is \(\min(m_0,m_1)\). Verification is optimal when

\[
\min(m_0,m_1)>(0.25+e)(m_0+m_1).
\]

The resulting exact expectations reproduce the archived analytical results.

| Bits | \(p\) | Unverified error | Verify | Risk |
|---:|---:|---:|---:|---:|
| 3 | 0.48 | 0.200000000 | 0.000000000 | 0.200000000 |
| 3 | 0.38 | 0.200000000 | 0.402547712 | 0.168152832 |
| 3 | 0.02 | 0.041089280 | 0.000000000 | 0.041089280 |
| 5 | 0.48 | 0.200000000 | 0.028289358 | 0.199568579 |
| 5 | 0.38 | 0.191363747 | 0.380486867 | 0.155284006 |
| 5 | 0.02 | 0.040071410 | 0.000000000 | 0.040071410 |

All 64 ordered three-bit codeword pairs were checked.

| Hamming distance | State-aware risk | State-blind risk |
|---:|---:|---:|
| 0 | 0.200000000 | 0.200000000 |
| 1 | 0.148253333 | 0.157701739 |
| 2 | 0.140406667 | 0.150040000 |
| 3 | **0.136414037** | **0.149293077** |

Imperfect verifier sensitivity at \(p=0.38\), three bits:

| Verifier error | Verify | Risk |
|---:|---:|---:|
| 0% | 0.402547712 | 0.168152832 |
| 2% | 0.402547712 | 0.176203786 |
| 5% | 0.095966144 | 0.182591891 |
| 10% | 0.095966144 | 0.187390198 |

**Exact analytical discrepancy against `sanity_check.json` was zero** after conversion of the rational results to float64.

### 2.2 Raw CSV population integrity

| Task | Unique units | Raw rows |
|---|---:|---:|
| balanced | 3,000 | 672,000 |
| masked | 3,000 | 672,000 |
| masked_fixed | 3,000 | 672,000 |
| oos | 3,100 | 694,400 |
| speech | 2,000 | 448,000 |
| **Total** | | **3,158,400** |

Every unit was checked across its 224 experimental conditions. Unit identifiers, labels and observation bits were consistent across repetitions.

The balanced task contains exactly 1,500 examples per class. Speech contains exactly 500 recordings from each of George, Jackson, Lucas and Nicolas.

### 2.3 Balanced real-verifier curves

Immediate gain is measured in percentage points. Local gain is absolute risk reduction relative to `Local-Only`.

| \(p\) | 3-bit verify | 3-bit immediate | 3-bit local | 5-bit verify | 5-bit immediate | 5-bit local |
|---:|---:|---:|---:|---:|---:|---:|
| 0.48 | 5.7541% | 0.0000 | −0.001084 | 9.9586% | 0.0000 | −0.001178 |
| **0.44** | 27.1000% | 0.0000 | +0.002628 | 28.7912% | 0.0000 | +0.007923 |
| **0.38** | **38.8071%** | **0.0000** | **+0.023045** | **36.2733%** | **+0.4964** | **+0.033469** |
| 0.30 | 31.9944% | +2.0563 | +0.051071 | 25.3651% | +3.9678 | +0.065280 |
| 0.20 | 14.8704% | +5.4653 | +0.081170 | 7.9309% | +8.2261 | +0.096403 |
| 0.10 | 6.6528% | +9.4253 | +0.107481 | 1.9958% | +11.0972 | +0.114940 |
| 0.02 | 0.5982% | +11.7315 | +0.117519 | 0.0391% | +11.8267 | +0.118280 |

### 2.4 Critical Round-4 check at \(p=0.38\)

| Independently recomputed metric | 3 bits | 5 bits |
|---|---:|---:|
| Real verification | **38.8071104%** | **36.2733104%** |
| Oracle verification | 38.8071104% | 36.2733104% |
| Immediate gain | **0.0000000 pp** | **+0.4964297 pp** |
| Local risk gain | **+0.023045029** | **+0.033468512** |
| Gain vs State-Blind | 0.000000000 | +0.001580597 |
| Immediate gain 90% CI, pp | [0, 0] | [0.377664, 0.615196] |
| Equivalence within ±0.5 pp | PASS | **FAIL** |

Two findings are particularly important for Round 4.

- **Three bits:** Verification produces substantial risk reduction with exactly zero immediate accuracy gain. However, State-Blind achieves identical risk at this state.
- **Five bits:** The observed immediate gain falls slightly below 0.5 pp, but its confidence interval exceeds the equivalence margin. The upper TOST p-value is approximately **0.480277**.

The real and oracle verification action masks coincide at this state under both code lengths. This does not imply equal final risk because the real verifier makes mistakes.

### 2.5 Uniform-mixture gains

I recomputed these from paired per-unit risk differences over the seven equiprobable channel states, including the 10,000-draw bootstrap.

| Dataset | Bits | Gain vs State-Blind | Gain vs Blind-Matched |
|---|---:|---:|---:|
| Balanced | 3 | **+0.005007089** | **+0.011230818** |
| Balanced | 5 | **+0.005171772** | **+0.008680116** |
| Speech | 3 | **+0.013474790** | **+0.011306478** |
| Speech | 5 | **+0.009380396** | **+0.013115796** |

Balanced 95% paired bootstrap intervals:

| Bits | State-Blind | Blind-Matched |
|---:|---|---|
| 3 | [0.003220, 0.006794] | [0.008045, 0.014439] |
| 5 | [0.003052, 0.007251] | [0.007510, 0.009879] |

G4 passes under its registered point-estimate and positive-lower-bound rule. Neither State-Blind comparison establishes a lower confidence bound above 0.005.

### 2.6 Masked intervention

The raw CSV confirms that `masked` and `masked_fixed` contain identical underlying \(Y,L,X,V\) observations.

| \(p\) | Masked 3-bit | Fixed 3-bit | Masked 5-bit | Fixed 5-bit |
|---:|---:|---:|---:|---:|
| 0.48 | 100.00% | 2.21% | 100.00% | 5.84% |
| 0.44 | 97.34% | 18.87% | 95.94% | 23.87% |
| 0.38 | 83.97% | 47.36% | 71.16% | 46.77% |
| 0.30 | 56.46% | 45.76% | 39.52% | 37.68% |
| 0.20 | 21.85% | 21.85% | 11.65% | 11.65% |
| 0.10 | 0% | 11.89% | 0% | 3.57% |
| 0.02 | 0% | 0.37% | 0% | 0.02% |

**Verified:** The 100% → 0% monotonic collapse occurs only when the receiver updates its likelihoods for degraded local evidence.

With the original receiver tables frozen, both verification humps survive. The intervention therefore supports a belief-dependent explanation, while limiting stronger causal claims.

---

## 3. Calibration selection and leakage audit

### 3.1 Independent calibration reconstruction

I reproduced the seed-42 stratified split directly from the permitted training JSON.

| Partition | Count |
|---|---:|
| Original training source | 15,095 |
| Model training | 10,566 |
| Calibration | 4,529 |
| Balanced calibration | 4,499 |
| Calibration OOS | 30 |
| Model-training/calibration index intersection | **0** |

The two conditional local-only verification benefits reconstructed from `frozen/likelihoods.json` were

- \(L=0\): 0.187583742742
- \(L=1\): 0.191592920354

Consequently,

\[
c=\operatorname{round}(0.191592920354+0.025,2)=0.22.
\]

The operating-point selection also reproduces.

| Interior state | 3-bit calibration immediate gain | 5-bit calibration immediate gain | Jointly eligible |
|---:|---:|---:|---|
| 0.44 | 0.000000 pp | 0.000000 pp | **Yes** |
| 0.38 | 0.000000 pp | 0.669576 pp | No |
| 0.30 | 2.704312 pp | 4.964498 pp | No |
| 0.20 | 6.429162 pp | 9.613486 pp | No |
| 0.10 | 11.256457 pp | 12.962804 pp | No |

The shared operating-point constraint forces **\(p^*=0.44\)**. Three-bit calibration alone would also admit 0.38, where its risk reduction is larger.

### 3.2 Label leakage verdict

**PASS within the inspected code and artifacts.**

- `fit.py` consumes the training JSON for text fitting and calibration.
- `policy.select()` consumes the balanced calibration joint distribution.
- The frozen lock's input hashes contain training text and development speech only.
- `CLINC150-DEV-VAL` enters the scoring path after policy freezing.
- Independent reconstruction of selection from calibration JSON matched to **1.1102230246251565e−16**.
- All four outer speech folds and their nested calibration splits satisfy speaker exclusion.

One additional data-quality qualification emerged. There were zero exact training/dev text matches, but **21 development utterances** matched same-intent training-source utterances after lowercasing and removing punctuation and whitespace. Fourteen matched model-training entries and seven matched calibration entries. This is potential near-duplicate contamination, with no evidence of direct development-label leakage into selection.

---

## 4. Discrepancy register

### Numerical discrepancies

The following are the actual maximum absolute differences from independent float64 recomputation. Markdown comparisons use the displayed numerical table values at their published precision.

| Comparison | R3-P1 | R3-P2 |
|---|---:|---:|
| Recomputed empirical values vs `summary.json` | **2.8199664825478976e−14** | **4.785061236134425e−14** |
| Recomputed numerical tables vs `REPORT.md` | **4.997063526857026e−10** | **4.976255238101773e−7** |
| Analytical tables vs `REPORT.md` | 4.89608353859694e−13 | 4.951594689828198e−13 |
| Independently replayed unit metrics vs raw CSV | 8.348877145181177e−14 | 4.440892098500626e−16 |
| Recomputed primary Holm-adjusted p-values | 0 | N/A |
| Recomputed paired bootstrap estimates and intervals | N/A | 0 |

The largest P2 Markdown discrepancy is the upper bootstrap endpoint 0.0067935023744761895 displayed as 0.006794. This is correct six-decimal rounding. The eight-decimal P2 tables have maximum discrepancy 4.993779190512471e−9.

**No material arithmetic error or incorrect rounding was identified in the checked numerical tables.**

### Methodological limitations

| Severity | Finding | Consequence |
|---|---|---|
| High | P1 cross-speaker distribution shift | Speech reversals cannot establish the same-law mechanism. |
| High | P2 shared \(p^*=0.44\) | Suppresses the stronger three-bit operating point through the five-bit calibration constraint. |
| High | P2 OOS cost degeneracy | Verification is structurally excluded. Maximum Bayes prediction loss is \(1/11<0.22\), even with an oracle. |
| High | P2 masked intervention | Monotonic collapse depends on updating receiver beliefs. |
| Moderate | P1 log-loss clipping | At \(p=0.75\), three binary and eight quartile CLINC families have zero-probability strong-decoder events that would produce infinite unclipped log loss. |
| Moderate | P2 speech verifier weakness | V accuracy is 84.00%, with 93 errors among 492 clean disagreements, or 18.9024%. |
| Moderate | Blind-Matched budget drift | Calibration budgets match exactly. Development verification volumes differ slightly. |
| Moderate | Four speech speakers | Speaker-level uncertainty remains weakly identified. |
| Moderate | Normalized text overlap | 21 same-intent near-duplicates warrant disclosure. |

The OOS check additionally confirmed **100/100 false acceptances**, zero verification, and risk \(100/3100=0.0322580645\).

---

## 5. Holdout integrity

| Integrity check | R3-P1 | R3-P2 |
|---|---:|---:|
| Recorded confirm-test JSON opens | 0 | 0 |
| Recorded holdout speech-manifest opens | 0 | 0 |
| `theo` unit rows | 0 | 0 |
| `yweweler` unit rows | 0 | 0 |
| Authorized speech WAV count | 2,000 | 2,000 |
| Authorized speaker identities | 4/4 | 4/4 |
| Frozen input hashes | PASS | PASS |
| Confirmation execution artifacts | Absent | Absent |
| Confirmation gate | Blocked | Blocked |

**Holdout isolation verdict: PASS for all inspected execution records, source paths, frozen artifacts and raw observations.** Both runs contain exclusively authorized development populations.

The available evidence supports zero holdout accesses by the recorded experiment runs. Absolute historical filesystem-wide certification would require independent operating-system access logs. I did not open either sealed JSON or any holdout recording during this audit.

---

## 6. Final scientific decision

| Gate | R3-P1 | R3-P2 |
|---|---|---|
| G1 | PASS | PASS |
| G2 | FAIL | PASS |
| G3 | NOT EVALUABLE | **FAIL** |
| G4 | FAIL | PASS |
| G5 | — | PASS |
| **Overall** | **KILL** | **KILL** |

**Round-4 implication:** The strongest independently verified observation is the three-bit result at \(p=0.38\), with 38.8071104% verification, exactly zero immediate gain, and +0.023045029 local risk reduction. Its equality with State-Blind at that operating point is an essential limitation. The five-bit result fails formal equivalence despite its favorable point estimate.

The original gates must remain unchanged for these experiments. Any revised operating-point selection or mechanism hypothesis belongs in a separately prespecified experiment.

**Audit complete. No files modified, no experiments relaunched, no confirmation data accessed, and no Git operations performed.**