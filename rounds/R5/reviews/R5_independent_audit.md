# R5-AUDIT — Independent Raw-Log Verification, Proof Audit and 11-Holdout Seal Check

**Audit date:** 2026-12-28  
**Scope:** R5-P1 and R5-P2, development data only  
**Audit disposition:** **Numerical reproduction PASS — scientific advancement NO-GO — confirmation BLOCKED**

---

## 1. Executive ruling

Both experiments' central numerical results reproduce independently from their recorded development data. The analytical arguments are sound under their stated source and channel assumptions. The discrete optimization results withstand direct feasibility checks, exhaustive enumeration and independent optimization checks.

**Neither experiment qualifies for confirmation release.**

| Finding | R5-P1 | R5-P2 |
|---|---|---|
| Analytical reproduction | PASS | PASS |
| Primary empirical tables | PASS | PASS |
| Per-unit numerical reconciliation | PASS | PASS |
| Discrete optimization | Training-support optimum verified, population optimum uncertified | Certified within the specified discrete decision alphabets |
| Central scientific failure | Complexity interaction and metadata robustness | Charged gain, graded robustness and free-history comparison |
| Recorded unauthorized holdout opens | 0 | 0 |
| Confirmation release | **BLOCKED** | **BLOCKED** |

The most important findings are:

1. **P1's approximately 42 percentage-point gain is real for exact descriptor recovery against the evaluated codes.** Its relationship to source complexity is weak, and its downstream pixel utility remains poor.
2. **P2's representation-switching benefit survives graded losses at equal forward rate when predictive history is available.** Its magnitude falls substantially under discrete partial credit. Purchasing an additional history bit has zero incremental value when the same information is already available through transport ACKs.
3. **The unrestricted continuous proper-score optimization remains incomplete.** Exactly 384 of 2,800 fits satisfy the certification tolerance.
4. **The access evidence supports zero recorded unauthorized opens across the 11 protected populations.** Application-level audit logs cannot establish an unconditional historical absence of every possible native, shell or unlogged access.

---

## 2. Audit procedure and numerical reconciliation

I used the specified frozen Python 3.10.12 executable, the prescribed temporary-directory environment, disabled Python bytecode generation and performed the audit in memory.

No repository files were edited, created, deleted, staged or committed. No experiment was relaunched. No protected confirmation file or directory was opened, enumerated or statted.

The audit included:

- Independent integer-arithmetic analytical calculations.
- Reconstruction of development descriptors and task labels from allowlisted development inputs.
- Independent decoding of per-unit result fields and recomputation of aggregate tables.
- Independent paired bootstrap calculations using the registered seeds and resampling units.
- Inspection of encoder, decoder, optimization, channel and access-control implementations.
- Replay of saved discrete policies, supplemented by independent exhaustive and MILP checks.
- SHA-256 verification of recorded source, input, result and replay manifests.

### 2.1 Maximum absolute discrepancies

The following are the measured maximum absolute discrepancies. The distinction between numerical records and rounded Markdown tables matters.

| Comparison | Maximum absolute discrepancy |
|---|---:|
| P1 analytical table, all numerical columns | \(1.1102230246251565\times10^{-16}\) |
| P1 finite curves, all 45 points | \(2.2204460492503131\times10^{-16}\) |
| P1 reconstructed X, Y, D and raw exact outcomes | **0** |
| P1 reconstructed descriptor predictive lengths | \(4.4408920985006262\times10^{-16}\) |
| P1 geometry recovery, F1 and IoU | \(2.7755575615628914\times10^{-17}\) |
| P1 geometry pixel-count means | \(1.7053025658242404\times10^{-12}\) pixels |
| P1 geometry gain | \(3.552713678800501\times10^{-15}\) pp |
| P1 geometry bootstrap endpoints | \(2.8421709430404007\times10^{-14}\) pp |
| P1 complexity point estimates | \(6.439293542825908\times10^{-15}\) |
| P1 complexity bootstrap endpoints | \(7.105427357601002\times10^{-15}\) pp |
| P1 practicality table | \(2.4371615836571436\times10^{-12}\) |
| P1 primary `summary.json` metrics excluding pixel counts | \(7.105427357601002\times10^{-15}\) |
| P2 toy | **0** |
| P2 interpolation, all 41 points | \(8.881784197001252\times10^{-16}\) |
| P2 reconstructed source labels and folds | **0** |
| P2 all 840 sweep rows, including bootstrap endpoints | \(5.242264955462872\times10^{-13}\) |
| P2 graded comparison numerical fields | \(5.242264955462872\times10^{-13}\) |
| P2 graded retention ratios | \(7.160083637103298\times10^{-11}\) |
| P2 primary and graded `summary.json` records | \(1.1785017406396037\times10^{-13}\) |
| P2 channel-check means | \(1.9872992140790302\times10^{-14}\) |
| P2 per-unit break-even identity | \(1.2000539451051395\times10^{-12}\) |
| P2 independent primary MILP objectives | \(1.0325074129013956\times10^{-14}\) |
| P2 independent exhaustive tree objectives | \(1.1102230246251565\times10^{-16}\) |

P2 saves individual utilities rounded to 12 decimal places. Recomputing differences and ratios from these rounded inputs explains the slightly larger discrepancies in identities and retention ratios.

### 2.2 Printed report discrepancies

| Printed table | Maximum absolute discrepancy |
|---|---:|
| P1 analytical table | \(4.064107188006538\times10^{-7}\) |
| P1 primary recovery point estimates | 0.000469914040 pp |
| P1 primary confidence endpoints | 0.005000000000 pp |
| P1 complexity point estimates | 0.000470338983 |
| P1 complexity confidence endpoints | 0.004816689481 pp |
| P1 preserved/shuffled reversal | 0.000489971347 pp |
| P1 pixel metrics | 0.000049361911 |
| P2 primary table | 0.000004855161 |
| P2 rate sweep | 0.000004994273 |
| P2 predictability table | 0.000004997960 |
| P2 graded-loss table | 0.000004901583 |
| P2 source information statistics | 0.000004928119 |
| P2 interpolation table | 0.000005000000 |

All are consistent with the displayed precision. No material numerical discrepancy or gate-changing transcription error was identified.

---

# Part A — R5-P1

## 3. P1-G1 — Analytical finite-block verification

### 3.1 Exact integer calculation

For \(p=a/c\), let \(K=2^b\). I independently summed binomial-shell probabilities using integer numerators and rational denominators.

For \(p\leq 1/2\), the optimal size-\(K\) list contains the lowest-weight strings first. If \(t\) is the first Hamming weight whose cumulative multiplicity reaches \(K\),

\[
S(m,b,p)=
\frac{
\displaystyle\sum_{w<t}{m\choose w}a^w(c-a)^{m-w}
+
\left(K-\sum_{w<t}{m\choose w}\right)a^t(c-a)^{m-t}
}{c^m}.
\]

This avoids floating-point probability sorting, underflow and sampling error.

### 3.2 Independently reproduced \(n=64\) table

Here \(S_3=S(192,129,p)\) and \(S_4=S(256,129,p)\).

| \(p\) | \(h\) | \(S_3\) | \(S_4\) | Review cap | Stronger cap |
|---:|---:|---:|---:|---:|---:|
| .10 | .468996 | .999851196388 | .817742232060 | 1.000000000 | .908871116 |
| .15 | .609840 | .915957306865 | .066657442989 | 1.000000000 | .533328721 |
| .18 | .680077 | .594632791541 | .003092707345 | .866242954 | .501546354 |
| .20 | .721928 | .321080359676 | .000227421919 | .674756252 | .500113711 |
| .30 | .881291 | .000171811253 | \(2.02947011614\times10^{-12}\) | .450120268 | .450034362 |

At the registered \(p=.30\),

\[
\begin{aligned}
S_3 &=0.00017181125314267266,\\
U_{\mathrm{review}} &=.45+.70S_3\\
&=0.4501202678771999,\\
U_{\mathrm{strong}} &=.45+.50S_4+.20S_3\\
&=0.4500343622516433,\\
L_{\mathrm{adaptive}} &=.90(.97)=.873.
\end{aligned}
\]

Therefore,

\[
\boxed{
100(.873-U_{\mathrm{review}})
=42.287973212280015\ \mathrm{pp}
}
\]

The stronger cap yields a certified separation of **42.296563774836 pp**.

I also independently reconstructed the rank-weighted random-syndrome lower bounds, all achievable lower-bound columns and adaptive upper-bound columns across the entire 45-point `finite_curves.csv`.

**P1-G1 numerical ruling: PASS.**

---

## 4. P1 analytical proof audit

### 4.1 Arbitrary blind encoder converse

The proof conditions on all four current descriptors \(Y\), fixes the code's randomness and considers each possible forward response.

For any two demands that are answered correctly using the same response, their estimates determine the union of requested historical descriptors. A response alphabet of size \(2^b\) therefore supplies at most \(2^b\) candidate union strings.

Under the analytical source assumptions, the changes \(D=X\oplus Y\) retain their independent Bernoulli distribution conditional on \(Y\).

The resulting intersection probability is bounded by the corresponding optimal list mass.

At \(r=.9\), the demand weights are

\[
(.45,.45,.05,.05).
\]

Charging the largest successful demand once and charging each remaining successful demand to an appropriate pair gives

\[
P_{\mathrm{blind}}
\leq .45+.70S_3.
\]

The two opposite-demand intersections cover four regions. Their combined coefficient is .50. The remaining four intersections cover three regions and have combined coefficient .20.

Consequently,

\[
P_{\mathrm{blind}}\leq
\min\left\{
1,\ .45+.50S_4+.20S_3,\ .5+.5S_4
\right\}.
\]

**Ruling:** Valid for arbitrary demand-blind response functions under the specified source law. Nonlinear encoders and randomized codebooks are covered by conditioning on their coins.

The union-bound argument can be loose. Its tightness is unnecessary for the stated certified separation.

### 4.2 Random linear syndrome achievability

For a random binary \(b\times n\) matrix, the collision probability between two distinct strings is \(2^{-b}\).

A string of probability rank \(j\) has at most \(j-1\) higher-priority competitors. Its success probability is bounded below by

\[
\max\{0,1-(j-1)2^{-b}\}.
\]

Averaging over source strings and random matrices proves existence of a fixed matrix achieving the resulting lower bound \(L(n,b)\).

Reusing that fixed matrix across independent regions gives pair success at least \(L(n,b)^2\).

**Ruling:** Valid. Independence is needed for the product argument after fixing the matrix. The analytical model supplies that independence.

The proof does not establish that the specific eight-bit component codes used on real imagery attain these existence bounds.

### 4.3 Three strict asymptotic regimes

| Entropy regime | Blind limit | Adaptive limit at 3% crossover | Audit |
|---|---:|---:|---|
| \(h<1/2\) | 1 | 1 | PASS |
| \(1/2<h<2/3\) | .5 | .97 | PASS |
| \(h>2/3\) | .45 | .873 | PASS |

These values use \(r=.9\) or the symmetric \(r=.1\).

#### Regime I — \(h<1/2\)

Allocating approximately \(n/2\) syndrome bits per region exceeds the source entropy rate. Each demanded region is recoverable with vanishing error. The blind architecture achieves the universal upper limit of one.

#### Regime II — \(1/2<h<2/3\)

The opposite-demand intersection requires four-region recovery with a rate approaching \(1/2\). Its attainable list mass vanishes.

The blind architecture can therefore achieve at most .5 asymptotically. Allocating approximately \(2n/3\) bits per region to three regions serves one row and one column, attaining .5.

For adaptive communication, the two response branches cover complementary row/column pairs. Correct feedback gives asymptotic recovery .97.

The noisy-feedback converse is sound. Outside the exceptional event of probability at most \(4S_4\), each branch can correctly serve at most one row and one column. Conditional on orientation, serving distinct demands on the two branches gives at most \(1-\epsilon\). Repeating one demand gives at most \(1/2\).

#### Regime III — \(h>2/3\)

The list mass for every pairwise intersection vanishes. A blind response can asymptotically serve only one demand, giving .45.

For two adaptive response branches, the union of exceptional pairwise intersections has probability at most \(12S_3\). Outside that event, each branch serves at most one demand.

The best distinct-target assignment has success at most

\[
(1-\epsilon)(.45+.45)=.873.
\]

Repeating the same target yields at most .45. Sending the dominant two row targets achieves the .873 limit.

### 4.4 Potential loopholes examined

| Potential issue | Audit conclusion |
|---|---|
| Feedback request may depend on current observations | Covered by fixing the source realization and considering both counterfactual response branches |
| Receiver might infer the feedback flip from the response | The converse already grants the actual branch to the receiver |
| Shared or private randomization | Covered by conditioning on coins |
| Dependence among intersection events | Union bounds require no independence |
| Extra reliable forward bit | Its rate contribution vanishes in the strict asymptotic regimes |
| Equality at \(h=1/2\) or \(2/3\) | No boundary theorem established |
| Transfer to natural images | Unsupported without an appropriate real-source distributional assumption |

**Proof ruling: PASS within the specified analytical model.**

---

## 5. P1 source integrity, grouping and leakage

### 5.1 Independent source reconstruction

I recomputed the historical and current descriptors from the allowlisted development images using separate integer luminance calculations and quadrant-local thresholding.

For all three descriptor lengths and both spatial conditions:

- Historical descriptor X matched every recorded hexadecimal value.
- Current descriptor Y matched every recorded hexadecimal value.
- \(D=X\oplus Y\) matched exactly.
- Quadrant mask-positive pixel counts matched exactly.
- Raw Row and Col outcomes under clean and flipped feedback matched exactly.
- Raw pixel TP/FP fields matched exactly.
- Historical roughness and all three stratification indicators matched exactly.

| Dataset | Unique units | Independent groups | Outer folds | Group leakage |
|---|---:|---:|---:|---:|
| LEVIR | 1,024 | 64 parents | 5 | 0 |
| OSCD | 349 | 14 city rows | 7 | 0 |

The raw per-unit CSVs contain 6,144 LEVIR rows and 2,094 OSCD rows after repeating each unit over three lengths and two spatial conditions.

### 5.2 LEVIR grouping

Each parent contains exactly 16 distinct crop suffixes, numbered 0 through 15. The embedded identifiers agree across historical, current and mask images.

Independent border reconstruction produced:

| Parent layout diagnostic | Mean absolute mismatch |
|---|---:|
| Column-major | 15.325781 |
| Row-major | 49.984071 |
| Next-parent control | 55.634217 |

The parent grouping is supported by both identifiers and spatial continuity.

The first failed execution's mask assertion is reproducible from the actual development masks. Their pixel-value counts include nine pixels of value 156 and one of value 254. The adopted \(>127\) change threshold handles all ten consistently.

### 5.3 OSCD grouping

The 14 development rows yield exactly 349 complete nonoverlapping 128×128 tiles.

The reconstructed coverage fraction is

\[
0.8773222200025838.
\]

The outer folds use source-row identity, so tiles from the same city row never cross the training/evaluation boundary.

The supplied parquet schema contains `image1`, `image2` and `mask`. The city-level interpretation relies on the established one-row-per-city development dataset construction.

### 5.4 Encoder and decoder leakage

Inspection of `data.py`, `coding.py`, `experiment.py` and `extend.py` found the following information flow.

| Component | Information used | Ruling |
|---|---|---|
| Historical X | Historical image only | PASS |
| Current Y | Current image only | PASS |
| Blind archive transmission | X and frozen codebook | PASS |
| Blind decoder | Received syndrome, permitted Y, training dictionary | PASS |
| Adaptive archive response | X and received request | PASS |
| Adaptive fusion | Received response, sent request, surviving current descriptors | PASS |
| Ground-truth masks | Scoring, descriptive strata and source checks | PASS |
| True held-out D | Scoring and diagnostic calculations | PASS |

The linear residual operation

\[
HX\oplus HY=H(X\oplus Y)
\]

is legitimate receiver-side processing of transmitted information and current side information.

The training dictionary uses training-fold changes. The encoder receives no held-out true residual as an input to message construction.

**Zero imageB leakage into X and zero mask leakage into communication decisions were found in the audited implementation.**

---

## 6. P1-G2 — Real-data exact recovery

### 6.1 Independent primary recovery table

The following results use preserved geometry, 3% feedback crossover and the registered preferred raw orientation.

| Dataset | \(n\) | \(r\) | Adaptive % | Joint blind % | Gain pp | Parent/city 95% CI |
|---|---:|---:|---:|---:|---:|---|
| LEVIR | 16 | .9 | 87.597 | 45.508 | 42.088770 | [41.818, 42.285] |
| LEVIR | 16 | .1 | 87.596 | 45.356 | 42.239990 | [42.111, 42.339] |
| LEVIR | 32 | .9 | 87.328 | 45.083 | 42.245410 | [42.137, 42.305] |
| LEVIR | 32 | .1 | 87.328 | 45.029 | 42.299121 | [42.275, 42.328] |
| LEVIR | 64 | .9 | 87.300 | 45.000 | 42.300000 | [42.300, 42.300] |
| LEVIR | 64 | .1 | 87.300 | 45.000 | 42.300000 | [42.300, 42.300] |
| OSCD | 16 | .9 | 88.453 | 44.742 | 43.711318 | [42.272, 45.494] |
| OSCD | 16 | .1 | 88.454 | 46.862 | 41.591404 | [40.708, 42.194] |
| OSCD | 32 | .9 | 87.564 | 45.530 | 42.033954 | [41.583, 42.332] |
| OSCD | 32 | .1 | 87.564 | 45.186 | 42.378223 | [42.276, 42.453] |
| OSCD | 64 | .9 | 87.425 | 45.100 | 42.324785 | [42.240, 42.383] |
| OSCD | 64 | .1 | 87.425 | 45.057 | 42.367765 | [42.316, 42.407] |

I independently reconstructed all 1,992 geometry sweep rows and their applicable paired bootstrap endpoints.

The primary joint-code comparison spans **41.59140401146132 to 43.71131805157593 pp**.

All 72 registered endpoint comparisons against the six executable blind competitors satisfy the numerical threshold.

| Criterion | Required | Recomputed worst case |
|---|---:|---:|
| Exact recovery gain | ≥10 pp | 41.591404 pp |
| Paired lower 95% limit | ≥5 pp | 40.708437 pp |
| Gain against fitted converse | ≥10 pp | 27.876599 pp |
| Lower limit against fitted converse | ≥5 pp | 26.373622 pp |

The LEVIR crop and parent bootstrap calculations both pass. Every applicable complexity bootstrap contained 10,000 valid resamples.

### 6.2 Blind-search and optimization audit

I replayed the registered search over all folds and compared its selected codes, inner scores, injectivity indicators, training objectives and support-hit counts against all **2,160 `codes.csv` rows**.

The selected search records matched exactly.

The integer allocation counts independently evaluate to

\[
{2n+4\choose3}-4{n+3\choose3},
\]

giving 3,264, 23,936 and 183,040 for the three lengths.

All 360 `Blind-Train-Opt` records are injective on the distinct training residual support and achieve training success one.

This certifies global optimality on that empirical support. The probability of any collision under a random \(b\)-row linear map is bounded by

\[
\frac{N(N-1)}{2^{b+1}},
\]

which is below one for the stated empirical support sizes and budgets.

The unsmoothed empirical list converse is consequently vacuous for establishing generalization.

I also independently reconstructed the 5% empirical and 95% Bernoulli mixture packing values. Their maximum discrepancy was \(3.33\times10^{-16}\).

**Scientific limitation:** The fitted converse depends on the assumed conditional mixture. Its confidence interval resamples observed units while conditioning on that model. It cannot establish superiority over every possible blind code on the unknown image population.

**P1-G2 ruling: executable numerical PASS, full unrestricted claim FAIL / uncertified.**

---

## 7. P1-G3 — Complexity interaction

### 7.1 Historical complexity results

I reconstructed the historical roughness, training-fold median splits, causal conditional predictive lengths and all 144 complexity rows.

| Dataset | \(n\) | Low length | High length | Interaction \(r=.9\), pp | Interaction \(r=.1\), pp |
|---|---:|---:|---:|---:|---:|
| LEVIR | 16 | .807675 | .906630 | +.066228 | −.076739 |
| LEVIR | 32 | .729253 | .859740 | +.085128 | −.018450 |
| LEVIR | 64 | .699690 | .848283 | .000000 | .000000 |
| OSCD | 16 | .617846 | .700883 | −.793646 | +.998620 |
| OSCD | 32 | .592392 | .671363 | +.567458 | +.068266 |
| OSCD | 64 | .588209 | .665431 | −.105419 | −.131389 |

| Stratification | Minimum interaction pp | Maximum interaction pp |
|---|---:|---:|
| Historical roughness | −.793645689 | +.998619632 |
| Realized predictive length | −.102211968 | +3.429416601 |
| Mask density | −1.167612666 | +.586826633 |

The largest historical interaction occurs on OSCD at \(n=16,r=.1\), with city-bootstrap interval approximately \([-.555,2.663]\) pp.

None reaches the required eight percentage points.

### 7.2 Why the interaction collapsed

The historical low/high group mean predictive lengths span

\[
\boxed{0.5882090538\text{ to }0.9066296707\ \text{bits/bit}.}
\]

Every historical group mean exceeds .5 bits/bit. LEVIR's means also exceed \(2/3\).

The analytical model predicts a major change in the utility of feedback when the source crosses distinct compressibility regimes. The historical stratification failed to provide convincing coverage of the low-entropy regime where a universal blind code can recover all four regions reliably.

Several effects therefore operate together:

- Both historical strata frequently lead to the same preferred specialization.
- Exact recovery is unforgiving of even a single descriptor error.
- The tested compressed and overlap codes have finite-block limitations.
- At LEVIR \(n=64\), the primary gain essentially saturates at \(.873-.45=.423\).

An important qualification is that the measured predictive length is an empirical conditional cross-entropy under a particular causal predictor. It can exceed the true conditional entropy. A group mean above .5 does not prove that every sample or the true source entropy lies above .5.

The evidence supports inadequate regime separation as an explanation for the failed interaction. It does not establish the causal mechanism uniquely.

**P1-G3 ruling: FAIL.**

---

## 8. P1-G4 — Geometry reversal

All preserved and shuffled comparisons reproduce.

| Spatial condition | Minimum reversal pp | Maximum reversal pp |
|---|---:|---:|
| Preserved | 68.368624642 | 80.000000000 |
| Shuffled | 69.813896848 | 80.000000000 |

Selected noisy-feedback results:

| Dataset | \(n\) | \(r\) | Preserved pp | Shuffled pp | Difference pp |
|---|---:|---:|---:|---:|---:|
| LEVIR | 16 | .9 | 75.252 | 75.214 | +.038 |
| LEVIR | 32 | .9 | 77.373 | 77.411 | −.038 |
| LEVIR | 64 | .9 | 77.600 | 77.600 | .000 |
| OSCD | 16 | .9 | 68.369 | 69.814 | −1.445 |
| OSCD | 32 | .9 | 75.484 | 75.929 | −.445 |
| OSCD | 64 | .9 | 76.599 | 77.044 | −.445 |

The opposite endpoint produces the corresponding reversed specialization.

The reversal follows naturally from unequal probabilities of row and column demands at identical marginal delivery rates. When accidental recovery is negligible, the clean reversal approaches .8 and the noisy reversal approaches

\[
.97(.9-.1)=.776.
\]

This explains the LEVIR \(n=64\) result directly.

**P1-G4 ruling: PASS.**

The defensible interpretation is that channel demand geometry determines the preferred specialization. The preserved/shuffled comparison provides little evidence of additional benefit from natural directional image correlation.

---

## 9. P1 downstream pixel utility

### 9.1 Recomputed F1 and IoU

Preserved geometry, \(r=.9\).

| Dataset | \(n\) | Blind F1 / IoU | Adaptive F1 / IoU | Perfect ACK F1 / IoU |
|---|---:|---|---|---|
| LEVIR | 16 | .097439 / .051215 | .105078 / .055453 | .106895 / .056466 |
| LEVIR | 32 | .094251 / .049456 | .102790 / .054180 | .104547 / .055156 |
| LEVIR | 64 | .094076 / .049360 | .102047 / .053767 | .103722 / .054698 |
| OSCD | 16 | .058744 / .030261 | .066365 / .034322 | .068691 / .035567 |
| OSCD | 32 | .057270 / .029479 | .070193 / .036373 | .072598 / .037666 |
| OSCD | 64 | .057860 / .029792 | .073225 / .038004 | .075719 / .039349 |

The task brief's approximate OSCD range slightly understates its full variation. The blind minimum is .057270 and the perfect-ACK maximum is .075719.

### 9.2 Why a 42 pp recovery gain produces F1 near .10

The descriptor compares quadrant-local luminance structure across dates. The downstream prediction broadcasts each differing bit over an entire spatial cell.

The reconstructed positive fractions show a severe mismatch between luminance changes and annotated changes.

| Dataset | Descriptor XOR fraction | Ground-truth positive fraction |
|---|---:|---:|
| LEVIR | .3284–.3444 | .04197 |
| OSCD | .1830–.1952 | .02379 |

For LEVIR \(n=64\), even with perfect archive recovery, the expected confusion counts per delivered pair are approximately

\[
TP=656.612,\qquad FP=10629.263,\qquad FN=718.519.
\]

The associated F1 is

\[
\frac{2TP}{2TP+FP+FN}=.103722.
\]

False positives outnumber true positives by approximately 16.2 to one.

The independently reconstructed descriptor-XOR versus mask-density correlations are approximately .294–.318 on LEVIR and −.067 to −.043 on OSCD.

The major limitation is the semantic specificity of this descriptor and the cellwise detector. Perfect communication itself leaves F1 very low.

OSCD supplies a general scene-change mask. Its scores should not be represented as a separate building-only evaluation.

**Scientific ruling:** Strong descriptor recovery improvement is established. Strong semantic change-detection improvement is unsupported.

---

## 10. P1-G5 — Timing, energy and metadata

All 480 `practicality.csv` rows reproduce from the per-unit outcomes and registered scenario assumptions.

| Deadline | Reverse energy price | Minimum gain pp | Maximum gain pp |
|---|---:|---:|---:|
| 1.5 ms | 1 | −45.257880 | −42.994269 |
| 1.5 ms | 2 | −45.257880 | −42.994269 |
| 3.0 ms | 1 | +41.591404 | +43.711318 |
| 3.0 ms | 2 | +21.284033 | +38.583381 |

The blind one-way response completes within 1.5 ms at all three lengths. The adaptive round trip exceeds that deadline.

Doubling the reverse energy price reduces the adaptive forward allocation by one bit, preserving total normalized energy.

For shared ACK metadata:

\[
P_{\mathrm{shared,no\ bit}}
=
P_{\mathrm{shared,extra\ bit}}
=1,
\]

and

\[
\boxed{\Delta_{\mathrm{shared}}=0.000000\ \mathrm{pp}.}
\]

This result follows from an actual raw reply to the known surviving pair. The optional extra bit is redundant.

The scenario excludes hardware processing delay, practical packet overhead and measured radio energy. It should be described as an analytical resource-accounting exercise.

**P1-G5 ruling: FAIL under the mandatory adversarial-review criterion.**

---

## 11. P1 final gate audit

| Gate | Original | Independent ruling | Reason |
|---|---|---|---|
| P1-G1 | PASS | **PASS** | Exact finite bound and all three strict regimes verified |
| P1-G2 | FAIL | **FAIL / scoped numerical PASS** | All executable comparisons pass, unrestricted population superiority uncertified |
| P1-G3 | FAIL | **FAIL** | Historical interaction never reaches 1 pp |
| P1-G4 | PASS | **PASS** | Both specializations reverse strongly in preserved and shuffled conditions |
| P1-G5 | FAIL | **FAIL** | Tight deadline and shared ACK metadata eliminate the operational advantage |

**P1 final decision: STOP. Confirmation BLOCKED. Learned retrieval advancement unsupported.**

---

# Part B — R5-P2

## 12. P2 development sources and task reconstruction

I independently reconstructed the task alphabets, fold assignments, ChartQA median thresholds, CelebA bit fields and CLINC balanced representative from the allowlisted source inputs.

The reconstructed labels and folds agree exactly with the saved fitted inputs and per-unit CSVs.

| Source | Development input | Evaluated primary units | Relevant limitation |
|---|---:|---:|---|
| ChartQA | 1,056 tables | 873 | 183 excluded by numeric filter |
| CelebA | 2,451 profiles | 2,451 | No identity column |
| CLINC | 3,100 validation records | 3,000 | Official domain mapping absent |

All 1,056 ChartQA validation-table hashes matched their development manifest.

The ChartQA secondary filter finds 475 tables with at least two valid columns, 471 aligned growth examples and 42 examples with explicit year headers.

The five independently reconstructed training medians used for the primary spread bit are approximately

\[
(.216769635,\ .250586854,\ .235346000,\ .217679277,\ .272727273).
\]

### 12.1 Source information statistics

| Source | \(H(A)\) | \(H(B)\) | \(I(A;B)\) | Observed joint states |
|---|---:|---:|---:|---:|
| ChartQA | 1.061473 | 2.306017 | .452922 | 47/48 |
| CelebA | 2.674775 | 2.902338 | .051590 | 94/128 |
| CLINC balanced | 3.321928 | 7.228819 | 3.321928 | 150 feasible |

The low CelebA mutual information and higher ChartQA mutual information by themselves do not determine the charged switching outcome.

### 12.2 Design-lock chronology qualification

The P2 source and input lock matches the current core implementation.

The access chronology also shows a development-data solver benchmark before the first recorded `dev_lock.json` write. Inspection of `.cache/bench.py` confirms that it constructed training-fold empirical counts and executed exact and Hamming optimization on several rates and posterior weights.

Its printed fields were runtime and solver gap.

There is no evidence from this benchmark of holdout access or outcome-driven label changes. The defensible chronology claim is that the lock binds the subsequent main fits. The available record does not establish a cryptographically frozen design before every development-data solver call.

---

## 13. Analytical toy and interpolation audit

### 13.1 Finite toy bound

With independent uniform 12-bit A and 24-bit B, the blind comparator receives 13 short bits and 25 long bits.

The short B success probability is bounded by

\[
\frac{2^{13}}{2^{24}}=2^{-11}.
\]

An event requiring long B and either short A or long A to be correct determines the entire source pair. Its probability is bounded by

\[
\frac{2^{25}}{2^{36}}=2^{-11}.
\]

I independently checked all eight Boolean cases of

\[
\frac{a+a'}2+\frac{3b}{4}
\leq
1+\frac{3(a+a')b}{8}.
\]

Combining the short B and joint-success bounds yields

\[
U_{\mathrm{blind},+1}
\leq1+\frac{3}{4096}
=\boxed{1.000732421875}.
\]

For predictable horizon probability \(q\),

\[
U_{\mathrm{adaptive}}\geq \frac12+\frac34q.
\]

At \(q=.95\),

\[
\boxed{U_{\mathrm{adaptive}}\geq1.21250}.
\]

The strict bound-crossing condition is

\[
\boxed{
q>\frac{2051}{3072}
=0.6676432291666666\ldots
}.
\]

All `toy.json` entries reproduced exactly.

This is a sufficient separation threshold between the two analytical guarantees. The true operational crossing could occur earlier.

The toy rewards both answers at each horizon. The empirical objective rewards A at the short horizon and B at the long horizon. Their numerical utility scales cannot be interchanged.

### 13.2 Interpolation family

For the registered distribution, define \(d=1-\lambda\). Independent reconstruction yields

\[
\begin{aligned}
U_{\mathrm{blind}}&=1-\frac38d,\\
U_{\mathrm{blind},+1}&=1-\frac14d,\\
U_{\mathrm{adaptive}}&=1-\frac{3}{80}d,\\
G_{\mathrm{refine}}&=\frac38d,\\
G_{\mathrm{switch}}&=\frac{17}{80}d.
\end{aligned}
\]

These expressions follow from the uniform independent component and the fully aligned component of the mixture. The same aligned codebooks attain their componentwise bounds in this family.

| \(\lambda\) | \(I(A;B)\) | Refinement gap | Charged gain |
|---:|---:|---:|---:|
| 0 | .000000 | .375000 | .212500 |
| .25 | .119759 | .281250 | .159375 |
| .50 | .451205 | .187500 | .106250 |
| .75 | 1.006607 | .093750 | .053125 |
| 1 | 2.000000 | .000000 | .000000 |

All 41 interpolation rows agree within \(8.88\times10^{-16}\).

**Analytical ruling: PASS.**

---

## 14. P2 MILP mathematical and computational audit

### 14.1 Prefix-leaf packing equivalence

Let

\[
P=2^{b_1},\qquad L=2^{b_2-b_1}.
\]

For each possible short answer \(a\), let \(k_a\) be the number of prefixes decoding to \(a\). Let \(x_{ab}\) indicate that some leaf beneath such a prefix decodes to \(b\).

The essential constraints are

\[
\sum_a k_a\leq P,\qquad
\sum_b x_{ab}\leq Lk_a,\qquad
x_{ab}\in\{0,1\},\quad k_a\in\mathbb Z_{\geq0}.
\]

The implementation also constrains active prefix counts to avoid unused or redundant representations.

**Tree to MILP.** Any deterministic progressive tree induces such a set of distinct decoder-answer pairs. Duplicate pairs have identical task utility.

**MILP to tree.** For each row, divide its selected B answers into blocks of at most \(L\). Allocate a prefix answering \(a\) to each block. Unused leaves can duplicate feasible answers. The number of prefixes is bounded by \(P\).

The source encoder may choose the most useful active pair for each joint source state.

Randomization cannot improve the maximum of the linear expected utility with unrestricted deterministic routing.

The packing equivalence is valid for both exact and graded utility as long as the score depends only on the source state and the two decoder answers.

### 14.2 Exact-match formulation

Let \(y_a,z_b\) indicate that the respective answers are available anywhere in the tree.

For nonnegative short and long weights \(\alpha,\beta\), the statewise optimum is

\[
\min(\alpha,\beta)
[x_{ab}+\operatorname{OR}(y_a,z_b)]
+(\alpha-\beta)_+y_a
+(\beta-\alpha)_+z_b.
\]

The expression is correct for all availability patterns:

- Both answers jointly available gives \(\alpha+\beta\).
- Both individually available without a matching pair gives \(\max(\alpha,\beta)\).
- Only A available gives \(\alpha\).
- Only B available gives \(\beta\).
- Neither available gives zero.

The relaxed OR variables are bounded above by availability and one. Their objective coefficients are nonnegative, so maximization fills them correctly for every positive-mass state.

### 14.3 Discrete graded formulation

Let the distinct attainable grades for a source state be

\[
0=h_0<h_1<\cdots<h_J.
\]

The maximum attainable utility can be written as

\[
\sum_{j=1}^J(h_j-h_{j-1})
\mathbf1\{\exists\text{ active pair scoring at least }h_j\}.
\]

Each threshold auxiliary is bounded by one and the total selected pair count reaching that threshold.

Positive increments enforce the correct maximum.

The formulation is mathematically exact for the declared finite decision alphabets, subject to the implementation's score rounding and solver tolerances.

For ChartQA, Hamming scoring uses valid three-element rankings combined with a spread bit. The certification applies to that declared answer space. It does not separately certify an enlarged decoder space allowing logically inconsistent pairwise-comparison patterns.

### 14.4 Affine interval certificates

The implementation reuses policies across posterior weight ratios when endpoint solutions attain identical aggregate short and long training scores.

For two endpoint-optimal score vectors with identical training components, either corresponding policy is optimal throughout the interval by linearity.

I checked the stored interval policies against both endpoint training objectives. Maximum discrepancy was \(3.33\times10^{-16}\).

The implementation correctly separates zero-training-mass routing from the training certificate.

### 14.5 Independent computational checks

I audited all **6,400 discrete progressive policy fits**, including analytical and affine-derived fits.

| Check | Result |
|---|---:|
| Prefix-packing violations | 0 |
| Infeasible recorded decoder-score combinations | 0 |
| Suboptimal final routing above numerical tolerance | 0 |
| Maximum routing-score discrepancy | \(2.22\times10^{-16}\) |
| Maximum saved training-utility discrepancy | \(2.22\times10^{-16}\) |
| Maximum affine endpoint discrepancy | \(3.33\times10^{-16}\) |
| Training-optima CSV discrepancy | 0 |

For CLINC, feasibility was checked on its 150 feasible joint source states.

I additionally constructed a separate primary exact-match MILP using explicit A-only and B-only routing-credit variables and independently solved **80 objectives** covering:

- ChartQA and CelebA.
- All five development folds.
- Both registered weights.
- Primary blind, predictive and charged comparison objectives.

The maximum normalized discrepancy against saved policy objectives was

\[
\boxed{1.0325074129013956\times10^{-14}}.
\]

The independent formulation used the same available SciPy/HiGHS solver backend. The following exhaustive checks provide an additional solver-independent comparison.

### 14.6 Independent exhaustive tree enumeration

I selected ChartQA fold 3 at the 1/2-bit rate.

Each prefix has four possible A answers and two distinct B answers drawn from 12. There are \(4{12\choose2}=264\) maximal prefix configurations. Enumerating pairs of these configurations covers 69,696 ordered two-prefix combinations, including repeated configurations.

| Loss | Relative long weight | Exhaustive optimum |
|---|---:|---:|
| Exact | 1 | .863376251788 |
| Exact | 1.5 | .861802575107 |
| Exact | 19 | .856294706724 |
| Hamming | 1 | .942954220315 |
| Hamming | 1.5 | .943276108727 |
| Hamming | 19 | .960318311874 |
| Kendall | 1 | .926680972818 |
| Kendall | 1.5 | .933190271817 |
| Kendall | 19 | .969110634239 |

All nine independent optima match the saved policies within \(1.11\times10^{-16}\).

### 14.7 Solver ledger

| HiGHS objective family | Calls | Maximum reported relative gap |
|---|---:|---:|
| Exact | 1,654 | \(9.2965350407\times10^{-16}\) |
| Hamming | 770 | \(3.8603821789\times10^{-14}\) |
| Kendall | 298 | \(3.1329626356\times10^{-15}\) |
| Accuracy frontier | 704 | \(4.8724620898\times10^{-16}\) |
| **Total** | **3,426** | **\(3.8603821789\times10^{-14}\)** |

All 3,426 entries report SciPy status zero and HiGHS status 7, Optimal.

The stored primal/dual values agree with the numerical-gap claims to floating-point tolerance. The maximum discrepancy between normalized solver dual objectives and recomputed discrete scores was \(2.12\times10^{-12}\), consistent with rounded graded score levels and numerical optimization.

These are numerical global-optimality certificates for empirical training objectives. They do not certify unknown population optima.

### 14.8 Zero-mass routing correction

I reconstructed the prior affine-policy routing and independently identified:

- 16,907 corrected zero-mass state assignments.
- 65 affected saved fit files.
- 84 corrected held-out routing instances across 36 policies.
- 12 instances across six primary ChartQA policies.
- 72 instances across 30 ChartQA year-subset policies.

The final policies maximize the requested deployment score on the affected source states without training on their held-out frequencies.

The initial routing defect and its correction are real. The final inspected policies resolve the identified routing issue.

**Discrete MILP audit ruling: PASS.**

---

## 15. Continuous posterior optimization

I independently separated the unrestricted proper-score rows from specialized DP, restricted shared-confidence models, synthetic sanity checks and deeper repeat searches.

| Objective | Certified | Open | Total | Worst gap |
|---|---:|---:|---:|---:|
| Brier | 274 | 1,126 | 1,400 | .0495403526 |
| Bounded log | 110 | 1,290 | 1,400 | .0322117515 |
| **Total** | **384** | **2,416** | **2,800** | **.0495403526** |

The certification fraction is approximately **13.71%**.

The maximum discrepancy between the stored unrestricted incumbent training objective and the independently evaluated saved utility arrays was \(2.22\times10^{-16}\).

The deeper challenge contains 120 repeated primary fits:

| Deeper-search result | Count |
|---|---:|
| Certified | 20 |
| Open | 100 |
| Improved incumbent | 0 |
| Worst relative gap | .021064110946 |

These repeated checks must be excluded from the denominator of 2,800.

### 15.1 Mathematical assessment of proper-score bounds

The principal bounding arguments are reasonable under the specified bounded utilities:

- For fixed cell assignments, empirical posterior forecasts optimize the corresponding proper score, with the prescribed floor for log scoring.
- Specialized task optimization can use deterministic partitions because the optimized Bayes value is convex in the unnormalized cell masses.
- The upper-envelope accuracy hull supplies valid MAP constraints.
- The sorted-posterior decomposition into uniform leading-label distributions permits a lower bound on Bayes risk through concavity.
- The row-wise DP bounds the number of long-horizon forecasts associated with prefixes correctly identifying a short label.
- Branch-and-bound can optimistically assign perfect utility to unassigned mass because accumulated optimal loss cannot decrease when observations are added.

The bounded log experiment uses a probability floor of \(10^{-6}\). Its values depend on that choice.

I verified the ledger gaps, incumbent objectives, implementation logic and challenge records. I did not independently exhaust the continuous partition space for every real fit. The open fits remain open regardless of incumbent stability.

**The requirement that every unrestricted proper-score comparison attain gap \(\leq10^{-4}\) fails.**

---

## 16. Primary P2 empirical reproduction

### 16.1 Audit coverage

| Raw result file | Rows checked |
|---|---:|
| `chartqa_per_unit.csv` | 44,982 |
| `celeba_per_unit.csv` | 137,256 |
| `clinc_per_unit.csv` | 12,000 |
| **Total primary/sweep records** | **194,238** |
| `channel_checks_per_unit.csv` | 105,294 |

I recomputed all 840 `rho_sweep.csv` rows, all 532 graded comparisons and all 70 aggregated channel checks.

The recomputation used paired source-unit bootstrap draws, preserving the registered fold predictions. All 112 channel-count records satisfy the specified stationary transition and crossover probabilities.

### 16.2 Primary 2/4-bit table

Clean feedback, \(\rho=.95\), with identical results at \(\rho=.05\).

| Source | B weight | Short specialist | Long specialist | Blind | Blind +1 | Adaptive | \(G_{\rm refine}\) | \(G_{\rm switch}\) [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ChartQA | 1 | 1 | 1 | .934135 | .974227 | .993356 | .065865 | +.019129 [.012543, .026088] |
| ChartQA | 1.5 | 1 | 1 | .94273 | .97663 | .99339 | .057274 | +.016758 [.011294, .022532] |
| CelebA | 1 | .764586 | 1 | .767850 | .893105 | .869574 | .114443 | −.023531 [−.032772, −.014361] |
| CelebA | 1.5 | .764586 | 1 | .79780 | .90959 | .89332 | .108038 | −.016271 [−.023558, −.008996] |

Equal-weight refinement-gap confidence intervals:

| Source | \(G_{\rm refine}\) | 95% CI |
|---|---:|---|
| ChartQA | .065864833906 | [.054982817869, .077319587629] |
| CelebA | .114443084455 | [.106079151367, .122807017544] |

Both pass the empirical refinement-gap threshold.

ChartQA's charged improvement misses the required .03 point estimate and .015 lower confidence limit. CelebA's charged effect is negative.

### 16.3 Training versus evaluation distinction

| Source | B weight | Mean training refinement gap | Held-out refinement gap |
|---|---:|---:|---:|
| ChartQA | 1 | .050975 | .065865 |
| ChartQA | 1.5 | .043872 | .057274 |
| CelebA | 1 | .111281 | .114443 |
| CelebA | 1.5 | .103223 | .108038 |

ChartQA's weighted training gap falls below .05. Its held-out estimate exceeds .05.

P2-G1 passes as an empirical held-out finding under the implemented criterion. It should not be described as a proof that the unknown population's optimal gap exceeds .05 under every weighting.

---

## 17. Break-even identity audit

Let

\[
S=\frac{U_s^*+wU_l^*}{1+w},
\]

and define

\[
\begin{aligned}
G_{\mathrm{refine}}&=S-U_{\mathrm{blind}},\\
\Delta_{\mathrm{pred}}&=S-U_{\mathrm{adaptive}},\\
\Delta_{\mathrm{bit}}&=U_{\mathrm{blind},+1}-U_{\mathrm{blind}}.
\end{aligned}
\]

Direct cancellation gives

\[
\boxed{
G_{\mathrm{switch}}
=G_{\mathrm{refine}}-\Delta_{\mathrm{pred}}-\Delta_{\mathrm{bit}}.
}
\]

This is an algebraic identity. It requires no source-independence assumption and holds for the evaluated per-unit scores.

The largest observed per-unit discrepancy was \(1.20\times10^{-12}\).

### Equal-weight 2/4-bit decomposition

| Quantity | ChartQA | CelebA |
|---|---:|---:|
| Refinement gap | .065864833906 | .114443084455 |
| Prediction cost | .006643757159 | .012719298246 |
| Extra forward-bit value | .040091638030 | .125254997960 |
| Equal-rate switching gain | +.059221076747 | +.101723786210 |
| Charged switching gain | **+.019129438717** | **−.023531211750** |

Even granting fitted specialists perfect horizon knowledge gives charged gains of approximately

\[
.025773196\quad\text{and}\quad-.010811914.
\]

Both fall below the .03 advancement threshold.

CelebA illustrates the central distinction particularly clearly. Its larger refinement gap is outweighed by the still larger value of an additional forward bit.

**Break-even identity ruling: PASS.**

---

## 18. Rate sweep and failure cases

Equal weights, clean predictive history at either extreme.

| Dataset | Short / long bits | Charged gain [95% CI] | B weight 1.5 | Shared 3% flips | Against free ACK +1 |
|---|---|---|---:|---:|---:|
| ChartQA | 1/2 | −.03763 [−.05040, −.02532] | −.05596 | −.03815 | −.10178 |
| ChartQA | 2/3 | +.03036 [.02254, .03860] | +.02631 | +.02664 | −.01939 |
| ChartQA | 2/4 | +.01913 [.01254, .02609] | +.01676 | +.01554 | −.00407 |
| CelebA | 1/3 | −.04912 [−.05948, −.03895] | −.03823 | −.05439 | −.15085 |
| CelebA | 2/3 | +.03676 [.02659, .04698] | +.03689 | +.02555 | −.14776 |
| CelebA | 2/4 | −.02353 [−.03277, −.01436] | −.01627 | −.03040 | −.11836 |
| CelebA | 3/4 | +.08231 [.07437, .09014] | +.06651 | +.06871 | −.01400 |

The favorable equal-weight 2/3-bit outcomes are reproducible. Both exceed the numerical G2 point and lower-confidence thresholds.

However:

- ChartQA at 2/3 falls below .03 with B weight 1.5.
- Both equal-weight 2/3 effects fall below .03 with the registered shared 3% noise.
- The Hamming retention ratios are only 29.7877% and 17.9939%.
- Every listed free-history-plus-one comparison is negative.

At CelebA 3/4, the short message can distinguish all eight A states. At 2/4, the extra bit moves the blind competitor across that same representational capacity threshold.

This is a substantive rate-dependent effect. It does not replace the frozen 2/4 primary result.

### Secondary ChartQA tasks

| Task | Units | Refinement gap | Charged gain [95% CI] |
|---|---:|---:|---|
| Aligned growth | 471 | .100849 | −.004087 [−.019481, .011412] |
| Explicit year headers | 42 | .190476 | +.107738 [.039881, .176786] |

The 42-table result is a favorable sensitivity analysis on a small, selected subset. It cannot serve as an independent primary replacement.

---

## 19. P2-G4 — Predictability and channel controls

### 19.1 Independently reconstructed predictability sweep

Equal weights, 2/4 bits.

| \(\rho\) | ChartQA equal rate | ChartQA charged | CelebA equal rate | CelebA charged |
|---|---:|---:|---:|---:|
| .05 | .05922108 | .01912944 | .10172379 | −.02353121 |
| .15 | .04593356 | .00584192 | .07628519 | −.04896981 |
| .30 | .02531501 | −.01477663 | .03818849 | −.08706650 |
| .50 | .00000000 | −.04009164 | .00000000 | −.12525500 |
| .70 | .02531501 | −.01477663 | .03818849 | −.08706650 |
| .85 | .04593356 | .00584192 | .07628519 | −.04896981 |
| .95 | .05922108 | .01912944 | .10172379 | −.02353121 |

The mirrored endpoints arise because the stationary two-state law supplies equally probable complementary posterior probabilities.

At independence, equal-rate gain is zero. The charged effect is the negative value of the extra forward bit.

### 19.2 Representation reversal

Conditional on the previous packet being long:

| Dataset | \(\rho=.05\), A/B accuracy | \(\rho=.95\), A/B accuracy |
|---|---|---|
| ChartQA | 1 / .870561 | .863688 / 1 |
| CelebA | .764586 / .765810 | .490004 / 1 |

The conditional policy changes in the required direction.

### 19.3 Permutation and hidden flips

| Control | ChartQA | CelebA |
|---|---:|---:|
| Permuted history with refitting | 0 | 0 |
| Permuted history with frozen predictive policy | −.000573 | −.012750 |
| Charged gain, shared 3% flip information | +.015542 | −.030400 |
| Charged gain, receiver unaware of transmitter flip | +.014541 | −.037051 |

I independently reconstructed the deterministic nested address ordering and hidden-flip scoring. The maximum per-unit discrepancy was \(3.34\times10^{-13}\).

The hidden-flip construction establishes feasibility under mismatched decoding. It does not certify an optimum over all possible joint designs with hidden feedback errors.

**P2-G4 ruling: PASS.**

---

## 20. Equal-rate switching with free ACK history

This is the principal additional positive finding of the audit.

Three comparisons must remain distinct:

- \(G_{\mathrm{same}}\) measures using predictive history against an equal-forward-rate encoder lacking that history.
- \(G_{\mathrm{switch}}\) charges the history acquisition against a blind competitor receiving an extra forward bit.
- Purchased-bit value given free ACK measures the incremental benefit of acquiring information already available at the transmitter.

### 20.1 Exact equal-rate paired confidence intervals

Clean history, 2/4 bits, equal weights, \(\rho=.05\) or .95.

| Dataset | Loss | Equal-rate gain | Paired 95% CI | Retention of exact equal-rate gain |
|---|---|---:|---|---:|
| ChartQA | Exact | **.059221076747** | [.049112256586, .069531071019] | 100% |
| ChartQA | Hamming | .016437571592 | [.013566723940, .019358891753] | 27.76% |
| ChartQA | Kendall + spread | .010170866743 | [.008189910271, .012208858343] | 17.17% |
| ChartQA | Brier | .029935894597 | [.025011513093, .034818765783] | 50.55% |
| ChartQA | Bounded log | .012336247149 | [.009394144033, .015730038922] | 20.83% |
| CelebA | Exact | **.101723786210** | [.094073847409, .109424979600] | 100% |
| CelebA | Hamming | .030311607507 | [.028076826635, .032576839385] | 29.80% |
| CelebA | Brier | .062105629287 | [.058330689763, .065794703412] | 61.05% |
| CelebA | Bounded log | .020642998531 | [.019573050552, .021708497734] | 20.29% |

The Brier and bounded-log results are fitted-policy diagnostics with incomplete unrestricted certification.

The exact, Hamming and Kendall comparisons have discrete optimization certificates.

### 20.2 Alternative utility weight

At B weight 1.5:

| Dataset | Loss | Equal-rate gain | Paired 95% CI |
|---|---|---:|---|
| ChartQA | Exact | .050664375716 | [.042061855670, .059381729668] |
| ChartQA | Hamming | .020022909507 | [.016566437572, .023528350515] |
| ChartQA | Kendall + spread | .013568155785 | [.011025200458, .016151202749] |
| ChartQA | Brier | .032076497021 | [.027102079217, .037231002273] |
| ChartQA | Bounded log | .011350724949 | [.008589573470, .014602466286] |
| CelebA | Exact | .095520195838 | [.088339249286, .102643818849] |
| CelebA | Hamming | .037266081871 | [.034591960764, .039941868965] |
| CelebA | Brier | .063050977180 | [.059353504804, .066711964331] |
| CelebA | Bounded log | .021299772735 | [.020384511440, .022210306188] |

### 20.3 Scientific interpretation

**Equal-rate representation switching remains beneficial under certified discrete graded losses.**

Its effect is substantially attenuated. Equal-weight Hamming retains approximately 28–30% of the exact-match improvement. ChartQA rank-and-spread scoring retains approximately 17%.

The lower confidence limits are positive for each of these equal-rate discrete comparisons.

The Brier fitted policies retain more than half of the equal-rate exact advantage on both datasets. Their unrestricted optimization remains uncertified, so this is a diagnostic observation.

The measured positive result supports exploiting already-available predictive history under a fixed forward budget. It does not establish a benefit from transmitting another feedback bit.

---

## 21. P2-G5 — Charged graded-loss robustness

At the primary 2/4 rate:

| Dataset | Loss | Equal-weight charged gain | B weight 1.5 charged gain | Equal-weight charged retention |
|---|---|---:|---:|---:|
| ChartQA | Exact | +.01912944 | +.01675830 | 100% |
| ChartQA | Hamming | +.00326460 | +.00387171 | **17.07%** |
| ChartQA | Kendall + spread | +.00072069 | +.00199885 | **3.77%** |
| ChartQA | Brier | +.01103149 | +.01315510 | 57.67%* |
| ChartQA | Bounded log | +.00776697 | +.00681383 | 40.60%* |
| CelebA | Exact | −.02353121 | −.01627091 | Undefined |
| CelebA | Hamming | −.01133806 | −.00366279 | Undefined |
| CelebA | Brier | −.00480549 | +.00170204 | Undefined |
| CelebA | Bounded log | +.00022615 | +.00243127 | Undefined |

\* Unrestricted continuous optimization remains incomplete.

The exact ChartQA Hamming retention is

\[
\frac{.003264604811}{.019129438717}
=.1706586826.
\]

The exact rank-and-spread retention is

\[
\frac{.000720694922}{.019129438717}
=.0376746507.
\]

The charged ChartQA rank confidence interval includes zero:

\[
[-.000357961054,\ .001856743986].
\]

The charged Hamming interval remains positive:

\[
[.001632302405,\ .004997315292].
\]

The practical magnitudes fail the registered 50% retention condition.

CelebA has no positive primary exact-match charged advantage against which to define retention.

**P2-G5 ruling: FAIL independently of the unresolved proper-score optimization.**

---

## 22. P2-G3 — Nested controls and CLINC symmetry

### 22.1 Nested controls

All three registered nested constructions satisfy \(H(A\mid B)=0\) in the audited data.

| Control | Primary rate | Equal-rate gain | Charged gain |
|---|---|---:|---:|
| ChartQA nested | 2/4 | +.006386 | −.037715 |
| CelebA nested | 2/4 | .000000 | .000000 |
| CLINC balanced | 3/6 | .000000 | −.293333 |

The maximum charged gain across the nested control rates and weights is zero up to floating-point precision.

The maximum equal-rate nested gain is

\[
.016997144023,
\]

on CelebA nested 2/3, B weight 1.5.

Even the corresponding equal-weight CelebA 2/3 nested gain is approximately .013494.

The nesting control therefore passes under the registered charged comparison. An interpretation requiring every equal-rate nested gain to remain below .01 would fail.

### 22.2 CLINC development schema

I independently inspected the two permitted CLINC files.

| Input | Rows | Fields |
|---|---:|---|
| Clean training | 15,044 | `id`, `intent`, `text` |
| Development validation | 3,100 | `id`, `intent`, `text` |

Neither contains an official intent-to-domain mapping.

The validation set contains 100 excluded OOS rows and 3,000 in-scope rows.

Every one of the 150 in-scope intents occurs 20 times. Each fold holds out four instances per intent and trains on 16.

### 22.3 Balanced-domain symmetry

Assume a deterministic assignment of 150 intents to ten domains with exactly 15 intents per domain.

Every such assignment is equivalent under a permutation of intent labels to the implemented representative

\[
A=\lfloor B/15\rfloor.
\]

Because the training and held-out intent counts are exactly balanced, relabeling the representative code design preserves the empirical task distribution and its aggregate paired-score distribution.

I verified identical paired-score multiplicities across the five recorded primary CLINC folds.

For \(P=4,8\) prefixes of eight leaves, distinct domain answers with eight matching intents each simultaneously attain the relevant task-specific top-mass bounds.

At \(P=16\), let \(d\) be the number of represented domains. The number of jointly correct intents is bounded by

\[
J(d)\leq8d+7\min(d,16-d).
\]

A second prefix for the same domain can add at most seven new correctly matched intents because a domain contains only 15.

With all ten domains represented, this gives 122 jointly correct intents. The remaining six leaf positions can provide additional intent-only coverage when the long task is weighted sufficiently strongly.

Maximizing the corresponding weighted upper bound over feasible \(d\) reproduces the saved balanced policies' objectives within \(2.22\times10^{-16}\).

### 22.4 CLINC caveats

The symmetry result is valid conditional on the balanced 10×15 taxonomy and an appropriately relabeled representative policy.

It cannot establish:

- The actual official domain attached to a particular utterance.
- That the supplied files independently prove the official domains are equally populated by intent.
- Performance under an unbalanced taxonomy, unequal intent frequencies or content-dependent utilities.
- Invariance under arbitrary unrelated choices among tied optimal policies.

The aggregate balanced negative control is mathematically defensible. Literal verification against an official per-unit domain map was **NOT_RUN** because that map was absent from the permitted files.

### 22.5 CelebA identity limitation

The development parquet contains 2,451 rows, an image structure, 40 attributes and `prompt_string`.

There is no `celeb_id`.

The independently reconstructed expression/mouth, hair/frame and nested attributes match the saved labels.

The experiment evaluates profiles using row-level folds and row-level bootstrap draws. It cannot exclude repeated identities across folds or estimate identity-clustered uncertainty.

**P2-G3 ruling: PASS for the registered charged aggregate control, with the CLINC taxonomy and CelebA identity qualifications above.**

---

## 23. P2-G6 — Causal transport-history comparison

If the transmitter already observes the previous delivery state through transport ACKs, it possesses the same clean predictive signal as the purchased-history scheme.

The feasible policy classes coincide at equal forward rate.

Consequently,

\[
U_{\mathrm{adaptive}}
=
U_{\mathrm{free\ ACK}},
\]

and the purchased bit has zero incremental value.

I inspected the implementation of both this equality and the separately optimized free-history-plus-one competitor.

| Dataset | Additional purchased-bit value given ACK | Adaptive minus free ACK +1 | 95% CI |
|---|---:|---:|---|
| ChartQA | 0 | −.004066437572 | [−.004868270332, −.003293241695] |
| CelebA | 0 | −.118359853121 | [−.126571042432, −.110363117095] |

The zero incremental value is an analytical equivalence encoded directly in the evaluation construction. It is not an independently noisy experimental estimate.

The free-history-plus-one comparison uses separate fitted policies and reproduces from the raw outcomes.

The graded comparisons against free ACK +1 also remain negative in both datasets at the equal-weight primary setting.

| Loss | ChartQA | CelebA |
|---|---:|---:|
| Exact | −.00406644 | −.11835985 |
| Hamming | −.00212629 | −.04088722 |
| Kendall + spread | −.00269664 | — |
| Brier | −.00216781 | −.06607884 |
| Bounded log | −.00062474 | −.01756794 |

**P2-G6 ruling: causal audit executed successfully, substantive survival criterion FAIL.**

---

## 24. P2 final gate audit

| Gate | Original | Independent ruling | Reason |
|---|---|---|---|
| P2-G1 | PASS | **PASS, empirical scope** | Both primary held-out refinement gaps exceed .05 |
| P2-G2 | FAIL | **FAIL** | Primary charged gains miss the registered threshold |
| P2-G3 | PASS | **PASS, qualified** | Charged nested controls pass, official CLINC mapping unavailable |
| P2-G4 | PASS | **PASS** | Independence, directional reversal, predictability sweep and toy verified |
| P2-G5 | FAIL | **FAIL** | Discrete graded retention fails and unrestricted proper-score certificates remain incomplete |
| P2-G6 | FAIL | **FAIL** | Existing ACK history makes purchased information redundant |

**P2 final decision: NO-GO. Confirmation BLOCKED. Conditional neural/image probe NOT_RUN.**

---

# Part C — Holdout seal and release decision

## 25. Independent access-log audit

### 25.1 P1 access evidence

The consolidated `audit_access.json` contains 19 event groups covering current and preserved historical attempts, sanity checks, inspections, verification and delivery.

| Event type | Count |
|---|---:|
| Python open | 4,673 |
| Directory listing | 307 |
| Explicit stat records | 268 |
| **Total** | **5,248** |

There are 28 recorded external development-file opens across exactly two unique allowlisted data paths.

- LEVIR development parquet.
- OSCD development parquet.

No forbidden path or unexpected external-dataset path was identified.

The P1 development lock was independently verified against:

| Manifest section | Entries | Hash mismatches |
|---|---:|---:|
| Code | 11 | 0 |
| Results | 20 | 0 |
| Preserved history | 53 | 0 |
| Development inputs | 2 | 0 |

All 1,620 original geometry rows remain present and unchanged in the expanded final geometry table. The historical and current complexity tables agree.

### 25.2 P2 access evidence

The current `audit_access.json` contains 42 recorded invocations.

| Quantity | Independently verified |
|---|---:|
| Total recorded Python opens | 66,977 |
| Opens before receipt generation | 66,870 |
| Receipt-generation difference | 107 |
| Recorded blocked opens | **0** |
| External input opens | 6,375 |
| Unique external development files | **1,060** |
| Unexpected external files | **0** |

The 1,060 external inputs comprise four registered development/training inputs and the 1,056 manifest-listed ChartQA validation CSVs.

I independently compared the recorded external path set against the exact expected set. The symmetric difference is empty.

| P2 manifest section | Entries | Hash mismatches |
|---|---:|---:|
| Core source lock | 5 | 0 |
| Post-run artifact receipt | 48 | 0 |
| Replay-matched outputs | 12 | 0 |
| Registered main inputs | 4 | 0 |
| ChartQA validation-table hashes | 1,056 | 0 |

The difference between the current event count and the receipt's count is consistent with the receipt's own subsequent audit events.

P2's receipt explicitly excludes its append-only access trail and itself from the post-run artifact hash set.

### 25.3 All 11 protected populations

The following checks concern the recorded R5 access evidence, implementation and the present read-only audit. No locked population was accessed to perform these checks.

| # | Protected population | Unauthorized opens recorded | Release |
|---:|---|---:|---|
| 1 | CORD-V2-TEST100 | 0 | SEALED |
| 2 | FUNSD-TE50 | 0 | SEALED |
| 3 | FSDD-HOLD-2SPK | 0 | SEALED |
| 4 | CLINC150-CONFIRM-TEST* | 0 | SEALED |
| 5 | R2-P3 confirmation seeds 10000–10047 | 0, no corresponding execution identified | SEALED |
| 6 | BBH-SHUFF7-CONFIRM100 | 0 | SEALED |
| 7 | BBH-ARITH2-CONFIRM100 | 0 | SEALED |
| 8 | OSCD-RGB confirmation | 0 | SEALED |
| 9 | LEVIRCD256 confirmation | 0 | SEALED |
| 10 | CelebA20K confirmation | 0 | SEALED |
| 11 | ChartQA confirmation manifest and test tables | 0 | SEALED |

The R5 numerical constant 10,000 is used for bootstrap replication and certain analytical checks. The inspected implementations contain no corresponding R2-P3 confirmation-seed execution.

### 25.4 Evidence boundary

**The audit verifies zero recorded unauthorized accesses across all 11 protected holdout populations.**

The experiment access hooks operate at application level:

- P1 additionally records guarded Python `stat` and directory events.
- P2 records Python open events after hook installation.
- Neither constitutes comprehensive kernel-level provenance.
- File-open logs alone cannot establish the absence of arbitrary in-memory confirmation-seed generation.

Consequently, a stronger claim that no historical process on the machine could ever have inspected a protected object would exceed the available evidence.

The confirmation entry points reject execution without the unavailable external authorization mechanism. No confirmation result is established by these development artifacts.

### 25.5 Audit evidence fingerprints

| Artifact | SHA-256 |
|---|---|
| P1 `audit_access.json` | `05b67a314581099fe988779b9be4e1938ab128b6741af224ccf0d120d59928a5` |
| P1 `dev_lock.json` | `47e1f1249a7df1ac9d30ccc199d0b017e2cd1a2c7909777b114a41620132c9d6` |
| P2 `audit_access.json` | `8a5e3239515245b63c73f80e255331f6a335e83cd577e63dcdb966401274bde4` |
| P2 `dev_lock.json` | `c2f699bd09e44ecf7e9b6499da9ecf3997feeb0008b597c721d2e21af494b078` |
| P2 `receipt.json` | `fa4f914d8bde37266c6ae22a43051dd6b5dfbbe639b73c59c5f6d996a909376c` |

---

## 26. Statistical and scientific limitations applying to both experiments

1. **Conditional bootstrap uncertainty.** Both experiments resample already fitted out-of-fold predictions. Their confidence intervals exclude uncertainty from refitting the complete pipeline.
2. **Pointwise inference.** The reported intervals do not correct for selecting the most favorable rate, task, loss or subset after examining a sweep.
3. **Small independent-group count.** OSCD has 14 city groups. The number of tiles should not be interpreted as the number of independent cities.
4. **Identity dependence.** CelebA lacks identity metadata, limiting the interpretation of row-level uncertainty.
5. **Development reuse.** The saved evidence supports reproducibility on development data. Independent confirmation generalization remains unmeasured.
6. **Transport assumptions.** The availability, timing, reliability and energy cost of ACK information determine the operational interpretation.
7. **Optimization scope.** Discrete training optimality, continuous posterior optimality and population-level optimality are three separate claims.

---

## 27. Round 5 Chinese summary — calibrated scientific claims

以下文字可直接用于第五轮中文阶段总结。

### 27.1 总体结论

第五轮两项实验均完成了独立原始数据复核，核心数值、主要统计表、理论推导及离散优化结果可以复现。两项研究均未通过全部预注册推进门槛，因此维持 **P1 STOP、P2 NO-GO、全部确认集继续封存** 的结论。

本轮最有价值的发现是，必须区分信道状态信息本身的价值、利用已有信道历史进行表示切换的价值，以及额外购买反馈比特的净价值。这三者在等资源比较下可以产生完全不同的结论。

### 27.2 P1：信道条件化历史视觉上下文检索

在独立均匀历史比特与独立 Bernoulli 变化源模型下，严格复现了三个渐近熵区间的可达性与逆定理。

当 \(n=64,p=0.30,r=0.90\) 且反馈翻转率为 3% 时，允许额外一个可靠前向比特的需求盲编码器，其理论成功率上界为 45.0120268%，自适应方案可达成功率下界为 87.3000%，获得至少 **42.2879732 个百分点**的严格分离。

在 LEVIR 和 OSCD 两个真实开发集上，相对于已实现并核验的需求盲联合编码器，自适应方案的双区域描述符精确恢复率提升 **41.59–43.71 个百分点**，最差聚类置信下界为 **40.71 个百分点**。这一数值结果可靠，但真实图像总体上针对任意最优联合盲编码器的普适优势仍未得到证明。

历史复杂度高低分组的交互增益仅为 **−0.79 至 +1.00 个百分点**，远低于预注册的 8 个百分点门槛。两个分组的平均条件预测码长均高于 0.5 bits/bit，范围约为 0.588–0.907 bits/bit，未充分覆盖理论所需的低熵区间。预测码长属于经验交叉熵指标，不能直接等同于真实条件熵。

行列专用策略的反转在空间打乱后仍然存在，说明主要作用来自需求概率和信道擦除几何。现有结果不足以证明自然图像方向相关性产生了额外的关键收益。

下游变化检测效果较弱。LEVIR 的 F1 约为 0.10，即使完全恢复历史描述符，仍存在大量亮度变化导致的伪阳性。描述符精确恢复增益不能直接解释为同等规模的语义检测增益。

当历史档案端已经能够免费获得传输 ACK 元数据时，额外反馈的增量价值为零。在 1.5 ms 严格时限下，自适应往返通信无法按时完成。

**最终裁决：理论结果成立，受限编码器比较成立，复杂度交互及实际反馈必要性未通过验证，停止推进。**

### 27.3 P2：何时应放弃统一渐进式表示

在 ChartQA 与 CelebA 两组预定义真实任务上，2/4-bit 主配置存在可复现的经验渐进编码损失。等权重下的 refinement gap 分别为 **0.06586 和 0.11444**。

当信道可预测度为 95% 时，利用已有历史进行等前向码率表示切换，可分别获得 **+0.05922 和 +0.10172** 的归一化效用增益，95% 配对置信区间为：

- ChartQA：**[0.04911, 0.06953]**。
- CelebA：**[0.09407, 0.10942]**。

这一等码率收益在离散分级损失下依然存在。ChartQA 的 Hamming 增益为 +0.01644，排序与跨度评分增益为 +0.01017。CelebA 的 Hamming 增益为 +0.03031，三项置信下界均为正。

但当额外反馈需要与竞争方案的一个可靠前向比特进行等预算比较时，ChartQA 和 CelebA 的净收益分别下降到 **+0.01913 和 −0.02353**，均未达到预注册推进门槛。

其原因可以由以下恒等式准确解释：

\[
G_{\mathrm{switch}}
=
G_{\mathrm{refine}}
-
\Delta_{\mathrm{pred}}
-
\Delta_{\mathrm{bit}}.
\]

存在较大的渐进编码损失，并不保证购买反馈能够获得正收益。额外前向比特所跨越的表示容量门槛具有决定性影响。

在 2/3-bit 配置下，两组任务的等权重净收益分别达到 +0.03036 和 +0.03676。CelebA 在 3/4-bit 配置下达到 +0.08231。这些结果揭示了明确的码率依赖性，但不能替代预注册主配置。

ChartQA 主配置的收费反馈收益在 Hamming 与排序评分下仅保留精确匹配收益的 **17.1% 和 3.8%**。全部离散精确匹配、Hamming 与 Kendall 优化均通过数值最优性核验。连续 Brier 与有界对数评分的 2,800 项无约束渐进优化中，仅有 384 项达到认证门槛，另有 2,416 项尚未闭合。

当发送端已经通过传输 ACK 免费获知上一包交付状态时，再购买相同历史信息的增量价值严格为零。允许竞争方案同时使用免费历史和额外一个前向比特后，两组主配置的相对收益分别为 −0.00407 和 −0.11836。

CLINC 的负对照成立于均衡的十域、每域十五意图的对称性假设。允许访问的数据文件缺少官方域映射，因此不能声称逐条核验了官方 Domain 标签。CelebA 缺少 `celeb_id`，无法排除跨折重复身份造成的统计依赖。

**最终裁决：已有信道历史驱动的等码率表示切换具有真实且可复现的价值。额外购买反馈、跨损失稳健性及相对最强免费历史基线的优势均未通过推进门槛。**

### 27.4 确认集封存声明

本轮独立复核未访问任何受保护确认集。对两项实验的现有应用级访问日志、开发数据白名单与文件哈希进行核验后，11 个受保护确认总体均未发现未授权访问记录。

现有证据属于应用级审计，无法替代完整的操作系统级历史访问证明。所有确认实验继续保持 **NOT_RUN / BLOCKED** 状态。

---

## 28. Final release ledger

| Item | Final status |
|---|---|
| P1 analytical theorem | **VERIFIED** |
| P1 real-data executable comparisons | **VERIFIED** |
| P1 unrestricted real-population superiority | **UNCERTIFIED** |
| P1 complexity interaction | **FAILED** |
| P1 learned retrieval advancement | **BLOCKED** |
| P2 analytical toy and interpolation | **VERIFIED** |
| P2 discrete global optimization | **VERIFIED within declared finite alphabets** |
| P2 unrestricted proper-score optimization | **INCOMPLETE — 2,416 open fits** |
| P2 equal-rate predictive switching | **VERIFIED on development data** |
| P2 purchased-feedback advancement | **FAILED** |
| P2 conditional neural/image probe | **NOT_RUN** |
| Recorded unauthorized holdout opens | **0** |
| Confirmation experiments | **NOT_RUN** |
| Protected populations | **11/11 REMAIN SEALED** |
| Round 5 confirmation release | **BLOCKED** |

**Independent auditor's final decision:** Accept both development experiments as reproducible evidence with the qualifications documented above. Preserve their positive and negative findings. Do not release confirmation data or represent either experiment as having passed the complete advancement criteria.

*End of R5-AUDIT report. Read-only audit completed. No filesystem modifications performed.*