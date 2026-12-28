# R17-REV — Independent Hostile Blind Review
**Cycle 5 · Round 1**

**Decision: 1 ADVANCE · 2 DEFER · 4 KILL**

Only **Blind-6** merits Phase-4 expenditure. Its strongest contribution would be an experimentally demonstrated physical recovery mechanism under an equal-rate coding constraint. Its mathematical decoder alone is insufficiently novel.

**Review boundary.** I read exclusively `R17_blind_review_dossier.md`. All numerical checks below are analytical calculations performed in memory. No experiments, repository modifications, external literature searches, dataset accesses, or confirmation-holdout accesses were performed. Literature assessments are necessarily conditional on the dossier's descriptions. All **17 locked confirmation holdouts remain untouched**.

---

# 1. Executive Verdict Table

Scores use four equally weighted dimensions of 10 points each.

| Candidate | Novelty | Mechanistic cleanliness | Baseline survival | Feasibility & PhD value | Score /40 | Verdict | Deadliest killer |
|---|---:|---:|---:|---:|---:|---|---|
| Blind-1 | 6 | 8 | 3 | 6 | **23** | **DEFER** | Zero-bit median and 4-bit PCA residual selection |
| Blind-2 | 5 | 8 | 2 | 5 | **20** | **DEFER** | Direct 255-bit estimated skeleton |
| Blind-3 | 4 | 6 | 2 | 5 | **17** | **KILL** | Static partial evaluation and canonical SQL |
| Blind-4 | 3 | 6 | 2 | 4 | **15** | **KILL** | Clique cover, unequal padding and offer overhead |
| Blind-5 | 2 | 9 | 1 | 4 | **16** | **KILL** | Exact calibrated Bayesian inference |
| Blind-6 | 7 | 9 | 5 | 7 | **28** | **ADVANCE** | Range-adaptive 6-bit depth with RS(5,3) |
| Blind-7 | 3 | 8 | 2 | 5 | **18** | **KILL** | Whole-transcript ensemble fusion and stronger FEC |

**Ranking:** Blind-6 > Blind-1 > Blind-2 > Blind-7 > Blind-3 > Blind-5 > Blind-4.

The advancement threshold here is substantive. A clean intervention, an exact theorem, or an interesting visualization cannot independently rescue a proposal whose central contribution is already implemented by a classical baseline.

---

# 2. Deep Hostile Audit

## Blind-1 — Four-bit geometric hypothesis transfer

**23/40 · DEFER**

### Lethal distinction between coherence and communication value

The independently permuted remote-ID intervention is unusually clean. Its weakness is what it establishes.

Let \(k^*\) be the selected sample and let \(\ell_B(k)\) denote its remote ordinal error. Uniformly permuting the remote identities yields exactly

\[
T=\mathbb E\left[\frac1{16}\sum_{k=1}^{16}\ell_B(k)
-\ell_B(k^*)\right].
\]

Thus the primary intervention measures improvement over a uniformly random sample. It establishes neither improvement over ensemble aggregation nor the value of spending four bits.

### Analytical check — large transfer with zero communication gain

Consider a single ordinal relation repeated across both regions.

- Nine hypotheses give the correct ordering in both regions.
- Seven give the incorrect ordering in both regions.
- Local selection identifies a correct hypothesis.

Then

| Method | Remote error |
|---|---:|
| Random or permuted hypothesis | 43.75% |
| Four-bit selected hypothesis | 0% |
| Zero-bit ensemble majority | 0% |

The proposed intervention produces **43.75 pp transfer**, yet the incremental communication gain is exactly **zero**.

This counterexample survives spatial separation. A shared low-dimensional residual can generate precisely this kind of dependence.

### Other killers

- Four-bit PCA selection can capture coherent global residual modes without requiring a diffusion-specific interpretation.
- A calibrated ordinal posterior conditioned on four transmitted comparisons can outperform hard hypothesis selection.
- Global rank normalization and detrending need a leakage audit. The local selector must never exploit remote ground truth, remote label-dependent pair selection, or fitted remote residuals.
- The sender requires a source of reliable local depth observations. Shared RGB alone gives both terminals the same deterministic ensemble. The private sensing contract is indispensable.
- The result is conditional on pre-existing shared RGB. It provides no evidence that four bits communicate an entire scene from scratch.

### Feasibility

The proposed pilot spends 150 GPU-seconds on 256 sample generations, implying approximately **0.586 GPU-seconds/sample**. Linear extrapolation allows roughly **83 scenes** in 13 GPU-minutes before significant additional model and baseline costs.

The dossier establishes neither this throughput nor availability of aligned raw-depth, filled-depth, physical-scene identity and room-category metadata through the proposed dataset interface.

**Death prediction:** Positive permutation transfer accompanied by negligible or negative improvement over zero-bit posterior aggregation. The remaining gain disappears under PCA residual selection or spatial detrending.

**Reason for defer:** A potentially publishable empirical question remains about nonlocal ensemble uncertainty. Advancement requires evidence of incremental communication value beyond aggregation.

---

## Blind-2 — VAR feedback amplification

**20/40 · DEFER**

### Analytical check — the direct skeleton is devastatingly cheap

The proposed accounting is correct.

\[
91(12)+64(4)+4=1,352\text{ bits}.
\]

A direct estimated skeleton needs

\[
17(7_x+7_y+1_{\rm visibility})=255\text{ bits}.
\]

The baseline can therefore retain the entire 1,092-bit exact prefix, transmit the skeleton, and still have five padding bits.

For normalized coordinates with 128 uniform bins, maximum two-dimensional quantization displacement is approximately

\[
\frac{\sqrt 2}{256}=0.00552
\]

of the normalized image width for a square image.

For a person whose normalization scale is at least 2.76% of image width, this quantization displacement alone lies within PCK@0.2. Detector error and person association remain, but coordinate precision is virtually free relative to the evaluation threshold.

The sender can run the same frozen keypoint detector on the original clean photograph. A generated-image receiver is then competing against an estimator operating before reconstruction degradation.

### Mechanistic merit

Holding the emitted token constant while changing transformer feedback is scientifically attractive. The intervention separates an autoregressive conditioning error from direct reconstruction distortion.

However, the stated representative minimizes embedding-space dispersion. It has no established optimality for future-token likelihood or pose consistency.

The required \(0.02\) nats/token gain over 100 scale-10 tokens corresponds to two nats of aggregate log-likelihood improvement. This does not imply a three-point PCK improvement.

### Hidden failure modes

- Multiple people require a specified target, person association protocol and potentially additional transmitted identity or bounding-box information.
- Charge any class condition, crop coordinates, person selection information and auxiliary conditioning available to VAR.
- Evaluate clean-image PCK separately on crowded, occluded and sports photographs. An aggregate 85% gate can conceal evaluator collapse.
- Compare posterior MAP feedback, posterior-mean embeddings, posterior-weighted medoids and direct pose prediction from received embeddings.
- Count sender-side skeleton estimation in the equal-compute comparison.

The four-minute pilot leaves **eight A800 GPU-minutes** for generation, competing feedback policies, clean evaluator checks, secondary evaluation and both OOD axes. No throughput evidence supports that allocation.

**Death prediction:** Either the likelihood gain misses 0.02 nats/token or the direct estimated skeleton wins the task metric despite an observable autoregressive effect.

**Reason for defer:** The conditioning intervention could support a useful diagnostic paper. The proposed semantic communication advantage is currently unconvincing.

---

## Blind-3 — Counterfactual executable SQL compression

**17/40 · KILL**

### Algebraic collapse into deterministic partial evaluation

Suppose a subexpression \(F\) satisfies

\[
F(S_1)=F(S_2)=\cdots=F(S_{37})=C.
\]

Replacing \(F\) with the typed literal relation \(C\) is deterministic partial evaluation over an enumerated uncertainty set.

For any fixed candidate grammar, a classical optimizer can enumerate the same residuals, reject unsafe ones, and select the minimum serialized length.

If the proposed optimizer and the classical optimizer search identical safe candidate sets, their optimum is identical. A learned optimizer could accelerate search, but the dossier supplies no distinct learned mechanism, search-complexity advantage or training contract.

### Analytical check — shorter SQL need not improve delivery

The wire budget is correct.

\[
5(48+12)8+3=2,403\text{ bits}.
\]

Consider compression from 90 bytes to 55 bytes. This is a 38.9% reduction, yet both require two 48-byte payload packets.

With independent packet erasure probability \(p\), uncoded completion remains \((1-p)^2\) for both.

The relevant envelope must measure packet boundaries, available redundancy and deadline completion. Byte savings alone can dramatically exaggerate task improvement.

### Additional fatal defects

- A fixed typed answer is unsafe whenever the correct answer varies across possible receiver states. Such a baseline must receive infinite cost or be excluded for that turn.
- The sender's knowledge of the base database and all eight private update possibilities needs an explicit provisioning cost.
- A fixed 37-state safety set does not automatically change with drift probability. Varying \(\delta\) can leave the entire safe residual envelope unchanged.
- The 37-state count assumes each transaction subset identifies one state. Noncommuting updates can invalidate that assumption.
- SQL equivalence must preserve NULL behavior, duplicate rows, ordering, types, collation, aggregation and deterministic LIMIT semantics.
- Prepared statements, canonical AST dictionaries and acknowledged-result deltas can eliminate most of the apparent opportunity.

The budget is **660–780 CPU-seconds**. With \(N\) queries and \(K\) candidate residuals, exhaustive verification alone can require roughly \(37NK\) executions, excluding state construction and channel evaluation.

**Death prediction:** Canonical SQL plus deterministic residualization reproduces essentially all achievable gain.

**Verdict rationale:** The proposal lacks a defensible contribution beyond known optimizer operations applied to a small finite uncertainty set.

---

## Blind-4 — Feedback-conditioned functional index coding

**15/40 · KILL**

### Classical index-coding collapse

The receiver demands exact native tile contents. Its cache provides side information. Selecting a binary mixing matrix for a family of possible receiver states is a conventional index-coding problem with uncertain side information and feedback.

Exact hit-testing does not create a distinct functional demand when reconstructing all demanded pixels already determines every hit-test answer.

The central comparison between native rows and sparse mixed rows is too weak. It largely retests whether index coding can outperform uncoded transmission.

### Analytical check — padding and offer costs

For two mutually decodable compressed tiles of lengths \(L_1,L_2\), a zero-padded XOR costs

\[
\max(L_1,L_2).
\]

The maximum byte saving relative to native concatenation is consequently

\[
\min(L_1,L_2).
\]

For tiles of 256 B and 16 B, the entire saving is **16 B**. The maximum offer costs

\[
824/8=103\text{ B}.
\]

Seven such savings are needed merely to exceed the offer cost, ignoring packetization and feedback latency. This is an illustrative break-even calculation, not an estimated natural-image distribution.

### Wire inconsistency requiring resolution

\[
19,299-9(256)(8)-3=864\text{ bits}.
\]

Only **108 B** remain beyond the nine payloads and feedback.

If the offer occupies 103 additional bytes, only five bytes remain for all conventional packet headers. If the offer is contained within payload capacity, that capacity must be deducted from usable tile bytes.

Forcing native baselines to pay an unnecessary offer is legitimate for the mechanistic ablation only. A deployable native or clique-cover competitor must be allowed to reclaim those bytes.

### Other killers

- Greedy clique cover exploits the most obvious XOR opportunities.
- Conditional MDS, changed-pixel transmission and rendering-command compression address the same system constraints.
- Offer loss, stale cache versions, feedback turnaround and decoder rank deficiencies must be included.
- Zero wrong commits is achievable by abstaining. Deadline-valid completion must therefore be the primary metric.
- Forty-eight images provide 48 independent units, not 480.
- The dossier specifies no CPU-minute ceiling and no empirical viewport/cache trace.

**Death prediction:** Any gain against native transmission disappears against deterministic clique cover once offer bytes and unequal tile lengths are paid honestly.

---

## Blind-5 — Informative missingness

**16/40 · KILL**

### Analytical verification — the numerical example is correct

For two links of erasure probability \(a=0.9\) and two of probability \(b=0.1\), enumeration over the six equiprobable active pairs gives the following unconditional contributions.

| Received reports | History-blind correct contribution | CSI-MAP correct contribution |
|---|---:|---:|
| Zero | 3.2778% | 13.5000% |
| One | 20.2222% | 30.0000% |
| Two | 19.6667% | 19.6667% |
| **Total** | **43.1667%** | **63.1667%** |

The claimed **20.00 pp** example is correct.

### Mathematical defect — the general formula is incomplete

Under the stated independent-erasure model, equiprobable pairs, uniformly randomized link identities and \(a\ge b\), exact enumeration gives

\[
\boxed{\Delta=\frac{(a-b)(4-a-b)}{12}}.
\]

The dossier's expression

\[
\Delta=(a-b)/4
\]

holds when \(a+b=1\), including its numerical example.

For \(a=0.6,b=0.3\), the true improvement is **7.75 pp**, whereas the proposed formula gives **7.50 pp**.

### The decisive killer is Bayes

The proposed rule is already the exact MAP decoder under the stipulated generative assumptions.

With a thumbnail \(Y\) and causal traffic history \(H\), the corresponding calibrated decoder is simply

\[
\hat S=\arg\max_{S\supseteq R}
P(S\mid Y,H)\prod_{i\in S\setminus R}e_i(H),
\]

subject to the assumed conditional independence structure.

No neural method can systematically improve on the correctly specified Bayes decision rule for the same observations and zero-one loss.

### Analytical check — negative heartbeats

Allow the two most reliable sensors to transmit a positive or negative status every episode, using two reports total. Assume equal report length and known scheduling.

For \(b=0.1\), exact Bayes accuracy is

\[
0.9^2\frac46+
2(0.9)(0.1)\frac13+
0.1^2\frac16
=60.1667\%.
\]

This elementary alternative recovers most of the proposed gain, although it does **not** dominate the 63.1667% event-triggered MAP example.

The calibrated Bayesian baseline already exhausts the central contribution.

### Feasibility

The claimed five-point overall margin at 25% ambiguity follows only if the remaining episodes contribute zero differential accuracy and the ambiguous episodes retain the stipulated 20-point advantage.

No synchronized real four-link trace, causal prediction accuracy, event prevalence or reporting-cost ledger is supplied. Seven A800 GPU-minutes cannot establish the prevalence of the required channel regime.

**Death prediction:** Exact calibrated Bayes ties the proposed method. Real causal link estimates further reduce the synthetic margin.

---

## Blind-6 — Visibility-constrained parity recovery

**28/40 · ADVANCE**

### Why this survives initial review

There is a genuine, testable physical mechanism. An erased symbol with no useful direct geometric evidence can benefit from evidence associated with another erased camera through a known parity constraint.

The strongest three-minute PhD explanation is straightforward.

> A surviving parity equation couples two missing depths. Physical impossibility in one camera can eliminate possible depths in another camera, even when that camera cannot establish visibility independently.

That claim is falsifiable on real scans without a learned evaluator.

### Novelty boundary — the inference algebra is classical

For spatial costs \(U_A,U_B\), visibility costs \(V_A,V_B\), and XOR syndrome \(s\),

\[
\hat a=\arg\min_a
\big[
U_A(a)+V_A(a)+U_B(s\oplus a)+V_B(s\oplus a)
\big].
\]

The corresponding parity-factor message is

\[
m_{A\rightarrow B}(b)=U_A(s\oplus b)+V_A(s\oplus b).
\]

This is ordinary constrained MAP or min-sum inference.

The proposal must acknowledge its relationship to distributed source coding, geometry-assisted decoding and standard factor-graph inference. Its contribution depends on demonstrating a useful physical effect under competitive resource accounting.

### Analytical check 1 — RS(5,3) fits exactly

For four 256-pixel tiles:

| Scheme | Source bytes | Parity bytes | Total |
|---|---:|---:|---:|
| 8-bit + RS(5,4) | 1,024 | 256 | **1,280 B** |
| 6-bit + RS(5,3) | 768 | 512 | **1,280 B** |

The 6-bit baseline packs the four views into three 256-byte source packets and generates two parity packets.

It requires no packet-budget increase and recovers any two packet erasures.

The proposed 12 stripes consume 15,360 B, leaving exactly **1,212 B** of the stated 16,572 B for calibration, headers and all auxiliary information.

### Analytical check 2 — stronger FEC dramatically reduces missing data

For independent packet erasure probability \(p\), the unrecovered probability of a particular systematic source packet is

\[
P_8=p[1-(1-p)^4],
\]

\[
P_6=p[1-(1-p)^4-4p(1-p)^3].
\]

| Packet loss | RS(5,4) | RS(5,3) |
|---:|---:|---:|
| 5% | 0.927% | 0.070% |
| 10% | 3.439% | 0.523% |
| 20% | 11.808% | 3.616% |
| 30% | 22.797% | 10.449% |

These are packet-level analytical probabilities. The packed 6-bit representation requires its own pixel-level decoding evaluation.

At 10% loss, the stronger code reduces systematic-packet failure by a factor of **6.58**.

### Analytical check 3 — the quantizer prevents an automatic classical victory

For log-depth quantization over \(0.25\)–\(64\) m with endpoint reconstruction levels,

\[
h_b=\frac{\ln256}{2^b-1}.
\]

| Precision | Maximum positive relative quantization error | Exceeds 3%? |
|---|---:|---|
| 6-bit | 4.499% | Yes |
| 7-bit | 2.207% | No |
| 8-bit | 1.093% | No |

Under a uniform within-bin log-depth phase assumption, the 6-bit quantization-only failure probability is approximately

\[
1-\frac{\ln(1.03/0.97)}{h_6}
=31.81\%.
\]

This is an analytical toy distribution, not measured ETH3D performance.

The 3% evaluator threshold can therefore artificially favor the proposed 8-bit representation.

**The actual killer is range-adaptive quantization.** For 64 endpoint levels, a depth-range ratio below approximately

\[
1.03^{126}=41.45
\]

suffices to keep worst-case positive quantization error within 3%. A suitably bounded indoor scene may consequently obtain both accurate 6-bit depths and two-erasure protection.

The metadata required for that range must be charged.

### Analytical check 4 — mechanism exposure is limited

The probability of exactly two source erasures with parity surviving is

\[
6p^2(1-p)^3.
\]

At 10% loss, this is 4.374% of stripes, corresponding to only **2.187% of source symbols** before restricting to zero-direct-support locations.

Across 12 stripes, the expected number of qualifying stripes is only 0.525.

A large conditional recovery effect can therefore coexist with a negligible end-to-end gain.

### Feasibility and integrity risks

- An ETH3D homepage response establishes no access to the needed aligned ground-truth depth archives.
- Verify every named scene, including `electro`, and its available calibrated views before execution.
- Sparse scan validity, occlusion, depth discontinuities, reprojection errors and calibration quantization can generate false visibility exclusions.
- Define zero support independently of the proposed decoder's success.
- Never provide fifth-view depth, ground-truth erasure partners or ground-truth visibility to the recovery algorithm.
- General RS parity is coefficient-weighted over GF(256). The XOR implementation requires an explicitly compatible parity construction or correct coefficient inversion.
- Three indoor and three outdoor scenes are a severe inferential limitation.

**Most likely death:** G4. Range-adaptive 6-bit RS(5,3), or a 7-bit unequal-protection competitor, matches or beats fifth-view geometry after all costs are charged.

---

## Blind-7 — Erasure-coherent CTC decoding

**18/40 · KILL**

### Analytical verification — the theorem is correct

For the two deterministic repair paths in the dossier, independent marginal averaging produces

| Transcript | Probability |
|---|---:|
| Empty | 0.25 |
| A | 0.50 |
| AA | 0.25 |

Persistent branch selection assigns probability one to A.

However, independent averaging already produces **A as its MAP transcript**. The example proves posterior contamination without proving a single transcript error.

Whole-transcript voting also returns A unanimously.

### Algebraic classical baseline collapse

For a single persistent repair variable,

\[
P_{\rm coherent}(y)=\sum_k w_kP_{\rm CTC}(y\mid x_k).
\]

This is exactly a sequence-level mixture of repair-conditioned CTC models.

An implementation that pools transcript hypotheses and rescores each transcript under all four repairs computes the same objective, subject to candidate-search approximation.

If the metric is WER, sequence-level minimum Bayes risk decoding under that mixture is the more directly aligned decision rule.

Whole-transcript majority voting is not universally equivalent to posterior mixture decoding. Nevertheless, the dossier's motivating theorem offers no advantage over even that elementary competitor.

The literature overlap with the dossier-described `1904.08311` is substantial. Spike-timing disagreement in CTC ensembles is already a recognized failure mode.

### Analytical check — stronger FEC may remove the opportunity

The stated wire accounting is correct.

\[
12(60+6)8=6,336\text{ bits}.
\]

Under independent 10% packet loss,

\[
P[\operatorname{Bin}(12,0.1)>2]=11.087\%,
\]

whereas

\[
P[\operatorname{Bin}(12,0.1)>4]=0.433\%.
\]

An RS(12,8) alternative permits 480 source bytes per 400 ms, equivalent to 9.6 kb/s before framing adjustments, reducing uncorrectable-block incidence by approximately **25.6×**.

Whether its codec degradation offsets that improvement requires actual WER measurements.

### Hidden costs

- Right-periodic concealment needs future audio and explicit lookahead accounting.
- Full-block parity recovery introduces buffering latency.
- Independent repair choices over \(r\) runs imply up to \(4^r\) waveform combinations. A four-waveform implementation requires a justified approximation.
- Contextual wav2vec2 posteriors can change outside the nominal erased interval.
- Beam width alone does not equalize transcript expansions, rescoring or memory.
- Eight DEV and twelve OOD speakers limit independent-unit inference.
- Clean WER, transcript normalization, VCTK access and comparable streaming context remain unverified.

The proposed **15–25 A800 GPU-minutes** lack an utterance-duration and decoding-throughput ledger.

**Death prediction:** Whole-transcript posterior rescoring or MBR reproduces the claimed gain, while stronger FEC substantially reduces exposure to residual erasures.

---

# 3. Final Phase-4 Execution Order

## Priority 1 — Blind-6 only

**Maximum authorization:** 14 CPU-minutes, zero GPU-minutes, DEV assets only.

All thresholds below are reviewer-proposed preregistration requirements. They are prospective decision rules, not observed performance.

### FIRST — Cheapest decisive falsifier

**Hard ceiling: 180 CPU-seconds, included in the 14-minute budget.**

Use only the designated DEV scene `pipes`, conditional on its verified availability and exclusion from every locked holdout.

| Order | Operation | CPU ceiling |
|---|---|---:|
| 1 | Validate calibration, scan validity, five-view availability and clean reprojection | 30 s |
| 2 | Measure clean 8-bit, global 6-bit and paid range-adaptive 6-bit geometry | 30 s |
| 3 | Exhaustively inject two source-tile erasures with surviving parity across all 12 positions and six camera pairs | 90 s |
| 4 | Compute paired recovery statistics and equal-wire RS(5,3) comparison | 30 s |
| | **Total** | **180 s** |

The exhaustive intervention contains

\[
12\binom42=72
\]

erasure patterns and at most

\[
72(256)(256)=4,718,592
\]

candidate parity-pair evaluations before visibility tests.

Cache common reprojections without changing either arm's admissible evidence.

### Immediate stop conditions

Terminate before the full DEV run if **any** condition holds.

1. Required calibrated assets cannot be established, or the pilot exceeds 180 CPU-seconds.
2. Clean full-precision source fusion achieves less than 90% correct fifth-view geometry on the preregistered evaluable region.
3. Fewer than 256 distinct eligible zero-direct-support source locations exist.
4. Joint visibility improves zero-support recovery by less than **5 absolute percentage points** over masked-partner recovery.
5. Joint visibility produces no positive fifth-view improvement over the masked-partner arm under forced two-erasure patterns.
6. Paid range-adaptive 6-bit RS(5,3) matches or beats joint recovery in both clean and forced-erasure fifth-view error.

This pilot directly attacks the physical mechanism and the strongest classical competitor. A positive toy demonstration alone earns no further budget.

---

## Full DEV resource ledger

| Stage | Maximum CPU time |
|---|---:|
| Initial falsifier | 180 s |
| Remaining scene and clean-evaluator validation | 90 s |
| Quantizers, packetization and classical baselines | 165 s |
| Paired erasure interventions and natural-channel evaluation | 255 s |
| OOD evaluation, bootstrap and accounting audit | 150 s |
| **Total** | **840 s** |

Count aggregate CPU-seconds across workers. Include decoding, reprojection, baseline processing and evaluation. Asset download availability must be established separately without presuming that homepage availability guarantees usable data.

If the full comparison cannot fit this envelope, record a feasibility failure. Do not silently remove the strongest competitors.

---

# 4. Blind-6 — Exact Conjunctive PASS/KILL Gates

**Advancement beyond Phase 4 requires G1 ∧ G2 ∧ G3 ∧ G4 ∧ G5 ∧ G6 ∧ G7.**

No compensatory scoring. No post hoc threshold changes.

## Frozen experimental contract

Use the six dossier-designated development scenes only, subject to explicit confirmation that none belongs to the locked set.

- Indoor DEV — `pipes`, `kicker`, `office`.
- Outdoor OOD — `courtyard`, `electro`, `terrace`.
- Exactly four source views and one evaluation-only fifth view per scene, chosen by a deterministic rule before measuring decoder outcomes.
- Primary channel — independent erasures at \(p\in\{0.10,0.20\}\), weighted equally.
- Robustness channel — stationary two-state packet erasures with the same marginal probabilities and mean loss-run length three packets.
- Use 128 fixed paired channel realizations per scene and channel setting.
- Include the exhaustive 72 forced double-erasure patterns separately.
- Fix packet ordering, calibration payload, geometry tolerances, spatial prior and tie-breaking before evaluating outdoor outcomes.

For the burst channel, set loss-to-good transition probability to \(1/3\) and good-to-loss transition probability to \(p/[3(1-p)]\). Start in stationarity.

Define primary fifth-view error as

\[
E_{\rm geo}=
\frac{\#\{\text{missing or relative error}>0.03\}}
{\#\{\text{eligible fifth-view ground-truth pixels}\}}.
\]

Freeze eligibility using valid scan geometry and full-precision source-view observability before applying any candidate decoder. Report full valid-fifth-view coverage separately. No method-specific denominator.

For paired comparisons define

\[
D_c=100(E_c-E_{\rm joint})
\]

in absolute percentage points, with positive values favoring joint recovery.

### G1 — Access, integrity and clean evaluator

**PASS only if all conditions hold.**

- All six named scenes have usable calibration and legitimate aligned depth.
- Each scene provides at least 1,024 eligible fifth-view pixels at the specified evaluation resolution.
- Full-precision, unerased source fusion achieves at least **90%** correct geometry independently on every scene.
- Unerased 8-bit reconstruction increases error by at most **2 pp** over full precision per scene.
- The visibility test incorrectly rejects at most **1%** of valid true quantized partners in its clean calibration audit.
- No evaluation-only geometry enters decoding.

**KILL** on missing scene provenance, inadequate clean geometry, excessive false exclusion or evaluator leakage.

### G2 — Exact parity and isolated mechanism

**PASS only if all conditions hold.**

- Exhaustively verify the parity mapping for all 256 possible byte values under each erased-camera pair.
- Every produced pair obeys the received parity exactly.
- Both arms share identical input bytes, channel masks, calibration, spatial priors, candidate sets and visibility evaluations.
- The masked arm removes only the partner's visibility contribution for the scored symbol.
- An independent conventional min-sum implementation reproduces the joint decoder's mathematical objective and cached scores to numerical tolerance \(10^{-6}\).
- Randomly permuting the partner visibility costs across the 256 candidate labels destroys at least **80%** of the mean conditional recovery gain.

The min-sum equivalence is an integrity check. It prevents ordinary message passing from being marketed as a new coding theorem.

### G3 — Genuine zero-support physical transfer

Define zero direct support before scoring as absence of a valid direct visibility constraint discriminating among the target symbol's candidate depths. Establish eligibility from received geometry only, without inspecting reconstruction success.

Use ground truth exclusively afterward to measure recovery.

**PASS only if all conditions hold.**

- At least 256 distinct eligible source locations per scene.
- Indoor mean zero-support recovery improvement of at least **5 pp** over masked partner visibility.
- Positive recovery improvement in every indoor scene.
- Paired scene-bootstrap 95% lower bound strictly exceeds zero.
- Forced double-erasure fifth-view improvement averages at least **0.5 pp** indoors.

Repeated channel exposure of a single location cannot inflate the distinct-location count.

### G4 — Equal wire, equal compute and strongest classical competitors

Every deployable method receives at most **16,572 B**, including headers, calibration, quantizer descriptions, range parameters, validity indicators, padding and error protection.

All competitors receive the same available camera information and the same maximum CPU allowance per decoded realization. Faster baselines may use their remaining allowance for improved reconstruction.

Mandatory competitors:

1. Global 6-bit log depth with RS(5,3).
2. Paid range-adaptive 6-bit log depth with RS(5,3).
3. Inverse-depth and shifted log quantizers across 5–8 bits with feasible protection.
4. Seven-bit mixed or unequal erasure protection.
5. Optimized lossless PNG/WebP plus GF(256) protection, with explicit handling of payload overflow.
6. Standard RS(5,4) with conventional multiview fusion and hole filling.
7. Parity-constrained spatial MAP without visibility.
8. Own-visibility-only masked recovery.

A concrete 7-bit competitor is feasible using two 128-byte substripes per packet. Protect one with RS(5,3), the other with RS(5,4). The source capacity is \(128(3+4)=896\) B, exactly sufficient for four 7-bit tiles.

**PASS only if all conditions hold.**

- Indoor primary-channel mean \(D_c\ge0.5\) pp against **every** mandatory competitor.
- At least **5% relative error reduction** against the strongest indoor competitor.
- Positive paired lower confidence bound for the improvement against the strongest competitor, with baseline selection repeated inside each bootstrap replicate.
- No auxiliary information, decoder latency or computational advantage is excluded from accounting.

**KILL** immediately if a mandatory classical competitor matches or exceeds the proposed system on the primary endpoint.

### G5 — Natural-channel relevance and threshold robustness

**PASS only if all conditions hold.**

- Joint recovery improves primary fifth-view error over masked recovery by at least **0.25 pp** averaged across indoor scenes.
- Improvement remains positive separately at 10% and 20% independent erasure.
- Improvement remains positive under the burst channel.
- Against the strongest deployable competitor, the direction of the aggregate advantage remains positive using a **5%** depth-error threshold and a continuous absolute log-depth metric with a fixed missing-depth penalty of \(\ln256\).
- Report recovered coverage, false visibility rejection, calibration loss and complete frame failure separately.

This gate prevents survival through a favorable 3% quantization threshold or a selectively conditioned erasure event.

### G6 — Frozen outdoor transfer

Freeze all method choices before outdoor evaluation. Permit only encoder-side per-scene quantizer adaptation that is algorithmically predetermined and paid on the wire.

**PASS only if all conditions hold.**

- Outdoor mean zero-support recovery improvement is at least **3 pp**.
- Outdoor primary-channel improvement over the strongest classical competitor is at least **0.25 pp**.
- Outdoor mean mechanism improvement retains at least **50%** of the indoor mechanism improvement.
- Both mechanism and end-to-end improvements are positive in all three outdoor scenes.
- The paired outdoor scene-bootstrap lower bounds exceed zero.

No replacing difficult scenes, adjusting visibility thresholds or reopening indoor tuning after observing outdoor results.

### G7 — Independent-unit inference, budget and holdout protection

**PASS only if all conditions hold.**

- Independent unit is the physical scene.
- Aggregate over pixels, tiles, camera pairs and channel realizations within scene before inference.
- Retain paired outcomes for every method.
- For each three-scene stratum, enumerate all \(3^3=27\) ordered scene-bootstrap resamples exactly.
- Report the percentile 95% interval using the empirical inverse-CDF quantiles at 0.025 and 0.975.
- Recompute the strongest baseline inside each resample.
- Report all six individual scene effects alongside the intervals.
- Total expenditure does not exceed **840 CPU-seconds and zero GPU-seconds**.
- Maintain a frozen data manifest and execution record.
- **Zero access to all 17 locked confirmation holdouts**, including labels, metadata, evaluator outputs and aggregate performance.

**Critical statistical limitation:** With three independent scenes per stratum, the specified percentile interval effectively reaches the extreme observed scene effects. Even three positive signs give an exact one-sided sign-test probability of \(1/8=0.125\). Passing this gate constitutes a stringent DEV screen, with no claim of population-level confirmation.

---

# 5. Final Death Prediction and Recommendation

| Expected failure order | Gate | Specific prediction |
|---|---|---|
| 1 | **G4** | Range-adaptive 6-bit RS(5,3) attains sufficient depth precision while recovering double erasures exactly. |
| 2 | **G5** | Conditional parity-transfer gains are diluted by the scarcity of usable double-erasure events. |
| 3 | **G6** | Outdoor depth ranges, sparse visibility and calibration errors suppress transfer. |
| 4 | **G1** | Named scene assets or clean reprojection reliability fail the required contract. |

**Final recommendation:** Release only the **180 CPU-second Blind-6 falsifier** initially. Release the remaining 660 CPU-seconds only upon passing every immediate cutoff.

Blind-1 and Blind-2 remain deferred. Blind-3, Blind-4, Blind-5 and Blind-7 should receive no Phase-4 allocation in their present formulations.

If Blind-6 fails, **close the round with zero survivors**. Do not promote a deferred candidate merely to fill an advancement slot.