# R16-REV — Independent Hostile Challenge Audit

**Round 16 · Cycle 4 · Round 4**  
**Disposition: Two bounded challenges, one immediate archival kill.**

I reviewed only `R16_cycle4_survivors_dossier.md`. All new calculations below are **in-memory analytical checks**. No empirical experiments, repository modifications, Git operations, or holdout accesses were performed.

**Locked confirmation holdouts opened: `0/17`.**

## 1. Executive Verdict Table

| Candidate | Verdict | Deadliest killer | Max budget |
|---|---|---|---:|
| `R16-C1` | **`GO_CHALLENGE`** | `SC-Deadzone-SQ` and state-aware lossy direct relay coding | 120 CPU-s **or** 4 GPU-min |
| `R16-C2` | **`GO_CHALLENGE`** | `FullTail-CartesianTree-64-Opt` and decoder-valid `OptScalarAlloc-64` | 180 CPU-s, 0 GPU-min |
| `R16-C3` | **`KILL_NOW`** | Oracle-information upper bound and zero-pilot causal sequential CSI | **0 CPU-s, 0 GPU-min** |

**Recommended aggregate authorization: 300 CPU-s, zero GPU-min, zero confirmation opens.** The CPU-only route is preferable for reproducible deployment-cost comparisons.

Neither surviving candidate currently establishes a new coding principle. C1 has credible evidence for the value of receiver-state conditioning. C2 has credible evidence for the importance of encoder search. Both still face straightforward classical explanations.

---

# 2. Deep Hostile Audit

## 2.1 `R16-C1` — Zero-Lookahead Causal Stateful Execution-Aware VQ

### Verdict — `GO_CHALLENGE`

**Scientific survival probability: Moderate.**  
**Probability that the original VQ-specific interpretation survives: Low.**

The Round-14 decomposition is compelling. It also substantially narrows the discovery.

### Analytical check A — What actually survived Round 14?

| Quantity | Exact calculation from reported errors |
|---|---:|
| Original Preisach absolute improvement | 2.885 percentage points |
| Zero-suffix absolute improvement | 2.669 percentage points |
| Zero-suffix relative improvement | 23.5279% |
| Original improvement recovered | 92.5130% |
| Remaining future-suffix contribution | 0.216 percentage points |

The defensible discovery is that conditioning on execution state substantially improves the particular tested encoder.

The dossier has yet to establish that vector quantization is necessary.

### Analytical check B — The scalar killer is structurally dangerous

For a scalar input \(x_t\), define the effective threshold of relay \(i\) given decoder state \(s\) as

\[
\tau_i(s)=
\begin{cases}
a_i,&s_i=0,\\
b_i,&s_i=1.
\end{cases}
\]

With consistent threshold conventions, the receiver's next relay vector is determined by the position of \(x_t\) among the sorted effective thresholds.

Consequently, for any fixed receiver state,

\[
|\mathcal R(s)|\leq 17.
\]

A 16-relay receiver therefore has at most **17 distinct one-step executable outcomes** from a given state under a common scalar drive.

This is the central hostile observation.

A state-conditioned scalar coder can select four representatives of these ordered outcomes using two bits. The Hamming distance between nested outcomes equals their rank difference when thresholds are distinct.

**Exact in-memory toy calculation.** Under uniformly distributed ranks \(0,\ldots,16\), the optimal four-representative absolute-rank quantizer solves

\[
F(k,n)=\min_{j<n}
\left[F(k-1,j)+\left\lfloor\frac{(n-j)^2}{4}\right\rfloor\right].
\]

I evaluated this recurrence in memory.

\[
F(4,17)=18,\qquad
D=\frac{18}{17\cdot16}=6.617647\%.
\]

This toy distortion is below the reported `8.675%`.

**This is not an empirical prediction or a universal bound.** It assumes uniform ranks, one-step optimization, and aligned initial states. Accumulated state mismatch can change the result substantially.

It nevertheless establishes that the proposed scalar attack has sufficient representational capacity to be a credible killer.

**Structural collapse condition.** If the challenged VQ merely selects one of four scalar reconstructions per sample using shared causal state, then a state-conditioned scalar lookup encoder can reproduce that decision rule exactly. Under that condition, a VQ-specific novelty claim collapses by reparameterization.

A genuine multi-sample vector encoder can escape that equivalence, subject to its actual decoding delay.

### Analytical check C — Direct relay coding was inadequately challenged

| Direct representation | Payload | Admissible? |
|---|---:|---|
| Full relay bank at every sample | 16,384 bits | No |
| Raw stride-4 relay snapshots | 4,096 bits | No |
| Raw stride-8 relay snapshots | 2,048 bits | Yes |
| Four selected relays every second sample | 2,048 bits | Yes, with frozen selection |
| Two selected relays every sample | 2,048 bits | Yes, with frozen selection |

The previous lossless direct-coder overflow establishes very little about rate-constrained lossy direct coding.

However, stride-8 transmission does not mathematically dominate state-conditioned VQ. Rapid transitions can make sample-and-hold arbitrarily poor, while slowly changing relay states can make it extremely competitive.

Likewise, a direct relay coder can emulate a waveform coder's executable outcomes if given the same code and reconstruction machinery. That establishes inclusion for an unrestricted direct-coding class, without proving that the proposed RLE or subsampling implementations dominate.

### Analytical check D — Zero suffix does not establish zero lookahead

This is a potentially fatal terminology problem.

An encoder that consumes an entire \(L\)-sample vector before releasing its first reconstruction has up to \(L-1\) samples of lookahead or equivalent buffering delay, even if its distortion objective contains no future suffix.

At WISDM's 20 Hz, an eight-sample vector can introduce 350 ms of initial buffering. At 50 Hz, it can introduce 140 ms.

The challenged encoder must document its actual sample availability, emission schedule, and decoder release schedule.

**If the implementation requires future samples to produce the current output, the strict zero-lookahead claim dies at G2.** A separately described block-delay result may remain scientifically useful.

### Most likely death prediction

`SC-Deadzone-SQ` or closed-loop state-conditioned DPCM recovers most of the 23.53% advantage at substantially lower encoder cost. On 50 Hz HAR, temporal persistence additionally strengthens subsampled direct relay coding.

The likely surviving boundary finding is:

> Receiver-state conditioning is valuable for hysteretic execution, while the incremental necessity of vector quantization remains unestablished.

---

## 2.2 `R16-C2` — Execution-Multiplicity Joint-Search RVQ

### Verdict — `GO_CHALLENGE`

**Scientific survival probability: Low to moderate.**

C2 deserves one prospective falsification attempt because the magnitude of the exploratory improvement is large. It also carries the greatest confounding burden of the two challenges.

### Analytical check A — The search advantage is large, but so is the compute asymmetry

| Beam \(B\) | Residual pair evaluations per subvector | Ratio to 240 candidates |
|---:|---:|---:|
| 1 | 256 | 1.067× |
| 4 | 1,024 | 4.267× |
| 16 | 4,096 | 17.067× |
| 64 | 16,384 | 68.267× |
| 256 | 65,536 | 273.067× |

These counts exclude first-stage search, pruning, memory transfers, distance arithmetic and packing. They are analytical enumeration counts, not measured runtime ratios.

Reported exploratory improvements are

\[
1-\frac{0.002303}{0.003986}=42.223\%
\]

against \(C_0\), and

\[
1-\frac{0.002303}{0.003733}=38.307\%
\]

against `CartesianTree-64`.

Exact joint search weakly dominates greedy selection **on the same optimized objective over the same frozen search space**, provided the greedy solution remains available.

That is an expected consequence of search-space inclusion. It does not establish superiority over equally optimized classical representations or the true SQLite execution metric.

### Analytical check B — Tail saturation could explain most of the discovery

Assuming the reported aggregate errors are equal-user means, the cumulative improvement over \(C_0\) is

\[
96(0.003986-0.002303)=0.161568.
\]

The five largest observed wins, each between `0.0106` and `0.0285`, could contribute between

\[
0.0530\quad\text{and}\quad0.1425,
\]

or approximately **32.8%–88.2%** of the aggregate improvement.

The other 91 users would then contribute a combined improvement between `0.019068` and `0.108568`, subject to rounding.

Importantly, another ten users exceeded the \(C_0\) ceiling.

Thus, the dossier does not establish a positive in-range advantage. It also does not establish that tail saturation explains the entire result.

This is precisely the unresolved question that justifies one prospective challenge.

### Analytical check C — Cartesian-tree coding has a real structural advantage

For 16 values, the number of binary Cartesian-tree shapes is the 16th Catalan number.

\[
C_{16}=\frac{1}{17}\binom{32}{16}=35,357,670.
\]

An enumerative fixed-length representation therefore requires

\[
\lceil\log_2 C_{16}\rceil=26\text{ bits}.
\]

A 64-bit payload can consequently allocate **26 bits to complete tree shape and 38 bits to values**, before any other payload metadata.

With deterministic tie handling, the tree identifies the maximizing index for every contiguous interval. This creates a natural classical decomposition for range-max execution.

For node \(i\), with left and right subtree sizes \(L_i,R_i\),

\[
m_i=(L_i+1)(R_i+1)
\]

is its interval-winning multiplicity under the corresponding tie convention.

The exact identity

\[
\sum_i m_i=\frac{16\cdot17}{2}=136
\]

holds for the complete set of nonempty contiguous intervals.

A tree coder that preserves the executable ordering can devote disproportionate precision to high-multiplicity nodes.

**Potential killer:** Much of RVQ's apparent execution-aware advantage may be available through this classical structure with a properly designed tail grid.

Tree coding does not universally dominate RVQ. Its topology charge and limited value precision remain genuine disadvantages.

### Analytical check D — `OptScalarAlloc-64` must pay for its allocation

The proposed optimal allocation baseline contains a dangerous implicit side channel.

There are

\[
\binom{79}{15}=5,391,644,226,101,705
\]

nonnegative integer allocations satisfying

\[
\sum_{i=1}^{16}b_i=64.
\]

Representing an unrestricted allocation with a separate fixed-width index requires **53 bits**.

Even requiring \(b_i\geq1\) leaves

\[
\binom{63}{15}=122,131,734,269,895
\]

allocations, requiring 47 bits for a separate fixed-width index.

These are counts for unrestricted allocation families, not unavoidable overheads for every practical allocator.

Consequently, an encoder that spends all 64 bits on source-dependent scalar values and supplies the decoder with the allocation for free is invalid.

Require two implementations:

- **Deployable `OptScalarAlloc-64`** using a decoder-known allocation rule, a charged allocation dictionary, or self-delimiting scalar codes.
- **Oracle-Allocation** as an explicitly nondeployable diagnostic upper benchmark.

The oracle may expose a weakness in RVQ. It cannot establish a fair wire-budget defeat.

### Analytical check E — Multiplicity-weighted distortion is not automatically the execution metric

Consider two original values \(x=(10,9)\). Their winning multiplicities are \((2,1)\).

| Reconstruction | Multiplicity-weighted squared error | Actual summed squared range-max error |
|---|---:|---:|
| \(y_A=(10,11)\) | 4 | 5 |
| \(y_B=(10,6.8)\) | 4.84 | 4.84 |

The multiplicity surrogate prefers \(A\), while true range-max execution prefers \(B\).

The reversal occurs because reconstruction changes the winning index.

Therefore, exact joint search against frozen original multiplicities can still optimize the wrong objective. Equality requires appropriate winner preservation or a suitable equivalent objective.

**Every deployment ranking must use actual decoded SQLite execution.**

### Additional accounting discrepancy

The reported `792,576` intervals are not divisible by 136.

\[
792,576=5,827\cdot136+104.
\]

This is not evidence of an error by itself. Partial blocks, query selection or another evaluation convention may explain it. The Round-16 protocol must reconcile this count before accepting the historical metric implementation.

### Most likely death prediction

The large wins shrink after full-tail extrapolation. `FullTail-CartesianTree-64-Opt` or a decoder-valid scalar allocator matches RVQ on in-range prospective users. Any residual RVQ advantage appears primarily at the expensive exhaustive beam and disappears under the matched latency cap.

The likely surviving boundary finding is:

> Joint additive-codebook search materially improves a frozen greedy encoder, with the benefit amplified by calibration-range mismatch.

---

## 2.3 `R16-C3` — Three-Way XOR Channel Deferral

### Verdict — `KILL_NOW`

**No sequential-CSI experiment is warranted for the original claim.**

This candidate already possesses the information-theoretic ceiling needed for adjudication, conditional on the original decision model and optimal oracle policy.

### Analytical check A — Information ordering

Let

- \(X\) denote information available to the history-blind decision;
- \(H\) denote the oracle channel state or sufficient channel history;
- \(Z\) denote zero-pilot packet observations used to estimate \(H\);
- \(R^*(I)\) denote minimum expected cost given information \(I\).

If \(Z\) is a garbling of the oracle information conditional on \(X\), with unchanged downstream dynamics, action set, costs and packet accounting, then

\[
R^*(X,H)\leq R^*(X,Z)\leq R^*(X).
\]

Consequently,

\[
\begin{aligned}
\Delta_{\mathrm{seq}}
&=R^*(X)-R^*(X,Z)\\
&\leq R^*(X)-R^*(X,H)\\
&=0.004474\\
&<0.005.
\end{aligned}
\]

Even perfect recovery of the oracle channel state cannot clear the original gate on the reported evaluation.

Giving sequential CSI to the baseline makes the residual oracle advantage smaller still.

### Analytical check B — The missed margin

| Quantity | Value |
|---|---:|
| Required saving | 0.005000 |
| Reported oracle saving | 0.004474 |
| Absolute shortfall | 0.000526 |
| Required improvement over oracle result | 11.7568% |
| Fraction of gate achieved | 89.48% |

The candidate requires an 11.76% improvement beyond its reported oracle-information advantage.

No finite-packet Bayesian estimator can supply that improvement merely by degrading the same oracle information.

### Analytical check C — Correct interpretation of the CI

The reported intent-cluster interval is

\[
[0.000068,\;0.009194].
\]

It supports a positive estimated effect. It does **not** establish that the population effect lies below `0.005`, since the interval crosses that threshold.

The kill is justified by the original empirical gate and information ordering on the fixed evaluation. It is not a universal population impossibility theorem.

### Why spend zero additional compute?

A sequential-CSI experiment could quantify how rapidly the gain contracts. It cannot reverse the original gate failure under the stated assumptions.

A different channel process, asymmetric cost structure, additional informative observations, or a different uncertainty regime could change the ceiling. Those changes define a new hypothesis and require independent registration.

**Archive recommendation for the Advisor Report**

> R14-P2 demonstrated a positive but practically sub-threshold value of channel history in the evaluated intent-deferral system. Oracle history saved 0.004474 expected cost against the history-blind-at-A policy. Under information garbling with unchanged decision dynamics, causal sequential CSI cannot exceed that oracle advantage. This complements the empirical CSI contraction observed in R4-C1.

Preserve the finding as a **conditional Jensen-compression boundary**, with the original confidence interval and failed practical-effect gate intact.

---

# 3. Exact Non-Negotiable Round-16 Execution Plan

The following thresholds are my proposed **prospective audit preregistration**. They are stricter than the exploratory evidence and must be frozen before evaluation.

## 3.1 Common execution constitution

### Data firewall

| Resource | Authorized use |
|---|---|
| Existing WISDM calibration partition | C1 calibration only |
| R14 WISDM 18-subject evaluation partition | C1 historical replication and C2 OOD |
| `UCI-HAR-DEV21` | C1 OOD evaluation only |
| Gowalla `CAL32` | C2 calibration only |
| `GOWALLA-R16-PROSP96`, ranks `#256..#351` | C2 prospective evaluation only |
| Gowalla `DEV96` | Historical dossier evidence only |
| Proposed `CAL64`, ranks `#352..#415` | Excluded from this challenge |
| `UCIHAR-CONFIRM9` | **SEALED** |
| `GOWALLA-R15-CONFIRM128` | **SEALED** |
| All other locked confirmation partitions | **SEALED** |

**Zero opens across all 17 locked holdouts.** This includes exploratory reads, feature computation, preprocessing, integrity scans over locked contents, and evaluation.

Use previously established authorized split manifests and allowlisted inputs. Do not load a combined dataset containing sealed records and filter afterward.

If safe partition isolation cannot be established, abort the affected challenge before data access.

### Statistical protocol

For every independent evaluation unit \(u\), compute its mean decoded execution loss \(D_{m,u}\). Give subjects or users equal weight.

For challenger \(C\) against baseline \(B\),

\[
\Delta_B=\frac1n\sum_u(D_{B,u}-D_{C,u}),
\]

\[
G_B=100\left(1-\frac{\sum_uD_{C,u}}
{\sum_uD_{B,u}}\right).
\]

- Paired bootstrap over complete subjects or users.
- Exactly 20,000 replicates, seed `160404`.
- Two-sided 95% percentile intervals using the 2.5th and 97.5th percentiles.
- Recompute the complete statistic inside every replicate.
- No interval-level, relay-level, window-level or packet-level pseudo-replication.
- For each mandatory baseline family, use the best aggregate eligible baseline within each bootstrap replicate when calculating the primary family comparison.
- An improvement requires a strictly positive lower confidence bound on \(\Delta_B\), alongside the registered practical-effect threshold.
- A zero baseline denominator cannot produce a relative-gain PASS.

Report individual baseline comparisons as well as the strongest-baseline comparison.

### Compute and latency protocol

1. Freeze hardware, software versions, thread count, batch size, precision and timing procedure before evaluation.
2. Use one pinned CPU thread and batch size one for the primary deployment comparison.
3. Measure complete encoder and decoder paths, including state tracking, searches, allocation optimization, packing, unpacking and reconstruction.
4. Charge all synchronization and host/device transfers if the C1 GPU alternative is selected.
5. Record encoder and decoder median, p95, total CPU time, operation counts, peak memory and algorithmic release delay. Report integer operations and table accesses separately from FLOPs.
6. Permit ten warm-up iterations on calibration data. Time evaluation streams once in a predetermined interleaved method order.
7. Give competitors the same deployment latency ceiling and calibration opportunity. Faster alternatives retain their actual measured runtime.
8. Charge calibration, benchmarking, controls, prospective evaluation, OOD evaluation and inference calculations to the authorized challenge budget.

No post-evaluation beam selection, range redesign, baseline deletion, threshold relaxation or budget extension.

**All seven gates are conjunctive.** A hard failure stops the affected claim. An incomplete run cannot be promoted to PASS.

---

## 3.2 `R16-C1` — Registered Gates G1–G7

### Mandatory baseline panel

Retain the original baselines and add all of the following:

- `Direct-LossyRelay-RLE/AC`, with causal event prioritization and bounded overflow handling.
- `Subsampled-Relay-2048b`, including stride-8 snapshots and frozen sub-bank variants.
- `SC-Deadzone-SQ`, with four state-conditioned executable representatives.
- `SC-ClosedLoop-DPCM`.
- `SC-JointRVQ`.
- `VQ-ThresholdLocal`, with identical frozen codebook and tie handling where applicable.

All adaptive encoder decisions must use information available at deployment.

| Gate | Exact PASS condition | KILL condition |
|---|---|---|
| **G1 — Hygiene and replication** | Zero locked opens. Reproduce the 18-subject WISDM evaluation, 18,284,544 relay outputs and historical zero-suffix and state-blind errors within ±0.005 percentage points. Freeze all parameters before HAR access. | Leakage, unreconciled denominator, replication miss or OOD tuning. |
| **G2 — Wire and causality** | Exactly 2,048 transmitted bits per 1,024 samples, including metadata and padding. Zero bitstream round-trip mismatches. Identical encoder/decoder state traces. Zero future-sample dependence and zero uncharged release delay. | Any overflow, hidden state, free metadata, future dependence or undeclared buffering. |
| **G3 — Strong-baseline WISDM win** | Against the strongest eligible new or historical baseline, relative error reduction ≥5.00%, absolute reduction ≥0.40 percentage points, lower paired 95% CI \(>0\), and wins on ≥14/18 subjects. | Any threshold missed. |
| **G4 — Exact mechanistic controls** | At \(a_i=b_i\), matched state-aware and state-blind VQ produce identical selected indices, decoded relay outputs and execution losses. Gain exactly **0.000%**. Restoring hysteresis recovers ≥15% relative improvement over the matched state-blind VQ on WISDM. | Any zero-hysteresis discrepancy or restoration below threshold. |
| **G5 — Cross-domain OOD** | Frozen transfer to all 21 HAR DEV participants. Evaluate body and total acceleration separately. Each must achieve ≥3.00% relative improvement over its strongest eligible baseline, positive paired 95% lower bound and ≥14/21 subject wins. | Failure on either representation, OOD calibration or unavailable independent-unit coverage. |
| **G6 — Matched deployment cost** | On calibration, establish a common encoder p95 ceiling of twice the fastest qualifying state-aware classical encoder's p95. Freeze the ceiling. Candidate must meet it on both domains, achieve G3/G5 against all eligible competitors within that ceiling, and maintain decoder p95 no greater than twice the matched state-blind VQ decoder's p95. | Gain requires exceeding the ceiling, uncharged preprocessing or unequal release delay. |
| **G7 — VQ-specific necessity** | Independently defeat the strongest state-conditioned scalar/DPCM baseline and the strongest causal lossy-direct baseline by ≥3.00% on WISDM and both HAR representations, each with positive paired 95% lower bound. Complete within the authorized compute cap. | Either classical family closes the margin, or the challenge exceeds budget. |

### Mandatory C1 implementation clarifications

**Zero-hysteresis control.** Hold the reconstruction set, initialization, tie-breaking, objective normalization and search procedure fixed. Only the state-conditioning contribution is removed. The exact collapse is a mechanism identity test.

It would be invalid to demand identical behavior from independently trained, differently parameterized scalar and vector encoders.

**Direct relay causality.** A stride-8 snapshot must be available when released. An arithmetic coder that delays decoding until the end of a run cannot receive zero-delay credit. Offline event prioritization is admissible only as a separately labeled oracle diagnostic.

**HAR framing.** Use genuinely contiguous sample sequences where authorized and available. If only independent 128-sample windows are available, freeze an eight-window framing rule, reset state at genuine discontinuities, charge any required signaling, and apply equivalent framing to the WISDM comparator. Never concatenate overlapping windows into fictitious continuous trajectories.

Freeze physical-unit conversion, axis selection, relay thresholds and signal transformation from source calibration.

### C1 budget allocation

| Stage | Maximum CPU-s |
|---|---:|
| Replication, causality and wire verification | 20 |
| Calibration and matched-cost baseline preparation | 25 |
| WISDM challenge | 25 |
| HAR OOD evaluation | 40 |
| Controls and paired inference | 10 |
| **Total** | **120** |

The alternative GPU route has a hard four-GPU-minute ceiling. It cannot be combined with a second full CPU challenge.

**Predicted first substantive failure: G7, followed by G6 or G5.**

---

## 3.3 `R16-C2` — Registered Gates G1–G7

### Mandatory baseline panel

Every competitive method receives a properly calibrated tail-capable representation.

| Method | Required implementation |
|---|---|
| `SQ4-MaxOpt-FullTail` | CAL32-optimized upper grid |
| `C_0-FullTail` | Original causal/block-memoryless structure with range correction |
| `Local-240-FullTail` | Charged local search and corrected range |
| `FullTail-CartesianTree-64-Opt` | Optimized value allocation and decoder-valid topology |
| `TwoHalfMax-64-FullTail` | Corrected tail support |
| `OptScalarAlloc-64` | Exact allocation optimization within a fully decodable representation |
| `Joint-Search RVQ` | Frozen CAL32 codebooks, beams 1, 4, 16, 64, 256 |
| `Joint-Search RVQ-Unweighted` | Same search and representation without execution multiplicity |

Include an uncharged-allocation oracle only as a diagnostic.

### Range registration

Freeze three range conditions before prospective evaluation.

1. **Native range** for historical confounder diagnosis.
2. **Tail-extrapolated range** reserving upper support through `25.8`.
3. **Full physical range** covering `[0,32]`.

Optimize interior grid placement and value allocations solely on `CAL32`. Charge representational changes to the original bit budget. Predetermine tie-breaking and extrapolation behavior.

All methods must have an equally legitimate opportunity to represent the prescribed upper support. Existing RVQ additive support cannot be counted as a free full-range correction if it still saturates below the registered ceiling.

Use the full-range condition as the primary comparison and the extrapolated condition as the mandatory sensitivity check.

### Prospective strata

Define the cohorts before accessing prospective outcomes.

- **ALL:** Every one of the 96 prospective users.
- **IN:** Users with original maximum gap \(\leq21.5\).
- **TAIL:** Users with original maximum gap \(>21.5\).

Classify using the original source values, independently of reconstruction and method performance.

| Gate | Exact PASS condition | KILL condition |
|---|---|---|
| **G1 — Prospective integrity** | CAL32-only tuning. One evaluation on SHA-256 ranks `#256..#351`. All 96 users included. Zero overlap with previous partitions and zero locked opens. Freeze methods, metric, beams and range grids beforehand. | Any contamination, adaptive selection, opening sealed users or split substitution. |
| **G2 — Wire and execution fidelity** | Exactly 64 payload bits and 128 total wire bits per 16-gap block. Zero pack/unpack mismatches. Decoder reproduces all values, allocations and tree information from the permitted stream and frozen tables. Actual SQLite execution matches an independent direct range-max reference for every scored query. | Hidden allocation, free topology, encoding overflow, query discrepancies or scoring only the multiplicity surrogate. |
| **G3 — Prospective classical-baseline win** | On ALL under full-range support, ≥10.00% relative reduction and ≥0.000200 absolute reduction against the strongest eligible classical baseline, lower paired 95% CI \(>0\), wins on ≥60/96 users. | Any threshold missed. |
| **G4 — Tail-confounder elimination** | IN contains ≥48 independent users. On IN, ≥5.00% relative improvement and positive paired 95% lower bound against the strongest eligible classical baseline under both full-range and tail-extrapolated conditions. On ALL, tail-extrapolated improvement ≥5.00% with positive lower bound. Report TAIL separately. | Insufficient IN coverage, advantage confined to tail users, or failure under either corrected range. |
| **G5 — Search and mechanism controls** | Exact joint search weakly improves its own frozen objective over greedy on every subvector. The registered deployable beam beats greedy by ≥10.00% on actual ALL execution loss. Multiplicity weighting beats equal-weight joint search by ≥3.00% on ALL and IN with positive paired 95% lower bounds. | Search implementation inconsistency, surrogate-only improvement or disappearance of execution-weighting benefit. |
| **G6 — Matched compute** | Benchmark all five beams on CAL32. Set a common p95 encoder ceiling equal to twice the optimized full-tail Cartesian-tree encoder p95. Select the lowest-CAL-loss RVQ beam satisfying it, breaking ties toward the smaller beam. Freeze this selection. The selected beam must satisfy the ceiling prospectively and pass G3–G5. | Only an over-budget beam wins, unequal compute treatment or post-evaluation beam selection. |
| **G7 — Independent-domain transfer** | On the 18 WISDM subjects, evaluate timestamp-gap and acceleration-amplitude range-max workloads separately. For each, achieve ≥5.00% improvement against the strongest eligible classical baseline, paired 95% lower bound \(>0\), and ≥13/18 subject wins. Complete within 180 CPU-s. | Failure on either workload, domain retuning, invalid transfer or budget exhaustion. |

### Mandatory C2 implementation clarifications

**Exact optimization must identify its objective.** For a separable multiplicity surrogate, a scalar allocation recurrence can take the form

\[
F(i,r)=\min_{\ell\leq r}
\left\{F(i-1,r-\ell)+m_i d_i(\ell)\right\}.
\]

Here \(\ell\) must represent the complete charged contribution to wire length under the selected decodable coding scheme.

If the allocator ignores reconstruction-induced winner changes, describe it as exact for the surrogate. Evaluate its final result using the same true SQLite metric as every other method.

**No accidental block memory.** Reordering blocks and independently resetting the decoder must leave every block's reconstruction invariant. Test this as an additional exact control.

**OOD workload.** Use nonoverlapping 16-value blocks within each subject and uninterrupted recording. Apply the original frozen gap transformation to timestamp differences expressed in a preregistered physical unit. Use acceleration magnitude with a fixed physical-unit conversion and preregistered transformation into the common numerical range. Do not estimate normalization constants, grids or codebooks from WISDM.

Freeze the SQL query construction, tie handling, error normalization and treatment of partial blocks before evaluation. Retain the historical Round-15 distortion definition. The dossier does not contain its complete formula, so that definition must be recovered and verified during authorized execution before scoring.

**Exact-search reporting.** Report the full \(B=256\) result even when it misses the deployment ceiling, provided calibration timing and remaining budget permit it. Such a result is an expensive-search diagnostic. It cannot rescue a failed deployable comparison.

If a beam-limited method passes while exhaustive search fails the cost constraint, the surviving claim must explicitly identify the beam-limited implementation.

### C2 budget allocation

| Stage | Maximum CPU-s |
|---|---:|
| Wire verification, SQL reference and controls | 20 |
| CAL32 range optimization and timing selection | 40 |
| Prospective evaluation | 65 |
| WISDM transfer | 40 |
| Paired inference and audit accounting | 15 |
| **Total** | **180** |

**Predicted first substantive failure: G4 or G6.** G5 is the strongest additional threat to a specifically execution-multiplicity-based interpretation.

---

# 4. Final Adjudication for the 4th Advisor Comparison Report

| Candidate | Finding already worth preserving | Claim still requiring evidence |
|---|---|---|
| `R16-C1` | Zero-suffix receiver-state conditioning recovered 92.51% of the original improvement. | VQ-specific superiority over state-conditioned classical and lossy-direct coding under genuine causal deployment. |
| `R16-C2` | Joint search substantially improved a frozen greedy RVQ encoder on exploratory DEV96. | Prospective, range-corrected, compute-matched execution superiority with transferable multiplicity benefit. |
| `R16-C3` | Positive oracle-history benefit of 0.004474, below the practical gate. | None under the original fixed evaluation and information model. Archive now. |

## Binding recommendation

- **Authorize `R16-C1`** for one bounded hostile challenge.
- **Authorize `R16-C2`** for one frozen prospective hostile challenge.
- **Terminate `R16-C3`** without additional computation.
- **Authorize no confirmation-holdout access**, regardless of DEV/OOD outcomes.
- Promote neither surviving candidate unless **all seven gates pass**.

The thresholds and budget subdivisions above are proposed Round-16 preregistration decisions. No prospective data or implementation details beyond the supplied dossier have been inspected.

**Final audit state: two conditional challenges, one analytical archival kill, zero experimental compute spent, `0/17` locked holdouts opened.**