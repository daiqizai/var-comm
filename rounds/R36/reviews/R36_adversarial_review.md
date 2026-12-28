# R36-REV — Independent hostile pre-registration review

**Round 36 · Cycle 9 · Round 4 — Real-Data Challenge**

**Disposition: Three conditional authorizations. Zero unconditional authorizations.**

No dataset was downloaded, no experimental record was opened, and no empirical experiment was run. I performed only deterministic mathematical and combinatorial accounting checks.

The dossier is sufficient to identify substantial experimental-design vulnerabilities. It does not contain the complete R34-REV or R35-REV documents, so I can certify alignment with the requirements reproduced in the dossier only.

## 1. Executive verdict

| Candidate | Verdict | Principal threat |
|---|---|---|
| `R36-C1` | **`AUTHORIZE_WITH_BINDING_MODIFICATIONS`** | Grid metadata, spatial selection, and a knockout that can confound storage removal with changes in evaluation difficulty |
| `R36-C2` | **`AUTHORIZE_WITH_BINDING_MODIFICATIONS`** | An omitted 134-bit competitor with a deterministic 4.695% worst-case Q₁ guarantee, plus potentially invalid tied-value interventions |
| `R36-C3` | **`AUTHORIZE_WITH_BINDING_MODIFICATIONS`** | The claimed relaxation gap is not demonstrably an upper bound under the supplied definition |

Every modification designated **BINDING** below is a pre-execution requirement. Failure to implement one suspends the corresponding authorization.

**C3 authorization covers the upper-bound pre-screen only.** It does not authorize Stage-2 codec development or evaluation.

---

# 2. Common mandatory controls

## 2.1 Sealed-holdout access

The dossier conflates three different operations.

1. Reading a dataset container.
2. Determining eligibility and constructing a split.
3. Exposing experimental records to the research process.

These distinctions matter. A single global GeoTIFF, a wide CSV, and a ZIP containing spectra cannot generally support content-based eligibility screening while guaranteeing that no holdout bytes have ever passed through a parser.

### BINDING G1 — Separate intake from experimentation

Use a frozen, independently auditable intake process.

| Intake operation | Permitted output to experimenter |
|---|---|
| Container integrity verification | File digest and dimensions |
| Eligibility filtering | Aggregate counts by rejection reason |
| Duplicate detection and grouping | Group manifest digest |
| Deterministic split | Authorized record identifiers |
| Holdout reservation | Count and manifest digest only |

The experimental process must have no access to holdout records, descriptive statistics, examples, or performance results.

Where literal non-reading is feasible, enforce it. Otherwise, describe the holdout accurately as **screened by isolated intake and never exposed to experimentation**.

## 2.2 Freeze the experiment before inspecting outcomes

### BINDING G2 — Immutable registration

Before data access, commit a machine-readable configuration containing:

- Dataset version, expected file identity and integrity checks.
- Eligibility predicates and rejection precedence.
- Canonical identifier construction and duplicate grouping.
- Split salts, sampling seeds and random-number generator.
- Codec definitions, field layouts, parameter ranges and fallback logic.
- Workloads, metrics, bootstrap procedure and numerical decision rules.
- Candidate and baseline family membership.
- Rules for missing data, ties and numerical degeneracy.

Use domain-separated hashes for splitting, query generation, intervention construction and bootstrap sampling.

Hash ordering must use a canonical byte representation. Resolve hash collisions by canonical identifier.

No additional seeds, alternative filters or supplemental DEV examples may be introduced after examining results.

## 2.3 Equal-rate verification

### BINDING G3 — Independent decoder

Each nonzero-rate competitor must produce an actual serialized message. Its decoder receives only:

- The serialized message.
- The registered query.
- Explicitly declared common public information.
- Frozen, globally shared decoder parameters where authorized.

The decoder must reconstruct its output in a separate process without access to the encoder's source object.

Charge all source-dependent:

- Modes and model selections.
- Scales, offsets and thresholds.
- Adaptive grids and knots.
- Coefficient positions and residual indices.
- Variable-length framing and termination.
- Dictionaries, masks and auxiliary lookup information.
- Compressor framing and checksums.

Report logical bits, actual serialized bits and padding separately.

A theoretical description-length calculation alone does not establish compliance.

## 2.4 Statistical decision integrity

### BINDING G4 — Paired inference

Use 10,000 paired cluster-bootstrap replicates. Each replicate must resample the independent experimental units and retain all associated queries, windows, workloads and codec results.

Use empirical lower quantiles with a fixed convention. For 10,000 sorted replicates, the one-sided 95% lower bound is the **500th smallest value**, using one-based indexing.

All challenger comparisons must use the same resamples. Recompute the strongest eligible baseline within each replicate or implement the simultaneous procedure specified below.

Do not bootstrap individual pixels, queries, intervals, peaks or pairwise comparisons as independent observations.

---

# 3. R36-C1 — NOAA ETOPO hydrological merge trees

## Verdict

**`AUTHORIZE_WITH_BINDING_MODIFICATIONS`**

The mathematical mechanism is credible. The principal danger is an apparently impressive compression gain arising from a privileged representation of query stages or an artificially weak component-volume competitor.

The knockout can be made particularly strong because the proposed terrain transformation has an exact invariance property.

## 3.1 Mathematical target and knockout

### BINDING C1.1 — Define the physical quantity exactly

Let \(X\) denote the registered active terrain cells, \(I\) the 64 inlets and \(a_x\) the spherical area of cell \(x\).

Define the minimax distance using four-neighbor paths, including both endpoints:

\[
d(i,x)=\min_{P:i\leadsto x}\max_{y\in P}z_y.
\]

For inlet subset \(S\),

\[
d_S(x)=\min_{i\in S}d(i,x),
\qquad
c_x=\min_{i\in I}d(i,x).
\]

The reference storage volume is

\[
V(S,h)=
\sum_{x\in X}
a_x(h-z_x)\mathbf1\{d_S(x)\le h\}.
\]

Define the hidden-storage contribution as

\[
D(S,h)=
\sum_{x\in X}
a_x(c_x-z_x)\mathbf1\{d_S(x)\le h\}.
\]

The activation-only contribution is

\[
A(S,h)=
\sum_{x\in X}
a_x(h-c_x)\mathbf1\{d_S(x)\le h\}.
\]

Consequently,

\[
\boxed{V=A+D.}
\]

This identity must be checked for every reference query.

Unreachable cells require an explicit exclusion rule. Do not silently replace infinite minimax distances with a finite maximum elevation.

### Knockout validity

For the transformed terrain \(z'_x=c_x\),

\[
d'(i,x)=d(i,x).
\]

Proof:

- Since \(c_x\ge z_x\), replacing \(z\) with \(c\) cannot decrease a minimax distance.
- Along a minimizing path from inlet \(i\) to \(x\), every prefix ending at \(y\) satisfies \(c_y\le d(i,y)\le d(i,x)\).

The original minimizing path therefore remains feasible at the same stage.

The transformation also gives

\[
V'(S,h)=A(S,h),\qquad D'(S,h)=0.
\]

**This proof fails as a causal interpretation of the proposed intervention if \(c_x\) is recomputed separately for each query subset.** The registered 64-inlet set must define one transformation per terrain.

### BINDING C1.2 — Knockout implementation

Require:

- Exact equality of all \(64\times |X|\) reference minimax distances.
- Identical inlet coordinates, subsets, stage values, terrain masks and area weights.
- Independent re-encoding of every competitor at both budgets.
- Identical codec algorithms and frozen tuning policies.
- No recalculation of experimental query quantiles from \(z'\).

The knockout must preserve the original workload.

---

## 3.2 Spatial independence and filtering

### Defect — The proposed buffer is ambiguous

A latitude extent of 126° contains 7,560 pixels.

A 128-pixel tile with a 120-pixel separation permits at most

\[
\left\lfloor\frac{7560+120}{128+120}\right\rfloor=30
\]

distinct buffered latitude positions.

If the dossier requires every pair of tiles to be separated in **both** latitude and longitude, obtaining 30 DEV and 30 holdout tiles is impossible.

### BINDING C1.3 — Spatial sampling rule

Adopt a rectangular lattice with:

| Quantity | Registered value |
|---|---:|
| Tile height and width | 128 pixels |
| Lattice stride | 248 pixels |
| Minimum intervening gap | 120 pixels |
| Candidate latitude rows | 30 |
| Candidate longitude columns | 87 |
| Maximum candidate locations | 2,610 |

Anchor at the northernmost eligible complete raster row and the western raster boundary. Verify the actual pixel registration before constructing coordinates.

For any two rectangles, require a gap of at least 120 pixels along at least one coordinate axis. Include cyclic longitude separation across the antimeridian.

The 2° longitude buffer represents substantially less physical distance at high latitude. Report inter-tile distances in kilometers and run a geographic-block sensitivity analysis.

### Defect — Positive elevation is an imperfect land mask

The predicate \(z>0\) cannot establish:

- Absence of ice-covered terrain.
- Absence of inland water.
- Absence of coastal artifacts.
- Inclusion of below-sea-level terrestrial depressions.

The use of a surface elevation product further weakens any interpretation involving actual subsurface hydrology.

### BINDING C1.4 — Domain definition

With the dossier's permitted sole data source:

1. Reject tiles with invalid or undefined raster values.
2. Require at least 90% positive-elevation cells.
3. Treat nonpositive cells as impermeable excluded cells.
4. Require all 64 predetermined inlets to belong to a single connected positive-elevation component.
5. Use that component as the active domain and require it to contain at least 90% of the tile.
6. Require relief of at least 50 m on the active domain.
7. Use impermeable tile boundaries.

Register a secondary analysis restricted to entirely positive-elevation tiles.

Report the experiment as a **surface-topography storage challenge**. Ice-free land or physically validated flood-storage claims require an independently registered additional mask or physical validation.

### Split

Hash eligible lattice locations by raster version and canonical row-column coordinates.

- Reserve 40 DEV and 40 holdout tiles when available.
- If fewer than 80 eligible tiles exist, allocate equal-sized groups of \(\lfloor N/2\rfloor\).
- Require at least 30 per group.
- Reserve remaining tiles without experimental access.
- Never replenish DEV after observing storage or compression outcomes.

The experimental unit is the tile. The inference remains conditional on the sampled geographic population.

---

## 3.3 Query integrity

### BINDING C1.5 — Freeze the workload

Use zero-based inlet coordinates

\[
(8+16i,\;8+16j),\qquad i,j=0,\ldots,7.
\]

For each tile, generate exactly 32 independently sampled subsets without replacement within each subset, for each size in \(\{1,4,16,32\}\).

Every one of the 128 queries receives an independently drawn continuous stage from the registered original-terrain quantile interval.

Freeze the quantile interpolation convention.

The numeric query stage is legitimate decoder input. The empirical quantile endpoints, original elevation distribution and collection of other experimental stages are unavailable to the decoder unless serialized.

The near-saddle workload must be separately generated and scored. Predeclare a fixed stage displacement, such as \(h_{\rm merge}\pm0.5\) m, and use distinct finite terminal merge levels.

Its outcome cannot replace the primary workload.

---

## 3.4 Exact bit accounting

The fixed component-volume baseline totals are mathematically consistent under one particular interpretation.

### `C1-COMP-FIXED`

| Field | 4,096-bit budget | 8,192-bit budget |
|---|---:|---:|
| 64-terminal Prüfer sequence | \(62\times6=372\) | 372 |
| Birth and merge **grid indices** | \(127\times3=381\) | \(127\times4=508\) |
| Component-volume entries | \(64\times4\times13=3,328\) | \(64\times8\times14=7,168\) |
| Subtotal | **4,081** | **8,048** |
| Remaining capacity | **15** | **144** |

The 127 indices use \(\lceil\log_2(K+1)\rceil\) bits, including a state for activation beyond the final sample.

The advertised totals do **not** accommodate independently quantized 13- or 14-bit birth and merge heights.

### BINDING C1.6 — Fixed-grid metadata

Publish an exact grid-generation rule.

At 4,096 bits, any tile-dependent grid description must fit in the remaining 15 bits or consume bits reclaimed from another field.

One admissible implementation uses a 7-bit lower-bound index and an 8-bit logarithmic span index, with globally fixed reconstruction tables covering the registered elevation domain.

A fixed public grid requires zero metadata. Its use must be specified before seeing elevations.

For each query:

1. Determine the activated components at each bracketing grid stage.
2. Deduplicate components reached by multiple queried inlets.
3. Sum the appropriate volumes at each stage.
4. Interpolate those aggregate volumes with a fixed monotone rule.

Interpolating independently duplicated inlet volumes can create systematic overcounting.

### `C1-PROP`

If birth and merge heights use 13 and 14 bits respectively, the following accounting applies.

| Field | 4,096 bits | 8,192 bits |
|---|---:|---:|
| Prüfer sequence | 372 | 372 |
| 127 heights | 1,651 | 1,778 |
| Example two 16-bit scale fields | 32 | 32 |
| Available for all remaining curve data | **2,041** | **6,010** |

At the smaller budget, 2,041 remaining bits average only 16.07 bits per tree node.

Any proposed adaptive-knot scheme must demonstrate how it stores counts, knot locations, ordinates, pooled ownership and omitted-node information inside this residual capacity.

The topology alone does not serialize those choices.

### `C1-COMP-ADAPT`

This is potentially the most dangerous existing competitor.

**BINDING**

- Permit node-specific allocation and vanishing-component elimination.
- Permit deterministic post-merge pooling.
- Permit monotone and delta coding.
- Charge quantile grids, adaptive sample positions and bit-allocation decisions.
- Permit the same relevant transform and quantizer optimizations as PROP.

An implementation forced to keep redundant post-merge entries would materially weaken this baseline.

### `C1-DEM-REPLAY`

Both required transform families must be implemented competitively.

- DCT with jointly optimized coefficient support and quantization.
- Multilevel Haar, downsampled and residual alternatives.
- Actual `zlib` output length, including framing.
- Deterministic fallback representation for incompressible source tiles.
- Charged selection among transforms and parameter settings.

The exact limits are **512 and 1,024 bytes**, including all fields.

A reference mask, elevation scale or true terrain-derived coefficient ordering cannot be supplied separately.

The decoded terrain must undergo the registered flood computation, including its decoded or deterministically reconstructed validity mask.

### `C1-ACT-ONLY`

The input to this ablation is exclusively \(c_x\), together with registered geometry and inlet locations.

Its encoder may use its entire budget to improve activation representation.

It must never access \(z_x\), the true \(D\), hidden-storage statistics or volume-conditioned parameter selection.

---

## 3.5 Missing lethal competitor

### BINDING C1.7 — Add `C1-COMP-EVENT`

Implement a merge-event component-volume codec.

At each terminal birth or component merge, store:

- Aggregate storage immediately after the event.
- Aggregate active area, providing a local stage-volume slope.

Use the decoded tree event heights as the knot locations. This eliminates a separate adaptive-knot location stream.

For a component born at \(t\), a basic approximation is

\[
\widehat V_C(h)=
\widehat V_C(t)+\widehat A_C(t)(h-t)
\]

until its next merge.

Use deterministic pooling and monotonicity constraints. At the larger budget permit an additional deterministic intermediate sample.

An example complete allocation is:

| Field | 4,096 bits | 8,192 bits |
|---|---:|---:|
| Topology | 372 | 372 |
| Tree heights | 1,651 | 1,778 |
| Scale fields | 32 | 32 |
| Event summaries | \(127\times16=2,032\) | \(127\times47=5,969\) |
| Padding | 9 | 41 |
| **Total** | **4,096** | **8,192** |

At the smaller budget, use two eight-bit summary fields. At the larger budget, use four fields totaling 47 bits.

This competitor directly exploits the sufficient component-volume structure while avoiding the proposed representation's explicit subsurface curve machinery.

It must participate in the primary competitive envelope.

---

## 3.6 Metrics and kill rules

### BINDING C1.8 — Exact estimands

For each tile \(g\), define

\[
W_g=\sum_q V_{gq},
\qquad
E_{mg}=\frac{\sum_q|\widehat V_{mgq}-V_{gq}|}{W_g}.
\]

Define \(H_g=\sum_qD_{gq}/W_g\).

Exclude a tile from primary NMAE only when \(W_g=0\), identically for all codecs.

For dry tiles separately report absolute predicted volume and false-positive rate. Individual dry queries within wet tiles remain fully scored.

Require at least 30 informative DEV tiles. Falling below this threshold yields `INCONCLUSIVE_INSUFFICIENT_UNITS`, without replacement sampling.

For each budget,

\[
P_B=\operatorname{mean}_g E_{\mathrm{PROP},g,B},
\]

\[
C_B=\min_{m\in\mathcal B}
\operatorname{mean}_g E_{m,g,B},
\]

where \(\mathcal B\) includes both component-table codecs, both replay families and `COMP-EVENT`.

Do not take the minimum separately per tile unless that oracle is clearly identified as a secondary diagnostic.

Define

\[
G_B=1-\frac{P_B}{C_B}.
\]

A zero-error competitive envelope makes the improvement gate impossible to establish.

### Knockout gain

Use the original \(W_g\) denominators for both original and knockout errors.

Fix the original winning baseline \(m_B^*\) for the paired mechanism comparison. Define

\[
I_B=\overline E_{m_B^*,B}
-\overline E_{\mathrm{PROP},B},
\]

\[
I'_B=\overline E'_{m_B^*,B}
-\overline E'_{\mathrm{PROP},B}.
\]

The knockout passes when

\[
I_B>0,\qquad \max(0,I'_B)\le0.30I_B.
\]

Also report results against the newly optimized knockout envelope and the activation-only ablation.

### Binding decision table

| Gate | Requirement | Failure |
|---|---|---|
| Stage 1 | Mean \(H_g\ge0.10\) and pooled \(\sum D/\sum V\ge0.10\) | `KILL_INSUFFICIENT_HIDDEN_STORAGE` |
| Stage 2 | \(G_B\ge0.15\) at both budgets | `KILL_COMPETITIVE_GAIN` |
| Stage 2 inference | Paired 95% LCB \(>0.05\) at both budgets | `KILL_UNCERTAIN_GAIN` |
| Mechanism | PROP improves over ACT-ONLY at both budgets | `KILL_ACTIVATION_EXPLANATION` |
| Stage 3 | At least 70% incremental-gain removal at both budgets | `KILL_KNOCKOUT_FAILURE` |
| Invariance | Exact minimax equality | `INVALID_EXPERIMENT` |

The dual Stage-1 requirement and explicit activation-only comparison are additional safeguards introduced by this review.

**C1 assessment:** scientifically worthwhile once these controls are binding. The event-volume competitor is the most important addition.

---

# 4. R36-C2 — Fluvius Cartesian-tree versus single-hole generalization

## Verdict

**`AUTHORIZE_WITH_BINDING_MODIFICATIONS`**

This candidate faces a substantially stronger competitive challenge than the dossier acknowledges.

The most significant finding is an exact 134-bit hybrid construction that guarantees compliance with the Q₁ constraint on every possible block.

## 4.1 Split and correlated observations

### BINDING C2.1 — Source unit

The independent unit is the underlying household or independently metered installation.

Require verification that:

- Meter identifiers represent distinct installations.
- Duplicate or effectively replicated channels are grouped.
- Multiple channels belonging to the same known household cannot cross splits.
- Synthetic columns are excluded before splitting.
- Unrelated metadata columns cannot be interpreted as measurements.

If household linkage is unavailable, limit the claim explicitly to generalization across recorded meters.

Hash canonical group identifiers into:

| Partition | Planned units | Maximum complete blocks |
|---|---:|---:|
| TRAIN_FIT | 260 | 31,460 |
| DEV_EVAL | 390 | 47,190 |
| SEALED_HOLDOUT | 650 | 78,650 |

These totals assume independently eligible meters. Any grouping-induced deviations must be logged. Require at least 200 independently eligible DEV groups.

The final 48 hours are consistently discarded.

### BINDING C2.2 — Calendar controls

Freeze:

- Timestamp and timezone interpretation.
- Daylight-saving handling.
- Missing-value rules.
- Earlier-timestamp tie-breaking.
- Block boundaries and season assignment.

Use a common chronological grid. Reject incomplete blocks without imputing their readings from another meter.

Do not allow a learned decoder to access:

- Contemporaneous readings from other meters.
- Meter-specific fitted features derived from DEV.
- An unexplained date-indexed residual lookup table.
- DEV-derived PCA centering, scales or quantizers.

The shared calendar creates correlated observations across households. Meter bootstrap alone supports inference conditional on the observed year.

Require two additional sensitivity analyses:

1. Leave-one-calendar-quarter-out TRAIN_FIT fitting, evaluated on the omitted quarter of DEV meters.
2. Paired two-way resampling of meter groups and shared calendar blocks, with a predeclared contiguous calendar resampling length.

Four seasonal aggregates by themselves do not establish independence across weather regimes.

---

## 4.2 Exact combinatorial verification

For 72 samples,

\[
\binom{72}{2}=2556.
\]

The number of Cartesian-tree shapes is

\[
C_{72}=\frac{1}{73}\binom{144}{72}
=20276890389709399862928998568254641025700.
\]

My independent calculations give:

| Quantity | Verified value |
|---|---:|
| \(\log_2 C_{72}\) | 133.896960 |
| Required exact tree bits | 134 |
| Surplus codewords | 1,501,181,093,230,661,798,726,976,307,378,524,507,484 |
| Log₂ surplus | 130.141294 |
| Surplus fraction of 134-bit space | 6.8931% |
| \(\log_2(72!)\) | 344.772938 |

The Catalan accounting is correct.

The interpretation of the surplus is crucial. It represents a global collection of codewords. It cannot be treated as 130 extra bits available independently to every encoded tree.

### Band accounting

For ordered bands with populations \(n_1,\ldots,n_s\), the required cardinality is

\[
M=\frac{72!}{\prod_j n_j!}.
\]

| Band sizes | \(\log_2 M\) | Required bits |
|---|---:|---:|
| 16, 16, 16, 24 | 132.984859 | 133 |
| 15, 17, 19, 21 | 133.960037 | 134 |
| 18, 18, 18, 18 | 134.742824 | **135** |

The advertised two band allocations fit. Equal 18-element bands do not.

The `(15,17,19,21)` description has no spare orientation bit.

---

## 4.3 Frame and competitor audit

### BINDING C2.3 — Frame layout

Every nonzero-rate competitor must produce exactly 19 bytes.

| Field | Bits |
|---|---:|
| Registered fixed header | 18 |
| Payload | 134 |
| **Total** | **152** |

Publish the exact header semantics. One admissible implementation uses seven bits for the chronological block index and eleven fixed reserved bits.

An adaptive codec identifier, orientation, quantizer scale or source-specific model identifier cannot occupy the fixed header.

A frozen TRAIN_FIT-trained decoder is admissible as globally shared code. Record its serialized size, version and digest, and separately report amortized rates including model deployment.

Results at 152 bits must be described as conditional on that shared decoder when a trained model is required.

### Competitor-specific requirements

| Competitor | Mandatory fairness condition |
|---|---|
| `CT-UNIF` | Exact enumerative tree encoding. Define the randomization distribution precisely. |
| `CT-COND` | Permit strong trained conditional prediction using all registered tree and calendar features. |
| `CT-ADAPT` | Provide an actual injective mapping and inverse over all admissible tree shapes. |
| `4BAND` | Charge the orientation bit. Permit a competitive trained within-band decoder. |
| `4BAND-OPT` | All 134 bits are committed to the enumerative representation. |
| `REPLAY-SCALAR` | \(8+54(2)+18(1)=134\). Locations of the 54 higher-precision samples must be fixed or encoded. |
| `REPLAY-DCT-PCA` | Charge support, coefficient allocation, scale and residual positions. PCA fitting is TRAIN_FIT only. |
| `PRIOR-0BIT` | Report genuine zero-payload performance separately. Include it in direct competition if constraint-feasible. |
| `KENDALL-HYBRID` | Freeze training objective, optimization budget, evaluation decoder and complete codebook before DEV. |

For `CT-UNIF`, distinguish uniformly random linear extensions from a fair random choice between opposing preorders. These distributions generally produce different pairwise predictions.

Report both when computationally feasible.

### BINDING C2.4 — Source-adaptive exact-Q₁ competitor

The implementation must retain an injective base code for every tree and distribute additional codewords across favored shapes.

For each tree \(T\), let \(r_T\) denote its available refinement count.

Require

\[
r_T\ge1,\qquad
\sum_T r_T\le2^{134}.
\]

A competitive implementation should include a source-independent fallback using the random-permutation shape probability

\[
p(T)=\frac{1}{\prod_{v\in T}|T_v|},
\]

alongside TRAIN_FIT-derived allocation.

This matters because the expected shape information under a random permutation is approximately **117.69 bits**, leaving substantial potential refinement capacity for common shapes.

An implementation that assigns surplus codewords only to exact tree shapes previously observed in TRAIN_FIT would be an unconvincing approximation to the strongest source-adaptive exact-Q₁ baseline.

---

## 4.4 Missing lethal baseline

### BINDING C2.5 — Add `C2-CT-PRUNE5-24`

This competitor is mandatory.

Construct a Cartesian tree recursively, stopping whenever the current subarray contains at most five samples.

For stopped subarrays, transmit no internal tree.

Let \(B(n)\) denote the number of distinct resulting truncated trees.

\[
B(n)=1,\qquad 0\le n\le5,
\]

\[
B(n)=\sum_{j=0}^{n-1}B(j)B(n-1-j),
\qquad n>5.
\]

Exact integer evaluation gives

\[
B(72)=1148023103560376177708685339245640,
\]

\[
\log_2 B(72)=109.822779.
\]

The entire truncated tree therefore requires **110 bits**.

The remaining **24 bits** can refine cross-subtree rankings.

### Guaranteed Q₁ feasibility

An interval containing a retained recursive maximum can be answered exactly.

Potential errors are confined to intervals lying entirely within stopped subarrays.

Let \(W(n)\) denote the maximum number of such non-singleton intervals.

\[
W(n)=\binom n2,\qquad n\le5,
\]

\[
W(n)=\max_{0\le j<n}
[W(j)+W(n-1-j)],\qquad n>5.
\]

Exact evaluation gives

\[
W(72)=120.
\]

Hence

\[
\boxed{
Q_1\text{ error}\le\frac{120}{2556}
=4.69484\%.
}
\]

This guarantee holds for every input block, including tied readings under the registered total ordering.

### Required implementation

| Field | Bits |
|---|---:|
| Header | 18 |
| Truncated tree enumerative rank | 110 |
| Adaptive comparison refinements | 24 |
| **Total** | **152** |

Use the 24 refinement bits for comparisons chosen deterministically from the decoded partial order and a frozen TRAIN_FIT ranking model. Both encoder and decoder must reconstruct the comparison-selection sequence.

Enforce retained ancestor constraints during decoding.

Also evaluate the following nearby truncation levels as a small registered frontier.

| Stop size | Tree bits | Refinement bits | Worst-case unresolved intervals |
|---|---:|---:|---:|
| 2 | 126 | 8 | 24 |
| 3 | 119 | 15 | 54 |
| 4 | 114 | 20 | 85 |
| 5 | 110 | 24 | 120 |

**This family belongs in the direct/permutation competitive envelope.**

Its omission would make a favorable result against weaker direct codecs scientifically unsafe.

### Additional inexpensive competitor

Include a top-heavy enumerative rank partition such as

\[
(1,1,2,4,12,24,28).
\]

Its enumerative description requires approximately 133.371 bits and therefore fits the full 134-bit payload.

It explicitly protects extreme ranks that disproportionately influence contiguous-range maxima.

---

## 4.5 Metric definitions and intervention integrity

### BINDING C2.6 — Total order

Define the reference rank key for sample \(i\) as

\[
(x_i,-i),
\]

ordered lexicographically with larger keys preferred.

Every reference Cartesian tree, ranking comparison and range query must use this same rule.

Report:

- Equal-value pair fraction.
- Constant-block frequency.
- Zero-valued reading frequency.
- Performance restricted to unequal-value pairs.

These diagnostics must accompany the all-pairs primary metric.

### Primary ranking error

\[
e_2=
\frac1{2556}\sum_{i<j}
\mathbf1\{\widehat{\operatorname{winner}}(i,j)
\ne\operatorname{winner}(i,j)\}.
\]

### Contiguous-range constraint

\[
e_1=
\frac1{2556}\sum_{0\le l<r<72}
\mathbf1\{
\widehat{\arg\max}_{[l,r]}
\ne\arg\max_{[l,r]}
\}.
\]

At block level, 5% permits at most **127** incorrect intervals.

For the primary aggregate constraint, average block errors within meter and then average meters equally. Report the fraction of individual blocks exceeding 127 errors.

### Real single-hole workload

Use every pair of nonempty disjoint intervals separated by at least one excluded sample:

\[
[l,a]\cup[b,r],
\qquad l\le a,\quad a+2\le b\le r.
\]

There are exactly

\[
\binom{73}{4}=1,088,430
\]

such queries per block.

Report overall argmax accuracy and accuracy on the harder stratum in which the excluded gap contains the full-range maximum.

For ranking-based decoders, exhaustive scoring can be implemented efficiently by counting contiguous runs of positions dominated by each common predicted and true winner. The protocol need not materialize every query individually.

### Structural quantities

For subtree left and right sizes \(L_v,R_v\), define

\[
D(T)=\frac{\sum_v L_vR_v}{2556}.
\]

This is the fraction of incomparable pairs.

I verified the reference expectations by recurrence.

| Reference distribution | Expected \(D(T)\) |
|---|---:|
| Uniform Catalan shape | 0.6546123 |
| Random permutation | 0.8350241 |

Both values in the dossier are correct.

`H_window` is undefined in the supplied dossier. Its original R35 definition must be registered before execution.

Additionally report the exact log-cardinality of the tree's linear-extension space:

\[
H_{\rm LE}(T)=
\log_2(72!)-\sum_{v\in T}\log_2|T_v|.
\]

This quantity provides a reproducible measure of residual ranking ambiguity. It cannot silently substitute for an externally defined `H_window`.

---

## 4.6 Intervention defect involving ties

The opposing-preorder construction is valid for distinct values. Equal measured values can prevent it from realizing the desired reversal.

Consider the simple readings

\[
(2,3,2).
\]

The central sample is the maximum. The two children are structurally incomparable, but timestamp tie-breaking forces the first sample to rank above the third.

Swapping their identical values produces no ranking reversal.

### BINDING C2.7 — Intervention verification

For each proposed intervention, verify:

1. Equality of sorted value multisets.
2. Equality of the full Cartesian tree.
3. Equality of every contiguous-range argmax.
4. Realized Kendall reversal count.
5. Fraction of the theoretical incomparable-pair reversal attained.

Report distinct-value and tied-value blocks separately.

For tied blocks that cannot realize the opposing preorders, record infeasibility. Do not discard them from natural-trace evaluation.

A symbolic-rank intervention may be reported separately, with its changed physical-value interpretation disclosed.

No artificial jitter is permitted in the primary experiment.

---

## 4.7 Competitive gates

### BINDING C2.8 — Name the challenger before DEV

The dossier lists multiple band codecs without naming the single primary challenger.

Select the primary representation and trained configuration using TRAIN_FIT only.

Alternatively, define a single adaptive band codec with its selection bits serialized.

The experimental team cannot inspect DEV outcomes and then designate the winning codec as the candidate.

Define:

- \(\mathcal E\) — all registered exact-Q₁ competitors, including source-adaptive variants.
- \(\mathcal D\) — all registered direct, replay, permutation and truncated-tree competitors.
- \(P\) — the frozen challenger.

Let

\[
\Delta_E=\min_{m\in\mathcal E}\bar e_{2m}
-\bar e_{2P},
\]

\[
\Delta_D=
\min_{\substack{m\in\mathcal D\\
\bar e_{1m}\le0.05}}
\bar e_{2m}
-\bar e_{2P}.
\]

The guaranteed-feasible truncated-tree competitor ensures that the second competitive set is populated.

### Binding primary gates

| Gate | Pass criterion |
|---|---|
| Frame | Exactly 152 bits |
| Candidate feasibility | \(\bar e_{1P}\le0.05\) |
| Exact-Q₁ advantage | \(\Delta_E\ge0.030\) |
| Direct-codec advantage | \(\Delta_D\ge0.010\) |
| Exact-Q₁ inference | One-sided 95% LCB \(>0\) |
| Direct-codec inference | One-sided 95% LCB \(>0\) |

Bootstrap equal-weighted meter groups and recompute the competitive envelopes.

A direct competitor close to the 5% boundary must not disappear from inference merely because of sampling noise. Include competitors whose one-sided lower confidence bound on Q₁ error is at most 5% in a conservative competitive sensitivity analysis.

Report the complete registered Pareto frontier, including infeasible methods.

The shared-calendar sensitivity, real single-hole accuracy and intervention results are mandatory reports. The dossier supplies no numerical knockout threshold for C2, so none should be retroactively invented.

**C2 assessment:** authorize only with the truncated-tree family and a genuine source-adaptive exact-Q₁ competitor. Without them, a successful result could merely expose weaknesses in baseline construction.

---

# 5. R36-C3 — MassBank assignment-market upper-bound pre-screen

## Verdict

**`AUTHORIZE_WITH_BINDING_MODIFICATIONS`**

This is the candidate with the most serious mathematical omission.

The dossier does not define \(U_Q\), \(F_Q\) or \(T_0^{(k)}\) sufficiently to establish that the reported relaxation gap bounds the prospective improvement.

The following specification repairs that defect and limits the authorization to an auditable pre-screen.

## 5.1 Chemical independence and eligibility

### BINDING C3.1 — Record screening

Require:

- Experimental MS/MS provenance.
- Explicit registered compatible record-level license.
- Valid parseable full InChIKey.
- Explicit positive ionization.
- Finite positive precursor mass-to-charge ratio.
- Finite positive fragment masses and intensities.
- Deterministic duplicate-peak consolidation.
- Valid, nonzero intensity norm after preprocessing.

Freeze intensity transformation and peak consolidation before record inspection.

The first 14 InChIKey characters establish a useful connectivity grouping. Residual chemical dependence remains possible through salts, chemically equivalent identifiers, mislabeled records, repeated exports and closely related connectivity classes.

Group or reject cross-block duplicates detected through normalized identifiers and exact canonical spectral fingerprints before allocating splits.

Report the frequencies of adduct types, charge states, repeated precursor masses, contributing laboratories and instrument categories where available.

Positive polarity alone does not establish compatible precursor chemistry.

### Defect — The 38-peak budget exceeds minimum eligibility

A source containing 32–37 valid peaks cannot supply exactly 38 distinct selected peaks.

Padding, repeating peaks or silently changing \(k\) invalidates the comparison.

### BINDING C3.2 — Split

Use the following eligibility and allocation.

| Partition | Units | Minimum valid peaks |
|---|---:|---:|
| LIB_REF | 512 independent groups | 32 |
| DEV_SCREEN | Target 600, minimum 500 independent groups | **38** |
| SEALED_HOLDOUT | Remaining independent groups | Registered eligibility |

Allocate references first using domain-separated hash order. Select DEV sources from eligible remaining groups.

Within a group, select one representative by deterministic hash among eligible records.

Never choose a representative using library-match score, estimated relaxation gap, spectral density beyond the eligibility predicate or assignment-conflict frequency.

All three \(k\) values must use exactly the same DEV source population.

A separate 32–37-peak analysis may be reported for smaller budgets if independently registered before intake.

---

## 5.2 Exact matching specification

### BINDING C3.3 — Registered score

For source peaks \((x_i,a_i)\) and query-reference peaks \((y_j,b_j)\), use full-spectrum L2-normalized nonnegative intensities.

Let source and reference precursor masses be \(p_x,p_y\).

An edge exists if

\[
\min\left(
|x_i-y_j|,
\left|(x_i-p_x)-(y_j-p_y)\right|
\right)\le\epsilon.
\]

A direct and shifted match between the same peak pair constitutes one edge.

Let \(m_j\in\{0,1\}\) denote query-reference peak availability.

\[
w_{ij}=a_ib_jm_j\,\mathbf1\{\text{edge exists}\}.
\]

Use inclusive mass tolerance, fixed numerical precision and deterministic duplicate handling.

Define

\[
F_Q(T)=
\max_{M\text{ matching on }T}
\sum_{(i,j)\in M}w_{ij}.
\]

Unmatched peaks have zero contribution.

Use an exact assignment implementation with zero-weight dummy or unmatched options. Sparse connected-component decomposition is permitted and desirable.

Never renormalize intensities after source selection, reference masking or assignment.

The registered bound depends on fixed weights.

---

## 5.3 Upper-bound validity

### Defect — A gap at an arbitrary reference set proves too little

Suppose the selected top-intensity peaks have no matching edges for any query.

Then

\[
U_Q(T_0)=F_Q(T_0)=0.
\]

A lower-intensity peak outside \(T_0\) might have a strong match.

The reported gap is zero even though an alternative selection can improve the score substantially.

Consequently, the original expression is a valid optimization upper bound only under additional conditions.

### BINDING C3.4 — Define and optimize the relaxation

Adopt the source-row relaxation

\[
U_Q(T)=\sum_{i\in T}\max_j w_{ij}.
\]

It permits multiple source peaks to claim the same reference peak and therefore satisfies

\[
F_Q(T)\le U_Q(T).
\]

For each source and predeclared workload distribution, calculate

\[
u_i=\mathbb E_Q[\max_jw_{ij}].
\]

Define the relaxed optimizer

\[
T_0^{(k)}=\operatorname{TopK}_i(u_i).
\]

Break ties by canonical peak index.

The relaxation is additive, so this selection maximizes expected relaxed score over fixed \(k\)-peak source selections.

For every registered query-independent alternative \(T\),

\[
\begin{aligned}
\mathbb E_Q F_Q(T)
&\le\mathbb E_Q U_Q(T)\\
&\le\mathbb E_Q U_Q(T_0^{(k)}).
\end{aligned}
\]

Subtracting the relaxed optimizer's actual assignment score gives

\[
\boxed{
\max_{|T|=k}\mathbb E_Q F_Q(T)
-\mathbb E_Q F_Q(T_0^{(k)})
\le
\Delta_{\max}(k).
}
\]

This establishes the required upper bound.

### Important limitation

The proof covers:

- A fixed, query-independent selected source subset.
- The same registered query distribution.
- Fixed full-spectrum normalization.
- Identical matching tolerances and weight definitions.

It does not cover arbitrary query-adaptive peak selection, intensity redistribution, changed normalization or quantization that introduces additional matching edges.

If the intended Stage-2 benchmark is a different practical selector \(T_{\rm ref}\), compute the appropriate upper bound separately:

\[
\max_{|T|=k}\mathbb E U_Q(T)
-\mathbb E F_Q(T_{\rm ref}).
\]

Do not attribute the smaller optimizer gap to an arbitrary practical baseline.

### Cheap exact computation of relaxed expectations

For a given source peak and reference, order its compatible positive weights:

\[
w_{(1)}\ge w_{(2)}\ge\cdots.
\]

With independent reference-peak availability \(p=0.70\),

\[
\mathbb E[\max_j m_jw_j]
=
\sum_{r\ge1}p(1-p)^{r-1}w_{(r)}.
\]

This computes the relaxed row expectation analytically.

Use all registered references in the workload support to determine \(T_0^{(k)}\). Use separately generated evaluation masks to estimate the exact-assignment expectation.

This prevents selection on favorable evaluation-mask realizations.

---

## 5.4 Workload and selection bias

### BINDING C3.5 — Two co-primary workloads

The dossier's choice between a 100 Da window and 20 nearest references must be resolved before execution.

Adopt:

| Workload | Reference selection | Availability |
|---|---|---|
| Uniform | 64 distinct references sampled uniformly from 512 | Independent Bernoulli 0.70 per reference peak |
| Retrieval | 20 closest precursor-mass references | Same masking model |

Resolve precursor-distance ties by reference identifier.

Register the 100 Da window as a separate sensitivity workload, reporting empty-window frequency and reference counts.

Use identical reference selections and masks across all \(k\), methods and tolerance settings.

Use the intended reference side for the availability mask. The supplied dossier does not specify its side unambiguously, so this review fixes it to the query-reference spectrum.

### Zero-similarity pairs

All sampled queries, including zero-match pairs, remain in the primary mean.

Report separately:

- Fraction with no eligible weighted edges.
- Fraction with zero optimal assignment score.
- Unconditional mean gap.
- Mean gap conditional on nonzero score.
- Per-source assignment score and gap.
- Precursor-distance distribution.
- Adduct-compatible and incompatible strata.

A query cannot be removed because the result is uninformative or unfavorable.

Uniform random library matching can strongly dilute the absolute score gap. That dilution is meaningful for its registered workload. It cannot establish absence of opportunity in an enrichment-based retrieval workload.

---

## 5.5 Component-mass diagnostic

### BINDING C3.6 — Exact component definition

Build the positive-weight bipartite graph on \(T_0^{(k)}\) and available reference peaks.

Let \(C\) index its connected components.

Define

\[
F_{Q,C}=\text{exact matching score in component }C,
\]

and

\[
M_{\ge3}(k)=
\frac{
\sum_{g,Q}\omega_{gQ}
\sum_{C:\,|C_{\rm source}|\ge3}F_{Q,C}
}{
\sum_{g,Q}\omega_{gQ}F_Q(T_0^{(k)})
}.
\]

Choose \(\omega_{gQ}\) to give equal source weight and equal query weight within source.

If the denominator is zero, report zero assignment score and an undefined component share. The cell cannot pass.

Also report mass for components with exactly two source peaks and the full-source graph before selection.

### Important scientific qualification

A three-source component is unnecessary for a meaningful assignment conflict.

Two source peaks competing for one reference peak can generate a large relaxation gap. For example, with equal positive weight \(w\),

\[
U=2w,\qquad F=w,\qquad U-F=w,
\]

while the three-source component share is zero.

The proposed 5% component gate is therefore a **mechanism-specific research-priority criterion**. It cannot establish a mathematical impossibility of assignment-based improvement.

Keep this gate because it is part of the dossier. Label its failure separately from a proven relaxation-bound failure.

---

## 5.6 Peak counts and bit correspondence

The pre-screen operates on ideal selected peaks. The association with 256, 512 and 1,024 bits requires additional serialization assumptions.

| Peak count | Nominal budget | Example 26-bit-per-peak cost | Remaining bits |
|---:|---:|---:|---:|
| 8 | 256 | 208 | 48 |
| 18 | 512 | 468 | 44 |
| 38 | 1,024 | 988 | 36 |

An illustrative layout with a common 36-bit header would leave respectively 12, 8 and 0 padding bits.

This accounting does not establish that a particular mass and intensity quantizer preserves the experimental score.

### BINDING C3.7 — Scope of rate claims

During Stage 1:

- Require exactly \(k\) distinct real source peaks.
- Preserve original full-precision masses and normalized intensities.
- Label these as peak-count upper-bound screens.
- Do not claim equal-bit serialized performance.

Before Stage 2, independently register:

- Mass quantization range and precision.
- Intensity representation.
- Precursor encoding.
- Scale and normalization metadata.
- Charge, polarity and mode fields where needed.
- Peak ordering and overflow behavior.

The effect of quantization on matching eligibility must then be evaluated explicitly.

---

## 5.7 Missing cheap baselines

### BINDING C3.8 — Diagnostic selectors

At every \(k\), include:

1. Highest-intensity peaks.
2. Exact expected relaxed-row optimizer.
3. Greedy incremental exact-assignment selector or a deterministic one-swap improvement of the relaxed optimizer on a registered small diagnostic panel.

The third method provides a feasibility check on whether measurable assignment opportunity is actually realizable by a simple CPU method.

Its diagnostic panel must be selected independently of gap magnitude.

Use the same fixed normalization, masks and matching objective throughout.

---

## 5.8 Statistical and decision gates

For each DEV source \(g\), calculate

\[
\delta_{gk}=
\operatorname{mean}_{Q}
[U_Q(T_0^{(k)})-F_Q(T_0^{(k)})].
\]

Then

\[
\widehat\Delta_{\max}(k)
=
\frac1N\sum_{g=1}^N\delta_{gk}.
\]

Verify every individual gap is nonnegative within a registered floating-point tolerance.

Bootstrap DEV chemical groups, preserving the common fixed reference library.

This inference is conditional on that library. Generalization to independently sampled libraries requires an additional library-level resampling or repeated-library design.

### BINDING C3.9 — Decision table

Evaluate all six primary cells formed by:

\[
k\in\{8,18,38\},
\qquad
W\in\{\text{Uniform},\text{Retrieval}\},
\]

at \(\epsilon=0.02\) Da.

| Condition | Decision |
|---|---|
| \(\widehat\Delta_{\max}<0.010\) | `KILL_BY_RELAXED_BOUND` for that cell |
| \(M_{\ge3}<0.05\) | `KILL_BY_COMPONENT_STRUCTURE` for that cell |
| Undefined component mass | `FAIL_ZERO_SCORE_SUPPORT` |
| Both thresholds met | `SCREEN_POSITIVE` for that cell |
| Invalid bound, weighting or mask handling | `INVALID_EXPERIMENT` |

The authorized broad challenge advances to consideration for Stage 2 only if all six primary cells pass.

A narrower workload-specific survivor requires an explicitly identified new preregistration. A successful 0.05 Da sensitivity result cannot rescue a failed 0.02 Da primary result.

Report bootstrap intervals for both screen quantities. Because the dossier specifies point-estimate screening gates, retain those gates and flag threshold-crossing intervals as statistically inconclusive evidence.

A sample mean below 0.010 constitutes the registered experimental kill decision. A claim that the population upper bound is below 0.010 additionally requires an appropriate upper confidence bound below 0.010.

**C3 assessment:** the corrected screen is cheap, mathematically defensible and potentially decisive. Its interpretation must remain conditional on the registered selector class, query distribution and fixed scoring representation.

---

# 6. Binding pre-registration checklist for `R36-AUDIT`

The following checklist consolidates the minimum records needed for mechanical verification.

## 6.1 Common audit manifest

| ID | Required evidence | Acceptance test |
|---|---|---|
| G01 | Frozen configuration digest | Created before experimental access |
| G02 | Dataset identity and integrity | Matches preregistered version |
| G03 | Eligibility counts and split manifest digests | No overlapping source groups |
| G04 | Holdout access log | Zero experimental access |
| G05 | Codec and model digests | Frozen before DEV evaluation |
| G06 | Serialized messages and decoder replay checks | Independent decoding succeeds |
| G07 | Randomization manifest | Reproducible paired workloads |
| G08 | Cluster-bootstrap indices or reproducible seeds | Exactly 10,000 paired replicates |
| G09 | Raw per-unit outcomes | All reported aggregates reproducible |
| G10 | Decision log | No post hoc threshold or baseline substitution |

## 6.2 C1 audit checklist

| ID | Mechanical requirement |
|---|---|
| C1-01 | Tile coordinates on the 248-pixel lattice, with antimeridian checks |
| C1-02 | Registered mask, connected domain, relief and inlet eligibility |
| C1-03 | At least 30 independent informative DEV tiles |
| C1-04 | Exactly 128 primary queries per tile, balanced across four subset sizes |
| C1-05 | \(V=A+D\) verified for every query |
| C1-06 | Fixed component table core lengths exactly 4,081 and 8,048 bits |
| C1-07 | Every complete message exactly 4,096 or 8,192 bits after padding |
| C1-08 | `COMP-EVENT` included in the competitive envelope |
| C1-09 | Original and knockout distance arrays exactly equal |
| C1-10 | Original and knockout experimental query manifests identical |
| C1-11 | Mean and pooled hidden-storage shares at least 10% |
| C1-12 | Relative gain at least 15% and paired LCB above 5% at both rates |
| C1-13 | Activation-only comparison favorable at both rates |
| C1-14 | At least 70% incremental-gain removal at both rates |

## 6.3 C2 audit checklist

| ID | Mechanical requirement |
|---|---|
| C2-01 | Source-group disjointness and frozen chronological grid |
| C2-02 | 121 registered 72-hour blocks and 48 discarded hours |
| C2-03 | Exactly 18 fixed header bits and 134 payload bits |
| C2-04 | Every exact-tree decoder recovers all Q₁ answers |
| C2-05 | Adaptive tree code allocation satisfies \(\sum_T r_T\le2^{134}\) |
| C2-06 | Both registered band cardinalities fit their message fields |
| C2-07 | `CT-PRUNE5-24` has 110 tree bits and 24 refinement bits |
| C2-08 | Every valid `CT-PRUNE5-24` block has at most 120 Q₁ errors |
| C2-09 | Exactly 2,556 pair and 2,556 contiguous-range outcomes per complete block |
| C2-10 | Real single-hole query definition and denominator frozen |
| C2-11 | Intervention multiset, tree, Q₁ and actual reversal counts logged |
| C2-12 | Primary challenger frozen before DEV |
| C2-13 | Candidate Q₁ error at most 5% |
| C2-14 | Exact-tree advantage at least 3 pp with positive LCB |
| C2-15 | Direct-codec advantage at least 1 pp with positive LCB |
| C2-16 | Calendar-block and seasonal sensitivity results reported |

## 6.4 C3 audit checklist

| ID | Mechanical requirement |
|---|---|
| C3-01 | Independent chemical groups and deterministic representative selection |
| C3-02 | 512 reference groups and at least 500 DEV groups |
| C3-03 | Every DEV source contains at least 38 valid peaks |
| C3-04 | Exactly 8, 18 and 38 unique source peaks selected |
| C3-05 | Fixed pre-selection and pre-mask intensity normalization |
| C3-06 | Direct and shifted edges counted once |
| C3-07 | Exact assignment score verified against component totals |
| C3-08 | Registered \(T_0\) maximizes the expected additive relaxation |
| C3-09 | Every computed \(U-F\) nonnegative within numerical tolerance |
| C3-10 | Uniform and precursor-nearest workloads independently reproduced |
| C3-11 | Zero-match queries retained in primary means |
| C3-12 | Three-source mass calculated from matched score weights |
| C3-13 | All six primary screen cells evaluated at 0.02 Da |
| C3-14 | Gap at least 0.010 and component mass at least 5% in each advancing cell |
| C3-15 | No serialized-rate or unconditional population-bound claim inferred from the pre-screen |

---

# 7. Final reviewer disposition

| Candidate | Final authorization | Most important binding modification |
|---|---|---|
| `R36-C1` | **`AUTHORIZE_WITH_BINDING_MODIFICATIONS`** | Charge the complete grid and curve representations, include the event-volume competitor, and preserve the knockout workload |
| `R36-C2` | **`AUTHORIZE_WITH_BINDING_MODIFICATIONS`** | Include the guaranteed-feasible 110+24-bit truncated-tree competitor |
| `R36-C3` | **`AUTHORIZE_WITH_BINDING_MODIFICATIONS`** | Establish the relaxed optimizer mathematically and enforce exact common-source peak-count eligibility |

**Reviewer priority for execution**

1. **C3 first.** The corrected relaxation screen offers an inexpensive opportunity to terminate an unpromising research direction.
2. **C2 second.** The newly identified truncated-tree family directly challenges the proposed generalization advantage.
3. **C1 third.** Its exact knockout is scientifically attractive, but the serialization and spatial controls require the most extensive implementation audit.

**Authorization remains suspended for any candidate whose binding modifications have not been incorporated into its frozen experimental manifest.**

No empirical conclusion about any candidate's survival is warranted from this review.

**— R36-REV**