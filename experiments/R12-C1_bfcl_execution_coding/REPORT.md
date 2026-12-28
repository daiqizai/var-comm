# R12-C1 | Multi-API execution-equivalence coding on DEV120

**2/7 gates pass. Overall FAIL.** The operating point is 32 bytes per packet, an 8-bit protected trailer and two erasures. This is a DEV comparison of these specific implementations. The rate was chosen after earlier filesystem exploration. No confirmation data were accessed.

All contrasts below use percentage points with simultaneous 95% bounds in brackets. The thresholds and population follow the [revised review](../../rounds/R12/reviews/R12_adversarial_review.md#15-mandatory-replacement-protocol--c1-g1-through-c1-g7).

| Gate | Verdict | Decisive measurement |
|---|---|---|
| C1-G1 Fidelity and coverage | PASS | 120/120 sessions, 702/702 calls, eight APIs, two independent cold processes, all canonical bytes equal |
| C1-G2 Resource and coding validity | PASS | 0 excess bits, 64,152 protected block/mask checks including no loss. B0 and B1 each recover 524/524 R9 and 2,625/2,625 full-trace eligible masks |
| C1-G3 Execution information | FAIL | Double loss E +8.696 [-0.555, +17.946], C_exec +10.435 [+0.433, +20.436]. Single E +3.913 [-2.293, +10.119], C_exec +5.217 [-2.151, +12.586] |
| C1-G4 Structured hierarchy | FAIL | C_exec minus E +1.739 [-2.582, +6.060]. Adjacent 24 and 48 B estimates +7.391, +2.609 |
| C1-G5 Delta and hybrid | FAIL | C_exec minus D +38.116 [+22.339, +53.893], minus H +1.739 [-2.556, +6.034] |
| C1-G6 State synchronization | FAIL | At 5% mismatch +0.696 [-4.465, +3.802]. First adverse crossing 0.25000, percentile lower bound 0.00000 |
| C1-G7 Bounded compute and robustness | FAIL | C_exec retains 100.00% of exhaustive gain. Outside FS +1.190 [-3.532, +5.414]. Worst leave-out TravelAPI +0.000 |

G3 requires both encoders to clear +5 with lower bound above +2 for doubles and +2 with lower bound above zero for singles. G4 requires +2, a positive lower bound and a positive adjacent estimate. G5 requires +3 and positive lower bounds against both controls. G6 requires +2 and a positive lower bound at 5%, plus a crossing lower bound above 5% or positive advantage throughout. G7 requires at least 80% gain retention, a positive non-FS lower bound and positive estimates in all eight omissions. The robustness comparator is the strongest classical arm or grouped policy. The CSV also gives C_exec versus E.

## Operating points

Success rates are percentages averaged within each of 115 clusters. The strict columns require all intermediate returns as well as terminal state. D transmits those returns explicitly in the strict task. Installing a patch cannot perform authorized external actions. If actual replay is mandatory, D is ineligible and H's patch path cannot be credited.

| Arm | Single | Double | Strict single | Strict double | 32 B overflows /120 | Source bytes, median / total |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0.000 | 0.000 | 0.000 | 0.000 | 120 | 209 / 25684 |
| B1 | 13.913 | 3.478 | 13.913 | 3.478 | 104 | 207 / 25444 |
| B2 | 72.174 | 61.449 | 72.174 | 61.449 | 32 | 106 / 12839 |
| B3 | 91.304 | 78.841 | 91.304 | 78.841 | 10 | 58.5 / 8193 |
| B4 | 91.304 | 78.841 | 91.304 | 78.841 | 9 | 58.5 / 8179 |
| B5 | 95.217 | 87.536 | 94.783 | 87.536 | 4 | 50 / 7003 |
| D | 63.913 | 51.159 | 24.493 | 9.565 | 44 | 134.5 / 15547 |
| H | 95.652 | 87.536 | 94.783 | 85.797 | 4 | 48.5 / 6911 |
| E | 95.217 | 87.536 | 94.783 | 87.536 | 4 | 50 / 7003 |
| C_exec | 96.522 | 89.275 | 94.783 | 87.536 | 3 | 37.5 / 5380 |
| blind_cv | 91.304 | 78.841 | 91.304 | 78.841 | 10 | 58.5 / 8193 |
| classical_cv | 94.348 | 86.667 | 93.043 | 84.928 | 4 | 49.5 / 6988 |

The following cells give double-erasure success (%) and aggregate packet bytes, including reserved failed slots. Add 960 protected bits per column and rate. The replay audit gives the exact per-session source sizes, packet lengths and modes for both tasks. The rate CSV includes the 4-bit results, single losses, raw mask totals and the separate 117-session length ≥3 analysis.

| B | B5 | D | H | E | C_exec |
|---:|---:|---:|---:|---:|---:|
| 16 | 49.275 / 8839 | 13.043 / 10901 | 53.623 / 8846 | 49.420 / 8839 | 67.536 / 7520 |
| 24 | 73.768 / 10438 | 31.739 / 15215 | 75.362 / 10365 | 74.058 / 10438 | 81.449 / 8480 |
| 32 | 87.536 / 11258 | 51.159 / 18357 | 87.536 / 11093 | 87.536 / 11258 | 89.275 / 8976 |
| 48 | 92.754 / 11783 | 73.623 / 21921 | 92.754 / 11555 | 92.754 / 11783 | 95.362 / 9527 |
| 64 | 95.362 / 12164 | 84.058 / 23318 | 95.362 / 11949 | 95.362 / 12164 | 95.362 / 9661 |
| 128 | 97.971 / 12404 | 97.101 / 25428 | 97.971 / 12189 | 97.971 / 12404 | 97.971 / 9870 |
| 512 | 97.971 / 12404 | 97.971 / 25737 | 97.971 / 12189 | 97.971 / 12404 | 97.971 / 9870 |

The final-return patch was shorter than B5 in 11 sessions, tied in 2 and longer in 107. Greedy equivalence checks removed 308 calls before minimum-size packing. At 512 B, B0 and B1 each recover 702/702 single and 1,929/1,932 double masks. Both lose every two-call double erasure. The separate R9 check uses only filesystem calls in order, with at least three such calls per session (27 clusters). It recovers 145/145 singles and 379/379 doubles.

### Where the differences came from

At 32 B with two losses, just two sessions separate C_exec from E. Both invoke TravelAPI. In `multi_turn_base_150`, pruning three calls down to one reduced the source from 44 to 14 bytes. In `multi_turn_base_163`, two active calls reduced 37 to 31 bytes. With one header byte and three packets, **31 bytes is exactly the two-loss source limit**. H also succeeds on the second example by selecting the patch. Its other loss relative to C_exec is `multi_turn_base_22`, where the selector takes a 124-byte syntax source to 125 bytes, one above the four-shard threshold. This explains why removing TravelAPI erases the margin over the strongest classical arm.

At the primary rate, changing 8 trailer bits to 4 left the double-loss means unchanged. B5, E and C_exec also coincide under strict all-return scoring. The observed primary increment is attributable to pruning on these traces. The largest numerical advantages appear at tight secondary budgets. By 64 bytes B5, H, E and C_exec tie. These secondary results cannot rescue a failed primary gate.

### Failure inspection

| Session | L | B5 / D / H / E / C_exec source bytes | C_exec 32 B mode | Double success (%) |
|---|---:|---|---|---:|
| multi_turn_base_100 | 2 | 15 / 128 / 16 / 15 / 11 | parts1 | 0.000 |
| multi_turn_base_106 | 5 | 117 / 214 / 118 / 117 / 105 | gf4 | 0.000 |
| multi_turn_base_155 | 3 | 39 / 158 / 40 / 39 / 34 | gf2 | 0.000 |
| multi_turn_base_176 | 3 | 59 / 79 / 60 / 59 / 40 | gf2 | 0.000 |
| multi_turn_base_177 | 2 | 40 / 162 / 41 / 40 / 40 | parts2 | 0.000 |
| multi_turn_base_182 | 2 | 38 / 18 / 19 / 38 / 14 | gf1 | 0.000 |
| multi_turn_base_193 | 4 | 162 / 221 / 163 / 162 / 138 | overflow | 0.000 |
| multi_turn_base_21 | 4 | 87 / 143 / 88 / 87 / 81 | gf3 | 0.000 |
| multi_turn_base_4 | 3 | 54 / 74 / 55 / 54 / 47 | gf2 | 0.000 |
| multi_turn_base_42 | 3 | 79 / 123 / 80 / 79 / 78 | overflow | 0.000 |
| multi_turn_base_75 | 5 | 110 / 187 / 111 / 110 / 108 | gf4 | 0.000 |
| multi_turn_base_78 | 3 | 73 / 103 / 74 / 73 / 69 | overflow | 0.000 |
| multi_turn_base_8 | 5 | 144 / 206 / 145 / 144 / 121 | gf4 | 0.000 |

A gfK block needs K surviving packets for guaranteed recovery. A second loss on a one-parity block may leave only a prefix, or no decodable call. A partsK block can preserve independent calls. Unsupported repairs, syntax or patch errors, timeout, total loss and overflow score zero. Equal scores can result from the same fully recoverable block regardless of trailer. This experiment establishes no random-hash superiority.

## Coverage and robustness

Invocation sets overlap. Leave-one-API-out removes all sessions invoking the indicated API and recomputes means inside surviving clusters. The last column gives C_exec minus the best classical comparator in percentage points.

| API | Listed | Invoking | Clusters | Calls | C_exec (%) | Omission gain |
|---|---:|---:|---:|---:|---:|---:|
| GorillaFileSystem | 31 | 31 | 31 | 153 | 87.10 | +1.190 |
| VehicleControlAPI | 31 | 31 | 28 | 195 | 92.86 | +2.299 |
| TradingBot | 29 | 29 | 27 | 127 | 95.06 | +2.273 |
| TravelAPI | 29 | 29 | 29 | 118 | 82.76 | +0.000 |
| TwitterAPI | 25 | 21 | 21 | 44 | 76.19 | +1.064 |
| MessageAPI | 22 | 17 | 17 | 37 | 100.00 | +2.041 |
| TicketAPI | 17 | 13 | 13 | 19 | 76.92 | +1.961 |
| MathAPI | 15 | 8 | 8 | 9 | 100.00 | +1.869 |

MathAPI contributes eight invoking clusters. Its nine calls do not support a universal API claim. The 89 non-filesystem sessions cover 84 clusters.

## State mismatch

One deterministic change per session, in priority order, edits a file or adds a note, credits 10 to a trading balance, adds 0.25 fuel units or increases a travel budget by 25. Counts are {'file_edit': 27, 'balance': 29, 'file_add': 4, 'budget': 29, 'fuel': 31}. State hashes use the leading 0, 8, 16 or 32 SHA-256 bits of canonical configuration, repeated and charged in **every** packet. Detection causes failure with no feedback or free resynchronization. Undetected mismatches use the actual altered receiver and are compared against the original outcome.

The execution policy selects E or C_exec and a sync length per outer fold at 5% mismatch, then freezes them. The comparator is the upper envelope of all 32 classical arm/sync combinations and a separately fitted classical policy. Both policies' fold choices are in the stale CSV. The paired difference against each fixed competitor is affine in mismatch probability. First adverse crossing is the earliest zero against any competitor, including zero for a nonpositive start and infinity for sustained positivity. Its paired 95% percentile interval is [0.00000, no crossing]. There were 855 no-crossing draws out of 19,999.

| Mismatch | Advantage (pp) |
|---:|---:|
| 0.00 | +0.870 [-4.454, +3.952] |
| 0.01 | +0.835 [-4.455, +3.920] |
| 0.02 | +0.800 [-4.456, +3.889] |
| 0.05 | +0.696 [-4.465, +3.802] |
| 0.10 | +0.522 [-4.498, +3.681] |
| 0.20 | +0.174 [-4.639, +3.518] |
| 0.50 | -0.870 [-5.745, +3.510] |
| 1.00 | -2.609 [-9.472, +4.255] |

## Protocol and audit

- Python 3.10 CPU run with GPU visibility empty and at most seven workers plus the parent. The first executable guard rejects all specified holdout path markers on open. The script verifies the DEV SHA-256 and R9 session IDs, all source and license bytes in the pinned manifest, and the commit `c15b2a151662cac9839c96d7dfb1493b5329c975`. It imports the eight classes and long_context from checked source. Each replay deep-copies the declared scenario, initializes listed but absent classes from empty configurations and skips scenario loading for MathAPI. Calls use literal AST arguments bound by signature. Returned objects are snapshotted immediately, so later mutations cannot rewrite history.
- Canonical UTF-8 JSON sorts keys, includes actual instance fields, vehicle forces, the file tree and working path, and omits circular parent pointers, descriptions, private PRNG machinery and wall-clock file timestamps. The primary observable is the final call's return. The strict task includes every returned value in order. This is a terminal snapshot comparison, with no claim of identical future random streams. A preliminary sweep exposed a mutable TwitterAPI default list leaking between repairs. The retained run isolates mutable defaults per program, preserving within-program aliases. Both worker replays are checked against independent cold processes. An earlier engineering sweep also motivated prefix decoding. Those runs are excluded from inference.
- The common block channel supplies ordered slots with holes, hence L and positions, and one protected tag per realization. No feedback or sender-side loss knowledge. The receiver gets surviving bytes, the trailer, its local configuration, fixed protocol and public fold book. Hash seeds denote separate channel trials. Each trial pays 4 or 8 bits once. Missing support, invalid or oversized frames always fail. Encoded overflow is represented by L reserved invalid slots charged at the full ceiling. All funded payloads were checked for exact no-loss outcomes.
- B0 repeats raw or zlib-9 compact JSON with a mode byte and two-byte length. GF packets use a one-byte header containing K and zero padding length in nibbles. Received shard size and padding recover the exact byte count. The inner byte identifies raw JSON, typed syntax, state-indexed syntax or a patch and its compression mode. Systematic GF(256) uses polynomial 0x11d, XOR and a second row of distinct nonzero multipliers. The encoder tries two parity packets then one where possible. B1 uses B0's source without its repetition length. B2 uses schema opcodes, argument bitmaps, varints, lexical reuse, repeated-value and numeric differences. B3 selects the smallest B1/B2 source including frequency-ordered out-of-fold zlib dictionary variants, with a reserved zero repeat header when it fits. B4 also tries omission of exact defaults and stable grouping of independent API instances before the last call. Strict mode preserves order.
- B5 adds a canonical initial-configuration zlib dictionary and deterministic symbol references. D uses immutable preorder indices, sparse replacements, inserts, deletions, list appends and old-object references. Copy plus deletion represents a move. It compresses the patch and required returns together. H chooses the shorter B5 or D source with a one-byte selector. B0–B5 use CRC-8 (polynomial 0x07, truncated at 4 bits) on typed syntax. D checks a CRC on the reconstructed outcome. The encoder does not supply the reference for scoring to the receiver.
- B4/B5 and both execution arms can send independently typed calls split into subblocks with a one-byte mode/K field, first call index and offset (one byte each), plus H's selector if applicable. One parity shard protects both offsets and contents when feasible. At equal one-loss protection this format takes priority over monolithic compression. If a GF block is underdetermined, complete calls before a gap can seed repair. B4 ranks by public schema and surviving syntax, checks CRC and executes the first match. B5, E and C_exec share the same state-aware base. E uses 16 keyed one-byte BLAKE2s outputs with keys 0 through 15. C_exec tries reverse-order removal of nonterminal calls only after exact replay equivalence and uses a folded changed-API bitmap plus an outcome CRC fragment with half the bits each. In the strict regime it disables pruning. No arm receives the lost calls or a hidden repair list.
- Five folds use sorted configuration hashes modulo five. For test fold f, dictionary training excludes f. Policy scores come from fold f+1 modulo five, whose own dictionary excludes both folds. Selection maximizes calibration cluster mean at each registered setting, breaking ties by arm order then smaller sync width. Fixed shortest-source choices use actual coded lengths. The benchmark reports all arms and held-out selections. Gate comparisons take the maximum over individual competitors and the relevant fitted policy, using minima of simultaneous pairwise contrast endpoints.

The bootstrap uses 19,999 multinomial cluster-count draws, NumPy seed 121201. It averages the 16 E realizations and all masks inside each session, then sessions inside cluster. The same cluster counts are used across methods and subsets, renormalized over included clusters. Fixed marginal bootstrap standard errors studentize centered deviations. The simultaneous 95% max-|t| critical value is 3.542382 over 406 superiority contrasts, with zero-variance contrasts held fixed. The separate descriptive family has critical value 3.550709 over 1344 rate means and uses the same draws. Fitted policies remain frozen during resampling. CSV rates and differences are fractions.

## Search and resource limits

The public single-hole vocabulary ranks unique survivors, zero-required-argument methods, then schema templates filled from public constants, surviving strings and local symbols. Its finite support ends at 320 distinct calls. Multiple holes use repeated calls then tuples of increasing total rank. Operational search executes at most 256 candidate programs per frame with the same two-second deadline. The 16 tags share one ordered candidate bank. Identical decoded blocks and repair banks can be memoized within one receiver context. The independent single-loss diagnostic uses every session fitting one typed call plus a two-byte length in each 32-byte slot. Only this offline reference enumerates the entire one-hole vocabulary. Gain uses the first executable untagged proposal as reference. This does not measure exhaustive search over arbitrary programs or double losses.

| Diagnostic | Sessions / clusters / masks | Untagged (%) | 256 (%) | Full (%) | Retention |
|---|---|---:|---:|---:|---:|
| B5 | 49 / 46 / 277 | 43.16 | 36.81 | 39.87 | no positive gain |
| E | 49 / 46 / 277 | 43.16 | 59.64 | 60.31 | 96.12% |
| C_exec | 49 / 46 / 277 | 43.16 | 52.71 | 52.71 | 100.00% |

The compute CSV gives median, p95 and maximum encoder/decoder time, candidate generation, attempts and execution counts. Encoder timing includes source preparation and packing. Decoder timing uses uncached funded frames at 32 B and 8 bits, with B0 measured at 512 B because it overflows every primary frame. Both loss counts are pooled. Search-only generation columns isolate the rare repair frames. Times are wall milliseconds and vary by run. Peak RSS was 47.8 MiB for the largest worker and 184.8 MiB for the parent, giving a conservative summed upper bound of 519.4 MiB. Evaluation and calibration took 49.95 seconds through the worker stage. Including inference and CSV writing took 59.18 seconds to this point.

There were 2236 caught decoder errors with stale state, including wrong compression dictionaries, 0 under matched state, and 0 deadline exceptions. All score zero. A tag or sync match never substitutes for exact evaluator comparison.

Run `run_r12_c1.py` with the specified frozen interpreter from this directory. The five required CSVs are supplemented by simultaneous_contrasts.csv and session_scores.csv for reaggregation and independent stale-state checks. Only the two cold replay rows per session repeat byte counts. Program text and state values are excluded from outputs.
