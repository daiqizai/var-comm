# R9-P1 · Executable consequences as redundancy

**KILL. Five of seven gates passed.** In Sparse at 4 bits the outcome tag recovered 93.13% of outcomes, versus 64.05% for canonical syntax and 63.47% for GF(16) parity. A structured checksum of successful transfers recovered **96.65%** at the same cost. It also won at 2 bits. The central claim of superiority over both classical baselines fails.

This is evidence that state-dependent equivalence matters. It does not establish that arbitrary outcome hashing is the best use of scarce bits. The winning checksum ranks initially occupied edges first, then sums ranks over successful transfers. For a small set of plausible successful moves this can keep alternatives distinct where a random hash collides. The checksum itself uses execution. The comparison therefore tests how to encode execution information.

## Decision from Stage B only

Effects are percentage points with simultaneous 95% intervals. LB and UB denote their lower and upper endpoints. All gates were required.

| Gate | Comparison | Requirement | Observed | Verdict |
| --- | --- | --- | --- | --- |
| B1.1 | Sparse 4, E−S | LB ≥ 5 | +29.078 [+27.016, +31.139] | PASS |
| B1.2 | Sparse 4, E−C and E−P | both LBs ≥ 2 | -3.520 [-4.362, -2.678] and +29.652 [+27.465, +31.839] | FAIL |
| B1.3 | Sparse minus Dense 4, E−S | LB ≥ 3 | +28.855 [+26.705, +31.006] | PASS |
| B1.4 | Trace 4, E−S | inside [−1, 1] | -0.020 [-0.057, +0.016] | PASS |
| B1.5 | Sparse 4, wrong state E−C | UB ≤ 0.5 | +3.520 [+2.678, +4.362] | FAIL |
| B1.6 | P, all regimes at 8 and 12 | exact program and outcome | 100.0000% at both rates | PASS |
| B1.7 | Sparse 2, E−S | LB > 0 | +17.496 [+16.016, +18.977] | PASS |

## A · Analytical check

For two equally likely classes, each with $k$ equiprobable programs, let $M=2^b$. With an independent uniform tag per class, only a collision can cause error. Collision probability $1/M$ and conditional error $1/2$ give $A_E=1-1/(2M)$. For syntax, occupancies in one bucket are independent $X,Y\sim\mathrm{Binomial}(k,1/M)$. MAP discards the smaller mass, giving $A_S=1-M\mathbb{E}[\min(X,Y)]/(2k)$. The code evaluates the exact rational expectation by both a double sum and a squared survival sum.

More generally, fix all other classes and one bucket. The maximum class mass is convex in the remaining class's bucket mass. For class total $w$, any partition into syntax groups gives mass in $[0,w]$ of mean $w/M$. The chord between 0 and $w$ upper bounds its expected maximum. A single class tag attains this bound. Replacing each class in turn proves weak dominance in expectation under independent uniform hashes and class-preserving syntax groups. This proof does not cover optimized checksums or the Trace canonicalizer.

| b | k | Outcome % | Syntax % | Gain pp |
| --- | --- | --- | --- | --- |
| 2 | 1 | 87.5000 | 87.5000 | 0.000000 |
| 2 | 2 | 87.5000 | 80.4688 | 7.031250 |
| 2 | 8 | 87.5000 | 66.8141 | 20.685882 |
| 4 | 1 | 96.8750 | 96.8750 | 0.000000 |
| 4 | 2 | 96.8750 | 94.1284 | 2.746582 |
| 4 | 8 | 96.8750 | 83.0018 | 13.873210 |
| 8 | 1 | 99.8047 | 99.8047 | 0.000000 |
| 8 | 2 | 99.8047 | 99.6109 | 0.193790 |
| 8 | 8 | 99.8047 | 98.4793 | 1.325366 |
| 12 | 1 | 99.9878 | 99.9878 | 0.000000 |
| 12 | 2 | 99.9878 | 99.9756 | 0.012201 |
| 12 | 8 | 99.9878 | 99.9025 | 0.085283 |

For each class with unconditional masses (0.498, 0.001, 0.001), all 4⁶ syntax tables give only **0.073828125 pp** gain at 2 bits. Counting programs alone ignores how little probability the alternatives carry.

GF(16) uses the polynomial x⁴+x+1 and distinct coefficients 1 through 8. Subtract the six known contributions by XOR. The two lost symbols have coefficient matrix with rows (1,1) and (aᵢ,aⱼ). The determinant aᵢ XOR aⱼ is nonzero. Explicit inversion recovered **7,168/7,168** for all 28 position pairs and 256 values per pair. Verification separately enumerated the syndrome images.

## B · Frozen ring experiment

Each of 1,024 calibration and 4,096 DEV sessions per regime has an independent uniform eight-nibble program and uniform unordered erasure pair. NumPy PCG64 uses seed lists [912027, split, regime], with split 1/2 for calibration/DEV and regime 1/2/3 for Sparse/Dense/Trace. Both endpoints share the initial counters. Sparse and Trace start with independent Bernoulli(0.25) counters. Dense starts with eight at each site. Move one unit clockwise if available, otherwise do nothing. Outcome includes final counters and success count. Trace appends the original sequence.

Every decoder executes all 256 completions, filters on the tag of the sampled truth, and counts survivors per outcome under a uniform prior. The truth scores 1/t when among t maximizing outcomes and zero otherwise. Wrong state is the tied MAP probability of a terminal vector different from the true vector. It includes missed changes. Equal terminal vectors imply equal successful edge counts because their difference would be a constant circulation and a nonzero circulation requires at least 16 moves. Consequently B1.5 mirrors the E−C accuracy deficit here. Trace can have a wrong program with the right state.

### Accuracy by session, in percent

| Regime | Tag | Total | E | S | P | C | S_raw | C winner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sparse | 2 | 34 | 81.0076 | 63.5111 | 63.5254 | 84.1337 | 63.5292 | C_active_rank |
| Sparse | 4 | 36 | 93.1269 | 64.0492 | 63.4748 | 96.6471 | 63.6204 | C_active_rank |
| Sparse | 8 | 40 | 99.4367 | 86.5617 | 100.0000 | 100.0000 | 81.5007 | C_parity_gf16 |
| Sparse | 12 | 44 | 99.9763 | 98.9110 | 100.0000 | 100.0000 | 98.2140 | C_parity_gf16 |
| Dense | 2 | 34 | 3.1422 | 3.1457 | 3.1395 | 3.1442 | 3.1853 | C_weighted_mod_2 |
| Dense | 4 | 36 | 12.5504 | 12.3280 | 12.1399 | 12.5767 | 8.5049 | C_canon_parity_0 |
| Dense | 8 | 40 | 78.8828 | 74.6150 | 100.0000 | 100.0000 | 63.8006 | C_parity_gf16 |
| Dense | 12 | 44 | 98.3139 | 98.1355 | 100.0000 | 100.0000 | 96.6723 | C_parity_gf16 |
| Trace | 2 | 34 | 1.5632 | 1.5631 | 1.5625 | 1.5625 | 1.5622 | C_parity_gf16 |
| Trace | 4 | 36 | 6.2380 | 6.2583 | 6.2500 | 6.2500 | 6.2469 | C_parity_gf16 |
| Trace | 8 | 40 | 63.0560 | 52.2654 | 100.0000 | 100.0000 | 63.5742 | C_parity_gf16 |
| Trace | 12 | 44 | 96.8469 | 72.4124 | 100.0000 | 100.0000 | 96.6873 | C_parity_gf16 |

### Paired differences in pp

| Regime | Tag | E−S | E−P | E−C | S−S_raw |
| --- | --- | --- | --- | --- | --- |
| Sparse | 2 | +17.496 [+16.016, +18.977] | +17.482 [+16.001, +18.964] | -3.126 [-4.398, -1.855] | -0.018 [-0.041, +0.005] |
| Sparse | 4 | +29.078 [+27.016, +31.139] | +29.652 [+27.465, +31.839] | -3.520 [-4.362, -2.678] | +0.429 [+0.179, +0.679] |
| Sparse | 8 | +12.875 [+12.159, +13.591] | -0.563 [-0.674, -0.453] | -0.563 [-0.674, -0.453] | +5.061 [+4.389, +5.733] |
| Sparse | 12 | +1.065 [+0.938, +1.192] | -0.024 [-0.043, -0.004] | -0.024 [-0.043, -0.004] | +0.697 [+0.514, +0.880] |
| Dense | 2 | -0.004 [-0.108, +0.101] | +0.003 [-0.020, +0.026] | -0.002 [-0.016, +0.012] | -0.040 [-0.173, +0.094] |
| Dense | 4 | +0.222 [-0.409, +0.854] | +0.410 [+0.296, +0.525] | -0.026 [-0.115, +0.062] | +3.823 [+3.138, +4.508] |
| Dense | 8 | +4.268 [+3.390, +5.146] | -21.117 [-21.566, -20.668] | -21.117 [-21.566, -20.668] | +10.814 [+9.905, +11.724] |
| Dense | 12 | +0.178 [-0.022, +0.378] | -1.686 [-1.818, -1.554] | -1.686 [-1.818, -1.554] | +1.463 [+1.240, +1.687] |
| Trace | 2 | +0.000 [-0.004, +0.004] | +0.001 [-0.002, +0.003] | +0.001 [-0.002, +0.003] | +0.001 [-0.003, +0.005] |
| Trace | 4 | -0.020 [-0.057, +0.016] | -0.012 [-0.034, +0.009] | -0.012 [-0.034, +0.009] | +0.011 [-0.026, +0.049] |
| Trace | 8 | +10.791 [+9.858, +11.724] | -36.944 [-37.348, -36.540] | -36.944 [-37.348, -36.540] | -11.309 [-12.229, -10.388] |
| Trace | 12 | +24.434 [+23.108, +25.761] | -3.153 [-3.320, -2.986] | -3.153 [-3.320, -2.986] | -24.275 [-25.595, -22.955] |

### Wrong terminal state, in percent

| Regime | Tag | E | S | P | C | S_raw |
| --- | --- | --- | --- | --- | --- | --- |
| Sparse | 2 | 18.9924 | 36.4889 | 36.4746 | 15.8663 | 36.4708 |
| Sparse | 4 | 6.8731 | 35.9508 | 36.5252 | 3.3529 | 36.3796 |
| Sparse | 8 | 0.5633 | 13.4383 | 0.0000 | 0.0000 | 18.4993 |
| Sparse | 12 | 0.0237 | 1.0890 | 0.0000 | 0.0000 | 1.7860 |
| Dense | 2 | 96.8578 | 96.8543 | 96.8605 | 96.8558 | 96.8147 |
| Dense | 4 | 87.4496 | 87.6720 | 87.8601 | 87.4233 | 91.4951 |
| Dense | 8 | 21.1172 | 25.3850 | 0.0000 | 0.0000 | 36.1994 |
| Dense | 12 | 1.6861 | 1.8645 | 0.0000 | 0.0000 | 3.3277 |
| Trace | 2 | 53.6198 | 53.2844 | 53.9570 | 53.9570 | 53.6258 |
| Trace | 4 | 51.1302 | 49.5567 | 52.5879 | 52.5879 | 51.0586 |
| Trace | 8 | 19.8719 | 15.2264 | 0.0000 | 0.0000 | 19.9422 |
| Trace | 12 | 1.6654 | 1.1581 | 0.0000 | 0.0000 | 1.7624 |

### Interpretation and simultaneous inference

Static canonicalization preserves the order of every pair with modular difference 0 or ±1. All other pairs access disjoint counters, so swapping adjacent independent instructions preserves state and successful transfers for every initial state. Repeatedly choosing the smallest available instruction in this dependency graph yields the lexicographically least linear extension. A randomized check passed 1,000/1,000 cases. Trace deliberately rewards exact order, so commutation can erase relevant information there, especially at high rates. In Dense every move succeeds, even eight requests on one edge. Consequently *all* permutations with the same histogram have identical terminal outcomes for these initial conditions. The static canonicalizer still uses only unconditional commutations.

E, S and S_raw use separate public simple tabulation domains over bytes of the full outcome, canonical sequence and raw sequence. SHA-256 of R9-P1/public-table/i for i = 0…15 supplies keys. SHAKE-256 expands domain and key into independent-position lookup tables. XOR the entries and take low b bits. This family gives pairwise uniform collisions under random tables, with possible higher-order dependencies. It differs from the fully independent idealization in A. The 16 realizations are averaged within session. P and C are deterministic and reused. No encoder takes hole positions as input.

The paired bootstrap resampled sessions with replacement independently within each regime 19,999 times using seed 912999. All rates, arms and metrics share each draw within regime. The 364 statistics comprise five means and ten pair differences for each of two metrics in twelve cells plus four Sparse minus Dense E−S contrasts. Divide each centered replicate by its bootstrap SD (ddof 1), take the maximum absolute value, then the 95th percentile. The multiplier was **3.436535**. Numerically constant statistics get zero width. Intervals condition on the frozen calibration choices and public tables. [Full family](results/stage_b_intervals.csv) · [Session shard index](results/stage_b_per_session.csv) · [Freeze record](results/stage_b_freeze.json)

### Bit and compute ledger

All arms use 32 payload bits, plus 2/4/8/12 tag bits, for **34/36/40/44** forward bits. Metadata and feedback are zero. The fixed slot erasures, initial state, rate, code and tables are public. No session-specific code selection. P transmits the low bits of s₀ at 2 bits, s₀ at 4, adds s₁ at 8 and s₂ at 12. Here sⱼ is the GF sum of symbol times coefficient to power j. All 3,145,728 DEV completions have unique syndromes within their frames at both high rates, checked via the shared low byte.

E and the active C encoders need one eight-step sender execution, S a dependency sort, P and raw syntax no execution. The vectorized simulator reuses the clean candidate's computation for the sender and shares one receiver pass across tags. Calibration and DEV respectively execute 786,432 and 3,145,728 candidate programs, plus separate validation. CPU wall seconds here were 3.74 for calibration, 17.33 for DEV, 2.37 for inference and 48.66 for BFCL. These timings cover batched research code, with no claim about deployment latency.

## C · BFCL external diagnostic

Only the isolated DEV manifest and JSONL were opened as benchmark inputs. The file matched the manifest SHA-256 and all 120 session IDs. The 120 rows have 115 configuration hashes. All 31 GorillaFileSystem subsequences replayed without invalid operations. Concatenating filesystem calls in turn order and requiring length ≥3 left 27 sessions from 27 clusters. Sessions 4, 8, 21 and 47 had fewer than three such calls. All 145 single and 379 double erasures were tested with 623,192 successful candidate executions.

The in-memory emulator loads all root entries, starts in the first top-level directory and includes the working directory in state. It treats sort as a read, echo as overwrite, successful mutations as a common acknowledgement, and directory listings as sorted. Its 19 operations have local tests. The isolated records contain calls and initial states, without reference tool outputs. Exact compatibility with the upstream implementation is unverified.

Canonical calls bind positional and keyword arguments in signature order and insert defaults. At each hole, the receiver tries surviving calls, listing/navigation/search/size commands, local file reads and line or word variants, file and directory edits, pairwise diffs, moves and copies to directories or visible fresh names. The second gap uses the simulated prefix. Invalid paths and operations are discarded. No erased text or target is added to the vocabulary. Novel strings, especially echo contents, can be absent. Empty tag matches score zero. All masks remain in the denominator.

One canonical call occupies a fixed 512-byte slot including a two-byte length. Forward cost is 4,096L+b bits, zero additional metadata and feedback. S and E use keyed BLAKE2b tables on canonical sequences and terminal state with final return respectively, with 16 public keys. P is the low b bits of a linear CRC-8 projection (polynomial 0x07, zero initialization) of the XOR of call slots. This is systematic parity for variable call contents, without the ring's two-symbol recovery guarantee. MAP uses a uniform working prior over valid repairs. The true program need not be supported to recover its outcome.

### Multiplicity and coverage

For N valid sequences in K outcome groups of sizes nᵢ, raw multiplicity is N/K. Effective multiplicity is exp(Σ nᵢ log(nᵢ)/N), the conditional program perplexity under that prior. Each frame is summarized before averaging masks within session, sessions within configuration and configurations equally. Coverage means a valid candidate matches the reference sequence or outcome. True multi means two or more distinct candidates match the actual outcome. Strict scores require identical returns at every step.

| Lost | N | K | N/K | Effective | Sequence % | Outcome % | True multi % | Strict N/K | Strict true multi % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 29.9243 | 10.1945 | 4.5788 | 10.6521 | 79.4665 | 87.4647 | 47.0370 | 1.4545 | 29.3342 |
| 2 | 1288.0543 | 88.3518 | 26.3967 | 207.6808 | 61.8048 | 75.5967 | 57.1840 | 2.2383 | 40.6614 |

### Outcome recovery on real traces

Accuracies are percentages. Paired differences in pp use separate exploratory 95% percentile intervals from 19,999 paired cluster draws with seed 912003. The strict sensitivity columns use every return.

| Lost | Tag | E | S | P | E−S | E−P | Strict E | Strict S | Strict P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 71.5199 | 67.5271 | 67.6031 | +3.993 [+2.155, +6.008] | +3.917 [+2.209, +5.793] | 48.3679 | 36.8148 | 36.5433 |
| 1 | 4 | 79.6082 | 70.8186 | 71.5056 | +8.790 [+5.352, +12.777] | +8.103 [+3.175, +13.474] | 66.8197 | 51.4878 | 49.7167 |
| 1 | 8 | 86.7325 | 77.7064 | 77.5485 | +9.026 [+4.113, +15.123] | +9.184 [+3.881, +15.529] | 84.6227 | 75.4107 | 75.0639 |
| 2 | 2 | 45.6527 | 39.5545 | 39.8635 | +6.098 [+4.173, +8.120] | +5.789 [+3.782, +7.911] | 17.5011 | 10.0790 | 11.0969 |
| 2 | 4 | 56.2221 | 41.5147 | 41.6685 | +14.707 [+10.557, +19.095] | +14.554 [+9.934, +19.358] | 28.6858 | 14.0264 | 12.8500 |
| 2 | 8 | 72.1258 | 48.2031 | 46.3839 | +23.923 [+17.194, +31.008] | +25.742 [+17.154, +35.235] | 55.9931 | 33.9833 | 31.7506 |

**Real traces admit multiple repairs in this sandbox.** Ignoring earlier reads strongly inflates multiplicity. Even with every return retained, more than one valid sequence matches the true trace in a substantial fraction of cases. These are generated alternatives around real calls. Their frequencies do not measure how often human users choose equivalent commands. Candidate coverage, the working prior, the return convention and the small number of configurations limit generalization. C was not tested on BFCL. No BFCL result enters the gates.

[Frame counts and scores](results/stage_c_frames.csv) · [Session means](results/stage_c_per_session.csv) · [Summary](results/stage_c_bfcl_summary.json)

## Appendix · Complete calibration pool

All 27 codes were evaluated at every width on 1,024 calibration sessions per regime. Highest mean wins, with first listed winning exact ties. The runner prints the unrounded table and saves the keys, codebook, encoder digest, calibration digest and winners before generating DEV. The same selection applies to every session in a cell. No C candidate uses a universal hash of the outcome.

The numbered candidate indices below start at zero. All scalar checksums take the low b bits. Let i range from 0 to 15, n be the number of successes, a the XOR of successful instruction IDs and q the low four bits of s₀.

* C_parity_gf16 is P. The four weighted modular sums use positional weights 1…8, (1,3,5,7,11,13,17,19), powers of 5 starting at 1, and (3,1,4,1,5,9,2,6).
* C_canon_parity takes the dot product of symbol counts with i, i²+3i+1, (i+1)³, 5ⁱ or floor((13i²+7i)/2).
* C_nsuccess_mod packs n, a, q in low-to-high nibble order. C_active_parity packs a, n, q. Its shift variant substitutes a XOR n for a.
* Active ranks are 1…16, occupied first, then empty, increasing by index within each group. C_active_rank sums successful ranks. The xor variant XORs ranks and packs n above five bits. The mask variant XORs one-hot rank bits and XORs n shifted left eight.
* C_direct_delta_pack takes a dot product of terminal minus initial counts with i, (i+1)², 5ⁱ, 3ⁱ, floor((11i²+3i)/2) or (i+1)³+i, adding (2j+1)n for variant j. C_active_sum sums weights i+1, 3ⁱ, (i+1)² or floor((13i²+7i)/2) over successful moves.
* C_direct_delta_frequent indexes the 2ᵇ−1 most frequent calibration deltas starting at 1 and sends zero otherwise. Training counts every equiprobable completion of every calibration frame equally. Tied frequencies use first occurrence. This in-sample dictionary may overfit calibration.

### Calibration accuracy in percent

#### Sparse

| Candidate | 2 | 4 | 8 | 12 | Selected bits |
| --- | --- | --- | --- | --- | --- |
| C_parity_gf16 | 63.8672 | 63.8672 | 100.0000 | 100.0000 | 8 12 |
| C_weighted_mod_0 | 63.7858 | 63.8184 | 70.9554 | 70.9554 | — |
| C_weighted_mod_1 | 63.8672 | 63.8672 | 86.0189 | 90.2669 | — |
| C_weighted_mod_2 | 63.8672 | 63.8672 | 78.1576 | 92.0247 | — |
| C_weighted_mod_3 | 63.9160 | 63.6963 | 70.7975 | 70.7975 | — |
| C_canon_parity_0 | 63.8672 | 63.8672 | 64.6826 | 64.6826 | — |
| C_canon_parity_1 | 63.8672 | 63.8672 | 80.9408 | 87.5895 | — |
| C_canon_parity_2 | 63.6475 | 65.7992 | 84.4889 | 95.3125 | — |
| C_canon_parity_3 | 63.8672 | 63.8672 | 73.0062 | 93.7500 | — |
| C_canon_parity_4 | 63.8672 | 63.8794 | 88.2975 | 95.9473 | — |
| C_nsuccess_mod | 78.1174 | 78.1743 | 99.0397 | 99.1699 | — |
| C_active_parity | 82.6416 | 95.6543 | 99.0397 | 99.1699 | — |
| C_active_parity_shift | 82.5521 | 94.5312 | 99.0397 | 99.1699 | — |
| C_active_rank | 84.7005 | 96.6634 | 98.4701 | 98.4701 | 2 4 |
| C_active_rank_xor | 84.0007 | 95.4102 | 99.4954 | 99.4954 | — |
| C_active_rank_mask | 78.2227 | 88.0371 | 95.0684 | 99.7070 | — |
| C_direct_delta_pack_0 | 73.3577 | 78.1743 | 79.9293 | 79.9293 | — |
| C_direct_delta_pack_1 | 72.8841 | 89.9577 | 99.0560 | 99.3978 | — |
| C_direct_delta_pack_2 | 78.1174 | 78.1743 | 99.0560 | 100.0000 | — |
| C_direct_delta_pack_3 | 78.1174 | 85.2600 | 99.6582 | 99.9023 | — |
| C_direct_delta_pack_4 | 82.4870 | 95.4427 | 99.5931 | 99.5931 | — |
| C_direct_delta_pack_5 | 81.3643 | 92.2559 | 99.0723 | 99.9512 | — |
| C_active_sum_0 | 81.4046 | 95.5892 | 98.8607 | 98.8607 | — |
| C_active_sum_1 | 80.1029 | 92.1265 | 99.8535 | 100.0000 | — |
| C_active_sum_2 | 73.4961 | 84.8551 | 97.5586 | 99.9023 | — |
| C_active_sum_3 | 81.8278 | 95.4997 | 97.9980 | 98.1934 | — |
| C_direct_delta_frequent | 67.3421 | 73.3301 | 87.2095 | 100.0000 | — |

#### Dense

| Candidate | 2 | 4 | 8 | 12 | Selected bits |
| --- | --- | --- | --- | --- | --- |
| C_parity_gf16 | 3.1169 | 12.0850 | 100.0000 | 100.0000 | 8 12 |
| C_weighted_mod_0 | 2.7123 | 6.2347 | 41.2989 | 41.2989 | — |
| C_weighted_mod_1 | 2.7004 | 8.7260 | 75.9098 | 82.8434 | — |
| C_weighted_mod_2 | 3.1189 | 9.8749 | 60.0179 | 84.3180 | 2 |
| C_weighted_mod_3 | 3.0023 | 6.9352 | 37.3247 | 37.3247 | — |
| C_canon_parity_0 | 3.1189 | 12.4756 | 23.4541 | 23.4541 | 4 |
| C_canon_parity_1 | 1.5575 | 6.2299 | 69.7103 | 84.3262 | — |
| C_canon_parity_2 | 3.0656 | 12.2986 | 74.7152 | 98.0957 | — |
| C_canon_parity_3 | 0.7780 | 3.1189 | 48.0062 | 94.2383 | — |
| C_canon_parity_4 | 3.1150 | 12.4570 | 86.5397 | 100.0000 | — |
| C_nsuccess_mod | 0.7780 | 0.7780 | 12.0850 | 12.0850 | — |
| C_active_parity | 3.1169 | 12.0850 | 12.0850 | 12.0850 | — |
| C_active_parity_shift | 3.1169 | 12.0850 | 12.0850 | 12.0850 | — |
| C_active_rank | 3.1189 | 12.4756 | 23.4541 | 23.4541 | — |
| C_active_rank_xor | 3.1169 | 12.0850 | 25.2197 | 25.2197 | — |
| C_active_rank_mask | 2.9039 | 8.1506 | 27.1048 | 62.2721 | — |
| C_direct_delta_pack_0 | 0.7780 | 0.7780 | 1.9466 | 1.9466 | — |
| C_direct_delta_pack_1 | 1.5594 | 6.2378 | 23.5640 | 34.9919 | — |
| C_direct_delta_pack_2 | 0.7780 | 0.7780 | 12.4355 | 85.0586 | — |
| C_direct_delta_pack_3 | 0.7780 | 2.3651 | 36.4974 | 94.2383 | — |
| C_direct_delta_pack_4 | 3.1189 | 12.4709 | 34.9919 | 34.9919 | — |
| C_direct_delta_pack_5 | 1.5575 | 6.2299 | 66.7725 | 85.9375 | — |
| C_active_sum_0 | 3.1189 | 12.4756 | 23.4541 | 23.4541 | — |
| C_active_sum_1 | 1.5594 | 4.7262 | 58.5124 | 97.0703 | — |
| C_active_sum_2 | 2.3651 | 7.0740 | 77.0508 | 89.4043 | — |
| C_active_sum_3 | 3.1150 | 12.4570 | 86.5397 | 100.0000 | — |
| C_direct_delta_frequent | 0.7781 | 0.8754 | 1.6569 | 11.8017 | — |

#### Trace

| Candidate | 2 | 4 | 8 | 12 | Selected bits |
| --- | --- | --- | --- | --- | --- |
| C_parity_gf16 | 1.5625 | 6.2500 | 100.0000 | 100.0000 | 2 4 8 12 |
| C_weighted_mod_0 | 1.3771 | 5.5084 | 41.3637 | 41.3637 | — |
| C_weighted_mod_1 | 1.5625 | 6.2500 | 74.9284 | 81.7155 | — |
| C_weighted_mod_2 | 1.5625 | 6.2500 | 58.9762 | 84.7412 | — |
| C_weighted_mod_3 | 1.4832 | 5.9326 | 36.4816 | 36.4816 | — |
| C_canon_parity_0 | 1.5625 | 6.2500 | 12.0630 | 12.0630 | — |
| C_canon_parity_1 | 0.7812 | 3.1250 | 35.9689 | 44.6452 | — |
| C_canon_parity_2 | 1.5233 | 5.9973 | 38.8810 | 52.2705 | — |
| C_canon_parity_3 | 0.3906 | 1.5625 | 25.3855 | 49.9268 | — |
| C_canon_parity_4 | 1.5625 | 6.2436 | 44.7266 | 53.1250 | — |
| C_nsuccess_mod | 1.4606 | 1.4774 | 4.4776 | 26.5909 | — |
| C_active_parity | 1.3279 | 3.3009 | 4.4776 | 26.5909 | — |
| C_active_parity_shift | 1.4134 | 3.5851 | 4.4776 | 26.5909 | — |
| C_active_rank | 1.4682 | 3.1860 | 4.2901 | 4.2901 | — |
| C_active_rank_xor | 1.3399 | 3.2811 | 4.5959 | 4.5959 | — |
| C_active_rank_mask | 1.1833 | 2.1077 | 3.1425 | 4.8294 | — |
| C_direct_delta_pack_0 | 0.7565 | 1.4774 | 1.7276 | 1.7276 | — |
| C_direct_delta_pack_1 | 0.7355 | 2.6487 | 4.7255 | 4.7622 | — |
| C_direct_delta_pack_2 | 1.4606 | 1.4774 | 4.7111 | 4.9510 | — |
| C_direct_delta_pack_3 | 1.4606 | 2.1161 | 4.9582 | 5.0649 | — |
| C_direct_delta_pack_4 | 1.5033 | 3.6054 | 4.8725 | 5.0156 | — |
| C_direct_delta_pack_5 | 1.5031 | 3.2381 | 4.8091 | 4.9506 | — |
| C_active_sum_0 | 1.2691 | 3.7179 | 4.6504 | 4.6504 | — |
| C_active_sum_1 | 1.3535 | 3.1030 | 4.9672 | 5.0649 | — |
| C_active_sum_2 | 1.0233 | 2.2080 | 4.5052 | 4.8124 | — |
| C_active_sum_3 | 1.2220 | 3.1181 | 4.5509 | 4.5572 | — |
| C_direct_delta_frequent | 0.5233 | 0.7458 | 2.0925 | 4.8927 | — |

## Reproduction and verification

Run `./run_all.sh` here with the specified frozen Python 3.10 CPU runtime. The driver fixes CUDA visibility to empty and CPU thread settings to eight, with local caches. Each entry imports the Python audit guard before numerical or data imports. [Guard log](results/holdout_guard_log.json) records zero denials. It covers audited Python events in these processes.

[Verification](results/verification.json) independently rebuilt all 364 intervals and seven decisions from 49,152 saved session-rate rows, checked bit counts, finite scores, source reproduction, calibration winners, canonical forms and MDS uniqueness, replayed nine full frames with a separate scalar decoder, and reaggregated all BFCL masks. Engineering checks passed. The experiment failed its joint criterion.
