# R12-AUDIT — Independent audit verdict

**Overall FAIL — 2/7 gates pass. Confirmation remains strictly sealed.**

I independently reproduced the registered statistics, reran the DEV120 evaluation and calibration workers, verified the pinned backend replays, and checked the packet construction and erasure recovery.

The reported numerical results are correct. The most important additional finding is that **execution-equivalent pruning can introduce intermediate API errors while preserving the exact canonical terminal outcome**. This materially limits the scientific claim.

All audit computations used the specified frozen Python interpreter, CPU only, in memory. No repository files or temporary files were written.

## 1. Holdout integrity

**PASS for the audited execution. Recorded confirmation status remains `0/16`.**

| Check | Result |
|---|---:|
| Registered locked populations | 16 |
| Registered IDs rejected by the guard in memory | 16/16 |
| Experiment files inspected, including hidden cache | 103 |
| CSV files inspected | 28 |
| Explicit locked dataset IDs or locked BFCL filename found | 0 |
| Holdout opens during this audit | 0 |

The guard in [run_r12_c1.py, lines 6–14](experiments/R12-C1_bfcl_execution_coding/run_r12_c1.py#L6) is installed before dataset I/O. Its seven substring checks cover all 16 registered identifiers in `DATASETS.csv`.

The DEV120 JSONL SHA-256 matches the R9 manifest. All pinned backend source files and the license passed their registered hash checks against commit `c15b2a151662cac9839c96d7dfb1493b5329c975`.

**Qualification.** The guard is a case-sensitive path filter. It does not constitute a system-wide access ledger, and cannot establish historical access by unrelated processes. The prior `0/16` status is supported by the project ledger, the inspected implementation and artifacts, and this audit's zero-access execution.

**`BFCL-V3-MT-BASE-CONFIRM80` remains STRICTLY SEALED.**

## 2. Independent raw-CSV recomputation

### Exact numerical agreement

I independently aggregated session scores into the 115 initial-configuration clusters, weighting clusters equally. I also replayed the 120 evaluation and 120 calibration jobs to check the selected fold policies, whose calibration scores are absent from the exported CSVs.

| Audited quantity | Coverage | `max_abs_diff` |
|---|---:|---:|
| Primary cluster scores | 5,520 values | `0.0` |
| Rate-sweep means | 672 rows | `0.0` |
| Length ≥3 means | 672 rows | `0.0` |
| Rate-sweep simultaneous CIs | 1,344 means | `0.0` |
| Mask and success totals | All rate rows | `0.0` |
| Source bytes, wire bytes, overflow and protected-bit accounting | All rate rows | `0.0` |
| Superiority contrast estimates | 406 | `0.0` |
| Marginal bootstrap SEs | 406 | `0.0` |
| Simultaneous critical values | 406 | `0.0` |
| Simultaneous lower and upper bounds | 812 endpoints | `0.0` |
| Stale-state affine means and contrasts | All registered settings | `0.0` |
| Finite crossing values | All bootstrap draws | `0.0` |
| API ablation means, gains and CI endpoints | All subsets | `0.0` |

All evaluation scores and cross-fitted choices matched during the independent worker rerun.

### Bootstrap verification

Using NumPy 2.2.6, seed `121201`, and exactly 19,999 paired multinomial cluster draws, I obtained:

| Quantity | Independent result |
|---|---:|
| Superiority family size | 406 |
| Simultaneous max-\(\lvert t\rvert\) critical value | `3.5423822735669113` |
| Descriptive rate family size | 1,344 |
| Descriptive critical value | `3.5507086139198676` |
| First adverse crossing \(\delta^*\) | `0.25000` |
| Immediate adverse crossing draws | 10,336 |
| No-crossing draws | 855 |
| Crossing 95% percentile interval | `[0, +∞]` |

The 855 no-crossing draws were retained correctly.

The crossing estimate requires particular caution. **51.68% of bootstrap draws already have nonpositive advantage at zero mismatch.** The point estimate of 25% therefore provides weak evidence of synchronization robustness.

### Stale-state curves

All values below are percentage-point advantages over the strongest registered classical comparator.

| Mismatch probability | Advantage | Simultaneous 95% CI |
|---:|---:|---:|
| 0% | +0.870 | [−4.454, +3.952] |
| 1% | +0.835 | [−4.455, +3.920] |
| 2% | +0.800 | [−4.456, +3.889] |
| 5% | +0.696 | [−4.465, +3.802] |
| 10% | +0.522 | [−4.498, +3.681] |
| 20% | +0.174 | [−4.639, +3.518] |
| 50% | −0.870 | [−5.745, +3.510] |
| 100% | −2.609 | [−9.472, +4.255] |

Both selected policies chose **zero synchronization bits in every fold**. The experiment demonstrates the behavior of this particular deterministic mismatch distribution and frozen policy. It establishes no general synchronization guarantee.

## 3. GF(256), budget integrity and leakage

**PASS.**

I independently constructed GF(256) multiplication using polynomial reduction, regenerated the systematic and parity shards, checked their framing against the runner, and exercised every feasible protected block under all supported erasure masks.

| Verification | Result |
|---|---:|
| Feasible protected block/mask checks | 64,152/64,152 |
| Funded packet-length checks, including sync options | 168,048 |
| Budget violations | 0 |
| R9 FS saturation, B0 | 524/524 |
| R9 FS saturation, B1 | 524/524 |
| Full DEV \(L\ge3\) saturation, B0 | 2,625/2,625 |
| Full DEV \(L\ge3\) saturation, B1 | 2,625/2,625 |

The R9 control comprises 145 single and 379 double erasures. The full eligible control comprises 696 single and 1,929 double erasures across 117 sessions.

The three two-call sessions remain in the overall evaluation. Their double erasures destroy every packet, yielding the correctly reported full-population ceiling of 97.971%.

### Header and receiver accounting

The implementation correctly charges:

- B0's mode and two-byte length.
- GF's one-byte shard-count and padding header.
- Fragment mode, call index and offset.
- H's selector.
- Synchronization bytes in every packet.
- One protected 4- or 8-bit trailer per realization.

The receiver obtains surviving packet bytes, ordered holes, the protected trailer, its local state and public coding information. I found no erasure-mask leakage into pruning, hidden target outcomes in receiver search, or uncharged sender-side repair lists.

The sender does consume the DEV `ground_truth` field. This is the source program being transmitted under the registered complete-block channel. The implementation derives its pruning target through local execution of that program before erasure enumeration.

## 4. `C_exec` pruning forensics

### Exact fidelity

| Measurement | Result |
|---|---:|
| Original calls | 702 |
| Removed calls | 308 |
| Remaining active calls | 394 |
| Sessions with at least one removal | 116/120 |
| Exact canonical terminal state and final return | 120/120 |
| Independent cold replay agreement | 120/120 |
| Strict-regime pruning | Disabled |

I independently repeated the reverse-order deletion procedure, retained the original call indices, replayed the resulting programs and verified the decoded source programs against the full canonical targets.

All 308 removals are sound under the registered final-observable definition.

### Why 308 calls were removable

I compared canonical state immediately before and after each removed call in its original execution context.

| Removal category | Calls | Share |
|---|---:|---:|
| No immediate canonical state change | 286 | 92.86% |
| `touch` superseded by a subsequent `echo` | 14 | 4.55% |
| `book_flight` subsequently canceled | 7 | 2.27% |
| `lockDoors` subsequently reversed | 1 | 0.32% |
| **Total** | **308** | **100%** |

The 286 state-neutral calls include inspections, calculations, redundant updates and authentication calls that leave the represented state unchanged.

Of the 308 deletions, 277 occurred before the final conversational turn. The remaining 31 were nonterminal calls within the final turn.

#### Breakdown by API

| API | Removed | Original calls |
|---|---:|---:|
| TradingBot | 75 | 127 |
| GorillaFileSystem | 74 | 153 |
| VehicleControlAPI | 74 | 195 |
| TravelAPI | 70 | 118 |
| TwitterAPI | 5 | 44 |
| TicketAPI | 4 | 19 |
| MessageAPI | 3 | 37 |
| MathAPI | 3 | 9 |
| **Total** | **308** | **702** |

#### Frequently removed operations

| Operation | Removed |
|---|---:|
| `get_stock_info` | 24 |
| `get_flight_cost` | 24 |
| `get_zipcode_based_on_city` | 20 |
| `get_order_details` | 15 |
| `touch` | 14 |
| `check_tire_pressure` | 14 |
| `wc` | 10 |
| `estimate_distance` | 10 |
| `grep`, `diff`, `retrieve_invoice`, `find_nearest_tire_shop` | 9 each |
| `ls` | 7 |
| `book_flight` | 7 |
| `view_messages_sent` | 2 |
| `cd` | 0 |

### Important newly verified caveat

**Seven pruned programs introduce a previously absent `Booking not found` intermediate error.**

These are sessions `170`, `176`, `180`, `184`, `193`, `195` and `196`.

The original program creates a booking and subsequently cancels it. Reverse-order pruning removes the booking while retaining the cancellation. The backend returns an error for the cancellation, and subsequent operations still produce the required terminal snapshot and final return.

I also verified that private PRNG states differ after pruning in eight sessions, comprising seven TravelAPI cases and one VehicleControlAPI case.

These differences are permissible under the registered canonicalization, which excludes private PRNG machinery and intermediate returns. They invalidate stronger interpretations involving:

- Identical intermediate behavior.
- Identical external actions.
- Identical future random streams.
- General-purpose safe program optimization.

The strict all-return experiment confirms this limitation. B5, E and `C_exec` all obtain **87.536%** under primary double loss when pruning is disabled.

The Round 12 summary should explicitly disclose these findings.

## 5. Why Delta-State performed poorly

### Filesystem versus non-filesystem breakdown

The following are actual encoded source bytes before GF expansion.

| Population | Sessions | B5 bytes | D bytes | D/B5 | D shorter / tie / longer |
|---|---:|---:|---:|---:|---:|
| GorillaFileSystem | 31 | 1,803 | 2,728 | 1.51× | 3 / 2 / 26 |
| Non-FS | 89 | 5,200 | 12,819 | 2.47× | 8 / 0 / 81 |
| **All DEV** | **120** | **7,003** | **15,547** | **2.22×** | **11 / 2 / 107** |

| Population | B5 median | D median | B5 recovery | D recovery |
|---|---:|---:|---:|---:|
| FS | 53 B | 74 B | 87.10% | 70.97% |
| Non-FS | 49 B | 158 B | 87.70% | 43.85% |
| All DEV | 50 B | 134.5 B | 87.54% | 51.16% |

Non-FS sessions contribute **7,619 of the 8,544 excess bytes**, approximately 89.2% of D's aggregate disadvantage.

### Non-FS API breakdown

These three main API groups partition the 89 non-FS sessions. Their sessions can also invoke secondary APIs.

| Main API | Sessions | B5 bytes | D bytes | D median | D overflows at 32 B |
|---|---:|---:|---:|---:|---:|
| TradingBot | 29 | 1,439 | 3,336 | 90 B | 10 |
| TravelAPI | 29 | 2,234 | 4,273 | 158 B | 16 |
| VehicleControlAPI | 31 | 1,527 | 5,210 | 176 B | 12 |

VehicleControlAPI is the largest contributor to the excess.

I verified substantial genuine state changes:

- TradingBot changes orders in 19 sessions and order counters in 15.
- TravelAPI changes credit-card records in 18 sessions and booking records in 14.
- VehicleControlAPI changes engine state, brake status and brake force in 27 sessions each, alongside door state, fuel and navigation changes.

The vehicle sessions alone require 274 patch operations.

### Serialization integrity and avoidable overhead

I found **no reconstruction bug in the retained D implementation**. Every independently decoded final-state patch reproduced the canonical state and required return.

The implementation does have measurable overhead.

| Diagnostic | Source bytes |
|---|---:|
| Actual D | 15,547 |
| Same patch with final return replaced by null | 12,730 |
| Same final return with empty patch | 6,342 |
| Actual strict all-return D | 25,192 |

The component diagnostics are separate encodings and are non-additive because compression operates jointly.

A supplementary in-memory raw-DEFLATE diagnostic retaining the same patch representation reduced D to 14,486 bytes, saving 1,061 bytes. This establishes some avoidable serialization overhead. The remaining size disadvantage is substantial.

D's generic operation records, field names, inserted objects and numeric representations are comparatively expensive against B5's typed opcodes, argument bitmaps, lexical references and explicit initial-state symbol indices.

### Reconciliation with R12-REV's 23/27 result

The exploratory comparison and the retained experiment use different syntax codecs, state representations and backend implementations. I repeated the filesystem-only projection using the retained R12-C1 codecs.

| 27-cluster comparison | Syntax bytes | Delta bytes | D shorter / tie / longer |
|---|---:|---:|---:|
| R12-REV shared-dictionary protected representation | 3,609 | 2,675 | 23 / 1 / 3 |
| R12-C1 filesystem-only source bytes | 1,177 | 1,843 | 1 / 1 / 25 |
| R12-C1 filesystem-only two-parity wire bytes | 2,239 | 3,434 | 1 / 1 / 25 |

The current syntax encoder is considerably stronger. Even on the same 145-call filesystem projection, the ranking reverses.

**Audit conclusion:** D's weak result is explained by genuine patch payloads, stronger syntax compression, and implementation-dependent serialization overhead. It does not establish that Delta-State is intrinsically inferior.

## 6. Why E tied B5 on the primary channel

### Primary 32 B double-erasure forensics

I traced the receiver path across all 1,932 double-erasure masks.

| Outcome | B5 | E | C_exec |
|---|---:|---:|---:|
| Complete GF recovery | 1,866 | 1,866 | 1,872 |
| Overflow failure | 22 | 22 | 12 |
| Complete packet wipeout | 3 | 3 | 3 |
| Failure without repair search | 24 | 24 | 33 |
| Repair search with no correct outcome in candidate bank | 17 | 17 | 12 |
| Successful repair beyond complete GF recovery | 0 | 0 | 0 |

B5 and E use identical source packets at this operating point. Every successful mask is already completely recoverable through GF coding. On the remaining repairable frames, the candidate bank contains no correct execution outcome.

Consequently, the random execution hash has no opportunity to improve the primary result.

### Separate 49-session single-loss diagnostic

| Decoder | Untagged prior | Bounded 256 | Exhaustive vocabulary |
|---|---:|---:|---:|
| B5 syntax CRC | 43.158% | 36.812% | 39.874% |
| E random outcome hash | 43.158% | 59.640% | 60.305% |
| C_exec structured tag | 43.158% | 52.705% | 52.705% |

I reproduced the 49 sessions, 46 clusters and 277 single-loss frames.

In this diagnostic, each packet independently carries one typed call. Losing a packet creates a genuine missing-call repair problem. Within the bounded vocabulary:

- A correct execution outcome is available at a cluster-weighted rate of **61.389%**.
- An exact original syntax candidate is available at only **25.422%**.
- E recovers **59.640%**, close to the available outcome-support ceiling.

An execution tag can accept a semantically equivalent candidate even when the exact original call is absent.

The reported **+16.481 pp** gain is E relative to the untagged prior. E exceeds bounded B5 by **22.827 pp** on this diagnostic.

This diagnostic establishes a mechanism under a different packetization and loss regime. It cannot establish primary-channel random-hash superiority.

## 7. Rate-frontier verification

Final-return recovery under two erasures and an 8-bit trailer follows the published results.

| B/pkt | B5 | D | H | E | C_exec | C_exec − E |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 49.275% | 13.043% | 53.623% | 49.420% | **67.536%** | +18.116 pp |
| 24 | 73.768% | 31.739% | 75.362% | 74.058% | **81.449%** | +7.391 pp |
| **32** | **87.536%** | **51.159%** | **87.536%** | **87.536%** | **89.275%** | **+1.739 pp** |
| 48 | 92.754% | 73.623% | 92.754% | 92.754% | 95.362% | +2.609 pp |
| 64 | 95.362% | 84.058% | 95.362% | 95.362% | 95.362% | 0 |
| 128 | 97.971% | 97.101% | 97.971% | 97.971% | 97.971% | 0 |
| 512 | 97.971% | 97.971% | 97.971% | 97.971% | 97.971% | 0 |

### The two decisive primary sessions

| Session | Calls → active | B5 / E | C_exec | Explanation |
|---|---:|---:|---:|---|
| `multi_turn_base_150` | 3 → 1 | 44 B | 14 B | Removes flight-cost and exchange-rate queries |
| `multi_turn_base_163` | 3 → 2 | 37 B | 31 B | Removes the flight-cost query |

Both invoke TravelAPI.

For three packets and two erasures, the one-byte GF header leaves exactly 31 source bytes. Both pruned programs cross that threshold.

H recovers session 163 through its 22-byte patch plus selector. H loses session 22 because its selector converts a 124-byte syntax representation into 125 bytes, exceeding the four-shard capacity of 124 bytes.

This explains why H and B5 tie in aggregate while succeeding on different sessions.

At 16 B, the large advantage deserves disclosure as an exploratory observation. It is outside the registered hierarchy contrast family. The 24 B hierarchy interval is **[−1.187, +15.970] pp**, and the 48 B interval is **[−2.701, +7.919] pp**. Neither establishes a positive simultaneous lower bound.

## 8. Independent API robustness verification

`C_exec` minus the strongest classical comparator, in percentage points.

| Omitted API | Remaining sessions / clusters | Gain | Simultaneous 95% CI |
|---|---:|---:|---:|
| GorillaFileSystem | 89 / 84 | +1.190 | [−3.532, +5.414] |
| VehicleControlAPI | 89 / 87 | +2.299 | [−3.436, +7.966] |
| TradingBot | 91 / 88 | +2.273 | [−3.415, +7.886] |
| TravelAPI | 91 / 86 | **0.000** | [−2.902, 0.000] |
| TwitterAPI | 99 / 94 | +1.064 | [−3.147, +4.832] |
| MessageAPI | 103 / 98 | +2.041 | [−3.074, +7.083] |
| TicketAPI | 107 / 102 | +1.961 | [−2.950, +6.798] |
| MathAPI | 112 / 107 | +1.869 | [−2.813, +6.482] |

The non-FS contrast is identical to the GorillaFileSystem omission.

No omission has a positive simultaneous lower bound. Removing TravelAPI eliminates the primary advantage completely.

## 9. Final gate certification

| Gate | Verdict | Independent determination |
|---|---|---|
| **C1-G1** | **PASS** | 120 sessions, 702 calls, eight APIs, exact independent canonical cold replays |
| **C1-G2** | **PASS** | Zero budget violations, 64,152 GF checks, both saturation controls reproduced |
| **C1-G3** | **FAIL** | Double-loss E +8.696 pp with LB −0.555. C_exec +10.435 with LB +0.433. Both single-loss lower bounds are negative |
| **C1-G4** | **FAIL** | C_exec − E +1.739 pp [−2.582, +6.060], below the +2 pp threshold |
| **C1-G5** | **FAIL** | C_exec − D +38.116 pp [22.339, 53.893]. C_exec − H +1.739 pp [−2.556, +6.034] |
| **C1-G6** | **FAIL** | At 5% mismatch +0.696 pp [−4.465, +3.802]. Crossing lower bound zero |
| **C1-G7** | **FAIL** | Candidate cap satisfied and 100% C_exec diagnostic gain retained. Non-FS LB negative and TravelAPI omission gain zero |

**Final certification: 2 PASS, 5 FAIL.**

The implementation's gate summary agrees with the independently evaluated registered criteria.

## 10. Mandatory disclosures for the Round 12 summary and 3rd Advisor Report

I recommend including all of the following.

1. **The registered superiority claim failed.** The primary advantage is 1.739 percentage points over both E and H, with simultaneous intervals spanning zero.
2. **The operating-point dependence is substantial.** The largest exploratory advantage occurs at 16 B. The primary margin contracts sharply at 32 B and disappears at 64 B.
3. **Pruning accounts for the primary improvement.** All successful primary double-loss masks for B5, E and C_exec were already fully GF-decodable.
4. **The primary gain depends entirely on two TravelAPI sessions.** Leave-TravelAPI-out advantage is exactly zero.
5. **Canonical terminal equivalence has limited scope.** Seven pruned traces introduce intermediate cancellation errors, and eight change private PRNG state.
6. **Strict all-return evaluation eliminates the primary C_exec advantage.** Action replay and external side effects require separate validation.
7. **The earlier Delta-State finding is codec-dependent.** The stronger current syntax representation reverses the ranking even on the filesystem-only projection. D also incurs measurable serialization overhead.
8. **The random-hash diagnostic uses a separate channel.** Its +16.481 pp gain is relative to the untagged prior on 49 selected sessions.
9. **The compute reference is vocabulary-bounded.** Exhaustive enumeration covers at most 320 proposed calls on a single-hole diagnostic. Operational search is capped at 256. This does not establish exhaustive recovery over arbitrary programs or double erasures.
10. **The crossing estimate is highly uncertain.** More than half of bootstrap draws have an immediate adverse crossing. All selected synchronization widths were zero.
11. **The statistical intervals condition on frozen fitted policies.** They do not incorporate fresh policy-selection uncertainty. The 32 B operating point was chosen following exploratory filesystem results.
12. **API coverage remains uneven.** MathAPI contributes only eight invoking clusters and nine calls. Non-FS comprises 89 sessions in 84 clusters.
13. **The result concerns offline complete-block coding.** Interactive availability, real external actions and future-state equivalence remain unverified.

---

## Final confirmation ruling

**`R12-C1`: FAIL — retain as a verified negative DEV result with an exploratory rate-dependent pruning advantage.**

**`BFCL-V3-MT-BASE-CONFIRM80`: STRICTLY SEALED.**

**Authorized confirmation opens remain `0/16`.**

No confirmation evaluation, GPU work, repository edits, commits or pushes were performed. The independent audit is delivered here in accordance with the read-only mandate.