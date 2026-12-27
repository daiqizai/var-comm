# EXP-4 | MultiWOZ 2.2 counterfactual census and atomic commit

**Development decision — KILL.** At 70% block survival, compact atomic commit with repetition scored **92.61%** entity-set F1. The sender-visible adaptive map scored **75.09%**. The paired advantage for atomic commit was **17.51 percentage points** (95% CI 16.90 to 18.21). Adaptive mapping beat forced splitting by 15.28 points, so omitting repetition would reverse the comparison.

Both interaction signs cleared the preregistered 10% threshold. Adaptive mapping failed the requirement to beat every practical comparator by at least 2 points. **1,708 of 1,714** whole transactions were below 128 bits. This is a development result for a specified erasure model and a synchronized prior state.

## Evaluation

The first 500 dialogue IDs in manifest order supply the dictionary and fitted policies. The second 500 supply 683 qualifying USER turns from 383 dialogues. The split follows the given order, which is not randomized. Scores are percentages averaged over turns and the three equiprobable pairing states. The final column gives the 95% paired interval for **adaptive minus the row method**, in percentage points.

| Method | F1 at .50 | F1 at .70 | F1 at .85 | Top-1 at .70 | Valid at .70 | Mixed at .70 | F1 difference CI at .70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Best-Fixed-Map | 55.20 | 71.83 | 85.43 | 61.31 | 83.69 | 30.04 | +2.90 to +3.65 |
| Independent-Diversity | 53.54 | 70.43 | 84.58 | 59.98 | 83.66 | 41.78 | +4.11 to +5.22 |
| Atomic-Commit (Forced Split) | 40.90 | 59.81 | 78.13 | 50.05 | 82.83 | 0 | +14.80 to +15.76 |
| Killer-Atomic-Commit (compact repetition when possible) | 79.95 | 92.61 | 98.05 | 78.76 | 84.67 | 0 | −18.21 to −16.90 |
| Adaptive-True-BlockMap | 59.09 | 75.09 | 87.41 | 64.10 | 83.75 | 9.69 | reference |
| Adaptive-Shuffled-BlockMap | 53.26 | 70.19 | 84.43 | 59.92 | 83.66 | 40.22 | +4.35 to +5.48 |
| Oracle-Delta-BlockMap | 59.83 | 75.71 | 87.78 | 64.53 | 83.75 | 15.19 | −0.78 to −0.46 |
| Oracle-Pair-Only | 59.83 | 75.71 | 87.78 | 64.53 | 83.75 | 19.34 | −0.78 to −0.46 |

- On the **581 nonempty targets**, compact atomic F1 was 93.04% versus 76.97% adaptive. The gap was 16.07 points (95% CI 15.46 to 16.69). Respective top-1 scores were 92.59% and 75.35%, and valid-match rates were 99.54% and 98.45%.
- For two changes, atomic and adaptive F1 were 92.80% and 76.21%. For three or more, they were 91.57% and 69.07%. Restricting to the 655 evaluation turns with one unit per change yielded 92.95% and 75.82%.
- **All six oversized transactions** occurred in evaluation. Adaptive scored 61.85% versus 58.71% for atomic on those six alone. This subgroup is too small for a reliable generalization. Repetition was available on 677 of 683 evaluation turns.
- In the separate per-domain analysis, 676 evaluation transactions yielded 92.64% atomic versus 75.00% adaptive, a 17.63-point gap (95% CI 17.02 to 18.32).

## Census and payloads

The primary `turn` view counts each qualifying USER turn once, including 66 with changes in multiple domains. Its target is the union of domain-tagged DB rows in the changed domains. A domain with many matches can dominate that measure. The separate `domain` view takes each domain with two or more changed constraints as its own transaction, including on simultaneous turns. The two views overlap and must never be pooled.

| Development view | Transactions | Pairs | Δ > .01 | Δ < −.01 | Neutral | Mean Δ | Median Δ | Bits median / P90 / max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole turn | 1,714 | 2,437 | 1,417 (58.15%) | 457 (18.75%) | 563 (23.10%) | .2295 | .0811 | 28 / 39 / 205 |
| Per domain | 1,696 | 2,309 | 1,356 (58.73%) | 447 (19.36%) | 506 (21.91%) | .2388 | .0811 | 28 / 35 / 186 |

Whole-turn Δ had P05 −.0839, P25 0, P75 .4180 and P95 1. Among non-neutral pairs, 75.61% were positive and 24.39% negative. Empty targets made all 247 of their pairs positive under the stipulated exact-state rule. Among the remaining 2,190 pairs, 53.42% were positive and 20.87% negative.

### Per-domain pairs by prior state

| Domain | Prior | Pairs | Positive % | Negative % | Neutral % | Mean Δ | Median Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| Attraction | Fresh | 142 | 61.97 | 27.46 | 10.56 | .3475 | .1446 |
| Attraction | Present | 13 | 46.15 | 53.85 | 0.00 | .0369 | −.1905 |
| Hotel | Fresh | 395 | 40.00 | 31.90 | 28.10 | .1711 | .0000 |
| Hotel | Present | 289 | 37.02 | 16.96 | 46.02 | .2160 | .0000 |
| Restaurant | Fresh | 316 | 89.56 | 8.23 | 2.22 | .3904 | .2071 |
| Restaurant | Present | 102 | 48.04 | 17.65 | 34.31 | .1932 | .0000 |
| Train | Fresh | 630 | 63.97 | 21.11 | 14.92 | .2017 | .1542 |
| Train | Present | 422 | 62.09 | 11.61 | 26.30 | .2402 | .1579 |

### State and utility

Each USER snapshot replaces the previous one, including turns with fewer than two changes. The schema in `run_exp4.py` includes query constraints in the four requested databases and excludes bookings and requests. Additions, replacements, explicit wildcards and removals are changes. A deletion has its own code. As a sensitivity check, requiring at least two changed fields to be present in the new state retained 1,688 whole turns. On the 671 such evaluation turns, F1 was 92.62% atomic and 75.13% adaptive. A prior means any query field previously present in the evaluated domain or domains.

Values are case-folded with normalized whitespace. Alternative annotations form an unordered set with OR semantics. Different slots use AND. `dontcare` imposes no filter. Time comparisons use inclusive departure lower bounds and arrival upper bounds after clock normalization. Unparseable time alternatives cannot match. There is no fuzzy entity linking. An unconstrained domain returns every row. Row identity is domain plus file row index, preserving distinct train services that reuse a train ID. Top-1 uses the first received row in schema then file order and checks membership in the target. Valid match requires at least one common row. Both indicators are zero for empty targets. Mixed means the reconstructed state differs from both the prior and the target.

Every counterfactual starts from the same correct previous state. Errors do not propagate to subsequent turns. Only received records modify that state. Domain projection and the target are used for scoring. Set F1 is twice intersection size divided by the sum of set sizes. If both sets are empty, only exact equality of the normalized states scores one.

For every unordered pair, U00 keeps both old values, U10 and U01 update just the indicated member, and U11 applies both. All other fields are fixed to their current target values. Δ = U11 − U10 − U01 + U00. For updates of three or more fields, the log also gives all four utilities with other fields kept old. This alternative yields 57.98% positive, 15.63% negative and 26.39% neutral over all whole-turn pairs. The summary includes exact zero counts, thresholded counts, quantiles, histograms and strata.

## Transmission and fitting choices

- The 128-bit preregistration threshold sets the physical block size. Each block contains two 64-bit units. Every method sends exactly 256 bits including padding. The channel erases complete blocks independently. No bit flips, feedback, dictionary distribution cost, or separate radio headers are modeled.
- Each changed domain contributes a 3-bit ID, full schema bitmap, one fixed-width index per changed field, 4-bit version and 8-bit CRC (polynomial 0x07, zero initialization, MSB first). Multiple records concatenate. Width is the ceiling of log2 of vocabulary size including delete, wildcard and escape. The shared dictionary contains DB values, all minute times and fit USER tuples. A literal escape pays for a five-bit alphabet with byte escapes, alternative separators, optional singleton references and an end marker. The measured lengths include these costs on 29 whole turns. No evaluation vocabulary is fitted.
- Forced split stripes alternating bits across blocks with a reserved three-bit split marker per block. Both blocks are required. The compact policy instead repeats any complete transaction of at most 128 bits, committing on either success. Otherwise it uses forced split. Commit probabilities at .70 are .91 and .49 respectively. F1 also credits retained prior results.
- Mapping methods use self-describing records with the same codec. Each 64-bit unit has two bits for its logical index and two for the first fragment index. Incomplete records are rejected. Short frames use zero padding. Long literals may fragment. If four units would overflow, records are merged by greatest unit saving then smallest encoded length, with stable ties. This covers all five-change turns. All 16 received unit subsets are checked against their intended updates for every sample.
- The three partitions are 12|34, 13|24 and 14|23. Fixed fitting enumerates all 24 physical permutations on fit. Each sees the same three partitions under uniform weighting, so all tie and identity wins. Diversity minimizes same-domain co-location. The adaptive predictor uses the mean fit Δ for domain set, slot pair and prior flag, backing off to pair, domains with prior, domains, then global. Single-domain samples use the per-domain fit and simultaneous samples the turn fit. Predicted sign accuracy was 80.30% on 736 non-neutral evaluation pairs.
- With packet layout fixed, the adaptive mapper first preserves intact records, then maximizes summed predicted Δ for co-located pairs, breaking ties toward balance. Predictions precede evaluation DB scoring. Shuffling averages the two incorrect observations for each true partition and uses the same routing rule. The pair-only oracle substitutes measured Δ. The exact oracle maximizes summed single-block F1 across all three feasible partitions using the full counterfactual table. Its bound applies to the given packetization. Higher-order interactions can invalidate a general pair-only bound.
- All four erasure outcomes are integrated exactly for each pairing and survival probability. The paired percentile bootstrap draws 2,000 dialogue samples with replacement from the full relevant manifest split, including zero-event dialogues. Cluster sums and counts preserve turn or pair weighting. The same draws serve every method. Intervals condition on the fitted policies. Seeds are 410022 for the census and 410023 for evaluation.

## Reproduction and audit

Use the frozen Python 3.10 environment with NumPy 2.2.6. Set the shell variables below to the Python executable, development manifest, MultiWOZ root and designated raw directory. Run from this directory.

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$PYTHON" -m unittest -v test_exp4
"$PYTHON" run_exp4.py --manifest "$MANIFEST" --multiwoz_root "$MULTIWOZ_ROOT" \
  --out_dir "$OUT_DIR" --summary_out dev_summary.json
```

[dev_summary.json](dev_summary.json) includes the input and code hashes, vocabulary sizes, fit diagnostics, paired intervals, separate views and log digest. The manifest must specify EXP-4, dev_explore and dev. The loader accepts the supplied flat dev directory or the nested data/MultiWOZ_2.2/dev layout.

The raw `$OUT_DIR/dev_per_sample.jsonl` contains 1,762 records shared between the views where applicable. Filter by membership in `scopes`. A bit in a state mask refers to the corresponding zero-based position in `keys`. Evaluation arrays use probability, method, pairing, metric order as recorded in the summary. Each plan gives the observed state and realized unit partition, with −1 for inapplicable entries. Each prediction gives the fitted mean, training count and backoff level.

All eight unit tests passed. The run replayed payload lengths, set scores from logged counts, paired utilities, channel averages and bootstrap summaries with maximum absolute discrepancy **2.22 × 10⁻¹⁶** (required below 10⁻¹²). A separate direct row scan agreed with the indexed executor on F1, top-1 and valid match for all 8,692 logged counterfactual states.
