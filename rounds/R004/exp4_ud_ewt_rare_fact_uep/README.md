# R004-EXP4 · Cand-R4-4 · UD-English-EWT

**The joint Stage A gate failed on dev.** In 847 balanced trials, the context model favored the common alternative by 87.78 percentage points. The unigram gap was even larger at 93.47 points. The paired contextual excess was **−5.69 pp** (95% CI −8.85 to −2.96), below the required +3 pp and outside the ±2 pp equivalence zone. Both NUM and PROPN had positive directional gaps. The data support a strong frequency preference but give no evidence for the proposed additional contextual amplification.

**At both low budgets, regex-only T3 had higher pooled error elimination than T5 in all four primary channels.** Four of the eight paired T5−T3 intervals excluded zero. T5 exceeded equal RS in point estimates in all eight comparisons, with five intervals excluding zero. These contrasts are descriptive, without multiplicity adjustment. The calibration-selected sender remained fixed. No holdout data were accessed.

## Stage A · balanced forced erasure

Each eligible rare or common occurrence supplies its own observed context. The counterpart is a uniform draw from sorted same-category opposite-frequency types observed by the offline evaluator, with fixed seed 20261228. Both true states use the same context, alternatives and fully erased slot, with likelihood one and exponent one. There is no length signal. This is a counterfactual two-choice task with a known candidate set. Its estimates do not measure the frequency of spontaneous substitutions in the packet decoder.

| Stratum | Pairs | Contributing docs | Uniform | Unigram | Context | Shuffled | Context minus unigram |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pooled posterior | 847 | 153 | 0 | 93.47 | 87.78 | 92.19 | −5.69 |
| NUM | 205 | 90 | 0 | 95.59 | 94.13 | 95.58 | −1.46 |
| PROPN | 642 | 116 | 0 | 92.79 | 85.75 | 91.10 | −7.04 |
| Pooled MAP | 847 | 153 | 0 | 100 | 92.92 | 97.64 | −7.08 |

Values are directional differences in percentage points. The context posterior gave 93.89% rare-to-common and 6.11% common-to-rare. Its pooled gap CI was 84.49 to 90.57 pp. The MAP contextual excess CI was −10.16 to −4.33 pp. The primary posterior statistic integrates both choices exactly. MAP ties average both deterministic orderings. Shuffling uses a bijection of all windows with no same-sentence matches. Pair selection and permutation remain fixed during resampling.

**NEG had zero rare in-vocabulary and zero OOV occurrences.** The rare/common NEG estimate is undefined. The separate polarity diagnostic compares each of 275 observed NEG contexts to a common affirmative alternative from the auxiliary, determiner and polarity lexicon. The contextual posterior flipped negative to affirmative 16.79% of the time and affirmative to negative 83.21% (gap −66.42 pp). These contexts originate from negatives, so this diagnostic cannot establish a population-wide polarity effect. OOV comparisons are also separate from the pooled gate.

## Stage B · transmitted text

The stream contained 125,391 UTF-8 bytes from 318 documents. Every sentence ends with a billed newline. All 2,090 source packets, including the final nine padding bytes, cost 133,760 bytes. There were 20 full blocks and one 10-packet tail. A block of k packets gets floor(k × budget / 100) check packets. The tail gets none.

| Budget | Full-block checks | Full-block overhead | Extra bytes across dev | Total wire bytes | Actual overhead |
|---|---:|---:|---:|---:|---:|
| 0% | 0 | 0 | 0 | 133,760 | 0 |
| 1% | 1 | 0.9615% | 1,280 | 135,040 | 0.9569% |
| 2% | 2 | 1.9231% | 2,560 | 136,320 | 1.9139% |
| 5% | 5 | 4.8077% | 6,400 | 140,160 | 4.7847% |

| Offline target | Tokens | UTF-8 bytes | Source packets touched | Packet share |
|---|---:|---:|---:|---:|
| NUM | 383 | 1,474 | 291 | 13.92% |
| PROPN | 1,867 | 13,058 | 1,023 | 48.95% |
| NEG | 275 | 833 | 245 | 11.72% |
| All category targets | 2,525 | 15,365 | 1,296 | 62.01% |
| Rare IV, counts 1–2 | 280 | 1,573 | 253 | 12.11% |
| OOV | 827 | 7,396 | 613 | 29.33% |
| Counts 0–2 | 1,107 | 8,969 | 747 | 35.74% |

### Primary channels

T0 is unprotected. The table gives its absolute pooled FER and the percentage of its errors eliminated by each arm, Q = 100 × (1 − FER / FER₀). The final column is a paired difference in Q, in percentage points. All 2,525 category occurrences enter the pooled FER denominator in each of eight draws. The rare-IV and OOV results are separately available for every arm.

| Loss | Budget | T0 FER % | T1 equal | T3 regex | T5 joint | T6 compact | T8 calibrated | T5−T1 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| IID 5% | 1% | 5.26 | 0.09 | 6.87 | 4.14 | 3.30 | 3.01 | 4.05 [1.96, 6.36] |
| IID 5% | 2% | 5.26 | 6.97 | 13.56 | 9.89 | 3.77 | 9.60 | 2.92 [−2.31, 7.77] |
| IID 10% | 1% | 10.72 | 0.00 | 7.90 | 4.25 | 2.59 | 2.49 | 4.25 [2.35, 6.42] |
| IID 10% | 2% | 10.72 | 0.32 | 13.07 | 11.59 | 2.91 | 11.50 | 11.27 [8.33, 14.28] |
| GE3 5% | 1% | 4.80 | 4.64 | 9.49 | 5.26 | 4.33 | 4.33 | 0.62 [−2.55, 3.69] |
| GE3 5% | 2% | 4.80 | 10.32 | 17.44 | 11.76 | 4.33 | 11.76 | 1.44 [−3.11, 6.00] |
| GE3 10% | 1% | 10.94 | 0.23 | 4.62 | 3.71 | 3.62 | 3.58 | 3.49 [1.82, 5.45] |
| GE3 10% | 2% | 10.94 | 1.49 | 10.14 | 9.87 | 3.76 | 9.78 | 8.37 [5.89, 10.74] |

For the 280 rare IV targets, T5 eliminated 2.62–9.52% of T0 errors at 1% and 11.35–18.10% at 2%. T6 uses the second packet to protect its first table, so its 2% budget adds reliability without increasing the number of unique records. The 5% results and GE2/GE4 sensitivity runs are in the summary.

### Model, controls and calibration

- The certified input hashes and all per-document text digests, sentence counts and integer-token counts are checked. Only 440 LM documents fit character and word counts. Word normalization uses Unicode case folding and folds curly apostrophes to ASCII. The unigram denominator is training tokens plus one, reserving one count for the unknown symbol. Sender surprisal is minus log₂ unigram probability.
- Witten–Bell interpolation uses contexts in the order left 1, right 1, left 2, right 2 with sentence sentinels. With N observations and T distinct continuations at a level, the next probability is (count + T × lower probability) / (N + T). Unseen contexts back off. Stage A uses unclipped normalized weights.
- Gold labels are derived in the offline evaluator only, using integer UD words and the supplied NEG lexicon plus Polarity=Neg. Byte offsets are recovered by matching each form to the original sentence text. Sender features come directly from the text. Regex flags cover digits, negations and non-initial capitalized words. The LM and calibration reader ignore UPOS and FEATS.
- The eight-document preflight used its own local lock. Full calibration used only the 100 calibration documents. T5 and T6 maximize recovered rare regex fragments under paired simulated losses on calibration, without gold tags. Per-packet risk sums surprisal plus a weighted flag. T5 weights were 10, 30, 30 at 1%, 2%, 5%. T6 ranks records with weight 2 at all budgets. T8 selected T6, T5, T6 respectively from T2–T6. Receiver calibration minimizes held-out cloze loss with cost 1 for an error and 0.85 for abstention. It selected a 0.45 unigram mixture and 0.15 abstention threshold for T7 and T8.
- The full lock was written and hashed before opening the dev corpus. Its SHA-256 is `aa18c152048bf7ea77ea0f7f908ad2832d55888edb535ea0e507b20027b3b285`. The lock binds the input manifest, training corpus, protocol code and hyperparameters. Repeat runs check the existing lock.

### Wire and reconstruction

- Four source header bytes contain a big-endian two-byte block ID, packet index and actual payload length. The remaining 60 bytes hold the raw slice, zero-filled on the tail. The scheduled source and check slots and arm are fixed by the experiment. Only surviving packet bytes reach the receiver. No target map, missing word count, document offsets or reference length are supplied to inference.
- T1 uses interleaved equal sub-blocks with one GF(256) Cauchy check per stripe. Its header carries block, row, source count and check count. T2 randomizes packet order, T3 sums flags, T4 sums surprisal and T5 sums their weighted combination. Each protects the top three remaining packets per row with one systematic MDS check. Their four-byte header packs an eight-bit block ID, three-bit row and three seven-bit indices. Each parity byte is the field sum of payload bytes scaled by inverse(index+1) under modulus 0x11d. One lost member can be recovered if its check survives. T7 uses T1 plus receiver calibration. The offline oracle ranks by gold target incidence. It is a privileged ranking benchmark and can lose to another ranking on individual masks. Formal transport upper bounds are calculated separately.
- T6 uses a four-byte header for block, row, table count and check-stream size. Records use one byte each for packet index, offset and length, followed by the actual bytes. Long or crossing tokens split into independently billed fragments. At one packet there is one data table. At two or five packets the last is GF(256) parity across the other tables. Surviving systematic tables remain usable if the parity is lost.
- Unrecovered byte runs are inferred from visible neighboring text using alternating inward MAP predictions and a training-derived average width. Low-confidence calibrated runs can abstain with spaces. Scoring truncates at true document boundaries only after inference. FER tests exact bytes in the original token span, counting abstentions as errors. Active overwrite counts wrong spans containing at least one generated non-space byte, divided by all targets. This is a byte-span proxy and does not imply a semantic contradiction. General WER uses per-document whitespace-token Levenshtein distance divided by total reference words. CPU times cover one corpus encode and mean decode per realization, including reconstruction with cached predictions. They exclude scoring and model fitting and depend on cache state and machine load.

### Analytical capacity and inference

The audit runs before evaluation encoding. Its denominator is expected targets touched by loss. For a target spanning h consecutive packets this is 1 − (1−p) P(G→G)^(h−1). Every recovered incident target earns a credit even when another fragment is missing. This relaxation bounds full byte repair from above. The calculation is exact for the stated credit bounds. It does not bound gains from changed language guesses or a particular eight-draw sample.

- Under IID, a protected member earns expected credit p(1−p)³ times its target incidence. Sum the top 3r weights for r checks. For bursts, enumerate all three-index sets i < j < h and sum weighted probabilities of BGGG, GBGG and GGBG at those indices and the check slot using powers of the stationary transition matrix. Maximizing each row independently relaxes disjointness.
- Compact recovery uses a 60-byte 0/1 knapsack over actual sender fragments. Each costs length + 3 bytes. Multiply its incident count by p times the conditional probability of at least one table copy surviving given erasure at the fragment's packet. For a gap d to the first table this probability is 1 − Pᵈ(B,B) P(B,B)^(r−1) at r = 1 or 2.
- For example, at IID 5%, pooled packet credit ceilings are 10.75% and 18.66% at the two low budgets. Compact ceilings are 10.11% and 10.62%. All per-channel values are in `capacity.transport_bounds`.
- GE starts in stationarity per block, with B→G = 1/L and G→B = p/[L(1−p)]. Source slots precede check slots. The same eight mask prefixes are used for every arm and budget. Intervals use 10,000 paired multinomial resamples of 318 document IDs, seed 20261228, and two-sided percentile endpoints. Draws are aggregated within document. Cross-document dependencies from shared coding blocks are not resampled separately. Zero denominators give null estimates and undefined bootstrap ratios are omitted.

## Reproduction and outputs

Run from this directory using the specified frozen Python 3.10 interpreter as `PY`, the supplied temporary directory as `TMPDIR`, the certified dev manifest as `MANIFEST`, and the private raw output directory as `RAW`. Keep assertions enabled.

```bash
export CUDA_VISIBLE_DEVICES="" TMPDIR PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" test_exp4.py
"$PY" run_exp4.py --manifest "$MANIFEST" --raw_dir "$RAW" --preflight
"$PY" verify_exp4.py --manifest "$MANIFEST" --raw_dir "$RAW" --split preflight
"$PY" run_exp4.py --manifest "$MANIFEST" --raw_dir "$RAW"
"$PY" verify_exp4.py --manifest "$MANIFEST" --raw_dir "$RAW"
```

The runner uses eight CPU workers by default. No GPU is used. Preflight had 90 source packets, hence zero 1% checks. The synthetic tests exercise full 104-packet recovery, parity loss, UTF-8 fragmentation, tail billing, guards and exact edit distance.

- `dev_summary.json` contains Stage A, gates, capacity, billing, timings, hashes and all 224 channel/budget/arm results. Stage B keys take the form `GE3_10/2/5` for mean burst length 3, 10% loss, 2% budget, T5. Arm 9 denotes the gold diagnostic. All rates are fractions. `R`, `OOV`, `low` and `all` denote rare IV, unseen, their union and all category targets.
- The raw directory holds `dev_per_doc.jsonl`, masks, lock receipt, capacity and metadata. Each document records its stream interval, word denominator, category counts and Stage A directional sums. Each B array holds eight-draw error counts in summary group order, active counts in the same order, then word edits. Raw identifiers stay local.
- `verify_exp4.py` independently rebuilds the ratios, document intervals, gates, masks, billing and paired contrasts from the raw artifacts. It checks input, lock and code hashes. It does not refit or regenerate predictions. `dev_verification.json` records 28,404 comparisons and maximum absolute error 1.11 × 10⁻¹⁵, below 10⁻¹². `dev_paired.json` gives paired differences in Q with document intervals.

### Separate Stage 5 only

No confirmation was run. A separately authorized one-shot invocation requires the existing dev manifest, the matching frozen lock, the confirmation manifest and **both** explicit switches. A persistent marker blocks repeat data loads. The confirmation manifest must supply the corpus path and SHA-256 under a test or holdout prefix, plus the corresponding document list with the same row schema. This interface has not been tested against the locked manifest.

```bash
"$PY" run_exp4.py --manifest "$MANIFEST" --raw_dir "$RAW" \
  --eval_split holdout --holdout_manifest "$CONFIRM_MANIFEST" \
  --lock_file calibration_lock.json --holdout_confirm --allow_holdout_confirm
```
