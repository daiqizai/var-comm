# EXP-3 · Does packet-specific value of information improve ChartQA stopping?

**Development result — inconclusive against interval arithmetic.** At a wait cost of 0.08, Adaptive-True-VoI reduced composite risk from 0.16722 to 0.15684. The relative reduction was **6.21%** with a paired table-bootstrap 95% interval of **−2.11% to 14.19%**. The point estimate exceeds 5%, but the interval includes zero. The joint preregistered criterion therefore failed. The point estimate also leaves open whether the interval rule comes within 5% of adaptive risk. These data do not establish equivalence.

The main tradeoff was waiting versus incorrect answers. Adaptive VoI waited on 25.23% of decisions, compared with 63.23% for the interval rule. It answered incorrectly on 2.83% of decisions. The interval rule had zero observed incorrect answers and rejected 46.65%.

## Primary comparison

Each question has equal weight. Each of its two link regimes has weight ½. Wrong means the joint probability of answering and being wrong. Regret is the risk difference from the diagnostic oracle. All values below use a rejection cost of 0.25.

| Policy | Risk | 95% CI | Wait | Reject | Wrong | Regret |
|---|---:|---:|---:|---:|---:|---:|
| Best-Fixed | 0.19325 | 0.18166–0.20626 | 100.00% | 33.84% | 2.86% | 0.10066 |
| Confidence-Only | 0.18262 | 0.16185–0.20595 | 60.92% | 33.50% | 5.01% | 0.09002 |
| Scalar-p_e0 | 0.17422 | 0.15633–0.19410 | 64.92% | 33.62% | 3.82% | 0.08163 |
| Killer-Interval-Dependency | 0.16722 | 0.15548–0.17931 | 63.23% | 46.65% | 0.00% | 0.07462 |
| **Adaptive-True-VoI** | **0.15684** | **0.14058–0.17478** | **25.23%** | **43.33%** | **2.83%** | **0.06425** |
| Adaptive-Shuffled-Link | 0.18403 | 0.16538–0.20485 | 25.23% | 53.34% | 3.05% | 0.09144 |
| Oracle-PostHoc (diagnostic only) | 0.09259 | 0.08208–0.10327 | 18.31% | 31.18% | 0.00% | 0 |

Relative reductions against Scalar-p_e0 and Adaptive-Shuffled-Link were 9.98% (7.07% to 12.89%) and 14.78% (11.19% to 18.30%). The preregistered test requires at least 5% reduction and a paired interval excluding zero against each of those controls and the interval rule.

The oracle changed its wait decision on 107 of 325 link swaps. Adaptive VoI matched both sides of 75 such reversals (70.09%), the interval rule matched 60 (56.07%), and shuffled VoI matched 3 (2.80%). The summary also gives the fraction over all questions and the unsigned decision change rate.

### Wait-cost sweep

| Cost | Fixed | Confidence | Scalar | Interval | True VoI | Shuffled | Oracle |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 0.13325 | 0.14606 | 0.12892 | 0.12543 | 0.12823 | 0.13227 | 0.07344 |
| 0.05 | 0.16325 | 0.16434 | 0.15411 | 0.14825 | 0.15042 | 0.17411 | 0.08710 |
| **0.08** | 0.19325 | 0.18262 | 0.17422 | 0.16722 | 0.15684 | 0.18403 | 0.09259 |
| 0.12 | 0.23325 | 0.20698 | 0.20603 | 0.19089 | 0.16698 | 0.19148 | 0.09992 |
| 0.16 | 0.25000 | 0.18308 | 0.23165 | 0.18302 | 0.17282 | 0.19597 | 0.10724 |

The interval rule had lower estimated risk at 0.02 and 0.05. The larger gain at 0.12 is exploratory. The primary cost remains 0.08. The JSON includes wait, rejection, wrong-answer and risk coordinates at every cost.

## Which questions survived?

The runner verifies each CSV's byte SHA-256 before use. The first column supplies row names, including years. Remaining finite numbers are parsed after stripping currency, percent marks, commas and whitespace. Percentages stay in the units shown. Other fields remain text. The parser uses only the query and visible schema. It chooses a single program before checking any label. Longest nonoverlapping header and row phrases select cells. Unsupported visual references, duplicate matches, missing operands and ambiguous extrema are skipped. Supported operations include lookups, extrema by name or value, range, sum of extrema, differences, sum, mean, ratios, threshold counts and binary linear comparisons.

| Step | Questions |
|---|---:|
| Manifest, 552 table hashes | 1,106 |
| Unsupported or ambiguous syntax/schema | −737 |
| Parsed programs | 369 |
| Tied entity or undefined result | −1 |
| Exact-table answer mismatched label | −42 |
| Exact-table matches | 326 |
| Failed after actual 8-bit refinement | −1 |
| **Evaluated, 259 table hashes** | **325 (29.39%)** |

Numeric acceptance is `abs(prediction − label) ≤ 0.05 × abs(label)`, including exact zero. Entities and Yes/No require equal case-folded strings after trimming. Exact ties for entity questions are excluded. The midpoint executor breaks quantization-induced ties in query or table order.

One full-table difference of 1.6 decoded to zero after refinement. It is logged as `fine_mismatch` to enforce the requested full-reception condition. The 325 retained questions had 155, 87, 136 and 0 errors under Z, Z+A, Z+B and Z+A+B. Full-reception success is a selection condition. The results describe this verified subset, with no claim of representative coverage or perfect semantic parsing. Label agreement alone cannot rule out coincidental matches.

## Wire format and bandwidth

The sender serializes Z and the receiver decodes its bytes. The format uses unsigned base-128 dimensions, length-prefixed UTF-8 headers and row names, a byte-padded row-major numeric bitmap, length-prefixed nonnumeric fields, two big-endian binary64 extrema per data column and two bits per numeric cell with final byte padding. A constant column has a zero-width interval. The encoder clips the 10-bit uniform index to [0,1023]. The upper two bits select one of four equal bins, and the lower eight bits select one of 256 sub-bins. The answer uses the midpoint of the narrowest received interval.

A carries even and B odd zero-based numeric slots in row-major order. B gets one padding byte for odd counts. Packet lengths and masks follow from Z and the fixed parallel channel positions. No per-slot IDs are needed. Conditional on waiting, expected delivered enhancement bits equal 0.55 times the sum of the packet lengths in either regime.

| Mean bits per unique retained table | Bits |
|---|---:|
| Z header including bounds and bitmap | 1,180.76 |
| Z numeric payload plus padding | 24.77 |
| **Z total** | **1,205.53** |
| A or B | 45.62 |
| Expected delivered enhancement bits when waiting | 50.18 |
| Compressed exact table | 1,059.71 |
| Compressed exact table plus CRC-32 | 1,091.71 |
| Exact table with CRC and ideal capacity coding | 1,985.40 |
| Z with the same CRC and ideal capacity coding | 2,250.51 |

The digital codec takes the shorter of two zlib level-9 encodings of the same metadata and exact typed numeric fields. One uses tagged signed integers or binary64 and the other uses round-trippable decimal text. A one-byte format tag is included. Losslessness refers to the executor's values and schema. Original CSV punctuation and numeric formatting are discarded. The idealized FEC budget is the ceiling of CRC-framed bits divided by 0.55. This is a capacity calculation with no finite-block reliability guarantee.

Given an already reliable Z, its raw size is below the protected digital budget on 254/259 tables. That comparison gives Z a protection advantage. **With equal protection**, Z is smaller on 70 tables, tied on 12 and larger on 177. Its aggregate cost is 13.35% higher (95% CI 9.98% to 16.68%). The header dominates transmission. These results provide no general bandwidth justification for progressive delivery. Per-table budgets in the log identify the cases where Z fits and the exact table does not.

## Decisions and estimation

Risk is `P(answer and wrong) + c_w P(wait) + 0.25 P(reject)`. Link_AB has independent delivery probabilities (0.90, 0.20) and Link_BA has (0.20, 0.90). Evaluation integrates all four outcomes exactly. Monte Carlo is used only for the visible receiver's beliefs.

* **Best-Fixed** selects the lowest pooled development risk per cost among answer now, wait then apply the common Monte Carlo terminal rule, and reject now. Waiting wins through 0.12, rejection at 0.16. The selected rule stays fixed in bootstrap replicates.
* **Confidence-Only** treats current error above the rejection cost as low confidence. It waits in that case if 0.55 × 0.25 exceeds the wait cost. This specifies the otherwise open threshold choice.
* **Scalar-p_e0** waits if 0.55 times current estimated error exceeds the wait cost.
* **Killer-Interval-Dependency** uses the same lexical dependencies. It propagates box bounds, signed linear gaps, possible extreme winners and threshold crossings. A ratio whose denominator interval includes zero is uncertified. A numeric answer must pass reference-relative tolerance at both endpoints. A unique winning entity needs strict separation. Certified answers terminate immediately. Otherwise the count-weighted mean delivery probability over unresolved dependencies is multiplied by 0.25 and compared strictly with the wait cost. The deterministic terminal rule rejects uncertified predictions. As a sensitivity check, using the common Monte Carlo terminal rule with these same wait decisions gives risk 0.17107 at 0.08.
* **Adaptive-True-VoI** samples 128 independent uniform worlds on the referenced coarse intervals. For each possible receipt it generates the corresponding hypothetical fine bins, then uses 128 inner conditional draws per world to estimate the midpoint answer's error. It caps each conditional error at 0.25 before averaging over worlds and delivery states. It waits only if the reduction from the capped current risk exceeds the cost. This is a Monte Carlo estimate under a uniform box model. The prior ignores correlations such as the requirement that column extrema be attained.
* **Adaptive-Shuffled-Link** reverses only the probabilities used to decide. Evaluation uses the real probabilities.
* **Oracle-PostHoc** knows all four correctness outcomes. It minimizes answer/reject cost in each state and compares immediate cost to expected waiting cost. It does not know the future erasure realization at decision time. This diagnostic gives a lower bound on risk for the fixed executor.

The common Monte Carlo terminal rule answers when estimated error is at most 0.25, using only the received intervals. Random streams are derived from serialized Z, query text and a stream number. Post-wait estimates never use a correctness label. The two link settings reuse draws. For uncertainty, 2,000 paired bootstrap replicates sample 259 table hashes with replacement using NumPy seed 342019. Every selected table contributes all its questions, policies and paired regimes with identical multiplicity. Relative reductions use the replicate baseline as denominator. Intervals are percentile intervals conditional on the selected development subset and rules.

## Reproduction and checks

Run from this directory with the frozen Python 3.10 interpreter and NumPy. Set the shell variables to the interpreter, development manifest, ChartQA repository and raw output directory.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" -m unittest -v test_exp3
"$PYTHON" run_exp3.py --manifest "$MANIFEST" --chartqa_root "$CHARTQA_ROOT" \
  --out_dir "$OUT_DIR" --summary_out dev_summary.json
"$PYTHON" verify_exp3.py --out_dir "$OUT_DIR" --summary_out dev_summary.json
```

The four-question preflight changes interior source values so both enhancement packets change while Z remains byte-identical. It also substitutes incorrect labels and identifiers and varies hidden packets independently. With fixed-rule selection frozen, it checks every non-oracle wait decision, unchanged-state predictions and terminal actions, certified full reception and log replay before the main policy evaluation.

* `dev_summary.json` contains the primary comparison, all cost points, per-link metrics, state errors, bootstrap intervals, bit accounting and verification hashes.
* The raw directory contains `dev_filter.jsonl` with every inclusion decision, `preflight.jsonl` with 56 records and `dev_per_sample.jsonl` with 4,550 records. Each question, table hash, regime and policy tuple appears once, with five cost entries. State order is Z, Z+A, Z+B, Z+A+B. Action lists include counterfactual states. Immediate termination uses only the first action.
* `verify_exp3.py` independently integrates logged actions, checks bit accounting and swaps, and recomputes pooled intervals by summing within tables first. The preflight replay difference was zero. The full independent check agreed within 1.43 × 10⁻¹⁴.
