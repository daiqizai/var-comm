# R1-P4 · Does placing related entities together beat half-rate MDS?

**No rate passed all three gates.** On FUNSD with layout, MDS won every recovery comparison. At 64 bits it recovered 1.474 correct pairs out of two on average, versus 1.216 for adaptive placement. The only adaptive recovery wins on the other inputs were below 0.18 percentage points (pp), and all three paired 95% intervals included zero. These are development results. Both confirmation sets stayed locked.

## Crossovers on the tested grid

The primary measure here is recovery, the expected number of correct true pairs divided by two. The protocol specifies both recovery and binding without specifying a single gate endpoint, so both are evaluated. The table pools A and B equally on the original horizontal relations. Each document has equal weight.

| Input | Adaptive wins at R | MDS wins at R | First R with MDS ahead through the end |
|---|---|---|---|
| FUNSD visual | 4 | 8, 12, 16, 24, 32, 48, 64 | 8 |
| FUNSD visual + layout | none | 4, 8, 12, 16, 24, 32, 48, 64 | 4 |
| CORD | 6, 12 | 4, 8, 16, 24, 32 | 16 |

Visual-only recovery changes sign between 4 and 8 bits. Layout has no crossing. CORD changes sign across 4–6, 6–8, 8–12 and 12–16. These are observed grid transitions. The data cannot locate a continuous R★ between tested rates. All eight layout differences exclude zero, as does visual-only at 16 bits. Every CORD recovery interval includes zero.

**Binding gives a different CORD ordering.** Scoring all four candidate edges for correct match or rejection, adaptive beats MDS on CORD at 4, 6, 8 and 16 bits, with all CORD intervals spanning zero. FUNSD has the same win/loss sets as for recovery. Visual-only at 4 bits gains 0.089 pp [0.032, 0.160] on binding. At 64 bits with layout, adaptive scores 56.01% against 73.62% for MDS.

## Rate sweep

Recovery is shown in percent. Differences are adaptive minus comparator in pp. Brackets are paired 95% percentile intervals from 2,000 document resamples. Flip counts use the full denominator including ties. Fixed-Best-Dev chose natural placement throughout. Its pooled score equals the exact shuffled-q expectation. Diagonal duplication and the mask oracle tie because each always delivers one designated full-rate pair under these channels.

### FUNSD visual only

| R | Adaptive | Fixed | Duplicate | MDS | Δ Fixed | Δ MDS [95% CI] | H↔V flips |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 50.078 | 50.043 | 50.086 | 50.019 | +0.035 | +0.059 [-0.056, +0.187] | 32/48 |
| 8 | 50.170 | 50.094 | 50.189 | 50.173 | +0.076 | -0.003 [-0.156, +0.149] | 36/48 |
| 12 | 50.075 | 50.042 | 50.083 | 50.182 | +0.033 | -0.108 [-0.321, +0.119] | 29/48 |
| 16 | 50.009 | 50.005 | 50.010 | 50.378 | +0.004 | -0.369 [-0.623, -0.110] | 34/48 |
| 24 | 49.837 | 49.910 | 49.819 | 50.166 | -0.072 | -0.329 [-0.801, +0.079] | 33/48 |
| 32 | 49.559 | 49.755 | 49.510 | 50.021 | -0.196 | -0.462 [-1.046, +0.066] | 30/48 |
| 48 | 49.130 | 49.517 | 49.033 | 49.638 | -0.387 | -0.508 [-1.285, +0.256] | 40/48 |
| 64 | 48.170 | 48.983 | 47.966 | 49.019 | -0.814 | -0.850 [-2.051, +0.373] | 40/48 |

### FUNSD visual + layout

| R | Adaptive | Fixed | Duplicate | MDS | Δ Fixed | Δ MDS [95% CI] | H↔V flips |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 55.157 | 52.865 | 55.730 | 58.615 | +2.292 | -3.458 [-4.400, -2.429] | 7/48 |
| 8 | 56.716 | 53.731 | 57.462 | 61.459 | +2.985 | -4.743 [-6.192, -3.195] | 4/48 |
| 12 | 58.887 | 54.937 | 59.874 | 62.352 | +3.950 | -3.465 [-4.840, -1.853] | 4/48 |
| 16 | 58.448 | 54.693 | 59.386 | 64.925 | +3.755 | -6.477 [-7.777, -5.128] | 4/48 |
| 24 | 59.767 | 55.426 | 60.852 | 69.748 | +4.341 | -9.981 [-11.474, -8.212] | 4/48 |
| 32 | 60.668 | 55.927 | 61.853 | 68.773 | +4.741 | -8.105 [-9.736, -6.257] | 6/48 |
| 48 | 60.874 | 56.041 | 62.082 | 71.704 | +4.833 | -10.830 [-12.745, -8.851] | 4/48 |
| 64 | 60.793 | 55.996 | 61.992 | 73.707 | +4.797 | -12.914 [-14.830, -10.626] | 5/48 |

### CORD names and prices

| R | Adaptive | Fixed | Duplicate | MDS | Δ Fixed | Δ MDS [95% CI] | H↔V flips |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 50.096 | 50.054 | 50.107 | 50.114 | +0.043 | -0.018 [-0.279, +0.267] | 44/52 |
| 6 | 50.024 | 50.013 | 50.026 | 49.852 | +0.010 | +0.171 [-0.241, +0.543] | 46/52 |
| 8 | 50.114 | 50.063 | 50.127 | 50.214 | +0.051 | -0.100 [-0.580, +0.335] | 43/52 |
| 12 | 50.145 | 50.081 | 50.161 | 50.052 | +0.064 | +0.093 [-0.903, +0.947] | 33/52 |
| 16 | 50.089 | 50.049 | 50.098 | 50.253 | +0.039 | -0.165 [-1.126, +0.764] | 33/52 |
| 24 | 48.342 | 49.079 | 48.158 | 50.322 | -0.737 | -1.980 [-4.191, +0.348] | 25/52 |
| 32 | 47.919 | 48.844 | 47.688 | 50.197 | -0.925 | -2.278 [-4.673, +0.183] | 27/52 |

## What the reversal measures

The gates require at least 25% sign reversals, +5 pp over Fixed-Best-Dev and +3 pp over MDS at the same rate. Visual-only and CORD clear the reversal gate at every rate. Neither clears either gain threshold. Layout misses all three at every rate. Its largest fixed gain is +4.833 pp at 48 bits. Adaptive ties natural on A and gains 9.666 pp on B there. Duplication beats adaptive at every layout rate.

The intervention changes labels only. Crops, quantized bits, individual edge predictions, packet maps and six masks stay fixed. D uses the natural source masks, so it repeats across methods and channels. With h and v the mean positive predictions on horizontal and vertical edges, recovery gives **D_H = h − 0.5** and **D_V = 0.5 − v**. A sign flip therefore occurs when both scores are on the same side of 0.5. This can happen through decoder bias alone. For four-edge binding, exchanging the two labels negates D algebraically, so the observed 100% binding reversal is uninformative.

| Input at highest R | D_H × 100 | D_V × 100 | Random D × 100 | True minus swapped probability, pp [95% CI] |
|---|---:|---:|---:|---:|
| FUNSD-visual | -4.07 | +4.83 | -0.22 | +0.76 [-1.22, +2.65] |
| FUNSD-layout | +23.98 | +24.34 | +24.11 | +48.32 [+43.24, +52.53] |
| CORD | -4.62 | +5.26 | -1.34 | +0.63 [-4.53, +5.86] |

The random control permutes a balanced H/V label pool across episodes within bins of both candidate matchings’ mean center distances (bin width 0.1 in normalized page units, odd remainders randomized). CORD uses within-receipt item separation as an order proxy. This keeps each episode’s geometry fixed. It does not equalize the distances of observed and alternate links.

**Exploratory distance check.** FUNSD true and alternative center distances average 0.170 and 0.409. In 427 episodes from 38 evaluation forms where both questions have candidate distance gaps ≤0.025, those means are 0.166 and 0.174. At 64 bits the layout probability gap shrinks from 48.32 to 8.08 pp [5.09, 11.08], with 36/38 reversals. Direction and box shapes remain potential cues. This supports a strong role for geometry (H2). The reversal statistic cannot establish semantic complementarity (H1), and the semantic-only inputs show no reliable recovery advantage over MDS.

## Data and decoder

- **FUNSD** used the 149 training forms, hash-ranked by document ID with seed 41603. Of 100 fit and 49 evaluation IDs, 98 and 48 supplied 28,026 and 12,593 eligible episodes. Forms 101 and 42 lack answers. Form 48 has overlapping answer crops. BIO union boxes were mapped from 0–1000 coordinates to image pixels. Each question takes the nearest answer entirely right or below by edge distance, then center distance. All combinations with four disjoint crops are retained. Links are heuristic. Spot checks included Brand → PHOENIX and several questions sharing an answer, which cannot appear together in an episode.
- **Visual features** cover 6,426 question, answer and header crops. The local DINOv2-wReg-Base weights were mapped to timm with strict loading, excluding only the unused mask token. RGB crops resized to 224² used ImageNet normalization. Each 768-vector averages CLS with mean patch features, excluding registers. Fit-only whitened PCA uses 32 components. Layout spends half the bits on normalized box coordinates in y₁, x₁, y₂, x₂ order.
- **CORD** had no train200 file. Five document folds cover all 52 validation receipts with at least two distinct name–price tuples, yielding 288 episodes. Duplicate tuples collapse, distinct items sharing a price remain ambiguous. Role-specific character 1–4 gram TF-IDF, 16-component SVD and scaling fit only on the other folds. No outside distractors were used.
- **Matching** uses two-bit uniform scalars over clipped standardized values from −2 to 2, with a one-bit tail as needed. A logistic head on bilinear products and absolute differences fits balanced positive and swapped edges separately per width. Training samples at most 64 episodes per form, weighted equally by document. Evaluation uses all eligible episodes. The head receives decoded endpoints only. Missing endpoints score 0.5. Recovery credits true edges by their predicted match probabilities. Binding also credits rejection of swapped edges by one minus that probability. The CSV includes visible-only and hard-decision binding. True-only scores can fall below chance, as at high visual-only and CORD rates.

## Channel, audit and reproduction

The source order is Q₁, A₁, A₂, Q₂. The two row masks have probability q/2 each and the column masks (1−q)/2 each. Both diagonal masks have zero probability but are cached. Each slot survives with probability 0.5. Adaptive transposes slots 2 and 3 on B using only q. Fixed searches 24 placements on fit data under a balanced channel prior. Shuffling averages over an independent fair choice of channel statistic. Duplication repeats one uniformly chosen pair on opposing diagonals. Oracle-Mask routes one uniformly chosen pair into the realized survivor slots and never selects by prediction correctness.

All schemes send 4R and receive 2R bits. MDS packs four R/2-bit entities into two R-bit blocks a,b and sends a, b, a+b, a+αb over GF(4). All 1,221,024 two-mask decoding checks across rates, episodes and feature variants recovered the exact source bits. The same half-rate head scores all four recovered edges. In the mask cache the first six rows are 12, 13, 14, 23, 24, 34 and the seventh is decoded MDS. Columns are 12, 43, 13, 42.

The 47,544-row CSV reproduced all summary metrics and intervals exactly. Independent mean and mask reconstruction errors were ≤4.45×10⁻¹⁶. Intervals are pointwise, conditional on fitted models and folds. The hashed split, per-fold settings, controls and checks are in `funsd_dev_split.json`, `cord_split.json`, `manifest.json`, `distance_control.json` and `sanity_check.json`.

Run `run_experiment.py --split dev` with the supplied frozen Python. Add `--audit-only` to verify existing outputs without inference. The separately guarded confirmation path was never executed. A fresh end-to-end run took about 43 s on GPU 1 and CPU, including 22.10 s of GPU extraction. Both extractions combined took 44.35 GPU-seconds. Peak PyTorch memory was 692.1 MiB allocated and 828 MiB reserved. Re-extraction reproduced identical feature, mask cache, CSV and summary SHA-256 digests.
