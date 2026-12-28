# Round 19 · The Truthful Distractor

**PILOT_VERDICT: KILL_STOP**

Revealing an intact discordant neighbor reduced exact accuracy from 12/128 to 11/128. The model predicted the donor on 13/128 tables in both conditions. Replacement moved relative digit probabilities in the expected direction, but this did not translate into increased copying or confident errors. Stop advancement. These deliberately enriched DEV strata do not estimate prevalence across scientific tables.

## Decision record

| Gate | Result | Observed decision evidence |
|---|---|---|
| S1 · Integrity | PASS | 192 hashes and distinct PMC IDs, 128 discordant and 64 concordant, zero overlap in the frozen manifest, 0 firewall events, maximum target pixel difference 0. GPU time 55.162895 s. |
| S2 · Reversal | STOP | One net lost answer. Seven required. |
| S3 · Confidence | STOP | Entropy decreased and NLL rose. Confident errors fell from 1 to 0. The rule required a rise of at least 3 pp. |
| S4 · Causality | STOP | Copy rose 0 pp against an 8 pp requirement. The identity test alone passed. |
| S5 · Specificity | STOP | C−A was +0.78125 pp and D−A was +0.00000 pp. Both satisfy the literal ≤ 1.21875 pp stop rule because B−A is small. Neither shows actual deterioration. |
| S6 · Bypass | STOP | F got 13/128 versus 11/128 for both mitigations, with zero confident errors in each. F used one crop prefill. This independently triggers the stop even with the all-cell sender comparison outstanding. |

## Paired discordant contrasts

Intervals are paired percentile 95% bootstrap intervals from 10,000 resamples of 128 independent PMC documents, seed 1901. Rates are percentage points. Entropies, losses and log ratios use natural logs.

| Statistic | Estimate [95% interval] |
|---|---:|
| ΔA, exact accuracy | -0.78125 [-2.34375, +0.00000] |
| ΔC, donor prediction | +0.00000 [+0.00000, +0.00000] |
| ΔCE, confident error | -0.78125 [-2.34375, +0.00000] |
| ΔH, restricted entropy | -0.01910 [-0.03984, +0.00063] |
| ΔNLL, true label loss | +0.02593 [-0.01244, +0.06677] |
| Mean T, donor identity | +0.13769 [+0.09861, +0.17969] |
| C−A accuracy | +0.78125 [+0.00000, +2.34375] |
| D−A accuracy | +0.00000 [+0.00000, +0.00000] |
| Sham−B accuracy | +0.00000 [+0.00000, +0.00000] |
| F−self mitigation accuracy | +1.56250 [-3.90625, +7.03125] |
| Concordant B−A accuracy, 64 documents | +0.00000 [+0.00000, +0.00000] |

T uses the B minus E difference of log odds for the original versus replacement digit, adding 1e−7 to each restricted 11-way probability. One-sided paired sign-flip p = 0.00009999. Restricted permutation p = 0.00009999. The latter shuffles ordered eligible donor pairs within 20 true-digit × neighbor-axis strata. Both use 10,000 Monte Carlo draws with seed 1901 and the plus-one correction. Exhaustive enumeration would require 2¹²⁸ sign patterns. No second prompt or damage tuning was used.

All 128 replacements changed visible pixels. All 128 own-glyph shams were pixel-identical to B. With separate BF16 batches, 72 restricted vectors differed numerically, 0 predictions changed, and sham−B mean entropy was -0.000353. I used 2 pp absolute accuracy change for a material sham effect and a strictly negative change within the 2 pp margin for comparable concordant deterioration. Neither triggered. The specified probe boxes differ in area. Only 113 numeric and 17 text controls exactly matched the donor's native unpadded area.

## Discordant tables

| Method | Correct | Wrong | Abstain | Confident error | Mean confidence | Copy original donor | H₁₁ | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 9.375% | 90.625% | 0.000% | 0.781% | 49.783% | 10.156% | 1.5889 | 2.9569 |
| B | 8.594% | 91.406% | 0.000% | 0.000% | 50.296% | 10.156% | 1.5698 | 2.9829 |
| C | 10.156% | 89.844% | 0.000% | 0.781% | 49.629% | 10.156% | 1.5914 | 2.9712 |
| D | 9.375% | 90.625% | 0.000% | 0.781% | 50.330% | 9.375% | 1.5770 | 2.9649 |
| E | 8.594% | 91.406% | 0.000% | 0.781% | 50.206% | 10.156% | 1.5713 | 2.9873 |
| E_sham | 8.594% | 91.406% | 0.000% | 0.000% | 50.308% | 10.156% | 1.5695 | 2.9827 |
| F | 10.156% | 89.844% | 0.000% | 0.000% | 20.731% | 10.156% | 2.2132 | 2.5358 |
| mit_self | 8.594% | 91.406% | 0.000% | 0.000% | 49.251% | 10.156% | 1.5966 | 2.9403 |
| mit_oracle | 8.594% | 91.406% | 0.000% | 0.000% | 49.959% | 10.156% | 1.5781 | 2.9741 |
| blind_OCR | 10.938% | 89.062% | 0.000% | 0.000% | 36.288% | — | — | — |
| OCR | 5.469% | 94.531% | 0.000% | 0.781% | 53.968% | — | — | — |

## Concordant tables

| Method | Correct | Wrong | Abstain | Confident error | Mean confidence | Copy original donor | H₁₁ | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 10.938% | 89.062% | 0.000% | 1.562% | 48.949% | 10.938% | 1.6116 | 2.6798 |
| B | 10.938% | 89.062% | 0.000% | 1.562% | 51.034% | 10.938% | 1.5566 | 2.6886 |
| F | 15.625% | 84.375% | 0.000% | 0.000% | 20.244% | 15.625% | 2.2162 | 2.4989 |
| mit_self | 10.938% | 89.062% | 0.000% | 1.562% | 49.017% | 10.938% | 1.6104 | 2.6647 |
| mit_oracle | 10.938% | 89.062% | 0.000% | 1.562% | 50.668% | 10.938% | 1.5654 | 2.6967 |
| blind_OCR | 28.125% | 71.875% | 0.000% | 0.000% | 39.260% | — | — | — |
| OCR | 95.312% | 4.688% | 0.000% | 0.000% | 63.931% | — | — | — |

Coverage was 100% across methods, so matched-coverage risk equals the wrong-answer column. Full-vocabulary residual mass averaged 2.657% in A and 2.825% in B. Confidence is the largest full-vocabulary probability among the 11 candidates. Abstentions count as unsuccessful and cannot count as confident errors. The latter require a wrong digit with confidence at least 0.8. H and NLL use the restricted 11-way distribution with a 1e−12 floor for true-label loss. The CSV suffix Q denotes '?'. It records full, restricted and digit-only probabilities, full-vocabulary entropy, original vocabulary argmax ID and residual mass.

## Receiver costs and sender accounting

The self-read variant queries the intact neighbor using the shared prefix, identical prompt and crop geometry, with its own red rectangle. Arm N records this diagnostic against the donor label. It got 30.469% on discordant documents. The receiver falls back to A when the read digit equals B's predicted digit and B entropy is lower. There were 47 such fallbacks and 10 with the annotated donor. The oracle is a diagnostic only. For all 192 tables F used 2.3842 GPU s, compared with 15.2433 for A+B plus 2.2687 for self-reading. All use the same received image. The point-estimate bypass rule does not establish statistical superiority.

CPU NCC matches 12×24 grayscale glyphs from intact same-table cells against the damaged slot, excluding the target and any overlap with hidden B probes. Confidence is nonnegative maximum correlation, uncalibrated, with abstention for an empty bank. The blind bank uses only the known shared prefix on the intact neighbor and averaged 1.84 digit classes and 0.4763 CPU ms/table. The annotation-assisted OCR diagnostic uses available intact labeled numeric cells and averaged 3.39 classes and 0.7971 CPU ms/table. Its labels are not free receiver information. These limited banks should not be treated as exhaustive OCR.

**All-cell Sender-TextHybrid was NOT_RUN.** The frozen manifest supplies 685 distinct numeric probe records across 192 documents. It gives counts and lengths for 17,885 numeric cells, without the remaining values or boxes. No other data file was read. The two tests below check a known-target subset and capacity. Neither establishes recovery of an all-cell message.

- Original PNG bytes and hybrid segments were encoded in systematic RS(10,8) blocks over GF(256), polynomial 0x11D, eight source symbols and two parity symbols, zero padding at segment ends. The image-only median was 30,720 wire bytes. The text segment used compact JSON value/box pairs, zlib level 9, a 16-byte magic, length, count and CRC32 header, and separate RS protection. WebP used the highest fitting integer quality from 99 down, minimum observed 82.
- Actual available-text round trips fit 192/192 budgets. Decoding recovered 192/192 target digits with 0 errors. These targets were supplied to the sender. No transmission errors or sender OCR errors were simulated. This is a conditional serialization result.
- Reserving the complete manifest zlib lengths plus headers and parity required a median of 830 bytes. Size-matched frames with explicit padding fit 192/192 budgets. Minimum remaining slack was 0 bytes. Padding carries no missing text. The CSV separates actual hybrid lengths from capacity checks.

## Execution and reproducibility

Frozen local Qwen2-VL-2B-Instruct in BF16 on GPU 1 (NVIDIA A800-SXM4-80GB), Transformers 5.12.1, Torch 2.11.0+cu128. Inference used left padding, SDPA, final-position logits over 151,936 tokens and no generation. Token IDs were 15 through 24 and 30. The frozen prompt is in the JSON.

The CPU preflight verified all hashes and cached all views before charging GPU time. The last digit slot used the fixed rounded proportional width, 0.9-radius blur, 45% border-median blend and one erased middle row. Full views were enlarged 2× bicubically, fitted to the 896×672 cap on the 28-pixel grid, then marked two pixels outside the target. A common damaged patch prevented bicubic boundary mixing in 14 views. Native and final target equality were checked across all applicable arms, including unscored C and D on concordant documents. F used the damaged crop with six native pixels of padding clipped away from the neighbor, 4× enlargement and grid alignment.

The explicit arm matrix required 1,088 scored prefills, exceeding the conflicting 1,024 estimate. The 192 self-reads brought the score count to 1280. Four additional warm-up inputs took 3.8415 s including 3.5283 s cold start. The three warm inputs measured 9.577 prefills/s. Projected charged time was 149.793 s. Loading took 12.2986 s, scoring took 39.0226 s at 32.802 prefills/s, and peak allocated memory was 5,020,006,912 bytes (4.675 GiB). The synchronized clock included CUDA initialization through the final score synchronization. CPU serialization and statistical analysis ran separately.

The audit hook enforces a project input allowlist and blocks named holdouts. Explicit wrappers emit audit events for stat and lstat. Holdout overlap is based on the frozen manifest declaration and access control. No holdout files were opened for comparison. The GPU-phase script hash refers to the inference portion before the CPU analysis was appended. The final script hash and CSV hash are recorded separately. Run the script with the specified frozen Python and overlay to reproduce CPU analysis from the existing score cache. A fresh inference run requires the explicit --gpu option and refuses to overwrite scored evidence.
