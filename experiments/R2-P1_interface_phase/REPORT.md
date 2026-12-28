# R2-P1 | Development experiment

**Mixed result.** Both full development sources show a Soft-to-Hard reversal for the optimized four-bit codes at equal delivered MI. The Hard advantage at δ=1 is uncertain on both sources. Equal capacity and uncoded comparisons show no such empirical reversal. These results do not support a universal transition.

**Numerical verdict — PASS.** All four one-symbol roots agree within 4.20 × 10⁻⁷. No additional pass/kill thresholds for B–D were supplied. The sign tests below describe the observed grid. They do not establish a continuous or unique transition. No Phase 5 evaluation was performed.

Throughout, Δ = D_H − D_S in expected errors per bit. Positive favors Soft (S), negative favors Hard (H), and |Δ| ≤ 10⁻⁹ is a tie. The eight grid positions are δ = 0, .02, .05, .08, .10, .15, .25, 1.

## A · One symbol

The entropy expression gives C_S = 0.551881369084 bits/use. The quoted 0.551880 prefix is slightly low. D_S(.2, δ) = 16/145 − (5/29) min(δ,.06), with maximum grid discrepancy 2.78 × 10⁻¹⁷.

| Matching | p* at δ=0 | δ* at p=.2 | ε_H at p=.2 | D_H / D_S at δ=0 | D_H / D_S at δ=.10 |
|---|---:|---:|---:|---:|---:|
| Capacity | .104507420 | .072329936 | .448118631 | .143397962 / .110344828 | .089623726 / .100000000 |
| Actual MI | .039802304 | .089447816 | .480214655 | .153668690 / .110344828 | .096042931 / .100000000 |

**Charging the tag.** Assume one shared state per B payload symbols and one extra noiseless binary slot per block, giving payload fraction a = B/(B+1). Two one-symbol accounting controls have different operational consequences. In `tag_rate`, set ε_H = 1 − a C_S and retain the Soft payload observation. In `tag_thin`, keep the baseline BEC and replace Soft observations by a known erasure with probability 1 − a. The latter models lost payload opportunities at fixed slots. These controls share the same effective Soft rate and need not share the same distortion. Amortization requires a shared tag. Independent per-use tags would cost one bit each.

| B | Rate Δ(0) | Rate Δ(.10) | Thinned Δ(0) | Thinned Δ(.10) |
|---:|---:|---:|---:|---:|
| 1 | .12135415 | .07169898 | −.04860204 | −.06037627 |
| 2 | .09192048 | .04226531 | −.00593537 | −.04370961 |
| 4 | .06837354 | .01871837 | .02201865 | −.03037627 |
| 8 | .05267558 | .00302041 | .02692287 | −.02148738 |
| 16 | .04344149 | −.00388355 | .02980770 | −.01625863 |

## B · Two symbols

All 256 functions were enumerated. Swapping transmitted coordinates and complementing any transmitted bits gives 36 representatives. The code verifies the corresponding output-column multisets for both channels and saves each orbit. No source permutations are assumed.

For each of 15 (p, ρ) pairs, a reversal means that each channel wins at least once across the eight δ values. The example columns use p=.20, ρ=0, δ=.15. Soft selects the non-injective map 0133, delivers .777145277 bits per block and has D_S=.098787500.

| Rule | Reversals / 15 | H wins / 120 | H map | ε_H | I_H | Δ |
|---|---:|---:|---|---:|---:|---:|
| Capacity | 6 | 80 | 0123 | .448118631 | .796837331 | −.008734662 |
| Each H map calibrated separately | 9 | 79 | 0123 | .461757146 | .777145277 | −.004548749 |
| Same map as S | 8 | 54 | 0133 | .471979744 | .777145277 | .017236731 |
| Maximum MI budget | 8 | 49 | 0123 | .493342878 | .731540022 | .005162638 |
| Must attain maximum | 1 | 13 | 0132 | .493342878 | .777145277 | .024876644 |

In `actual_MI`, fix the distortion-optimal Soft map's delivered MI and solve ε separately for every feasible Hard map before minimizing D_H. A map is infeasible if its noiseless output entropy is too low. Between 19 and 33 representatives qualified. In `max_MI_budget`, one ε makes max_f I_H equal the target. The distortion minimizer underspends that budget in **96/120** cases, by up to .069804 bits. `max_MI_attaining` restricts that same channel to MI maximizers. `same_map_MI` fixes the Soft map on both sides. These distinctions change the winner. Even the direction can change repeatedly with δ, as in HSHHHHHH at p=.02, ρ=0 for map-specific matching.

## C · Four synthetic facts

With probability ρ all bits copy one Bernoulli(p) draw. Otherwise the bits are IID. This gives the requested pairwise correlation and specifies the higher moments. For n=2 it yields P(11)=p²+ρp(1−p) within the Fréchet bounds. The table shows the best codes in a common finite pool for each source.

| p | ρ | Maps | Capacity winners | MI winners | Capacity Δ(1) | MI Δ(1) |
|---:|---:|---:|---|---|---:|---:|
| .05 | 0 | 13 | SSSSSSSS | SHHHHHHH | .0008886 | −.0073968 |
| .05 | .4 | 11 | SHHHHHHH | HHHHHHHH | −.0054478 | −.0111070 |
| .15 | 0 | 20 | SSSSSSSS | SSSHHHHH | .0031269 | −.0146602 |
| .15 | .4 | 16 | SSSSSSSS | SSSHHHHH | .0000084 | −.0165734 |
| .20 | 0 | 20 | SSSSSSSS | SSSSSHHH | .0097026 | −.0092953 |
| .20 | .4 | 18 | SSSSSSHH | SSSHHHHH | −.0001098 | −.0236993 |

**Search boundary.** Reversals occur in 2/6 capacity and 5/6 actual-MI settings. Two capacity endpoints lie within .00011 of a tie. Each decoder is LP-optimal. Four-bit encoder optimality is limited to the reported pool, far smaller than 16¹⁶.

The structured starts are identity, the three most marginally uncertain bits plus XOR parity, two least prevalent bits sent twice each, and one-hot encoding of the rarest present bit (zero if absent). Each structured comparison uses the same map on both channels. For `one_pass`, start with the best structured map, also allowing the selected Soft map as a Hard start. Visit positive-mass source states in descending probability and try all 15 alternative transmitted words per state. A lower bound from unconstrained Bayes risk, strengthened at δ=0 with separate bit marginal quotas, skips candidates that cannot improve the incumbent.

The independent searches sometimes returned worse distortion with more slack. As a follow-up check, `optimized` pools all structured and final one-pass maps from both channels and all δ for that source, then reselects at each point. Both series remain in the CSV. Where the best Soft map changes, the MI target can also change. For example, short receipts at equal capacity favor H at δ=1 in the one-pass search (Δ=−.0012550) and S in the common pool (Δ=.0018311). This is evidence of search sensitivity.

## D · Development documents

Bits in order from most to least significant, with prevalence in parentheses

- CORD-V2-VAL100 uses key presence in `gt_parse`. The four flags are `sub_total.tax_price` (.47), either `sub_total.discount_price` or `sub_total.service_price` (.16), `total.creditcardprice` (.14), and `total.menuqty_cnt` (.26). A menu dictionary counts as one item. A list contributes its length.
- FUNSD-TR149 uses ≥6 B-HEADER tags (19/149), ≥20 O tokens (52/149), ≥25 B-QUESTION tags (50/149), and ≥20 B-ANSWER tags (49/149). Counts use the parquet tag dictionary. These development choices define the sources and were not independently validated.

| Source | n | Optimized capacity | Optimized MI | MI Δ(.10) | MI Δ(.25) | MI Δ(1) |
|---|---:|---|---|---:|---:|---:|
| CORD | 100 | SSSSSSSS | SSSSSSHH | .0102804 | −.0035332 | −.0035332 |
| CORD ≤2 items | 73 | SSSSSSSS | SSSHHHHH | −.0044874 | −.0140405 | −.0140405 |
| CORD >2 items | 27 | SSSSSSSS | SSSSSSSS | .0331878 | .0225172 | .0165631 |
| FUNSD | 149 | SSSSSSSS | SSSSSSHH | .0226157 | −.0001306 | −.0006249 |

For identity, Soft wins all 64 points including both strata. For pooled codes, only short receipts retain a reversal after stratification, and only under MI matching. The strata are separate source laws with their own TV limits and MI calibrations. Menu count is an assumed shared context for this diagnostic. The pooled receiver does not receive it. The 27-document stratum is particularly small.

### Paired document bootstrap

Each of 2,000 draws per dataset samples whole documents with replacement, rebuilds all 16 probabilities and uses the same draw across conditions. Each draw re-solves the decoder LPs and recalibrates actual MI. Optimized intervals condition on the full-sample candidate pool and repeat selection within it. They omit uncertainty from discovering that pool. Operating points were chosen for this analysis. Intervals are pointwise 95% percentiles with linear interpolation.

| Dataset | Code | δ | Capacity Δ [95% CI] | Actual MI Δ [95% CI] |
|---|---|---:|---:|---:|
| CORD | identity | 0 | 0.04400312 [0.03182489, 0.05091275] | 0.05232439 [0.04133622, 0.05813994] |
| CORD | identity | 0.1 | 0.02817890 [0.01496921, 0.03767268] | 0.03626026 [0.02411635, 0.04450902] |
| CORD | optimized | 0 | 0.03153184 [0.01866973, 0.03854543] | 0.02805690 [0.01877327, 0.03558487] |
| CORD | optimized | 1 | 0.01457921 [0.00503711, 0.02624232] | -0.00353318 [-0.00912003, 0.00754508] |
| FUNSD | identity | 0 | 0.03995362 [0.03058266, 0.04723876] | 0.04777950 [0.03952776, 0.05394071] |
| FUNSD | identity | 0.1 | 0.02859848 [0.01852099, 0.03736721] | 0.03603382 [0.02677308, 0.04390126] |
| FUNSD | optimized | 0 | 0.02968949 [0.02118042, 0.03728548] | 0.03591307 [0.02058829, 0.04452207] |
| FUNSD | optimized | 1 | 0.01877167 [0.01097941, 0.02688197] | -0.00062489 [-0.00899898, 0.00743842] |

Both optimized MI intervals at δ=1 include zero. Hard wins 1,296/2,000 CORD draws and 1,119/2,000 FUNSD draws at that point. At δ=0 both optimized intervals favor Soft. No confidence interval for a crossover location is inferred.

## Numerical audit

Across 245,466 HiGHS solves the maximum primal residual was 9.565 × 10⁻¹³, dual violation 3.323 × 10⁻¹⁰, absolute duality gap 5.401 × 10⁻¹⁶, joint TV excess 2.335 × 10⁻¹², and MI calibration error 1.423 × 10⁻¹² bits. Residuals here are rounded upward. A separate check of all 1,780 sweep rows used a two-sided absolute-value LP for both channels. The maximum distortion discrepancy was 3.30 × 10⁻¹⁶. Re-evaluating the finite pools without pruning gave identical optima. The 32,000 bootstrap rows reproduce all 16 intervals and match the seeded document draws.

## Computation and reproduction

For observation z and reconstruction y, the LP variable x(z,y) is their joint probability. Row totals equal P(z). Costs are posterior expected normalized Hamming losses. Dividing each nonzero row by P(z) recovers the stochastic decoder. Column totals induce the reconstruction law. The sum of positive column excesses over the source law is exactly joint TV. At δ=0 the columns match exactly, and at δ=1 the constraint is redundant. Scaling masses by 1,000 improves numerical conditioning. The decoder uses only received observations and the specified source law.

All channels are memoryless in the main sweep. BEC MI sums the entropy of every subset of transmitted coordinates weighted by the probability of receiving exactly that subset. Forty bisection steps determine ε. Direct entropy differences on the channel matrix check delivered MI. Maps list one hexadecimal output word per input in ascending binary order, preserving leading zeroes. In `per_unit_results.csv`, filter `record_type` to `document`, `point`, or `bootstrap`. Replicate counts are ordered from 0000 to 1111.

Run from this directory using Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3 and PyArrow 21.0.0.

```bash
CUDA_VISIBLE_DEVICES="" TMPDIR="$PWD" $SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python -B run_experiment.py --mode dev --workers 6
```

The command regenerates both CSVs and both JSON files. The report is a written analysis. Development mode opens two allowlisted dataset files, hashes their bytes, and parses them in memory. The access log records zero holdout opens. Confirmation requires a separate explicit Phase 5 switch and writes separately.

