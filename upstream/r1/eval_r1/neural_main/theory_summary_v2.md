# Theorem 1 with RV2 rescue

The frozen QP 24 P-frame fit fixes the payload and compares continuous grants. The 1,008 data RE model excludes pilots. The packet experiment uses integer TBS and 952 data RE at a 1,024 RE grant.
Payload 2452.1884 bits, Base fraction 0.636425, common MCS offset index 4. Monolithic and Base framing add 32 bits each. Detail retains the original 64-bit cost. PLH searches η from 0.5 to 0.995 in steps of 0.005 subject to 12 bits/RE. It uses the entire grant on either feedback branch. IR solves n₁ + E[e₁] n₂ = 1,008 at each of 67%, 75% and 80% and takes the lowest failure probability. Its peak exceeds the common charge whenever the ACK probability is positive, up to numerical precision.

With a shared SINR draw, h = E[min(e₁, e₁₂)] and b = E[e₁ − min(e₁, e₁₂) + (1 − e₁)e_det]. Writing A = ln(D_H/D_F) and L = ln(D_B/D_F), strict improvement requires h + bL/A < min(h_IR, h_G0). This implies lower hold probability because bL/A is nonnegative. The grid uses the original exponential distortion fit.

Maximum charge residual 3.41e-13 RE. Reference integration uses 1,536 Legendre nodes over ±9σ. Direct GH15 took 0.0487 ms per three-outcome prediction. Its single-shot BLER mean and maximum absolute errors were 0.01963 and 0.13093.

## Winning σ values in dB by μ

All 494 cells include σ = 0, 0.1 and 0.25 through 6 in steps of 0.25. The robust columns require margins above 10⁻¹⁰ in both hold and expected log MSE. The strict column compares excess costs without tolerance and can include negligible numerical tails.

| μ | Robust vs best IR and G0 | Strict vs best IR and G0 | Robust vs IR75 and G0 |
|---:|---|---|---|
| 0 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 1 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 2 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0, 0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 3 | 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 4 | 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 5 | 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 6 | 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 2.75, 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 7 | 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 | 3, 3.25, 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 8 | 5, 5.25, 5.5, 5.75, 6 | 5, 5.25, 5.5, 5.75, 6 | 3.5, 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 9 | 5.75, 6 | 5.75, 6 | 3.75, 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 10 | — | — | 4, 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 11 | — | — | 4.25, 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 12 | — | — | 4.5, 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 13 | — | — | 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 14 | — | — | 4.75, 5, 5.25, 5.5, 5.75, 6 |
| 15 | — | — | 5, 5.25, 5.5, 5.75, 6 |
| 16 | — | — | 5.25, 5.5, 5.75, 6 |
| 17 | — | — | 5.5, 5.75, 6 |
| 18 | — | — | 5.5, 5.75, 6 |

`dominates` covers 157/494 points.

`strict` covers 157/494 points.

`dominates75` covers 234/494 points.

## Integer TBS check

This second grid uses the same source and a 1,024 RE ceiling including 72 pilots. Each packet adds a 32-bit header and takes the smallest MCS that fits. All PPV inputs use 8 × the arena byte capacity, including padding. PLH tests all 8-RE splits with η ≥ 0.5, with the same padded Base TB over 952 RE after a NACK. IR uses the nearest 8-RE first slot to 75% of each candidate data grant. The comparison takes the lowest hold among adjacent peak pairs from 1,024 through 1,360 in steps of 8 whose mixture gives exactly 1,024 expected RE with pilots. This theoretical mixture is separate from the fixed per-regime matched grants in the video experiment.

Maximum IR charge residual 1.14e-13 RE. The online rule uses GH15 through σ = 0.25 dB and a 0.1 dB grid out to ±7σ thereafter. Maximum error on the original single-shot grid is 9.35706e-06. Across all integer-grid candidates and outcome probabilities it is 7.35489e-05.

Robust wins total 308/494. Strict wins total 308/494.

| μ | Robust winning σ values |
|---:|---|
| 0 | 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 1 | 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 2 | 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 3 | 0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 4 | 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 5 | 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 6 | 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 7 | 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 8 | 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 9 | 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 10 | 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 11 | 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 12 | 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 13 | 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 14 | 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 15 | 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 16 | 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 17 | 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
| 18 | 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 5.75, 6.0 |
