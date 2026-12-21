# S2-PLH mechanism and conditional dominance

## Observation 1. Entropy synchronization

The conditional scale indexes a discrete CDF. A small feature perturbation can
cross a table boundary, changing the inverse rANS operation and potentially all
later symbols. Even when the CDF sequence agrees, different conditional means
can change the child state. The terminal state and byte cursor only certify
stream termination. They cannot certify reference equality.

The Gaussian KL diagnostic in `entropy_audit_r1.json` teacher-forces the first
TX residual. It is a local mismatch diagnostic, not a theorem about decode
failure. The free-running experiment independently checks exact termination.
At QP 32, σ = 0 gave 30/30 exact decodes. At σ = 0.00001, 27/30 streams
failed termination. The other three had different FP32 states. A different
float alone does not establish visible drift. See the separate quantized-state
and RGB8 comparisons in the session tracker.

## PPV approximation and conditional uncertainty

For n resource elements (REs), D independent complex layers consume Dn symbols.
For linear post-MMSE layer SINRs g, use

    C = Σ log₂(1 + g_l)
    V = Σ [1 − (1 + g_l)⁻²] / (ln 2)²
    e(k,n) = Φ((k − n C) / √(n V)).

C is in bits/RE and V in bits²/RE. Φ denotes the standard normal CDF.
This is the second-order normal approximation of Polyanskiy, Poor and Verdú
(2010), specialized to a sum of parallel complex AWGN channels. It omits
higher-order terms. The scalar predictor assumes two equal layers at effective
SINR Γ in dB, using g = 10^((Γ − Δ)/10). This reduction cannot reproduce
arbitrary unequal-layer dispersion. For Γ = μ + σ Z, Z standard normal, use
nine Hermite nodes scaled by √2 and weights divided by √π. All subslots see
the same sampled Γ. Integrate products of conditional probabilities before
averaging. Use the nested-failure approximation min(e₁,e₁₂) for IR and
conditional independence of the two separately coded PLH blocks given Γ.

Only AWGN informs the link offsets. Each MCS uses one reproducibly scrambled
random TB, 756 first-round REs and 252 additional RV2 REs. The sweep uses
independent complex Gaussian noise, max-log LLRs, py3gpp base graphs, CRC,
segmentation, Thangaraj encoding and rate matching. The local layered normalized
min-sum decoder uses factor 0.75 and at most 24 iterations. BLER counts errors
in the transmitted information block including CRC. Pilot bisection locates
the transition, then each of 11 SNRs receives 240 independent noise draws.
The combined curve always decodes the sum of RV0 and RV2 soft information.
We report both the shared per-MCS offset and separate offsets per redundancy
mode. The latter drive the controller. The leave-one-SNR-out score refits the
offset without that SNR. This check does not validate other block lengths,
codewords, channels or decoder implementations.

## Theorem 1. Exact dominance criterion at equal expected charge

Fix the source, B information bits, and common full, base and hold distortions
D_F < D_B < D_H. Let h be the PLH hold probability, b the probability of
base-only delivery and h_M the monolithic hold probability. Write
A = ln(D_H/D_F) and L = ln(D_B/D_F). At equal expected charged REs and zero
remaining horizon, PLH strictly improves both expected log distortion and hold
probability against both monolithic comparators if and only if

    h + b L/A < min(h_IR, h_G0).

**Proof.** Subtract ln D_F from each expected log distortion. The PLH excess
is h A + b L and the monolithic excess is h_M A. The common charge cancels.
Divide by A > 0. Since b L/A ≥ 0, the strict inequality implies h < h_M.
The reverse direction follows from strict log-distortion improvement. This
also proves the mean PSNR comparison for common peak intensity under the
same per-frame log convention. With continuation, augment A and L by the
corresponding expected positive next-frame log gaps times Φ_gop, provided
the same outcome costs apply to each mode. When hold is better than base,
evaluate the original objective directly.

The controller minimizes

    J = E[ln D] + Φ_gop(r) E[(ln D_next − ln D_next,full)₊]
        + λ_RE E[R_used]/n_max,
    Φ_gop(r) = Σ_{i=0}^{r−1} γ_gop^i.

All costs are in nats. The price is nats per normalized grant. A common
price does not impose equal expected resource consumption. The controller
uses empirical RGB8 MSE and an ε = 10⁻¹² floor solely for the logarithm.
No manufactured hold or partial distortion multiplier is used.

## Split condition

For D(B) = D₀ 2^(−βB), L = β B (1−θ) ln 2. For fixed total grant n_d,
set n₁ = η n_d and n₂ = (1−η)n_d. The first source rate relative to the
monolithic rate is θ/η before framing. Write e for the conditional first
error and d for the conditional detail error. Then h = E[e],
b = E[(1−e)d], R = n₁ + (1−h)n₂. At an interior optimum,

    0 = E[e' (A − L d) + L (1−e) d'] + λ_RE R'/n_max,
    R' = n_d h − n₂ h',
    ∂e/∂n = −φ((k−nC)/√(nV)) (k + n C)/(2 √V n^(3/2)).

Here φ is the standard normal density. Multiply the last derivative by n_d
for e' and by −n_d for d' with the respective block parameters. At fixed
expected charge, replace the price by a Lagrange multiplier and impose
stationarity also in n_d. Equivalently differentiate along the charge
constraint using dn_d/dη = −R_η/R_n when R_n ≠ 0. Boundaries and multiple
stationary points must be compared. At a smooth strict local minimum of the
reduced objective F, dη*/dθ = −F_ηθ/F_ηη. Monotonicity requires a sign
condition on the mixed derivative. PPV alone gives no such global sign.

## Numerical comparison and limits of a threshold claim

The source fit uses geometric mean full-frame distortion and unframed mono
bits at QP 0, 12, 24 and 36 on full-scale cal inter frames. The test point
uses QP 24, B ≈ 2452 bits and measured θ ≈ 0.6364. The base-only exponential
law is a modeling assumption. Actual measured base MSE is recorded separately.
To isolate the split, use the nearest nominal monolithic MCS offset for all
single blocks and its combined offset for IR. Mono and base add 32 bits each.
Detail adds 32 header bits and a 32-bit separate rANS flush allowance.
These are continuous PPV grants with a two-layer 64-QAM ceiling for split
blocks, not a discrete NR scheduler.

Every action has expected data charge N = 1008 REs and peak allowance 2N.
For IR, solve n₁ + E[e₁] n₂ = N for each η in {0.67, 0.75, 0.80}, refining
the last bracketed crossing and selecting minimum hold. For PLH, scan n₁/N
from 0.25 to 1 by 0.005, set n₂ = (N − n₁)/(1 − h), enforce η ≥ 0.5 and
the peak and modulation constraints, then minimize expected log distortion.
The field `etas` follows θ = [0.5, measured, 0.75]. Null means infeasible
on this mesh. The grid uses 1536-point Gauss-Legendre integration against the
Gaussian density truncated at ±9 standard deviations. These are numerical
optima on the stated grids. Dominance uses a 10⁻¹⁰ tolerance per metric.

For smooth conditional costs f and fixed allocations,

    E[f(μ + σZ)] = f(μ) + σ² f″(μ)/2 + O(σ⁴).

At a smooth optimized constrained branch apply this expansion to its
Lagrangian, including the charge multiplier. For the difference G between
PLH and a comparator a local crossing estimate is √(−2 G₀/G₂), only if
the signs oppose and the remainder is small. Neither sign is guaranteed.
At σ = 0 a reliable monolithic block already approaches the full quality
bound, but an overloaded known channel can still favor PLH. At μ = 0 dB
the fixed source overloads the mono grant even at σ = 0. At μ = 3 dB the
sampled strict wins occur from σ = 1.5 through 3.75 dB and then disappear.
At μ = 5 dB, σ = 2 dB, IR hold is about 0.00741 and PLH hold about 0.05971.
Thus neither a universal positive threshold nor unconditional high-uncertainty
dominance follows. The measured grid also contains split monotonicity
violations. Solver ties near zero BLER are not evidence of a unique split.
