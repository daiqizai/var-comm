=== [agy-codex Summary] ===
exit_code  : 0
session_id : 01a2c353-aa10-7151-8eb4-bcebc94efda9
workdir    : <WORKTREE>
sandbox    : read-only
result_md  : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-034248-4177769/result.md
full_log   : <ISOLATED_HOME>/tmp/agy-codex-runs/20261230-034248-4177769/exec.log
=== [Codex Result] ===
# R52-V1 independent forensic audit

## Binding verdict — `PASS_WITH_AMENDMENTS`

**The numerical results, cohort isolation, blind coded receiver and physical channel replay pass.** I found no invalidating implementation bug or experimental confound. Several scientific claims require qualification before publication, particularly multiplicity correction, adaptive superiority, evaluator jitter and the interpretation of the hybrid advantage.

All audit computations were read-only. No repository files were modified, and no GPU resources were used.

## 1. Independent numerical verification — PASS

I used the requested frozen Python 3.10.12 interpreter with `-I -B`, `py_overlay_r19`, NumPy 2.2.6 and SciPy 1.15.3.

I independently reconstructed the statistics from [r52_v1_per_image.csv](experiments/R52-V1_var_blind_adaptive_uep/r52_v1_per_image.csv), using direct bootstrap resampling with seed `20261233`, 10,000 draws and the original 64-photo ordering.

| Verification | Rows | Numerical fields | `max_abs_err` |
|---|---:|---:|---:|
| Aggregate metrics and telemetry | 27 | 582 | 0.0 |
| Four-SNR pooled metrics | 6 | 72 | 0.0 |
| Pooled paired contrasts | 5 | 30 | 0.0 |
| Per-SNR paired contrasts | 24 | 240 | 0.0 |
| **Total** | **62** | **924** | **0.0** |

**Exact result — `max_abs_err = 0.0` across all 924 numerical fields.**

Additional checks passed.

- All 1,728 per-image records were complete, uniquely keyed and correctly paired.
- All YN decisions matched their recorded probabilities and threshold definitions.
- All 24 exact McNemar tests, discordance counts and Holm-adjusted p-values reproduced.
- An independent integer-binomial-tail calculation differed from SciPy by at most `1.0842021724855044e-19` after Holm correction, attributable to floating-point rounding.
- All 142 numerical entries in the two main report tables agreed within displayed rounding precision.

### Recomputed pooled paired contrasts

| Adaptive minus | ΔYN, pp [95% CI] | ΔLPIPS [95% CI] |
|---|---:|---:|
| M0 | +5.08 [−3.13, +13.28] | −0.04024 [−0.05218, −0.02695] |
| M1 | +12.89 [+8.59, +17.19] | −0.11842 [−0.12369, −0.11236] |
| M2 | +24.61 [+17.97, +30.86] | −0.23416 [−0.25209, −0.21637] |
| M3 | +43.75 [+35.55, +51.95] | −0.39484 [−0.41551, −0.37428] |
| M4 | +34.77 [+26.17, +43.75] | −0.14239 [−0.16212, −0.12289] |

Pooling correctly preserves the original photograph as the independent sampling unit.

## 2. Cohort isolation — PASS

I independently reconstructed the historical exclusion permutations, read the other four exclusion manifests, applied the annotation eligibility rule, regenerated the deterministic SHA-256 ordering, reconstructed every target and distractor, and hashed only the selected image files.

| Check | Independent result |
|---|---:|
| Original COCO2017 validation population | 5,000 |
| Remaining after exclusion union | 1,543 |
| Eligible under the unified annotation rule | 1,030 |
| Exact ordered selection reproduced | 64/64 |
| Unique IDs, filenames and file hashes | 64/64 |
| Correct metadata, options and answers | 64/64 |
| Historical overlap | **0/3,057** |
| Locked confirmation overlap | **0/128** |
| R25 overlap | **0/80** |
| R50 overlap | **0/128** |
| R51 overlap | **0/128** |
| Actual image SHA-256 matches | **64/64** |

The R20 manifest SHA-256 prefix `f1e2727afc725ce5` also matches its original dossier.

The R52 runner correctly defers image-file hashing until after selection. No locked confirmation image was opened during this audit.

Two provenance qualifications apply.

- Six selected photographs appear in unlocked R20 FIT and six in unlocked R20 DEV. R20-C2 was deferred without GPU execution.
- The R50 implementation hashed eligible candidates before selection. All 64 R52 photographs satisfy that earlier candidate rule.

Consequently, “fresh” is valid relative to the five specified exclusion cohorts. A claim of universally previously untouched image files would be inaccurate.

## 3. Blind receiver and physical accounting — PASS

I inspected the receiver implementation, its compiled closure variables, its transitive reconstruction helpers and its header functions.

The [blind receiver](experiments/R52-V1_var_blind_adaptive_uep/run_r52_v1.py#L443) has exactly three arguments.

```python
blind_decode_coded_frame(y_hdr_18, y_pay_1074, sigma)
```

There is no transmitted mode, ground-truth token tensor, source-dependent cached reconstruction or oracle error flag in its accessible decoding inputs.

The empty-prefix fallback is source-independent. Exactness comparisons occur after decoding.

All eight header codewords passed noiseless round-trip testing, with minimum Hamming distance six. Four distinct coded modes are implemented.

| Mode | Physical allocation | Uses |
|---|---|---:|
| M0 | 18 header + 1,074 Polar | 1,092 |
| M1 | 18 header + 1,074 Polar | 1,092 |
| M2 | 18 header + 918 Polar + 156 soft MAP | 1,092 |
| M3 | 18 header + 1,074 joint Polar | 1,092 |
| M4 | 1,092 uncoded, separately configured | 1,092 |

All 1,536 active-arm records correctly charge 1,092 uses.

### Uniform evaluator verification

The official evaluation uses six-item batches for both padded anchors and active arms.

| Prior Only versus M1 | +1 dB | +2 dB |
|---|---:|---:|
| Exact coded prefixes | 64/64 | 64/64 |
| Maximum absolute LPIPS difference | 0.00e+00 | 0.00e+00 |
| Maximum absolute positive probability difference | 0.00e+00 | 0.00e+00 |
| Maximum absolute negative probability difference | 0.00e+00 | 0.00e+00 |
| YN flips | 0 | 0 |
| MCQ flips | 0 | 0 |

The specific R51 batch-size sensitivity check passes exactly. A broader numerical qualification appears in F3 below.

## 4. Frozen-weight CPU and Polar-SCL replay — PASS

I loaded both frozen checkpoints on CPU with strict state-dictionary matching, regenerated the VQ-VAE tokens for all 64 original photographs, independently reconstructed the VAR-d16 scale-six entropy ordering and PCA-2opt permutation, and regenerated the paired AWGN using seed `5210`.

| Checkpoint | Verified SHA-256 |
|---|---|
| VQ-VAE | `7c3ec27ae28a3f87055e83211ea8cc8558bd1985d7b51742d074fb4c2fcf186c` |
| VAR-d16 | `4f6151aad91c94e03e224dd7358d8389fa05301c0c291279566998efb54b0ecb` |

The independently reconstructed PCA-2opt distortion was `1.0197555723838845`, matching the stored `1.019756`.

I replayed every physical transmission using the repository codec. I also implemented a separate recursive min-sum list decoder with independent CRC verification. The two decoders produced matching payload and CRC-decision digests across all four replay partitions.

### Replayed CRC passes

Each fixed-arm cell contains 64 transmissions.

| Arm | −2 dB | 0 dB | +1 dB | +2 dB |
|---|---:|---:|---:|---:|
| M0 | 63 | 64 | 64 | 64 |
| M1 | 0 | 57 | 64 | 64 |
| M2 | 0 | 5 | 56 | 64 |
| M3 | 0 | 0 | 1 | 48 |
| Adaptive, reused | 63 | 57 | 64 | 64 |

### Physical decoder reconciliation

| Quantity | Independent result |
|---|---:|
| Unique fixed coded transmissions | 1,024 |
| First-image determinism replays | 4 |
| **Physical Polar-SCL calls** | **1,028** |
| Calls with `N_tx=1074` | 770 |
| Calls with `N_tx=918` | 258 |
| Correct physical header decisions | 1,026 |
| CRC passes | 618 |
| CRC-passing exact coded payloads | 618 |
| Fallbacks | 410 |
| **Observed undetected errors** | **0** |
| Coded-arm telemetry records verified | **1,280/1,280** |
| **Telemetry mismatches** | **0** |

The only two physical header misroutes occurred on image `481390` at −2 dB.

- M0 transmitted mode 0 and decoded mode 2.
- M1 transmitted mode 1 and decoded mode 3.

Both failed CRC and used the correct fallback. Adaptive inherits the M0 misroute. Its reported `63/64` header success is correct.

The additional four determinism replays all passed CRC and reproduced the decoded payloads.

## 5. Binding amendments for `AUDIT_AMENDMENT.md`

### F1 — Multiplicity and adaptive superiority · HIGH

The [research design](rounds/R52/R52_RESEARCH_DESIGN.md#L39) requires narrowing claims if header misrouting occurs or adaptive performance fails to establish superiority over the strongest fixed arm.

Both conditions apply.

The implementation performs Holm correction over 24 per-SNR YN tests. Pooled contrasts and LPIPS intervals receive no such correction, despite the runner's introductory claim concerning pooled Holm adjustment.

Adaptive versus M0 produces:

- **Pooled ΔYN = +5.078125 pp [−3.125, +13.28125]**.
- Strict-threshold ΔYN = +6.25 pp [−2.34375, +14.84375].
- Pooled ΔLPIPS = −0.0402424 [−0.0521825, −0.0269492].

My additional exploratory exact paired photograph-level sign-flip test gives `p = 0.262644` for pooled YN against M0. The four other fixed-arm comparisons remain significant under this exploratory five-comparison Holm analysis.

**Required amendment:** Withdraw any claim of confirmed pooled semantic superiority over the strongest fixed arm. Label pooled intervals and LPIPS results as nominal. Explicitly disclose that the planned broader multiplicity correction was absent.

### F2 — Adaptive reuse and physical decoder semantics · HIGH

The [adaptive selection implementation](experiments/R52-V1_var_blind_adaptive_uep/run_r52_v1.py#L657) is valid.

```python
res_ad = dict(res_by_mode[adapt_m])
res_ad["phys_polar_calls"] = 0
```

The policy is predetermined by SNR. It never selects using observed reconstruction quality or source correctness.

However, the 256 adaptive records reuse fixed-mode decoding. The four `ri == 0` replays account for the difference between the CSV sum of 1,024 and the summary total of 1,028.

**Required amendment:** Distinguish 1,024 unique fixed transmissions, 256 reused adaptive observations and four repeated physical calls. Clarify that the original determinism assertion checks mode and CRC, while this audit additionally verified payload identity.

For M2, `payload_exact` covers only the protected 660-bit coarse prefix. Its 156 uncoded fine-layer bits are outside CRC coverage. Anchor CRC and exactness fields are placeholders and should be displayed as N/A.

### F3 — Residual evaluator jitter · MEDIUM

Although the requested anchor comparison is exactly reproducible, adaptive and selected fixed arms share the same reconstructed tensor while occupying different evaluator batch positions.

| SNR | Reused arm | Nonzero LPIPS differences | Maximum absolute difference |
|---|---|---:|---:|
| −2 dB | M0 | 21/64 | 1.1921e−7 |
| 0 dB | M1 | 13/64 | 1.1921e−7 |
| +1 dB | M1 | 14/64 | 5.9605e−8 |
| +2 dB | M2 | 16/64 | 5.9605e−8 |
| **Total** | | **64/256** | **1.1921e−7** |

All other recorded evaluator fields matched exactly across these adaptive duplicates.

**Required amendment:** Restrict the zero-jitter claim to the verified anchor comparison and the elimination of differing evaluation batch sizes. Disclose the negligible residual LPIPS variation. No substantive conclusion changes.

### F4 — Hybrid versus M1 interpretation · HIGH

I independently calculated the direct fixed M2 minus fixed M1 comparison at +2 dB.

| Metric | Difference | 95% CI | Additional evidence |
|---|---:|---:|---|
| YN | **0.00 pp** | [−10.94, +10.94] | 6/6, p = 1.0 |
| Strict YN | 0.00 pp | [−10.94, +10.94] | 6/6, p = 1.0 |
| LPIPS | **−0.01632** | [−0.02152, −0.01115] | Nominal improvement |
| MCQ | +4.69 pp | [−3.13, +12.50] | 5/2, p = 0.453125 |
| DINO | +0.02139 | [−0.00326, +0.04792] | Unconfirmed |

R51 reported a positive YN estimate of +5.47 pp and strict +2.34 pp. R52 reports zero for both.

**Required amendment:** Replace “replicates R51's exact pattern” with “replicates the direction of the nominal LPIPS benefit, with semantic superiority remaining unconfirmed.” Treat MCQ and DINO gains as descriptive. Zero observed YN difference establishes neither equivalence nor absence of a meaningful effect.

### F5 — M2 versus M3 outage decomposition · HIGH

The +1 dB semantic advantage is verified at +62.50 pp, with Holm-adjusted `p = 4.3655745685100555e−11`.

At +2 dB, the comparison gives +10.9375 pp, 10/3 discordances, raw `p = 0.09228515625` and **Holm-adjusted `p = 1.0`**.

The image-level decomposition is particularly important.

| M3 outcome at +2 dB | N | M2 − M3 net YN successes | Mean ΔLPIPS |
|---|---:|---:|---:|
| M3 CRC failure | 16 | +7 | −0.540922 |
| M3 CRC success | 48 | 0 | **+0.013058** |

All seven net semantic gains occur on M3 outages. Among the 48 jointly successful frames, M3 has better mean LPIPS.

**Required amendment:** Attribute the realized overall advantage to outage resilience under these particular allocations. Avoid claiming intrinsic hybrid fine-layer superiority or general dominance over joint digital coding.

### F6 — CSI, header scope and statistical independence · MEDIUM

The [report](experiments/R52-V1_var_blind_adaptive_uep/REPORT.md#L40) correctly discloses perfect TX-side SNR knowledge. Retain this limitation and explicitly include known receiver noise variance.

The design describes five header-addressable modes. The executed receiver implements four coded modes, with modes 4–7 invoking fallback and M4 evaluated separately without a header. The third header bit is constant across the four valid transmitted modes.

The same standard-normal noise vector is reused across arms and SNRs for each photograph.

**Required amendment:** Describe four-mode blind coded routing, a separately configured uncoded comparator, perfect CSI assumptions and paired common-noise evaluation. Replace “four SNRs independently” with “all four per-SNR comparisons survive Holm-24 correction.”

### F7 — Protocol, provenance and compute accounting · MEDIUM

Document the following departures and qualifications.

- Planned `N=128`, batch 3, executed `N=64`, batch 6.
- Stale runner docstrings, cohort function names and logging still reference the superseded configuration.
- Six unlocked R20 FIT and six unlocked R20 DEV overlaps.
- R50 candidate-stage hashing predates R52 selection.
- R52-V1 consumed `11.7333 + 17.6018 = 29.3351` GPU-min, including the cancelled attempt.
- The two R52 tracks consumed `47.8418` GPU-min against the original round design cap of `22.0`. The updated queue reconciles to `359.9268/360.0` cumulative GPU-min, leaving `0.0732`.

The documented rolling ceiling arithmetic passes. The original round-level allocation was exceeded and requires explicit disclosure.

### F8 — Threshold sensitivity and supported conclusions · MEDIUM

The 1,728 records contain 26 positive-probability ties and 11 negative-probability ties. Strict scoring changes 26 paired outcomes across ten photographs.

All 11 Holm-significant primary per-SNR YN contrasts remain significant under strict scoring.

The strongest supported semantic finding is adaptive superiority over M4.

| SNR | ΔYN | Exact McNemar p | Holm-24 p |
|---|---:|---:|---:|
| −2 dB | +42.19 pp | 1.118e−7 | 1.900e−6 |
| 0 dB | +34.38 pp | 5.948e−5 | 8.921e−4 |
| +1 dB | +37.50 pp | 8.430e−6 | 1.349e−4 |
| +2 dB | +25.00 pp | 1.450e−4 | 0.00202942 |

These four comparisons are supported.

## 6. Final scientific disposition

| Claim | Disposition |
|---|---|
| Five-exclusion cohort isolation | **PASS** |
| Genuine blind four-mode coded routing | **PASS** |
| Exact 1,092-use accounting | **PASS** |
| Complete numerical reproducibility | **PASS** |
| Frozen-weight CPU channel replay | **PASS** |
| Adaptive superiority over M4 at all four SNRs | **SUPPORTED** |
| Adaptive pooled LPIPS advantage over M0 | **SUPPORTED, nominal** |
| Adaptive pooled YN superiority over M0 | **UNCONFIRMED** |
| Hybrid semantic superiority over M1 at +2 dB | **UNCONFIRMED** |
| Intrinsic hybrid superiority over joint digital coding | **UNSUPPORTED** |
| Universal zero evaluator jitter | **REQUIRES QUALIFICATION** |
| Complete preregistered multiplicity compliance | **REQUIRES AMENDMENT** |

**Final binding verdict — `PASS_WITH_AMENDMENTS`.**

Preserve the original source and numerical artifacts. Incorporate F1–F8 into `AUDIT_AMENDMENT.md` before representing R52-V1 as scientifically closed.

**Audit boundary:** Full frozen-weight CPU token extraction and coded-channel replay completed. Fresh neural image reconstruction and Qwen2-VL, LPIPS and DINOv2 evaluator inference were `NOT_RUN`. Their recorded outputs were independently audited for numerical consistency, pairing and statistical reproducibility.
