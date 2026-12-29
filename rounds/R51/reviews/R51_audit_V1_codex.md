=== [agy-codex Summary] ===
exit_code  : 0
session_id : 01a2c317-55a5-7370-8f22-e7a853b986ae
workdir    : <WORKTREE>
sandbox    : read-only
result_md  : <ISOLATED_TMP>/agy-codex-runs/20261230-023655-865609/result.md
full_log   : <ISOLATED_TMP>/agy-codex-runs/20261230-023655-865609/exec.log
=== [Codex Result] ===
# R51-V1 Independent Forensic Audit

**Binding verdict — `PASS_WITH_AMENDMENTS`**

**Exact `max_abs_err = 0.0` across all 1,467 audited numerical summary fields.**

The fixed-arm experimental results are numerically reproducible. Independent CPU replay recovered every coded-arm telemetry record, with zero undetected CRC-16 errors. However, the report requires substantial methodological amendments concerning header ambiguity, decoder accounting, protocol deviations, and scientific interpretation.

## 1. Strict holdout and cohort isolation

| Independent check | Result | Verdict |
|---|---:|---|
| COCO2017 validation population | 5,000 | PASS |
| Historical exclusion reconstruction | 3,057 | PASS |
| Historical overlap | 0/3,057 | PASS |
| Locked confirmation overlap | 0/128 | PASS |
| R25 FIT+DEV overlap | 0/80 | PASS |
| R50-V1 overlap | 0/128 | PASS |
| Remaining candidate population | 1,671 | PASS |
| Eligible after geometric filtering | 1,158 | PASS |
| Unique selected IDs and filenames | 128/128 | PASS |
| Exact selection order | 128/128 | PASS |
| Target, distractor, MCQ options and answers | 128/128 | PASS |
| JPEG SHA-256 verification | 128/128 | PASS |
| Unique JPEG hashes | 128/128 | PASS |

The primary `manifest_clean_coco.json` path is absent. The runner correctly resolves the existing [R20 manifest](rounds/R20/manifests/coco_r20_var_manifest.json), whose SHA-256 prefix `f1e2727afc725ce5` matches the original R20 dossier.

I independently reconstructed the historical exclusions, geometric eligibility, deterministic SHA-256 ordering and question-generation rules. All selected records matched exactly.

[run_r51_v1.py, lines 185–190](experiments/R51-V1_var_e2e_hybrid_map_crc16/run_r51_v1.py#L185) correctly defers image hashing until after selection.

**No locked confirmation image was opened or hashed.**

Two qualifications apply.

- The selected cohort shares 17 images with unlocked R20 FIT and seven with unlocked R20 DEV manifest entries. R20-C2 was deferred without GPU execution. These overlaps violate none of the four specified exclusions.
- All 128 belonged to R50's 1,222 eligible candidates, whose implementation hashed candidates before selection. R51 is fresh relative to the specified evaluation cohorts. Claims that these files were previously untouched would be inaccurate.

## 2. Exact numerical recomputation

Executed with the requested frozen Python 3.10.12 interpreter, `-I -B`, `py_overlay_r19`, NumPy 2.2.6 and SciPy 1.15.3.

I independently implemented direct indexed bootstrap resampling, using seed `20261231`, 10,000 draws, exact integer-binomial McNemar probabilities and Holm adjustment.

| Audited component | Numeric fields | Maximum absolute error |
|---|---:|---:|
| 33 aggregate rows, means and telemetry rates | 429 | 0.0 |
| Aggregate bootstrap CI endpoints | 462 | 0.0 |
| 30 detailed telemetry records | 180 | 0.0 |
| 36 paired contrasts, differences and discordances | 180 | 0.0 |
| Paired bootstrap CI endpoints | 144 | 0.0 |
| Exact two-sided McNemar probabilities | 36 | 0.0 |
| Holm-36 adjusted probabilities | 36 | 0.0 |
| **Total** | **1,467** | **0.0** |

Additional checks passed.

- All 4,224 per-image records form complete, unique 128-image groups.
- All four YN decision columns reproduce exactly from their probabilities.
- All 300 inspected numerical entries in the active-arm Markdown tables match their prescribed rounding.
- The independently reconstructed PCA-2opt geometry is `1.0197555723838845`, matching stored `1.019756`.

### Principal paired results

Differences are first arm minus second arm. YN differences and intervals are percentage points.

| Comparison | dYN [95% CI] | W→C / C→W | Exact p | Holm-36 | dLPIPS [95% CI] |
|---|---|---:|---:|---:|---|
| A3a−A1, 0 dB | +10.16 [1.56, 18.75] | 23/10 | .03508 | 1 | −.04207 [−.04765, −.03669] |
| A3b−A5, 0 dB | −0.78 [−8.59, 7.03] | 13/14 | 1 | 1 | +.00455 [.00121, .00799] |
| A3b−A5, +1 dB | +7.81 [0, 15.63] | 18/8 | .07552 | 1 | +.00460 [.00186, .00730] |
| A3b−A5, +2 dB | +4.69 [−2.34, 11.72] | 14/8 | .28628 | 1 | +.00166 [−.00120, .00453] |
| B5−B1, +1 dB | −3.13 [−10.94, 4.69] | 12/16 | .57159 | 1 | +.02991 [.00387, .05950] |
| B5−B1, +2 dB | +5.47 [−2.34, 13.28] | 17/10 | .24779 | 1 | −.02015 [−.02360, −.01671] |
| B3−B2, +2 dB | −1.56 [−8.59, 6.25] | 11/13 | .83882 | 1 | −.00127 [−.00463, .00208] |
| B3−B4, +2 dB | +2.34 [−4.69, 9.38] | 12/9 | .66362 | 1 | +.00040 [−.00223, .00295] |

Exactly **seven of 36** contrasts survive Holm correction. All seven favor B1 over weaker coarse-protection allocations at 0 or +1 dB.

## 3. Independent codec verification

I independently constructed the polar generator matrix \(G=F^{\otimes n}\), verified every mother-code basis vector against the implementation, and checked the complete information-to-shortened-coordinate submatrix.

| \(N_{\rm tx}\) | \(N_m\) | Payload + CRC | Shortened coordinates | Nonzero forbidden entries |
|---:|---:|---:|---:|---:|
| 240 | 256 | 168+16 | 16 | 0 |
| 432 | 512 | 240+16 | 80 | 0 |
| 840 | 1024 | 660+16 | 184 | 0 |
| 924 | 1024 | 660+16 | 100 | 0 |
| 1080 | 1024 | 660+16 | 56 repeated | Valid |

The natural-order generator is lower triangular. Freezing every input coordinate at or above \(N_{\rm tx}\) guarantees that every omitted output coordinate is zero. The 1,080-use implementation correctly repeats the initial 56 coordinates.

Additional independent verification included polynomial division for CRC-16, generator-matrix encoding, 15 noiseless round trips and an independently implemented recursive min-sum SCL decoder matching all 90 additional noisy tests.

### Actual frozen-weight CPU replay

I loaded the frozen VQ-VAE and VAR-d16 checkpoints on CPU, independently reconstructed the source tokens and Scale-6 entropy ordering, regenerated the paired AWGN, and replayed the coded transmissions.

| Physical decoder block | 0 dB | +1 dB | +2 dB | Undetected |
|---|---:|---:|---:|---:|
| A7 P432 | 127/128 | 128/128 | 128/128 | 0 |
| B1 P1080 | 120/128 | 128/128 | 128/128 | 0 |
| Shared P840 | 0/128 | 23/128 | 123/128 | 0 |
| B2 P240 | 0 attempts | 21/23 | 121/123 | 0 |
| B5 P924 | 12/128 | 118/128 | 128/128 | 0 |

**All 2,304 coded-arm telemetry records reproduced exactly.**

- Physical decoder calls — **1,682**
- CRC-passing physical decodes — **1,305**
- Undetected errors — **0**
- Telemetry mismatches — **0**

### Channel-use accounting

| Arms | Physical allocation | Total |
|---|---|---:|
| A1, A3a, A3b, A5 | 36 × 12 | 432 |
| A7 | Polar 432 | 432 |
| B1 | 12 + 1080 | 1,092 |
| B2 | 12 + 840 + 240 | 1,092 |
| B3, B4 | 12 + 840 + 20 × 12 | 1,092 |
| B5 | 12 + 924 + 13 × 12 | 1,092 |

**All active-arm budgets pass.** Regime A retains its explicitly error-free coarse prefix.

## 4. Hostile methodological stress-test

### F1 — Header ambiguity and receiver knowledge · HIGH

[run_r51_v1.py, lines 272–284](experiments/R51-V1_var_e2e_hybrid_map_crc16/run_r51_v1.py#L272) implements two information bits repeated six times each.

| Arm | Mode ID |
|---|---:|
| B1 | 0 |
| B2 | 1 |
| B3 | 2 |
| B4 | 3 |
| B5 | 2 |

**B3 and B5 transmit identical mode headers despite incompatible payload boundaries.**

The receiver cannot distinguish P840+240 from P924+156 through this header alone. Furthermore, the header routine returns equality with the transmitted mode, which implements an oracle correctness check when handling header errors.

Independent regeneration confirmed **1,920/1,920 correct header decisions**, so the erroneous-header branch never affected these measurements.

**Required amendment:** Restrict the results to individually configured fixed-arm simulations. Withdraw any claim that this experiment demonstrates a self-identifying five-mode adaptive receiver. Future adaptive evaluation requires unambiguous signaling and receiver decisions derived entirely from received observations.

### F2 — Decoder-count and telemetry semantics · HIGH

[REPORT.md, line 15](experiments/R51-V1_var_e2e_hybrid_map_crc16/REPORT.md#L15) incorrectly describes 2,304 physical Polar decodes.

There are 2,304 coded **arm records**, comprising 1,451 passing records and 853 fallback records. The shared P840 decoder and conditional B2 fine-layer decoding produce 1,682 actual decoder calls.

Also:

- A1/A3a/A3b/A5 and anchors use placeholder CRC and exactness flags.
- B3/B4/B5 exactness covers their coded coarse payload only.
- B2 exactness requires both coded blocks.

**Required amendment:** Correct the decoder denominator, label uncoded CRC entries `N/A`, define exactness separately for each arm and describe zero undetected errors as an empirical observation.

### F3 — Scale-6 selection, pairing and fallback · PASS

No realized selection or noise-pairing bug was found.

- B2's `dec_ord_p840[:14]` correctly reconstructs the transmitter's `pos14` whenever the prefix is exact. Every accepted P840 prefix was exact.
- B2/B3/B4 share their P840 realization and final 240 noise coordinates.
- B3 and B4 share the same fine observations and posterior.
- B5 correctly uses the first 924 payload coordinates and remaining 156 coordinates.
- B1 uses all 1,080 payload coordinates.

B2's four fine-only CRC failures were independently identified.

| SNR | Image IDs |
|---|---|
| +1 dB | 297084, 242060 |
| +2 dB | 446206, 520871 |

Every one reproduced the corresponding B1 intact-prefix evaluation exactly.

The implementation does use transmitter-ground-truth equality to select cached exact-prefix computations. These shortcuts are mathematically reproducible from correctly decoded tokens. They should be disclosed and removed from a deployment-oriented receiver implementation.

### F4 — BF16 evaluator jitter · CONFIRMED

B1 at +1 and +2 dB has identical recorded scores across both SNRs.

| Image | Prior_Only | B1 | Consequence |
|---|---:|---:|---|
| 488710, negative Yes probability | 0.500000 | 0.46879063 | YN failure → success |
| 255536, MCQ correctness | 1 | 0 | MCQ success → failure |

For image 488710, the absolute LPIPS difference was `2.9802322387695312e-08`.

Across all 128 images, 42 positive probabilities and 51 negative probabilities differed, producing the single YN decision change. The evidence supports the stated batch-dependent numerical explanation. Definitive causal attribution to BF16 would require controlled evaluator reruns.

Within-SNR active comparisons share batch size 10, substantially reducing this concern.

### F5 — Threshold sensitivity · HIGH

There were 58 positive-probability ties and 18 negative-probability ties. Switching to strict positive `>0.5` changed exactly 58 paired outcomes.

| Comparison | Standard dYN | Strict dYN | Strict exact p | Strict Holm |
|---|---:|---:|---:|---:|
| A3a−A1, 0 dB | +10.16 | +10.16 | .02945 | .85403 |
| B5−B1, +2 dB | +5.47 | +2.34 | .69004 | 1 |
| B3−B2, +2 dB | −1.56 | **+0.78** | 1 | 1 |
| B3−B4, +2 dB | +2.34 | +1.56 | .83181 | 1 |

All seven originally Holm-significant results remain significant.

**Required amendment:** Explicitly disclose that B5's apparent semantic advantage falls below the design's four-percentage-point threshold under strict scoring. B3 versus B2 reverses direction.

### F6 — B5 superiority and causal attribution · HIGH

The report attributes B5's advantage over P840 alternatives primarily to five coarse-prefix outages at +2 dB.

The paired image-level decomposition contradicts this explanation for YN.

| Comparison | Total net YN gains | From five P840 outages | From 123 P840 successes |
|---|---:|---:|---:|
| B5−B2 | +2 | +1 | +1 |
| B5−B3 | +4 | +1 | +3 |
| B5−B4 | +7 | +1 | +6 |

The LPIPS mechanism differs. Among the 123 P840 successes, B5 has **worse** mean LPIPS than B2, B3 and B4 by `0.00803`, `0.00935` and `0.00977`, respectively. Its overall LPIPS ranking benefits substantially from avoiding coarse outages.

Additional exploratory +2 dB paired tests give B5 versus B2, B3 and B4 exact YN probabilities of `.8450`, `.5413` and `.2478`. All three corresponding LPIPS intervals include zero.

**Required amendment:** Retain B5's nominal LPIPS improvement over B1. Describe its semantic ranking as descriptive and remove the unsupported causal attribution for YN.

### F7 — Protocol deviations and multiplicity · HIGH

The [R51 research design, lines 46–54](rounds/R51/R51_RESEARCH_DESIGN.md#L46) specifies an all-digital joint P1080 comparator carrying 15 Scale-6 tokens. The executed B2 uses separate P840 and P240 blocks carrying 14 fine tokens.

The design also lists 1,173 eligible images, whereas the independent reconstruction confirms 1,158.

Furthermore, B5's P924 allocation is absent from the written primary comparison specification.

**Required amendments:**

1. Record the comparator substitution and eligible-pool correction explicitly.
2. Classify the P924 finding as exploratory unless independently timestamped prospective registration exists.
3. State that the originally specified joint-digital comparison remains `NOT_RUN`.
4. Clarify that Holm-36 applies to McNemar tests. The reported LPIPS intervals are pointwise, without familywise adjustment.

### F8 — Scientific claim calibration · REQUIRED

| Claim | Audit disposition |
|---|---|
| A3a reproduces R50's +10.16 pp estimate | **Supported as point-estimate replication.** R50 had 17/4 discordances and R51 has 23/10. R51 Holm p=1. |
| Discrete MAP superiority confirmed | **Unsupported.** No Regime-A contrast survives Holm-36. |
| A3b versus A5 indicates a directional trade-off | **Acceptable as exploratory.** Semantic superiority remains unresolved. |
| B3 versus B2 establishes semantic equivalence | **Unsupported.** The CI permits meaningful effects in both directions. Token count, protection and fallback also differ. |
| B3 versus B4 isolates MAP versus MMSE | **Supported for realized successful headers and matched fine observations.** |
| B5 significantly improves LPIPS over B1 at +2 dB | **Supported by the nominal paired interval.** |
| An adaptive B6→B1→B5 strategy is established | **Unsupported.** B6 and −2 dB belong to R50, and adaptive switching was never evaluated here. |

## 5. Binding disposition

**`PASS_WITH_AMENDMENTS`**

The archived fixed-arm measurements qualify as reproducible experimental evidence. I found no numerical aggregation error, realized codec failure, holdout contamination or noise-pairing defect that invalidates those measurements.

The strongest defensible conclusions are:

- Coarse-prefix protection produces robust semantic gains at the tested low-SNR operating points.
- P924+SoftMAP13 improves nominal paired LPIPS relative to P1080 at +2 dB.
- Semantic superiority of the hybrid design remains unconfirmed.
- Native Joint-MAP replicates R50's point estimate without achieving multiplicity-corrected confirmation.
- A deployable adaptive mode-selection system remains unverified.

**Audit scope:** Full frozen-weight CPU token extraction and coded-channel replay completed. Full neural re-evaluation of Qwen2-VL, LPIPS and DINOv2 was `NOT_RUN`.

**Preservation:** All six R51-V1 artifact SHA-256 hashes were unchanged before and after inspection. No repository files were modified. The required amendments above are supplied for `AUDIT_AMENDMENT.md` without writing that file.
