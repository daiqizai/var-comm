# R27-P1 Independent Cross-Model Forensic Audit

**Verdict — `UPHOLD KILL_STOP-S2`**

**Disposition — ARCHIVE. No Round 28 advancement.**

The primary scientific rejection is independently reproducible. Both inversion gates fail with statistically significant effects in the opposite direction. However, the pilot violated its stage deadlines, reserved-VRAM limit and immediate-stop requirement. Its causal mechanism claims exceed the evidence.

## 1. Evidence integrity and physical firewall

| Audit item | Independent finding | Status |
|---|---|---|
| SHA-256 ledger | 7/7 hashes and byte sizes match, 768,409 bytes | PASS |
| File coverage | All experiment files covered except the ledger itself | PASS |
| Manifest SHA-256 | `0c2f9cd1ae291d9c59e0631dc2b49de5ae49237851b6a2f67a4ff45ce5331078` | PASS |
| Cohort separation | 52 distinct speakers, 328 distinct utterances, paths and audio hashes | PASS |
| Locked holdouts | No prohibited access identified in runner source. Historical `0/18` remains independently unverified | QUALIFIED |

Sources — `sha256_ledger.json:1–45`, `r27_p1_speech_manifest.json:1–3338`, `pilot_summary.json:266–292`.

**Firewall findings**

- The offline splitter deterministically partitions 33 dev-other speakers into 8 FIT, 20 EVAL and 5 reserved. Audio download tasks originate exclusively from authorized speaker lists. Reserved metadata is handled separately. `prepare_r27_p1_speech_splits.py:92–135,137–222`.
- The permitted manifest contains exactly FIT_OTHER 8/48, EVAL_OTHER 20/120, FIT_CLEAN 8/64 and EVAL_CLEAN 16/96 speakers/utterances. All six pairwise speaker intersections are empty. `r27_p1_speech_manifest.json:24–50,532–533,1734–1735,2376–2377`.
- The runner's sole split manifest is the authorized speech manifest. No executable access to the reserved lock or `.tar.gz` appears. S1 additionally reads and verifies all listed audio, including FIT. The diagnostic restart reloads EVAL audio without repeating the SHA checks. `run_r27_p1.py:44–51,1376–1434,1564–1574,2926–2947`.
- The splitter substitutes metadata/API downloads for the contracted archive verification. Its Parquet SHA is a constant, with no corresponding downloaded-archive digest verification. Locked-speaker extraction also lacks an explicit assertion that exactly 16 locked identities were discovered. `prepare_r27_p1_speech_splits.py:28–34,63–90,244–266`; `R27_adversarial_review.md:54–56`.

No locked holdout, reserved lock, audio, model weight or unauthorized file was opened during this audit. The evidence supports structural isolation. It cannot independently establish historical filesystem access or validate all 328 external audio digests.

## 2. Compute compliance — FAIL

The contract requires cumulative deadlines of 90/300/450/630/720 seconds, peak VRAM ≤24 GiB and immediate termination on the first failed gate. `R27_adversarial_review.md:49–65`; `run_r27_p1.py:6–12,53–76`.

| Attempt | Last logged local time (s) | Peak allocated GiB | Peak reserved GiB | Finding |
|---:|---:|---:|---:|---|
| 1 | 91.160961 | 20.104103 | 25.824219 | S1 and reserved-memory breach |
| 2 | 90.657299 | 20.104128 | 25.824219 | S1 and reserved-memory breach |
| 3 | 91.740000 | 19.963000 | 24.500000 | S1 and reserved-memory breach |
| 4 | 300.097360 | 11.057058 | 28.316406 | S1, S2 and reserved-memory breach |
| 5 | 18.237109 | 3.252053 | 5.628906 | Post-kill S3 retry |
| 6 | 104.169157 | 8.534134 | 22.056641 | Post-kill S3/S5 |

Source — `gpu_charge.jsonl:1–25`.

- **Total charged wall time passes on the recorded accounting.** Final cumulative time is `697.5364723886921 s`, leaving `22.46352761130788 s`. Summed phase walls are `690.3085183071718 s`, GPU events `690.292803955078 s`. The final logged phase ends at `696.7561231061443 s`. `pilot_summary.json:2327–2335`; `gpu_charge.jsonl:25`.
- **Stage compliance fails.** Attempt 4 records S1 `PASS` at `92.55436156783253 s` against 90 s. Primary S2 finishes locally at `298.37042185105383 s`, cumulatively `571.9604218510538 s`. CLEAN S2 overruns the local 300 s deadline. S3 diagnostic work continues through `696.7561231061443 s`, exceeding 450 s. S4 was never executed. S5 finishes within 720 s. `pilot_summary.json:28–55`; `gpu_charge.jsonl:16–25`.
- **S2 timing is misattributed.** The summary's `7.222514635883272 s` wall and `17.36973608378321 s` cumulative values belong to Attempt 5's S3 encoding phase. The restart selects `saved_charge[-2]` without checking its stage. `run_r27_p1.py:2883–2889`; `gpu_charge.jsonl:20`; `pilot_summary.json:52–56`.
- **VRAM accounting understates the maximum.** The runner enforces allocated memory only. The actual all-attempt peaks are `20.104127883911133 GiB` allocated and `28.31640625 GiB` reserved. The summary reports `11.057058334350586 GiB`. `run_r27_p1.py:158–190,2846–2848`; `pilot_summary.json:2332–2335`.
- Attempts 1–3 are reconstructed from embedded entries, including rounded Attempt 3 values. Its encoding phase reports 16.05 s while its endpoints differ by 16.06 s. The restart removes the prior budget exception and bypasses individual stage deadlines after Attempt 4. `run_r27_p1.py:60–74,114–124,2771–2778,2856–2858`; `gpu_charge.jsonl:11`.

**The total-cap result survives. The blanket resource-compliance claim does not.** Post-kill diagnostics violate the explicit immediate-stop contract regardless of remaining aggregate budget.

### Grouped Whisper cross-attention

The five-beam grouping is mathematically reasonable provided each utterance's beams share identical encoder K/V and beam ancestry stays within utterance. Query reshaping, scaling and output restoration are consistent with that assumption. `run_r27_p1.py:1457–1527,2949–3003`.

The equality test covers generated tokens on only four clean utterances, all from **one speaker, 1272**. It establishes neither bitwise equality of intermediate tensors nor zero ASR bias across masked speech, alternative batch shapes or all 4,464 records. The diagnostic restart installs the optimization without repeating the test. `run_r27_p1.py:1529–1557`; `r27_p1_speech_manifest.json:2376–2410`; `pilot_summary.json:23–25`.

Similarly, EnCodec's sequential-sum parity is recorded as exact on four utterances. The production grouped sum and batched decode exhibit respective differences of `2.086162567138672e-06` and `3.1851232051849365e-06`. `pilot_summary.json:293–305`; `run_r27_p1.py:1609–1678`.

**Restrict bit-exactness claims to the tested cases.**

## 3. Independent raw-log recomputation

I independently reconstructed the masks, edit-distance alignments, condition aggregates, speaker-clustered paired bootstraps and physical transient aggregates using the specified CPU-only Python environment. No experiment runner was executed.

### Coverage and numerical integrity

| Check | Result |
|---|---:|
| Raw rows / unique six-field keys | 4,464 / 4,464 |
| Schema fields per row | 27 |
| Duplicate or unexpected executed cells | 0 |
| Missing executed cells | 0 |
| NaN / Inf | 0 / 0 |
| Independently verified mask hashes | 4,464 / 4,464 |
| Independent normalized-transcript S/D/I disagreements | 0 |
| Maximum utterance-WER discrepancy | 0.0 |
| `hit_max_len_flag` | 0 / 4,464 |

The executed grid consists of 864 anchors, 2,880 OTHER Arm N rows and 720 OTHER Arm W rows. The contracted CLEAN Arm N grid is missing all **2,304** rows. Arm M and S4 are absent. Physical measurements have 2,160 edge and 1,437 steady observations, with missingness consistent with the reconstructed windows.

Sources — `per_utterance_raw.jsonl.gz:1–864,865–3744,3745–4464` (decompressed line numbers), `run_r27_p1.py:196–268,422–491`, `pilot_summary.json:1392,2028–2035`.

### Mask verification

All reconstructed periodic masks satisfy the exact framewise three-phase partition. The maximum absolute error is `0.0`.

| Markov regime | EVAL_OTHER delivery fraction | EVAL_CLEAN delivery fraction |
|---|---:|---:|
| M-1.5 | 0.332914968304 | 0.332404655770 |
| M-3 | 0.332524494276 | 0.331475978207 |
| M-9 | 0.333126143033 | 0.329768980400 |
| M-30 | 0.324021723106 | 0.331723625557 |

Maximum error from one third is `0.009311610227231981`, satisfying 0.01. CLEAN masks are independently regenerated from anchor lengths. CLEAN masked recognition remains unobserved. `run_r27_p1.py:234–268,1683–1718`; `pilot_summary.json:306–355`.

### Exact replay result

Using NumPy's seeded generator, seed `27001`, 10,000 paired speaker resamples and linear percentile intervals, I verified all 18 condition summaries, anchor duplicates, S2/S3 contrasts, available pooled comparisons, exclusions, physical contrasts and calibration-file headline copies.

**Machine-readable statistical `max_abs_diff = 0.0` across 1,949 numeric comparisons**, including 256 CI endpoint comparisons with repeated summary copies. All speaker counts agree.

Sources — `summary_tables.csv:1–19`, `pilot_summary.json:65–250,356–2317`, `fit_calibration_table.json:10–195`, `run_r27_p1.py:497–684`.

This establishes aggregation reproducibility from logged metrics. Waveform-level SI-SDR, LSD and RMS cannot be independently regenerated without audio and models.

### Report discrepancies

Of 373 numerical comparisons in the report's result tables and truncation audit, nine S/D/I entries disagree with correctly rounded independent values.

| `PILOT_REPORT.md` line | Corrected component deltas (pp) |
|---:|---|
| 99 | S −1.17 |
| 100 | S −2.38, D −0.07 |
| 101 | D +0.19 |
| 103 | S −1.20 |
| 104 | S −0.23, I +0.00 |
| 105 | D −0.51 |
| 107 | D −0.36 |

Maximum unrounded-to-printed discrepancy is `0.013065595716198156 pp` at line 100. Maximum discrepancy after rounding to displayed precision is `0.01 pp`. The principal WER and CI results reproduce.

Source — `pilot_summary.json:1023–1390`; `PILOT_REPORT.md:67–110,124–139,151`.

## 4. S1 anchor parity — scientific checks PASS

| Cohort | 8cb corpus WER | 4cb corpus WER | 2cb corpus WER |
|---|---:|---:|---:|
| EVAL_CLEAN | 3.293622985284% | 4.414856341976% | 8.479327259986% |
| EVAL_OTHER | 6.961178045515% | 9.069611780455% | 17.336010709505% |

CLEAN speaker-macro 2cb and 4cb WER are `8.390974138912878%` and `4.323903237006924%`. Their absolute differences from the supplied R20 targets are `0.0009741389128770095` and `0.003903237006923632 pp`.

Both corpus and speaker-macro monotonicity hold on both cohorts. Individual-speaker monotonicity is not universal. The report's corpus proximity claim of `≤0.09 pp` is slightly inaccurate for 4cb, whose difference is `0.09485634197617365 pp`.

Sources — `summary_tables.csv:2–5,16–19`; `pilot_summary.json:561–566`; `PILOT_REPORT.md:76`.

## 5. S2 inversion and Free-Packet Harm — decisively rejected

All differences below are corpus WER percentage points. Negative values favor dispersion.

| Contrast | Δ corpus | Paired 95% CI | Δ macro | Worse / better / tied |
|---|---:|---:|---:|---:|
| P-3 − P-30 | −1.528335564480 | [−2.245838117893, −0.954989390724] | −1.567690722060 | 1 / 19 / 0 |
| P-1 − P-30 | −2.945113788487 | [−3.796213365179, −2.187041059626] | −2.971621190026 | 0 / 20 / 0 |
| M-1.5 − M-30 | −1.762605979473 | [−2.446516814397, −1.050988975464] | −1.763768680146 | 2 / 16 / 2 |
| M-3 − M-30 | −1.450245426149 | [−2.141879012841, −0.767458986719] | −1.502849772974 | 4 / 16 / 0 |

The registered periodic threshold was +2.0 pp with ≥14/20 worse speakers. The Markov threshold was +1.5 pp with ≥13/20. Every primary comparison fails in the opposite direction. `R27_adversarial_review.md:59–62`; `pilot_summary.json:1023–1137`.

### Exact leave-out sensitivity

I exhaustively evaluated all 20 single-speaker, 190 two-speaker, 120 single-utterance and 7,140 two-utterance exclusions, retaining all corresponding phases/seeds.

| Contrast | Leave-one-speaker-out range (pp) | Largest Δ after removing two speakers | Largest Δ after removing two utterances |
|---|---:|---:|---:|
| P-3 − P-30 | [−1.663152963223, −1.261197548326] | −1.152808437577 | −1.317882299477 |
| P-1 − P-30 | [−3.072692491631, −2.710985384253] | −2.526367427030 | −2.698961937716 |
| M-1.5 − M-30 | [−1.942776404097, −1.615798922801] | −1.473015873016 | −1.515669515670 |
| M-3 − M-30 | [−1.613093135523, −1.304608019150] | −1.163663663664 | −1.245894212255 |

No tested exclusion reverses the sign. Excluding the single 35.155-second utterance yields respective deltas of `−1.567147105925`, `−3.019903912148`, `−1.967513154884` and `−1.612903225806 pp`.

Sources — `per_utterance_raw.jsonl.gz:865–3744`; `r27_p1_speech_manifest.json:986–989`; `pilot_summary.json:2175–2316`.

Zero recorded max-length flags make the exclusion replay identical. The flag uses batch output width and EOS detection, so it cannot exclude every shorter hallucination. `run_r27_p1.py:1123–1135`; `pilot_summary.json:2028–2174`.

### Free-Packet Harm

| Dispersed − Base-2cb | Δ corpus (pp) | Paired 95% CI | Worse / 20 |
|---|---:|---:|---:|
| P-1 | −6.269522534583 | [−8.850288139757, −4.362865670268] | 0 |
| P-3 | −4.852744310576 | [−7.114027278395, −3.054243129838] | 1 |
| M-1.5 | −5.165104863900 | [−7.325769988263, −3.419986570333] | 0 |
| M-3 | −4.852744310576 | [−6.983945980997, −3.128356328486] | 1 |

All four aggregate benefits survive every tested one- and two-speaker/utterance exclusion. Speaker 4570 nevertheless experiences harm under P-3 and M-3. Universal individual benefit is unsupported. `pilot_summary.json:1161–1206,1253–1298`; `per_utterance_raw.jsonl.gz:73–96,1297–1440`.

**Residual Markov confound.** M-30 receives `2.958097753977 kbps` empirically versus `2.998117357367 kbps` for M-1.5. The tolerance passes, but realized payload differs. As a secondary sensitivity check, restricting to utterances where the dispersed regime received no more enhancement frames than M-30 retains negative differences of `−1.084010840108 pp` for M-1.5 (50 utterances) and `−0.528735632184 pp` for M-3 (57 utterances). The exact periodic result remains the strongest rate-controlled evidence. `per_utterance_raw.jsonl.gz:865–3744`; `pilot_summary.json:309–329`.

**EVAL_CLEAN directional replication — `NOT_RUN`.** Its 16-speaker inversion win-count cannot be reported. `pilot_summary.json:1392`; `gpu_charge.jsonl:18`.

## 6. S3 mechanism attribution — partial diagnostics only

### Physical transients

Independent paired speaker bootstrap results reproduce exactly.

| Regime | Edge − steady LSD (dB) | Edge − steady RMS | Positive speakers |
|---|---:|---:|---:|
| P-30 | +1.601747715894 | +0.005460576864 | 20/20 |
| M-30 | +1.698114278794 | +0.005285790985 | 20/20 |
| Pooled | +1.649930997344 | +0.005373183924 | 20/20 |

Pooled LSD CI is `[1.576970599279, 1.717588393074] dB`. Pooled RMS CI is `[0.004731787303, 0.006100314701]`, corresponding to `+70.632230662916%` relative to steady RMS.

`pilot_summary.json:1740–1813`; `run_r27_p1.py:422–491`.

These measurements establish increased disagreement between N and W near transitions. They do not identify which waveform is closer to the original speech.

### Arm W and Arm M

- **W:** The 120-sample raised-cosine cross-fade is correctly centered at `320t`, spanning ±2.5 ms. Its dual continuous decodes depend on enhancement information unavailable to a real receiver during erasures. The fade anticipates boundaries, introduces mixtures with uncontrolled relative gain/phase, and has no explicit loudness matching. Reconstructed timing identifies 28 clipped terminal fades among 360 P-1 rows. `run_r27_p1.py:393–416,3035–3063,3079–3105`; `per_utterance_raw.jsonl.gz:3745–4464`.
- **M:** The implementation uses `floor(0.75*(mel_idx+0.5))`, introducing a 5 ms offset relative to a centered Mel timestamp at `10j ms`. Under that centered convention, the index advances on one quarter of interior frames. Separate feature extraction, hard switching and final-mask clamping introduce further potential differences. The arm was never executed. `run_r27_p1.py:2124–2169,3124–3157`; `pilot_summary.json:252–259`.

### Causal adjudication

Arm W retains a dispersed advantage of `−2.119589468987 pp`, CI `[−3.033578766654, −1.347992081448]`, with 19/20 better and one tie.

| Native N − waveform W | Corpus Δ pp | 95% CI |
|---|---:|---:|
| P-1 | −0.245426149041 | [−1.168432428339, +0.558788040531] |
| P-30 | +0.580098170460 | [−0.133295569342, +1.161974132911] |

`pilot_summary.json:1625–1647,1694–1739`.

An additional paired difference-in-differences estimate is `−0.825524319500 pp`, corpus CI `[−1.601675293053, −0.033288394361]`. Its macro CI crosses zero. This supports possible regime-dependent decoder effects while leaving the specific mechanism unresolved.

**Retract the asserted beneficial LSTM carryover and Whisper sub-phonemic interpolation as established causal conclusions.** Neither endpoint corpus comparison isolates H1, Arm M is missing, and no positive dispersed WER penalty exists to explain. `PILOT_REPORT.md:33–35,141–143`.

**Provenance defect.** All 2,160 post-kill N transient measurements were appended to existing S2 rows retaining `AUTHORIZED`. This contradicts the report's permanent diagnostic-label assertion. `run_r27_p1.py:3065–3077`; `per_utterance_raw.jsonl.gz:865,999,3744`; `PILOT_REPORT.md:116`.

## 7. S4 lethal baselines — `NOT_RUN`

`fit_calibration_table.json:1–10` contains a skip declaration and S2 statistics. No selected γ*, τ* or adaptive threshold exists.

| Baseline | Forensic finding |
|---|---|
| FEC-W9 | Full-block nominal rate arithmetic is correct. Nine frames contain 180 enhancement source bits for q3–4, encoded into nine 60-bit packets. Three survivors recover the block. Protected base plus coded enhancement equals `(20+60)×75 = 6,000 bit/s`. Short final blocks use `ceil(length/3)`. Actual coding and latency were untested. |
| Arm S | **Invalid receiver implementation as written.** EMA weights remain positive after an erasure, and the decoder multiplies them by the true current erased enhancement latent. This introduces unavailable information. |
| Arm H | Run-length gating uses received masks causally. No measured effectiveness. |
| Arm A | Past-only run estimator is causal. Its EMA fallback inherits Arm S's unavailable-latent defect. |
| Placebo | The derangement uses another regime's decision trace. No measured comparison exists. |

Sources — `run_r27_p1.py:271–370,1247–1255,2353–2461,2497–2518`.

The intended scoring grid uses FIT records, with EVAL throughput influencing calibration sample sizing. No executed calibration outcome exists to demonstrate leakage or superiority. `run_r27_p1.py:2574–2614,2634–2655`; `pilot_summary.json:260–264`.

Whether smoothing removes a penalty, adaptation beats the best fixed policy, or adaptation clears the shuffled placebo remains **unanswered**.

## 8. Final scientific disposition

**UPHOLD `KILL_STOP-S2`. Archive R27-P1.**

- **Survives:** On the measured EVAL_OTHER cohort and frozen pipeline, dispersion improves aggregate WER relative to long bursts under periodic and sampled Markov delivery. Dispersed enhancement also improves aggregate WER over Base-2cb. The primary results survive exhaustive small-outlier exclusions.
- **Narrow:** Physical edge disagreement is reproducible as a post-kill diagnostic. Universal interleaving claims, cross-cohort consistency, global bit-exactness, independently certified historical holdout isolation and full compute compliance are unsupported.
- **Retract:** Established H1/H2 causal attribution, beneficial LSTM carryover as demonstrated mechanism, and any implication that S4 mitigation or adaptive superiority was evaluated.
- **Correct before archival:** S2 timing, all-attempt memory reporting, post-kill field provenance and the nine erroneous printed S/D/I values.

The original counterexample fails its registered scientific gates. **R27-P1 earns no Round 28 Survivor Challenge slot.**