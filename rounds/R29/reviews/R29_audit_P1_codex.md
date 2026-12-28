# R29-P1 Independent Forensic Audit

**Binding verdict — `INVALID_CONFOUND_FOUND`**

**The numerical S2 stopping decision survives independent correction. The causal experiment fails forensic acceptance.** Whisper control tokens contaminate the scored transcripts and are subsequently re-injected as ordinary linguistic history. This invalidates the published WER comparison, causal interpretation, semantic-direction screen and S4 engineering conclusion.

All verification was read-only, CPU-only, using the specified Python interpreter with `OMP_NUM_THREADS=1`. No Git commands, file modifications, reserved-lock access or locked-holdout access occurred.

## 1. Integrity and resources

| Check | Independent result |
|---|---|
| SHA-256 and byte sizes | **7/7 exact**, 2,459,623 bytes |
| Attempt 1 charged | 532.0499 s |
| Attempt 2 external wall | 327.6977 s |
| Cumulative external wall | **859.7476 s = 14.329127 GPU-min**, PASS |
| Attempt 2 CPU | 227.7742 s = 3.796237 core-min |
| Peak allocated / reserved | 4.6796 / 6.3438 GiB, PASS for recorded attempt |

The report's 844.10 s is an intermediate measurement. The final external receipt governs. Both documented attempts are charged. Append-mode writes are implemented, but supervisor receipts are outside the SHA ledger. Attempt 1 CPU and memory telemetry are absent. Complete CPU compliance, historical append-only integrity and absence of undisclosed retries cannot independently be certified.

**Evidence** — `sha256_ledger.json:4–33`, `supervisor_receipts.jsonl:1–4`, `compute_charge.jsonl:1`, `run_r29_p1_supervisor.py:23–34,58–59,84–97`, `run_r29_p1.py:930–934,1064–1092`, `PILOT_REPORT.md:6`.

## 2. Sample and S1

- **240 unique utterances, 36 speakers**, 129 test-other and 111 test-clean. All 240 SHA-derived outage positions independently reproduced. Every outage spans 6,400 samples on the 320-sample grid. Minimum post-gap duration is **4.30 s**. Preselection precedes ASR in the implementation.
- **Speaker exclusion is incompletely evidenced.** The custodian reads prior CSV files without parsing their speaker IDs, silently tolerates missing metadata, and reports only 40 excluded speakers. Zero overlap against all three historical populations remains unverified. The manifest declares zero holdout access. This audit accessed **0/18**.
- One clean CTC alignment supplies immutable reference zones. All 240 encoder digest strings are distinct and valid. The implementation reuses cached tensors and checks their hashes afterward. Independent tensor-level verification is unavailable because tensors and condition-specific input hashes are absent.
- Stored S1 reproduces **140 substitution events, 113 utterances, 36 speakers**, including 123 clean-correct events across 102 utterances and 35 speakers. Marker removal yields **138 events, 112 utterances, 36 speakers**, including 121 clean-correct events across 101 utterances and 35 speakers. A stricter single-substitution, otherwise correct pre-gap/gap sensitivity retains **41 utterances across 25 speakers**. Event scarcity does not explain the failure.

**Evidence** — `r29_p1_speech_manifest.json:4–57,2474–2489`, `prepare_r29_p1_speech_custodian.py:39–75,128–132,215–242,277–296`, `run_r29_p1.py:539–576,610–628,652–698,749–778`, `per_utterance_results.jsonl:1–240`, particularly line 43.

## 3. Independent numerical replay

Independent dynamic programming reproduced **2,400/2,400** transcript alignments' stored metrics, including every zone and whole-utterance count. Independent speaker-frequency bootstrap used 20,000 PCG64 draws, seed `20261229`, sorted speakers and linear percentiles.

**`max_abs_diff = 0.0 ≤ 1e-12`** across all 32 published contrast records, WER values at their stored four-decimal precision, and numeric S4 gate fields. Unrounded WER differs from rounded JSON by at most `4.788162387825423e-05` percentage points.

| Published contrast, pp [95% CI] | ALL 240 | Natural gap 113 |
|---|---:|---:|
| Late C2−C1 | −0.152 [−0.954, 0.623] | 0.000 [−1.342, 1.347] |
| Late C2−C3 | −0.457 [−1.719, 0.751] | −0.326 [−2.098, 1.365] |
| Late C3−C1 | 0.304 [−0.735, 1.343] | 0.326 [−1.068, 1.829] |
| Early C2−C1 | 2.112 [0.939, 3.288] | 4.262 [2.405, 6.231] |
| Early C2−C3 | 0.151 [−2.112, 2.219] | 2.295 [−0.888, 5.243] |
| Late C4a | 0.913 [−0.148, 2.031] | 0.651 [−0.865, 2.326] |
| Late C4b | 1.218 [0.155, 2.370] | 1.629 [0.000, 3.732] |
| Late C4c | 1.370 [0.295, 2.553] | 0.977 [−0.533, 2.963] |
| Late CTC | 0.152 [−0.479, 0.794] | −0.326 [−1.466, 0.730] |
| Late deletions | 0.500 [−0.886, 2.072] | 0.000 [0, 0] |
| Late insertions | −0.071 [−0.221, 0.000] | 0.000 [0, 0] |

All remaining published early controls, wrong-history contrasts, confidence bounds, macro estimates and denominators matched exactly. Reference timestamps themselves cannot be reconstructed from the exported rows, which contain zone counts only.

**Evidence** — `run_r29_p1.py:112–181,272–345,786–868`, `pilot_summary.json:18–68,82–540`, `per_utterance_results.jsonl:1–240`.

## 4. Fatal decoder and intervention confound

### 4.1 Control-token leakage explains the WER anomaly

**Every C1 and C2 transcript starts with `STARTOFTRANSCRIPT NOTIMESTAMPS`.** C3 contains both markers twice in 239/240 utterances. C4a and C5A/B double them in 238/240. C4c doubles them in all 240.

The decoder concatenates prefix IDs with generated IDs before decoding. Its `skip_special_tokens=True` fails to remove these markers in the recorded outputs. Normalization converts them into scored words. Prefix extraction then lowercases and re-tokenizes the leaked control words.

The suppression lists are consulted, with beginning suppression restricted to `P <= 2`. Suppression cannot remove already supplied prefix IDs. Casing, contraction and numeric normalization contribute additional errors, but the marker defect explains the headline discrepancy.

| Whole WER, ALL 240 | Published % | Markers removed and realigned % |
|---|---:|---:|
| C1 clean | 12.1538 | **6.1338** |
| C2 erased | 15.7202 | **9.7509** |
| C3 corrected | 18.6670 | **6.6017** |
| C4a | 21.7782 | 9.7888 |
| C4b | 25.4964 | 19.5270 |
| C4c | 20.8549 | 11.3064 |
| CTC clean | 6.1465 | 6.1465 |
| CTC erased | 10.3832 | 10.3832 |

C1 errors fall from 961 to 485 over 7,907 words. C3's apparent deterioration reverses. These are retrospective scoring sensitivities. Removing markers cannot undo their influence during generation.

**Evidence** — `run_r29_p1.py:105–109,387–397,433–445,485–527,643–689`, `per_utterance_results.jsonl:1–3,43,64,105,221`, `pilot_summary.json:301–310`.

### 4.2 History and boundary failures

- **C3** replaces the entire clean-aligned prefix. C1/C2 pre-gap prefixes differ in 26 utterances. Twenty-one outages overlap no aligned reference word. Line 43 counts control markers as substitutions for `OF A`. Line 64 collapses to `LUKE 2`. Lines 113 and 211 produce boundary fusions `FEELABLE` and `SHESTIM`.
- **C4a** uses reference-derived boundaries and discards unanchored boundary insertions. Line 148 produces `VALIDAND`. It is an oracle-assisted diagnostic.
- **C4b** forces one timestamp without enforcing subsequent timestamp progression or acoustic cropping. At least 43 transcripts repeat an entire pre-gap prefix of three or more words. Line 82 repeats `SORRY` 21 times. Line 106 duplicates ten pre-gap words.
- **C4c** independently re-encodes audio slices. Marker removal changes its late excess from +1.370 to +0.913 pp.
- **Architecture** is honestly disclosed in JSON. Full-utterance Whisper and separate wav2vec2 CTC do not establish matched streaming lookahead, output deadlines or identical-encoder CTC. S3/control decoding also precedes the S2 gate.

**Evidence** — `run_r29_p1.py:589–631,652–691,709–721,888–928,953`, `per_utterance_results.jsonl:20,43,64,82,106,113,125,145,148,154,211,227`, `R29_adversarial_review.md:161–186,199`.

## 5. S3 semantic-direction audit

The exported **231 pairs, 142 aligned, 85 opposite, four ties, +24.6753 pp** reproduce exactly from stored labels. Late counts reproduce at 27/15. Embedding weights were outside authorized scope.

**The claimed nonliteral blinded assessment fails.**

- The Boolean `or` permits an injected literal on one substituted side. **16 pairs** contain such a literal substitution. Eighteen contain an injected vocabulary word on either side.
- **17 pairs** contain leaked control markers. Four late aligned votes arise from those markers in a single utterance.
- Thirteen of 42 late pairs contain forced-prefix material. Excluding these leaves 16 aligned versus 13 opposite, **+10.345 pp**, speaker-bootstrap CI **[−29.412, +52.000]**.
- Requiring two generated, nonliteral substitutions leaves **19/17** overall, +5.556 pp, and **3/4** late, −14.286 pp. The seven late comparisons are predominantly phonetic or orthographic variants.
- Genuine artificial-prefix susceptibility appears in `NURSE` versus `CAPTAIN` and the repeated kitchen/heat hallucination. Neither establishes natural semantic persistence. The fixed-domain embedding screen is unblinded.

**Evidence** — `run_r29_p1.py:348–375,678–684,723–747,878–886,921`, `s3_divergent_substitutions.json:15–27,366–404,444–456,509–521,600–612,1549–1561,1822–1873,2251–2263,2810–2822,2966–2978`, `per_utterance_results.jsonl:3,49,127,137,159,171,177`, `R29_adversarial_review.md:194,197`.

## 6. Surviving finding and binding disposition

**The narrow offline natural late null survives.** Marker removal preserves all C1/C2 early and late content-substitution counts. Late natural excess remains **−0.15220700152207 pp** overall (41 versus 42 substitutions over 657 words), and **0.000 pp** in the corrected 112-utterance cohort (12 versus 12 over 306 words). Alternative optimal edit-path tie-breaking preserves the late result.

Early excess is less robust. Alternative tie-breaking reduces the overall estimate to +1.207 pp [−0.146, +2.424]. The natural-gap late interval also admits effects above the +1 pp threshold. Definitive temporal decay and universal absence of persistence are unsupported.

**Retract S4 sufficiency.** Corrected overall CTC-erased WER exceeds C2 by **+0.6323510813 pp**, violating the 0.5 pp tolerance. The separate-encoder limitation independently prevents matched-control certification.

**Evidence** — `per_utterance_results.jsonl:1–240`, especially `10,20,41,43,49,52,91,116,156,173,181,211,234`, `run_r29_p1.py:125–136,890–917`, `R29_adversarial_review.md:192–199`.

### Recommended text for `R29_summary_zh.md`

> **R29-P1：INVALID_CONFOUND_FOUND，维持停止投入。** 独立复算全部已报告统计量，按存储精度最大绝对误差为 0。发现 Whisper 控制标记泄漏至评分文本并被重新注入解码历史，污染 WER、历史干预和语义方向检验。清除标记并重新对齐后，全样本及修正后的自然替换子集在恢复后 2–4 秒的内容词替换超额仍分别为 −0.152 和 0.000 个百分点，均未达到 S2 门槛。仅保留该离线描述性负结果。撤回因果中介、确定性时间衰减、S3 语义持续性及 S4 工程充分性结论，不外推至共享编码器流式系统。