# R28-C1 — Independent Cross-Model Forensic Audit

**Binding verdict — `INVALID_OR_KILL_STOP` / `KILL_STOP_RESOURCE_BREACH` UPHELD.**

**Scientific certification — DENIED.** S1 exceeded its cumulative deadline. S2–S5 remain `NOT_RUN`. No external-transfer conclusion is admissible.

**Custody finding — No evidence of CONFIRM peeking. Absolute physical-seal certification withheld.** The supplied evidence supports continued scientific preservation of CONFIRM, subject to independent custody verification before reuse.

## 1. SHA-256 ledger — 8/8 PASS

Independently recomputed every listed byte count and SHA-256 digest. All match `sha256_ledger.json:9–43`.

| Artifact | Bytes | Recomputed SHA-256 |
|---|---:|---|
| `PILOT_REPORT.md` | 4,286 | `31c5aa15f108a27da46f56c8fa88686e7bd93b1827c6205ee6cae780535f5f45` |
| `access_receipts.jsonl` | 1,655 | `80cf5767b3f95d6c9819783a01be004cb122672ce21d8a2f3da46f37bea2430c` |
| `compute_charge.jsonl` | 597 | `f20473f088a6256acb7cbd7a43f6639642070dc9f635d4460aba39e2b47f7f39` |
| `pilot_summary.json` | 5,857 | `f288928a70757cc20d267f0cfc0ef3b95fddd09529944bd7bea5e4a28ffaac70` |
| `replay_r28_c1_from_disk.py` | 26,593 | `189e160e0228ebbf915f72de595e05f7b71f0101f05744fa538fd7b2f25b8252` |
| `run_r28_c1.py` | 175,459 | `2aeb826739f66b55e653f99916e7286113819602a96f5adc5d88f5a659672e73` |
| `run_r28_c1_supervisor.py` | 3,417 | `98e39a4f1b3790d4b3b1da1999b851ae821c7363e4a8545c2cc8b4f6c21f2625` |
| `supervisor_start_receipt.json` | 307 | `12aa8eb6264ab080916c2e2e76b737f7b04639d882c65f482a27817e423f6c63` |

External, non-self-embedding ledger, 1,419 bytes — `fd8f0c843e9f541741d7d01d8efa9f657e340201cdbe76c31aba52abeb7140d6`.

Recursive inventory found exactly three additional files under `__pycache__/`. All predate launch and match independent in-memory compilation of their corresponding sources byte-for-byte after the 16-byte cache header.

| Unlisted cache | Bytes | SHA-256 |
|---|---:|---|
| `run_r28_c1.cpython-310.pyc` | 125,343 | `45302b87458dad83290b59947c8596a57ad76a3f567fd314956f54e21aafec4a` |
| `replay_r28_c1_from_disk.cpython-310.pyc` | 20,595 | `41eb6cf86f86d101292081c3d01fc76dcad28d71fd52b1feb905c346638dd07b` |
| `run_r28_c1_supervisor.cpython-310.pyc` | 2,970 | `d886500cf24523006ef47f514249fe704b1e6fb8414dd2529426edf3e2e26cd3` |

No unlisted scientific output. **Present-file integrity passes. Original execution-receipt immutability fails verification under §3 below.**

### Independent reference digests

| Reference | SHA-256 |
|---|---|
| `prepare_r28_c1_aloi_custodian.py` | `f226e89d9329ec35dcc16ce6e651452e9533ed2a38a4bf4305b8d66ad902d5ed` |
| `aloi_calib_manifest.json` | `ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331` |
| `aloi_confirm_manifest.json` | `a63f04267abe5a1a099b292a9607e0c119c05d22983d8b659a11741a6edc512a` |
| `R28_adversarial_review.md` | `a94d92744abc02d55cb37e27ee564b8dc69c95b5266ad9ec9cc85e54eb85c949` |
| `R28_S2_amendment_codex.md` | `0430bcf1b14b3229617ae27fc5458920e25451e21d17977334aab347150f0600` |

Subsequent citations use **RUN**, **SUP**, **REPLAY**, **CUST**, **REV**, **AMD** for the respective runner, supervisor, replay, custodian, review and amendment files identified above.

## 2. Offline custody and non-contamination

### Split reconstruction — PASS

Independently ranked all 1,000 numeric IDs by SHA-256 of the prescribed ASCII string, breaking ties numerically. Verified every manifest row, class index, canonical path, angle, view index, positive byte count and digest format.

| Check | CALIB | CONFIRM |
|---|---:|---:|
| Exact prescribed ranks | 1–100 | 101–200 |
| Objects | 100 | 100 |
| Views/object | 72 | 72 |
| Image records | 7,200 | 7,200 |
| Distinct image digests | 7,200 | 7,200 |
| Declared image bytes | 186,728,992 | 187,703,567 |

**Object overlap = 0. Image-digest overlap = 0.** The complementary 800 IDs occupy ranks 201–1000.

Evidence — both manifests `:2–72124`, CUST `:133–149,261–285`, RUN `:85–89,746–753`.

Both manifests `:108–120` agree on the official URL, expected and verified length **1,913,379,328 bytes**, research-only terms and recorded archive SHA-256 `4439e76259179587935e7b124b89e83ef703fb4b5d74fe040bd7f097975cc34f`. Archive bytes were deliberately inaccessible to this audit. That digest is attested, not independently recomputed.

### Custodian limitations

- CUST `:164–229` skips reserved members before extraction, checks 57,600 skipped members and verifies both selected grids. Physical non-extraction is supported by source and manifest attestations. Independent filesystem verification was outside authorization.
- CUST `:102–138` hashes the complete archive before ranking. This necessarily processes raw archive payload bytes. Ranking precedes selective image extraction. The stronger literal claim of never reading any reserved payload byte is unsupported.
- CUST `:168–169` strips leading dots and slashes before testing traversal, potentially concealing unsafe member names. Validate original member names before normalization.
- CUST `:31,287–307` incorporates 1,033 seconds of prior attempts and records an after-the-fact `within_cap` flag. The private charge receipt is outside scope. The cumulative 1,800-second custody cap remains unverified.

### CONFIRM firewall — qualified finding

`access_receipts.jsonl:1–5` contains exactly five events. The sole CONFIRM event is `DENIED_PRE_S2_CONFIRM_SEALED` at 67.042425 seconds. RUN `:234–244,871–877` raises before opening that manifest. The remaining S1 accesses concern the checkpoint and CALIB, including 100 verified CALIB records and eight decoded samples (`:879–924`).

RUN `:187–193,1498–1518,3601–3611` unlocks CONFIRM only upon entering S3 after S2 success. `pilot_summary.json:167–168` records `false` and `null`. No S2/S3 artifacts exist.

**No observed unauthorized CONFIRM, archive, reserved or historical holdout access. No evidence of outcome leakage. Recorded historical holdout count remains 0/18.**

However, REV `:275–281` requires independently enforced physical isolation and attempted-open logs. RUN `:195–244,297–302,805–807,912–914` implements voluntary string guards and ordinary file reads. SUP `:30–66` establishes environment variables without demonstrating independent mount restrictions, network isolation or syscall auditing. The holdout count is initialized and exported as a constant (RUN `:361–362,3664`).

Both manifest access timestamps predate launch, including CALIB despite its documented subsequent reads. They cannot establish absence of access.

**Binding custody disposition — scientifically unpeeked on available evidence, absolute legal/protocol cleanliness uncertified.** Preserve CONFIRM sealed. Require independent custody evidence before authorizing reuse. Nothing observed establishes contamination warranting automatic replacement.

## 3. Resource breach and receipt provenance

### Independently reconciled accounting

| Metric | Result | Finding |
|---|---:|---|
| S1 cumulative wall | 85.0786 s | **BREACH +25.0786 s** |
| In-process total | 85.1029 s | Recorded |
| External total | 99.0417 s | Reported, +39.0417 s over S1 |
| External wall charge | 0.027512 GPU-h | Arithmetic verified |
| Pre-verification interval | 66.898097 s | Verified subtraction |
| Subsequent S1 work | 18.036175 s | Verified subtraction |
| External-minus-process tail | 13.9388 s | Verified subtraction |
| Recorded allocated peak | 0.3225 GiB | Below 16 GiB, incomplete sampling |
| Recorded reserved peak | 0.3340 GiB | Below 16 GiB, incomplete sampling |

Evidence — `supervisor_start_receipt.json:4–9`, `access_receipts.jsonl:1–5`, `compute_charge.jsonl:1–2`, `pilot_summary.json:123–168`.

The external start monotonic value matches across receipts. All five UTC/monotonic offsets reconcile within 38 microseconds. The wall charge recomputes as `99.0417 / 3600 = 0.0275115833333`.

**P0 — Immediate termination claim contradicted.** The first S1 verification receipt occurs at 67.042425 seconds. Checkpoint verification, manifest verification, CALIB reads and GPU equivalence work followed the deadline. SUP `:21–23,71–88` enforces only the global 705/719.5-second watchdog. RUN `:845–1064,3542–3548` contains no intervening S1 deadline check. This violates REV `:431–440` and contradicts `PILOT_REPORT.md:7,38`.

The 66.898097-second interval includes imports, thread checks, CUDA initialization and allocator configuration. Individual import costs and cold-PFS causality are uninstrumented. The interval is established. Its exclusive attribution to filesystem latency is unproven.

**P0 — Failure-path resource measurements are incomplete.** RUN `:339–350,964,1021,1064,3565–3585` skips CUDA event completion and peak sampling when the equivalence function raises. Consequently `gpu_s=0.0` is an accounting artifact. The reported peaks are the last sampled maxima, potentially excluding inference peaks. No memory breach is demonstrated, and lifetime compliance cannot be certified.

### P0 — Post-execution receipt reconstruction

The sealed files cannot be the unchanged outputs of the supplied runner.

1. RUN `:3565–3570` maps this `ValueError` to `ERROR` and `KILL_STOP_IMPLEMENTATION`. The subsequent total check tests 720 seconds and memory only (`:3627–3635`). It would miss the exceptional S1 deadline breach.
2. RUN `:3576–3589,3637–3669` does not generate the observed `secondary_error`, external elapsed field, detailed breach breakdown or ledger-level CONFIRM flag. The early-stop report template (`:3617–3625`) differs materially from the present report.
3. `compute_charge.jsonl:2` assigns `TOTAL.cap_s=60`, while `pilot_summary.json:163` assigns 720. SUP `:90–103` prints final elapsed time to stdout without persisting an independent completion receipt.
4. The reported external exit corresponds to **18:16:19.965458 UTC**. Filesystem modification times are **18:17:15.335591** for compute accounting, **18:17:15.353905** for the report, **18:17:27.221087** for the summary and **18:17:27.241191** for the ledger.

The resource reclassification is scientifically correct. The original raw receipt and independently verifiable amendment history are missing. REV `:413` immutability therefore remains unsatisfied.

**Retries and continuation:** One attempt is visible. No subsequent stage, retry or second allocation is evidenced. RUN `:3597–3598` truncates both logs on startup, preventing exhaustive retry certification. Work after the deadline is positively established. Further computation after the fatal exception is unevidenced.

## 4. Secondary failure and mandatory engineering corrections

### Exact observed equivalence failure

RUN `:967–997,1021` and `pilot_summary.json:126–128` establish

\[
\min_i\langle f_{\mathrm{processor},i},f_{\mathrm{GPU},i}\rangle
=0.9880949258804321<0.995.
\]

Shortfall **0.006905074119567867**.

Both branches share the same black-padded, PIL-bicubic 128×128 images. The reference executes `AutoImageProcessor` and ordinary model inference. The candidate executes FP32 antialiased bicubic interpolation to 256×256, clamps, crops to 224×224, normalizes and performs BF16-autocast inference.

The failed comparison therefore concerns **downstream preprocessing and inference precision jointly**. It does not isolate the alternative GPU 192→128 resize, tested separately at `:1022–1023`. Processor implementation, rounding, interpolation and BF16 contributions cannot be individually established from the surviving receipt.

Require CALIB-only factorial isolation of preprocessing versus model precision, frozen processor/configuration digests and per-sample diagnostics. Preserve the equivalence threshold unless prospectively amended.

### Latent blockers before any new execution

| Priority | Finding and required correction |
|---|---|
| P0 | **Deadline enforcement.** SUP `:71–88`, RUN `:321–332,1143–1144,1231–1243,1562–1563,2930,3509`. Enforce every cumulative stage externally, including shutdown margin. Replace optimistic throughput floors and fixed 28-second forecasts with measured conservative bounds. |
| P0 | **Verdict propagation.** RUN `:410–415,3090–3092,3535–3591,3679–3680`. `set_stop` ignores failures after the verdict becomes `PENDING_INDEPENDENT_AUDIT`, including potential S5 replay failures. Make failure precedence unconditional and return unsuccessful exit status. |
| P0 | **Exact amended S2/S3 decisions.** RUN `:104–110,1190–1198,1228,1624–1641` implements AMD `:9–28` conceptually. Floating-point means can reject equality or defeat priority ties. Independent counterexample `[662,662,661,661,661]` correct out of 7,200 per seed produces `0.09186111111111109`, below the computed lower bound despite totaling exactly 3,307. Use exact rational counts including fractional ties. |
| P0 | **Gate C matched policy.** RUN `:2954–2965` and REPLAY `:443–453` independently derive INT8 and FP32 policy rates. Freeze identical policy decisions for the matched fidelity comparison or obtain explicit prospective authorization for separate recalibration. |
| P0 | **Incomplete serialized evidence.** RUN `:2237–2299,2431–2452,2503–2516,2653–2660,3481–3503`. Direct erased-byte verification covers only 60 bursts on one primary seed. Full evaluation uses utility lookups. Packet streams and complete quantization metadata are discarded. Preserve reconstructible bytes, metadata and all schedule boundaries. Explicitly reconcile three transmitted RS blocks. |
| P0 | **Incomplete S5 exports.** RUN `:1346–1350,1406–1445,1540–1551,3455–3463,3495–3503`. Selected primary logits and aggregate histogram statistics omit mandatory calibration, diagnostic, nonprimary, likelihood, posterior and shuffle records required by REV `:390–415`. |
| P0 | **Incomplete self-replay.** REPLAY `:106–119,227–322,335–360,362–498`. Only H=16 is enumerated. Numerous fits, Acc1/Acc2/Acc3, objectives, per-seed decisions, Gate A seed criterion, RS results and packet-level reconstruction escape comparison. `track` (`:173–180`) also permits NaN differences to evade its comparison. Require finite checks, complete key/count coverage and exact discrete decisions. |
| P1 | **Degenerate cases.** RUN `:733–739,1863–1865,1900–1924,1993–1995,2782–2790` and REPLAY `:341–355` inconsistently abort, suppress or parse missing nonlinear quantities. Preserve zero denominators, failed fits and genuine zero gains without numerical false-positive seed passes. |

### Independent mathematical controls — PASS, theory only

Reconstructed the E/O channel probabilities using exact integers, independently aggregated every compatible histogram and verified probability normalization.

| H | Histograms | Six-stat classes | Full regime accuracy | Six-stat accuracy |
|---:|---:|---:|---:|---:|
| 4 | 330 | 329 | 0.743652344 | 0.740356445 |
| 8 | 6,435 | 6,105 | 0.825058007 | 0.784055608 |
| 16 | 245,157 | 194,769 | 0.907321394 | 0.781696528 |

The channel construction and conditional-shuffle weighting are mathematically consistent with RUN `:930–956,1688–1758`. Both decomposition identities and the interaction identity passed independent exact checks across 729 synthetic configurations (RUN `:2012–2031`, REV `:78–95`). The Gate A/B conjunctions match REV `:334–360`.

These checks establish no empirical ALOI utility, suppression or codec result.

## 5. R26 administrative closures — PASS

`PILOT_REPORT.md:40–43`, `pilot_summary.json:111–122`, RUN `:159–184` faithfully retain REV `:29–40`.

- **P1-2 — `CLOSED_BY_RESTRICTED_CLAIM`.** Cooperative RS(3,1) remains an analytical upper bound excluding inter-camera payload exchange, synchronization and associated latency. No deployable matched-total-resource claim.
- **P2-2 — `CLOSED_BY_DISCLOSURE`.** R25’s 83.83% receipt remains unavailable. R26’s separately charged 84.54% replacement differs by 0.71 percentage points. `PHASE_A_MIXED` retained.

Neither historical reproducibility nor cooperation bandwidth has been established.

## 6. Binding advisor-report disposition

Under REV `:440–457`, the exact permitted outcome is **`INVALID_OR_KILL_STOP`**, with specific cause **`KILL_STOP_RESOURCE_BREACH`**.

Recommended wording for `ADVISOR_REPORT_R25_R28_zh.md`:

> R28-C1 在 S1 阶段因累计墙钟时间超限终止，同时出现预处理等价性检查失败。ALOI-CONFIRM 未发现被启封或窥视的证据，但独立物理隔离和原始执行回执的完整性尚未获得充分认证。Law 22 与 Law 24A 的跨数据集迁移、机制分解、INT8 保真度及交织收益均未完成验证。保留 R26 的 `PHASE_A_MIXED` 结论，不得将本次资源终止解释为迁移成功、迁移失败或光学工作点不适用。

Retain R25’s conditional Bayesian observation and R20’s exploratory waveform improvement at their existing evidentiary levels. C2 remains `DEFERRED_SOFT_FEC_NOT_RUN`. C3 remains `KILLED_DESIGN_PERCEPTUAL_SEARCH_NOT_RUN`.

### Fresh authorization prerequisites

1. New prospective authorization and budget. No R28 retry, retrospective deadline relaxation or uncharged warm-up.
2. Independent physical custody verification, restricted mounts, attempted-open logging, complete offline charge and signed source/model/configuration registration.
3. Correct all P0 findings above and qualify preprocessing using CALIB alone.
4. Preserve AMD eligibility, frozen \(H=16,w=0.23\), complete receiver/control matrix, exact-M1 reporting, paired bootstrap and R26 restrictions.
5. Demonstrate bounded end-to-end runtime before CONFIRM release. Preserve append-only attempt receipts, independently recorded supervisor completion and immutable raw artifacts.
6. Require complete fresh disk replay and independent CPU reconstruction within \(10^{-12}\), with exact discrete agreement, before any scientific promotion.

**Final certification — resource kill upheld. External transfer remains unverified. CONFIRM remains presumptively scientifically clean and must stay sealed pending independent custody qualification.**

---

**Audit compliance:** Specified frozen Python 3.10.12, CPU-only, `OMP_NUM_THREADS=1`, bytecode writes disabled. Consolidated independent verification measured 1.5320 seconds wall and 1.4565 seconds CPU, excluding preliminary inspection. Zero Git commands, file writes, GPU allocations, image decodes, archive accesses, reserved-lock accesses or historical holdout inspections. No experimental runner or replay execution.