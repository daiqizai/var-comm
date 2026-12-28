# R32-AUDIT — Independent forensic verdict

**R32-C3 survives independent reconstruction. R32-C1 fails mandatory resource certification, despite numerically reproducible diagnostic results.**

| Experiment | Binding audit verdict | Disposition |
|---|---|---|
| **R32-C3** | **`VALID_WITH_MINOR_NOTES`** | Uphold `CLOSED_FEVER_MOTIF_RARE` |
| **R32-C1** | **`INVALID_OR_KILL_STOP`** | Preserve diagnostic measurements. Withdraw formal qualification and resource certification |
| **R32-C2** | **`KILL_NOW_UPHELD`** | Zero recorded execution |

I performed the audit using the specified Python 3.10.12 runtime, entirely read-only and in memory. No Git commands, file modifications, network downloads, GPU inference, CONFIRM access or historical holdout access occurred.

## 1. Ledger and receipt integrity — PASS

| Verification | R32-C3 | R32-C1 |
|---|---:|---:|
| SHA-256 and byte counts | 7/7 | 13/13 |
| Supervisor chain | 3/3 | 6/6 |
| Stage chain | 7/7 | 9/9 |
| Attempt identities and sequence numbers | PASS | PASS |
| Monotonic timestamps | PASS | PASS |

**All 20 ledger entries and 25 chained receipt records verified.**

The private FEVER file independently matched `33,024,303` bytes and SHA-256:

`eba7e8f87076753f8494718b9a857827af7bf73e76c9e4b75420207d26e588b6`

One reproducibility detail matters. C3 stage receipt 5 uses integer histogram keys before JSON serialization. Naive lexicographical re-sorting of the decoded JSON produces a false digest mismatch. Restoring numeric keys reproduces the recorded digest exactly.

The ledgers establish internal artifact consistency. They provide no independent cryptographic attestation against wholesale replacement.

## 2. R32-C3 — `VALID_WITH_MINOR_NOTES`

### Independent raw-data reconstruction

I parsed every training record directly without importing either experimental runner. I reconstructed minimal annotated proofs using strict set inclusion and independently traversed the claim–page bipartite graph.

| Quantity | Independently reconstructed | Agreement |
|---|---:|---|
| Unique claims | 145,449 | Exact |
| SUPPORTS | 80,035 | Exact |
| REFUTES | 29,775 | Exact |
| NOT ENOUGH INFO | 35,639 | Exact |
| Quarantined | 0 | Exact |
| V | 109,810 | Exact |
| A | 19,776 | Exact |
| B | 3,273 | Exact |
| E₂ | 108,063 | Exact |
| E₃ | 109,230 | Exact |
| T | 2 | Exact |
| I₂ | 2 | Exact |

The 221,476 raw verifiable conjunctions reduce to 172,707 distinct conjunctions and **168,597 minimal annotated proofs**.

Both binding integer inequalities fail.

\[
200<19,776,\qquad 2,000<109,810.
\]

The S2 rarity stop and S3 skip were correct.

### Both motif claims are genuine

Claims **168808** and **168815** are distinct SUPPORTS claims with identical minimal sentence graphs.

| Center | Two leaves |
|---|---|
| `(Bhutan, 0)` | `(Limbu_language, 0)`, `(Limbu_language, 11)` |
| `(Nepal, 5)` | `(Limbu_language, 15)`, `(Limbu_language, 16)` |

Each has exactly six vertices, four edges, two disconnected components and degree sequence `[1,1,1,1,2,2]`.

Both genuinely instantiate \(K_{1,2}\sqcup K_{1,2}\). Their shared evidence structure further limits independent empirical support.

### Component dependence and bootstrap

All **777 component CSV rows** matched my independently reconstructed graph.

| Quantity | Independent result |
|---|---:|
| Unique annotated pages | 12,549 |
| Largest component | 83,815 |
| Largest component share | 76.3273% |
| Motif-bearing components | 1 |
| Leave-largest-out V | 25,995 |
| Leave-largest-out A | 3,611 |
| Leave-largest-out I₂ | **0** |

Independent PCG64(3203), 2,000 paired component draws produced:

| Ratio | Point estimate | 95% sensitivity interval |
|---|---:|---:|
| I₂/A | 0.0101133% | [0%, 0.0115462%] |
| I₂/V | 0.0018213% | [0%, 0.0021667%] |

**Bootstrap `max_abs_diff = 0.0`.** Both T ratios, bootstrap means and sample standard deviations also matched exactly. Of 2,000 draws, 748 omitted the giant component entirely.

I additionally verified the six-vertex fixture through independent integer enumeration. The corrected expected completion probabilities are 15.1845660% at M=20 and 14.4184315% at M=21.

### C3 accounting notes

The recorded 29.8047 seconds, 0.1103 CPU core-minutes, 276.273 MiB child peak RSS and 31.494913 MiB transfer are within their ceilings.

Two implementation limitations deserve disclosure.

- [Acquisition code](experiments/R32-C3_fever_proof_census/run_r32_c3.py#L118-L154) reconstructs HTTP header length and records the unusual `application/x-www-form-urlencoded` response type without enforcing an expected MIME type. The complete downloaded body nevertheless passes independent JSONL schema verification.
- [Supervisor](experiments/R32-C3_fever_proof_census/supervisor_r32_c3.py#L144-L225) measures child RSS and enforces the overall watchdog. Individual stage deadlines depend on child checks. Aggregate concurrent CPU and RAM enforcement is incomplete.

These limitations narrow resource-assurance claims. The independently verified finite-population rarity conclusion survives.

**Binding scientific disposition — `CLOSED_FEVER_MOTIF_RARE`.** Closure applies to the registered multi-star family in FEVER training annotations. General Shapley failure prevalence, selector superiority and factual-verification improvement remain unestablished.

## 3. R32-C1 — Numerical reconstruction PASS

I verified the CALIB manifest digest, the deterministic R28 rank assignment for all 100 objects, the recorded checkpoint digest against R28 registration, all 64 diagnostic image identities and their ordering.

All twelve serialized vector arrays were finite and had shape `(64,768)`.

### All 18 recorded contrasts

| Contrast | Minimum | Failures / 64 | Recorded decision |
|---|---:|---:|---|
| Clean A–B | 0.996610 | 0 | PASS |
| Clean A–C | 0.974377 | 15 | FAIL |
| Clean A–D | 0.974625 | 15 | FAIL |
| Clean B–C | 0.970302 | 20 | FAIL |
| Clean B–D | 0.970754 | 19 | FAIL |
| Clean C–D | 0.998268 | 0 | PASS |
| Clean A–D_gpu128 | 0.950338 | 31 | FAIL |
| Clean D–D_gpu128 | 0.983022 | 34 | FAIL |
| Clean A–C_gpu128 | 0.947684 | 34 | FAIL |
| Clean C–C_gpu128 | 0.982842 | 33 | FAIL |
| M1 Af32–Bf32 | 0.999737 | 0 | PASS |
| M1 Af32–C | 0.997506 | 0 | PASS |
| M1 Af32–D | 0.997065 | 0 | PASS |
| M1 Apil–Bpil | 0.999703 | 0 | PASS |
| M1 Apil–C | 0.999341 | 0 | PASS |
| M1 Apil–D | 0.999152 | 0 | PASS |
| M1 Af32–Apil | 0.995011 | 0 | PASS |
| M1 C–D | 0.999703 | 0 | PASS |

I independently recomputed all 1,152 per-image similarities, minima, fifth percentiles, medians, means, gaps, failure counts and 20,000-draw PCG64(3201) paired object-cluster intervals.

| Verification | Maximum absolute difference |
|---|---:|
| Per-image similarities | \(1.111\times10^{-15}\) |
| Summary statistics and bootstrap intervals | \(7.772\times10^{-16}\) |
| Discrete mismatches | **0** |

The implementation computes FP64 dot products of previously FP32-normalized vectors. Explicit FP64 renormalization changes individual similarities by up to \(1.474\times10^{-7}\), with zero threshold-decision changes.

### Interaction and first-eight verification

| Interaction | Mean | 95% object-cluster CI |
|---|---:|---:|
| Clean | +0.000217608 | [+0.000105400, +0.000373009] |
| M1 float | −0.000001513 | [−0.000009226, +0.000006804] |
| M1 PIL | +0.000001158 | [−0.000006947, +0.000009328] |

The first-eight minima independently reproduce A–B `0.998121612`, A–C `0.989969626`, A–D `0.988019857` and C–D `0.998977787`.

R28 recorded `0.988094926`. R32 reproduces the threshold failure, with an absolute numerical difference of approximately \(7.51\times10^{-5}\).

### Additional adverse finding — BF16 qualification is overstated

The [candidate-B decision](experiments/R32-C1_dinov2_aloi_preproc_qual/run_r32_c1.py#L549-L553) checks matched processor-reference paths only.

I independently tested the omitted cross-reference comparisons using the existing vectors.

| Additional M1 comparison | Minimum | Failures |
|---|---:|---:|
| Af32–Bpil | **0.994790968** | 1/64 |
| Apil–Bf32 | **0.994545798** | 1/64 |
| Bf32–Bpil | 0.994458136 | 1/64 |

All three failures occur on CALIB object **387**, view **20**, CSV row index **16**.

Section 1.2 requires M1 candidate agreement against each registered reference. Consequently, the evidence supports matched-path BF16 equivalence only. **Unrestricted BF16 replacement qualification is withheld.**

The per-image CSV also omits explicit failure-indicator columns, although every indicator is exactly recoverable from the stored similarities and thresholds.

## 4. R32-C1 — Custody and resource adjudication

### Recorded timing — PASS

| Stage | Cumulative receipt time | Hard cap | Result |
|---|---:|---:|---|
| S1 | 91.048892 s | 120 s | PASS |
| S2 | 97.608124 s | 165 s | PASS |
| S3 | 205.704130 s | 270 s | PASS |
| S4 supervisor finish | 219.537060 s | 300 s | PASS |

All recorded stages also satisfy their 15-second shutdown reservations.

The measured S3 reference throughput reconciles to **7,200 images in 108.086719 seconds**, or **66.613 images/s** end-to-end.

The recorded charge is 3.65895 GPU-min and 1.62302 CPU core-min. The final SHA ledger was generated approximately 28 milliseconds after the supervisor finish receipt, so the recorded charge slightly precedes complete ledger accounting.

### Open audit — PASS within observed coverage

| Check | Independent result |
|---|---:|
| Total logged opens | 7,382 |
| Allowed CALIB image opens | 7,328 |
| Distinct CALIB images | 7,200 |
| Blocked opens | **0** |
| CONFIRM, archive, COIL or holdout matches | **0** |
| Unexpected image paths | **0** |

The complete image-open sequence exactly matches two reads for each of the 64 S2 images followed by one read for every S3 manifest entry.

The [supervisor](experiments/R32-C1_dinov2_aloi_preproc_qual/supervisor_r32_c1.py#L166-L253) implements `unshare -m -n`, restricted mounts and `LD_PRELOAD` auditing. The stage receipts support successful isolation setup.

Custody remains qualified because the interposer selectively logs matching libc paths, the compiled `.so` lacks a ledger digest, and S4 runs outside that namespace. The historical R28 physical-isolation limitation remains unresolved.

### P0 — Independent GPU memory monitoring failed

The report's `800+` monitor ticks claim is incorrect.

| Monitor observation | Actual count |
|---|---:|
| Total samples | **698** |
| `gpu_mib = 0.0` | **697** |
| `gpu_mib = UNKNOWN` | **1** |
| Positive GPU-memory measurements | **0** |
| Samples between model-load receipt and S3 completion | 375 |
| Positive measurements during that interval | **0** |

The [monitor implementation](experiments/R32-C1_dinov2_aloi_preproc_qual/supervisor_r32_c1.py#L129-L144) initializes matched memory to zero. A successful query with no matching process therefore becomes a zero-memory measurement.

The [resource acceptance logic](experiments/R32-C1_dinov2_aloi_preproc_qual/supervisor_r32_c1.py#L271-L279) accepts any non-`None` result as functioning monitoring.

The PID-namespace explanation is plausible. The retained records lack raw host PIDs or a verified namespace mapping, so that explanation remains unconfirmed.

The in-process allocator reports credible lifetime peaks of **1.037651 GiB allocated** and **1.599609 GiB reserved**. There is no observed evidence of a VRAM overrun. Independent process-memory certification remains unavailable.

[Section 1.2](rounds/R32/reviews/R32_adversarial_review.md#L159-L173) expressly disqualifies incomplete accounting. Its [S4 stop rule](rounds/R32/reviews/R32_adversarial_review.md#L244-L254) mandates `INVALID_OR_KILL_STOP`.

**This is a binding monitoring failure. Neither `VALID_WITH_MINOR_NOTES` nor `QUALIFIED_RESOURCE_CERTIFICATION` satisfies the registered contract.**

The original supervisor verdict `VALID_QUALIFICATION_COMPLETE` must therefore be superseded through a separately attributed amendment preserving the original receipts.

## 5. C2, holdouts and unauthorized claims

| Boundary | Audit disposition |
|---|---|
| R32-C2 | `KILL_NOW` honored in the available records. Zero recorded transfer and experimental compute. No C2 experiment directory |
| ALOI-CONFIRM | **Remain SEALED.** Zero observed R32 opens |
| Historical locked holdouts | **0/18** on available evidence |
| FEVER dev/test | No access evidenced |
| Law 22/24A transfer | **`NOT_RUN`** |
| New pilot or retry | Unauthorized |

The [C2 queue entry](QUEUE.json#L5690-L5700) confirms zero GPU and wall-time charges. No independent machine-wide transfer ledger was supplied for proving universal zero-byte activity.

I found **no unauthorized Law 22/24A transfer verdict** in the C1 report or implementation.

## 6. Mandatory advisor-report narrowings

For `ADVISOR_REPORT_R29_R32_zh.md`, apply the following constraints.

1. **Withdraw C1 formal qualification.** Preserve the measured results as resource-uncertified engineering diagnostics.
2. **Remove the queue's “100% preprocessing” claim.** Only 14 of the 15 A–C and 15 A–D failures overlap. The clean precision interaction is measurably positive.
3. **Restrict BF16 claims to matched paths.** Disclose the two additional cross-reference failures.
4. **Remove exclusive cold-PFS attribution.** R32 measured 84.894 seconds of Torch and Transformers imports. R28's startup cause remains incompletely identified.
5. **Label 1,226.7 seconds as extrapolation.** The 218,400-forward extraction was never executed.
6. **Correct monitor and replay reporting.** Record 698 samples, including one `UNKNOWN`. The S4 internal replay took 0.7797 seconds, while supervised S4 execution took 2.520633 seconds.
7. **Limit FEVER closure to the registered annotated structural family.** Both positives share identical evidence and one component. No selector competition or factual-verification improvement was established.
8. **Preserve the R31 correction.** M=20 gives 15.1845660%, while M=21 gives 14.4184315%.

### Recommended binding Chinese wording

> **R32-C1：数值诊断复算通过，资源认证不通过。** 在 64 张 ALOI-CALIB 图像上，下游预处理差异是本次观测到的主要不一致来源。HF+BF16 在同输入路径比较中通过，但跨退化参考路径存在阈值失败。由于独立 GPU 显存监控未取得有效进程级测量，按预注册协议判定为 `INVALID_OR_KILL_STOP`。保留诊断数据和实测吞吐，撤销正式替代资格认证。Law 22/24A 外部迁移仍为 `NOT_RUN`。
>
> **R32-C3：维持 `CLOSED_FEVER_MOTIF_RARE`。** FEVER 训练集的 109,810 条可验证声明中，仅 2 条符合预注册不相容多星图结构，两者共享相同证据图且均位于最大连通分量内。该结论限于现有训练标注中的结构频率，尚未验证事实核查性能或一般性选择器优势。
>
> **R32-C2 严格止损。ALOI-CONFIRM 继续封存，历史锁定确认集保持 0/18。**

**Final disposition — C3 rarity closure upheld. C1 formal acceptance overturned. No holdout release, retry or scientific promotion authorized.**

No files were created or modified during this audit.