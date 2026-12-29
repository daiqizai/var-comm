# R39-AUDIT — Independent Forensic Audit

**Audit date:** 2026-12-29 UTC  
**Audited HEAD:** `897f90cf8708d6b44fb4c30df895c3f8eeca00b3`  
**Binding specification:** `rounds/R39/reviews/R39_adversarial_review.md`, Section 3

## 1. Binding forensic audit verdict

> **`INVALID_BUG_FOUND`**
>
> **R39-P1 — `FAIL_PREREG_GATES (1/8 PASSED) → ARCHIVE / DO NOT ADVANCE`**

The published numerical results reproduce to floating-point precision. However, the implementation deviates materially from the binding specification in its treatment of individual depth-prediction ties.

The deviation changes the observed confidence concordance from **0.474914 to 0.545486**, changes the mixed-outcome population from 27 to 26 facts, and changes the calibration-selected multistep competitor.

I independently recomputed the experiment under both conventions. **Both produce exactly the same gate disposition. P6 passes, and the other seven gates fail.**

Additional findings include an unreported Stage 0 tolerance change, incomplete cumulative compute accounting, a permutation that breaks whole-map coherence, and an incorrect population label in the byte-summary table.

| Audit dimension | Finding |
|---|---|
| Raw CSV integrity | **PASS — 6/6 hashes** |
| Independent numerical reproduction | **PASS — maximum discrepancy \(1.11\times10^{-16}\)** |
| Dataset selection and partition reconstruction | **PASS** |
| Sealed59 isolation in available artifacts | **PASS** |
| Exact codec packet reconstruction | **PASS — 120/120** |
| Binding statistical definition | **FAIL — individual prediction ties** |
| Whole-map permutation compliance | **FAIL** |
| Cumulative accelerator accounting | **Incomplete evidence** |
| Scientific advancement | **KILL — robust to corrections** |

### Audit execution record

I used independently written Python programs executed from `/tmp` with bytecode generation disabled. The sandbox prohibits filesystem writes even in `/tmp`, so the scripts were supplied through stdin and retained in memory.

The statistical reconstruction consumed only `prereg_config.json` and the six raw CSVs. I inspected the original implementation to identify its exact conventions but did not import or execute `analyze_r39_p1.py`, `run_r39_p1.py`, or the project's codec and intake modules.

The independent environment matched the locked Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2 and Pillow 12.2.0 versions. The remaining locked Python dependency versions also matched.

No workspace file was modified, no GPU inference was performed, and no sealed image was extracted to disk.

---

## 2. G01–G08 compliance audit

### 2.1 Compliance scorecard

| Rule | Finding | Independently verified evidence |
|---|---|---|
| **G01 — Preregistration** | **PARTIAL** | Six files committed before cached dataset acquisition. Three subsequent runner patches. One changes the Stage 0 tolerance. Runner hash in `env_lock.txt` is stale. No contemporaneous clean-tree receipt established. |
| **G02 — Dataset provenance** | **PASS with qualification** | Both source SHA-512 values and file sizes match. All 100 MAT records inspected. Official source identity confirmed. Exact licensing terms remain independently unverified. |
| **G03 — Partition isolation** | **PASS with qualification** | Reconstructed 100 → 84 eligible → 83 deduplicated → 8/16/59. Zero ID, MAT SHA-256 or RGB SHA-256 intersection. Exactly 24 active NPZs. |
| **G04 — Decoder side information** | **PASS with qualification** | Model forward calls consume RGB-derived tensors, frozen model inputs and predetermined noise. No GT depth, correctness, masks or scene-name tensor enters the models. Scene ordinal determines seed scheduling. |
| **G05 — Equal bytes** | **PASS** | 120/120 packets independently reconstructed. Every packet is 12,288 bytes with a charged four-byte header. All recorded packet-hash prefixes, quality settings and PSNRs reproduced. |
| **G06 — Compute** | **PARTIAL** | Successful-run timing reconstructs to 597.1923 seconds. Stage 0 official forward omitted from counters. Loading and unsuccessful invocation expenditure are outside the recorded cumulative total. |
| **G07 — Statistical inference** | **FAIL** | Exact 20,000-replicate bootstrap reproduced. Individual ties violate the binding binary vote definition. Published permutation operates independently per fact, breaking whole-map coherence. |
| **G08 — Raw evidence** | **PARTIAL** | All six raw hashes match, complete grid present, all 16 scene summaries reproduced. Results remain untracked at audit time. Failed-run logs and full serialized packet hashes are absent from the supplied record. |

### 2.2 G01 — Git provenance and chronology

`git log -n 6 --stat --format=fuller` establishes the following linear ancestry. Author and committer timestamps agree.

All timestamps below use **2026-12-29, UTC+08:00**.

| Time | Event | Finding |
|---|---|---|
| 09:59:48.578639 | Binding review mtime | Predates the registration |
| 10:16:25 | `e73aa00bb` | G01 lock, six files and 2,990 insertions |
| 10:16:51.778860 | `imagelist.txt` mtime | 26.78 seconds after lock |
| 10:17:24.279190 | `iBims1_core_mat.zip` mtime | 59.28 seconds after lock |
| 10:17:34.890807 | `intake_manifest.json` mtime | Deterministic intake completed |
| 11:14:12 | `eefb5dfbf` | CUDA initialization patch |
| 11:15:56 | `7eee02d1b` | Official preprocessing and Stage 0 tolerance patch |
| 11:16:22 | `897f90cf8` | VAE preprocessing call-site fix |
| 11:31:11.772749 | Raw A votes mtime | Successful-run result serialization |
| 11:31:12.042113 | `compute_ledger.json` mtime | Successful-run compute receipt |
| 11:32:16.681291 | `results_summary.json` mtime | Aggregation completed |

The chain is consistent with preregistration before download and the three patches preceding successful result generation. File timestamps alone cannot establish the absence of earlier unsuccessful forward passes.

#### Patch-by-patch inspection

| Commit | Actual modification | Assessment |
|---|---|---|
| `eefb5dfbf` | Adds `torch.cuda.set_device(device)` and one-element CUDA allocation | Runtime initialization only |
| `7eee02d1b` | Replaces manual normalization with official `MarigoldImageProcessor.preprocess`, asserts zero padding, updates runner call and changes synthetic equivalence tolerance | **Contains a threshold change** |
| `897f90cf8` | Supplies the missing `pipe` argument in the VAE diagnostic | Call-site plumbing only |

The material provenance correction is visible in `run_r39_p1.py:231`.

```diff
-    if max_diff > 2e-3:
+    if max_diff > 5e-3:
```

The tolerance increased by a factor of 2.5.

The successful run recorded `stage0_equivalence_max_abs_diff = 0.0`. Consequently, this change did not rescue a failing synthetic equivalence check on the recorded run.

I found no modification to P1–P8 gates, hypotheses, codec settings, scene selection, fact selection, noise salts, bootstrap parameters, calibration procedure or evaluation aggregation between the original lock and audited HEAD.

#### Frozen SHA-256 verification

| File | SHA-256 at audited HEAD |
|---|---|
| `prereg_config.json` | `a04433085517f644ae7497f411cc290bdbca1d984697e2173ef2ba8111d51a00` |
| `codecs_r39.py` | `f0d24a50107eed47b30dcfeed9c034181e400c48ddab216e739f970bf61adf57` |
| `intake_ibims1.py` | `697ce37ee0d82f5537c89610a328722c3bc4e4b6a1662581f88ed54ccd889c64` |
| `analyze_r39_p1.py` | `5fecc897fa9e76352906b37456710d79851146eae996a09a6aae3f041435222f` |
| `run_r39_p1.py` | `4936d61649206ce15190b319c7af5f33650415605fdb4d260b68dfb8354dc918` |
| `env_lock.txt` | `4f9f1d5fd8dfe19ec745c22168d5f8656a1d4a8e899df69ca87dd33800921139` |

**Confirmed stale runner hash in `env_lock.txt`:**

```text
G01 registered runner
253c4744e839975f5bdaf2cd99d2543f20f224306481d635ed12df651a18acb6

Final committed runner
4936d61649206ce15190b319c7af5f33650415605fdb4d260b68dfb8354dc918
```

The original registered hash correctly matches the runner at `e73aa00bb`. The other four registered file hashes remain current.

The audited branch is `explore/semcom-lead-20261227`. The six tracked experiment files match HEAD. The experiment results and binding review are untracked, and `DATASETS.csv` is modified. This limits the strength of any claim that the complete experimental record is already immutable in Git.

### 2.3 G02/G03 — Dataset integrity and isolation

#### Source checksums

**`iBims1_core_mat.zip` — 169,453,682 bytes**

```text
cae479ad99ca57f358ab46af496a36634e52cbde6aa0c140bae1a46b7cdbcb1f
16578b560e500bb48947eae9e83eed4eb1abd1366ea2e99a5cc1359d4cfc0ae1
```

**`imagelist.txt` — 1,344 bytes**

```text
45d62faf9055cb68ce52182104486cf2fde9bf5b94da7ffac2ac7697b99d9b6c
192dbe15f7d7b581841c05f6be535079c5975dbd197d1d2b8e299347f94fd2f4
```

Both SHA-512 values match the registration and intake manifest exactly.

The [official TUM iBims-1 description](https://www.asg.ed.tum.de/en/lmf/ibims1/) confirms the 100-image core dataset, native VGA RGB-D data and transition and validity masks. The linked MediaTUM record was inaccessible during this audit, so the precise licensing terms recorded in `DATASETS.csv` could not be independently authenticated.

#### Independent population reconstruction

I independently parsed the original ZIP members in memory, recomputed full RGB and MAT hashes, reproduced the duplicate screening, and reconstructed candidate and selected facts.

| Check | Independent result |
|---|---:|
| Listed scene IDs | 100 |
| Unique MAT SHA-256 values | 100 |
| Unique RGB SHA-256 values | 100 |
| Valid native shapes | 100 |
| Insufficient-fact exclusions | 16 |
| Qualifying before duplicate removal | 84 |
| Near-duplicate exclusions | 1 |
| Final qualifying groups | 83 |
| Calibration | 8 |
| Evaluation | 16 |
| Sealed unused | 59 |
| Active NPZs | 24 |
| Sealed NPZs in active directory | **0** |
| Active cached RGB/depth mismatches | **0** |
| Cross-partition ID/hash overlaps | **0** |

The sole preregistered near-duplicate edge reproduces as `restaurant_05` versus `restroom_01`, dHash Hamming distance 8. The exclusion log agrees.

All three deterministic partition hashes reproduce exactly.

| Partition | SHA-256 |
|---|---|
| cal8 | `8d9305cde5f2602e5bfc5b8c5fd4dee53578f113c4c736a29b599d4dcd1220ff` |
| eval16 | `ffc1fc80658d70cca0d1dbd07cff438d9357a55ffb414360053f00749840835c` |
| sealed59 | `b832f5bdca86d03b496c0475cbde0f3f38f9bbea70952dd31bda0ec072e442f8` |

`DATASETS.csv:153–155` agrees on dataset identity, partition sizes and hash prefixes.

One wording correction is required. The sealed partition was screened in memory for both deduplication **and physical-fact eligibility**. The ledger's `dedup_only` description understates that access. I found no sealed-scene prediction rows or extracted sealed NPZs.

The available evidence establishes distinct content under the registered grouping rule. It cannot independently certify physical-room identity beyond the supplied identifiers and similarity checks, or the claimed overlap checks against all 18 historical holdouts.

#### Physical-fact reconstruction

I checked every selected fact instead of sampling a subset.

| Rule | Recomputed result |
|---|---:|
| Selected facts | 3,072/3,072 identical |
| Facts per scene | 128 exactly |
| Endpoint reuse | 0 |
| Minimum endpoint border distance | 32 px |
| Minimum absolute depth gap | 0.300754309 m |
| Maximum endpoint 3×3 depth range | 0.099949837 m |
| Axis and ±4-pixel offset violations | 0 |
| Endpoint validity-mask violations | 0 |
| GT label mismatches | 0 |
| Deterministic hash-order mismatches | 0 |

A qualification concerns the reference transition center. The implementation validates both endpoint neighborhoods but does not require the center pixel itself to be valid and nontransparent. I found 31 masked or invalid center locations, including 24 evaluation facts. None belong to the 27 mixed or eight recoverable facts.

The selected endpoints satisfy the explicit endpoint rules.

Manifest SHA-256 values also match the intake receipt.

```text
scene_manifest.csv
667330e1f7b613b448a3e5d80e6a65505ec91045bf84ee538d53453410f89683

fact_manifest.csv
5b5480fdf72bdf414e11bc96e27ebb30298e7106b97c517d0f991f203c31765b

scene_exclusion_log.csv
9d5ff18090f69b57dd3ca0397ea350c29930cea155d78c1e146be7a490807e2b
```

### 2.4 G04/G05 — Side information and equal-byte verification

`run_r39_p1.py:115–190` uses the official preprocessing path with:

```python
processing_resolution=0
```

It rejects any nonzero padding or unexpected original resolution.

The Marigold inputs consist of the shifted RGB image, generated noise, empty text embedding, scheduler state and frozen parameters. GT endpoints and labels enter prediction extraction and evaluation after the forward pass.

The DAV2 and VAE diagnostic wrappers receive fact records, but their neural-network forward calls use image-derived tensors only.

**Seed qualification.** The runner incorporates `scene_idx_global` in seed generation. I regenerated all 2,544 distinct seed specifications and found 2,544 unique seeds, with no collision with the synthetic seed. The schedule is independent of pixel content and GT labels and is shared across corresponding codec comparisons. It nevertheless depends on a predetermined scene ordinal. An operational decoder claim must explicitly account for that scheduling convention.

#### Independent packet replay

I independently reran the registered quality searches, encoded the active RGB images, reconstructed the headers and zero padding, decoded the frames and recomputed PSNR.

| Check | Result |
|---|---:|
| JPEG packets | 48 |
| JPEG2000 packets | 48 |
| WebP packets | 24 |
| Total packets | **120** |
| Exact 12,288-byte lengths | **120/120** |
| Header + useful + padding identity | **120/120** |
| Reproduced packet SHA-256 prefixes | **120/120** |
| Reproduced quality and PSNR entries | **120/120** |
| Aggregate headers | 480 B |
| Aggregate useful bytes | 1,456,968 B |
| Aggregate padding | 17,112 B |
| Aggregate transmitted bytes | **1,474,560 B** |

The exact rate is \(12,288\times8/(640\times480)=0.32\) bpp.

The independent replay used Pillow 12.2.0 with JPEG 6.2, OpenJPEG 2.5.4 and WebP 1.6.0.

#### Byte-summary reporting defect

`analyze_r39_p1.py:982–1002` aggregates all 24 origin-zero scenes. `REPORT.md:21–28` labels the table as evaluation-only.

| Codec | Reported mean useful B | Recomputed all24 | Correct eval16 | Eval16 mean padding |
|---|---:|---:|---:|---:|
| JPEG | 12,056.2 | 12,056.1667 | **12,078.0625** | 205.9375 |
| JPEG2000 | 12,264.2 | 12,264.2083 | **12,268.1875** | 15.8125 |
| WebP | 12,085.1 | 12,085.0833 | **12,114.2500** | 169.7500 |

The error affects reported population labeling. Every underlying packet remains properly rate matched.

### 2.5 G06 — Compute and VRAM audit

| Component | Independent count |
|---|---:|
| Intervention A | 6,144 UNet evaluations |
| Intervention B additional | 1,728 |
| Vertical controls | 384 |
| Additional flip | 96 |
| Two-step and four-step | 384 |
| Real-scene UNet evaluations | **8,736** |
| Counted synthetic runner evaluation | 1 |
| Ledger UNet count | **8,737** |
| Additional official synthetic pipeline evaluation | **1 omitted from counter** |
| Successful-process total inferred UNet evaluations | **8,738** |
| Ledger Marigold VAE encodes | 1,369 |
| Ledger Marigold VAE decodes | 8,497 |
| Separate VAE diagnostic round trips | 1,008 |
| DAV2 forwards | 96 |

The official Stage 0 pipeline call at `run_r39_p1.py:214` and custom runner call at line 227 both perform inference. Both are timed. Only the custom call increments the ledger's UNet counter.

The official call also contributes an additional VAE encode and decode. The 1,008 diagnostic round trips are separately counted.

| Timing or memory quantity | Verified value |
|---|---:|
| Stage 0 maximum absolute difference | 0.0 |
| Calibration CUDA time | 192.1255 s |
| Calibration GPU-span wall time | 192.2920 s |
| Calibration throughput | 15.1436 eval/s |
| Projected expenditure | 578.1515 s |
| Recorded cumulative CUDA | 596.6612 s |
| Sum of rounded CUDA breakdown | 596.6614 s |
| Recorded cumulative wall GPU spans | 597.1923 s |
| Sum of wall breakdown | 597.1923 s |
| Effective reported expenditure | **597.1923 s** |
| Hard cap | 1,800 s |
| Reported within-cap flag | True |
| Separately reported loading time | 33.2632 s |
| PyTorch peak allocation | 7,387.55 MiB |
| PyTorch peak reservation | 12,062.00 MiB |
| PID-matched NVIDIA measurement | **Unavailable** |

Adding the entire reported model-load wall time conservatively would yield 630.4555 seconds for those recorded components, still well below the cap.

However, G06 explicitly requires additional and failed executions to be recorded. The supplied compute ledger starts a fresh timer for the successful invocation and does not establish cumulative expenditure across prior attempts.

**I found no evidence of a cap overrun. I cannot certify the exact all-attempts cumulative expenditure.**

#### NVIDIA PID qualification

The audit environment exposes nested PID namespaces. The original process PID is no longer present, and `nvidia-smi` cannot communicate with the driver from the current sandbox.

The runner's `query_pid_gpu_mem_mib()` returns `-1` for multiple failure modes, including a missing PID match, command failure and timeout.

Container PID isolation is plausible. The original cause cannot be established retrospectively. The `-1` is a missing measurement sentinel and should be displayed as `N/A`.

This is a telemetry limitation. The available PyTorch measurements do not establish a memory violation.

---

## 3. Independent statistical recomputation

### 3.1 Raw evidence integrity

All six CSVs match `compute_ledger.json` byte for byte.

| CSV | Data rows | SHA-256 |
|---|---:|---|
| `codec_byte_ledger.csv` | 120 | `bf135ffcc0fa96c5063b975b7336463fe2de882eab30ed788326f658ee813a3a` |
| `raw_intervention_a_votes.csv` | 12,288 | `b4bf34d58a80d27f9e425df590a3fc197daf2ead11a9d94b582a65c76b9fd2b7` |
| `raw_intervention_a_margins.csv` | 12,288 | `6c64c12a01f357a32982694f1eb793687d84fddee8416ccaf16031783a2d10b8` |
| `raw_intervention_b_cells.csv` | 9,216 | `d1b7244ea429f1c2c1ebc38015c73bfbcc0b911386c39d66d2dfd38f01e63b98` |
| `raw_intervention_c_controls.csv` | 3,072 | `9a0e48e6cbaa5da75b3e3f61cf7da1428e430846d5f485558b4fc57c6c91a59d` |
| `raw_vae_diagnostic.csv` | 9,216 | `6ef2315d817209c9277334c6562ed1d923e2d1bcf9383e916203bb0fb91e5876` |

I independently checked row identities, GT agreement, complete fact populations, A-to-B vote reuse, flip vote reuse, VAE cell reuse, and all 73,728 recorded B-cell correctness probabilities.

All internal identities passed under the implemented tie convention.

### 3.2 Shared bootstrap and permutation reconstruction

| Parameter | Independent result |
|---|---|
| Bootstrap RNG seed | `2026122902` |
| Bootstrap matrix | 20,000 × 16, int32 |
| Bootstrap unit | Physical scene |
| Permutation RNG seed | `2026122903` |
| Permutation replicates | 10,000 |
| Randomized TTA seed | `2026122901` |
| Retained evaluation facts per ensemble | 1,638/2,048 |
| Retained calibration facts per ensemble | 819/1,024 |

The independently generated bootstrap matrix SHA-256 is:

```text
6a731a3eda04c427ede90941bcbd799754d2bfb9b8baf18dca8fd6a5e001e642
```

It matches exactly.

For selective-risk bootstrapping, I independently calculated the multiplicity of each nonzero-loss prediction retained after replicated-scene ranking. This produces the same confidence bounds as the original cumulative-weight implementation.

### 3.3 P1–P8 verification under the published implementation

All error differences below use percentage points where marked. The confidence bounds are one-sided 95% limits.

| Gate | Reported | Independent recomputation | Result |
|---|---|---|---|
| **P1** | 0/16, 27 facts | 0/16, 27 facts | **FAIL** |
| **P2** | 0.4749, U95 0.6345 | 0.474913549, L95 0.308718148, U95 0.634524389 | **FAIL** |
| **P3** | 0.39%, null 0.02% | 0.390625%, null 0.022490%, excess 0.368135 pp | **FAIL** |
| **P4** | 1.09% → 1.01%, 7.3% relative | 1.092529% → 1.013184%, reduction 0.079346 pp, 7.262570% relative | **FAIL** |
| **P5** | −0.80 pp | −0.801282 pp, L95 −1.419414 pp, U95 −0.259463 pp | **FAIL** |
| **P6** | −0.05 pp | −0.051880 pp, L95 −0.134277 pp, U95 +0.018311 pp | **PASS** |
| **P7** | JPEG +0.00042 | +0.000415802, both required effect-size comparisons fail | **FAIL** |
| **P8** | −0.85 pp | −0.854701 pp, L95 −1.465201 pp | **FAIL** |

#### P1 and P2 support

The mixed-outcome counts reproduce in manifest evaluation order.

```text
3, 1, 0, 0, 1, 0, 1, 7, 5, 1, 0, 1, 4, 0, 0, 3
```

Only 10 scenes contribute a defined concordance. Six have no eligible mixed-outcome facts. The largest count is seven.

The registered minimum is eight facts in each of at least twelve scenes.

#### P3 permutation distribution

The published implementation identifies 34 facts capable of producing both high-confidence outcomes under permutation.

| Recoverable facts in replicate | Replicates |
|---:|---:|
| 0 | 6,241 |
| 1 | 3,015 |
| 2 | 649 |
| 3 | 88 |
| 4 | 6 |
| 5 | 1 |

| Statistic | Independent |
|---|---:|
| Observed | 8/2,048 |
| Null mean | 0.00022490234375 |
| Null SD | 0.000323980272211 |
| Null 95th percentile | 0.0009765625 |
| Null maximum | 0.00244140625 |
| Plus-one permutation p-value | 0.000099990001 |
| Observed scene-bootstrap L95 | 0.146484% |
| Observed scene-bootstrap U95 | 0.683594% |

The small permutation p-value does not satisfy the preregistered minimum of 10% recoverable facts and three percentage points of excess.

#### P4 high-confidence failures

The fixed ensemble has 179 high-confidence wrong predictions out of 16,384 phase-fact decisions. The mixed ensemble has 166.

The difference is thirteen decisions.

- Absolute reduction L95 equals **0.012207 pp**.
- Relative reduction L95 equals **1.886438%**.
- The required point reductions are 1 pp absolute and 25% relative.

### 3.4 Calibration and lethal baselines

I independently fitted the calibration-only models using leave-one-scene-out selection over cal8, then refitted on the full calibration partition. Isotonic regression was reconstructed through independent pool-adjacent-violators logic.

#### Calibration-only selection

| Candidate | Reported LOSO R80 | Recomputed LOSO R80 |
|---|---:|---:|
| Fixed raw | 0.763126% | 0.763126% |
| Fixed Cal-Iso | 0.992063% | 0.992063% |
| **Fixed Cal-Margin** | **0.137363%** | **0.137363%** |
| DDIM 2-step raw | 0.732601% | 0.732601% |
| **DDIM 2-step Cal-Margin** | **0.610501%** | **0.610501%** |
| DDIM 4-step raw | 1.343101% | 1.343101% |
| DDIM 4-step Cal-Margin | 0.976801% | 0.976801% |

Both reported calibration-selected identities reproduce exactly.

#### Evaluation baselines

| JPEG method | Reported full / R80 | Independent full / R80 |
|---|---:|---:|
| Fixed average | 1.54% / 0.95% | 1.544189% / 0.953907% |
| Fixed unshifted F₀ | 1.59% / 1.04% | 1.586914% / 1.037851% |
| Fixed Cal-Iso | 1.54% / 0.95% | 1.544189% / 0.953907% |
| **Fixed Cal-Margin** | 1.54% / 0.05% | 1.544189% / **0.053419%** |
| Mixed Latin square | 1.49% / 0.85% | 1.492310% / 0.854701% |
| Random partition of 64 | 1.49% / 0.85% | 1.486206% / 0.847070% |
| Random i.i.d. shifts | 1.53% / 0.86% | 1.531982% / 0.862332% |
| Flip raw | 1.71% / 0.85% | 1.708984% / 0.854701% |
| Flip Cal-Margin | 1.71% / 0.00% | 1.708984% / **0.000000%** |
| DDIM 2-step raw | 1.66% / 0.92% | 1.660156% / 0.915751% |
| DDIM 2-step Cal-Margin | 1.66% / 0.00% | 1.660156% / **0.000000%** |
| DDIM 4-step raw | 3.37% / 1.77% | 3.369141% / 1.770452% |
| DDIM 4-step Cal-Margin | 3.37% / 0.15% | 3.369141% / 0.152625% |
| DAV2-Small | 1.56% / 0.00% | 1.562500% / **0.000000%** |

The Latin-square R80 difference from random partition is +0.007631 pp. Its difference from the reported i.i.d. control is −0.007631 pp.

Both are far inside the binding one-percentage-point novelty exclusion.

#### Cross-codec reconstruction

Each pair below is fixed / mixed, except DAV2, which is full / R80.

| Arm | Full error | R80 | HC wrong | Concordance | Between-phase variance share | DAV2 |
|---|---:|---:|---:|---:|---:|---:|
| JPEG | 1.5442 / 1.4923% | 0.9539 / 0.8547% | 1.0925 / 1.0132% | 0.474914 | 27.0629% | 1.5625 / 0% |
| JPEG2000 | 1.1475 / 1.0864% | 0.6410 / 0.5418% | 0.7874 / 0.7080% | 0.678757 | 28.7438% | 1.8555 / 0.3053% |
| WebP | 0.8179 / 0.7813% | 0.4502 / 0.3816% | 0.5554 / 0.4578% | 0.707440 | 28.6577% | 1.0742 / 0% |
| RGB diagnostic | 1.0101 / 1.0284% | 0.5952 / 0.4731% | 0.7263 / 0.6226% | 0.660714 | 34.8617% | 1.0254 / 0% |

WebP delivers a substantially stronger equal-byte result than the primary JPEG mixed system.

#### Measured latency reconstruction

| Execution | Recomputed CUDA seconds |
|---|---:|
| Fixed eight-sample JPEG | 0.438184 / scene |
| Two-step, four samples | 0.322925 / scene |
| Four-step, two samples | 0.323400 / scene |
| Four additional flipped predictions | 0.271350 / scene |
| DAV2-Small | 0.092370 / image |

The DAV2 value is pooled across all 96 calls. Its timer lacks the split-by-codec breakdown needed to establish a distinct eval16-JPEG latency.

The mixed construction requires eight different image encodes when deployed as a standalone eight-phase ensemble. The shared-map comparison establishes matched denoiser-map use, while equal standalone end-to-end latency remains unestablished.

### 3.5 P7 — Independent codec-origin interaction

I reconstructed every cell probability from the four underlying vote characters before calculating the contrasts.

| Arm | Reported \(S\) | Independent \(S\) | L95 | U95 |
|---|---:|---:|---:|---:|
| JPEG | +0.00042 | +0.000415802 | +0.000122070 | +0.000736237 |
| JPEG2000 | +0.00028 | +0.000278473 | +0.000053406 | +0.000514984 |
| RGB | −0.00007 | −0.000070572 | −0.000196457 | +0.000041962 |

| Contrast | Estimate | L95 | Required |
|---|---:|---:|---|
| JPEG − JPEG2000 | +0.000137329 | **−0.000179291** | ≥0.005 and positive L95 |
| JPEG − RGB | +0.000486374 | +0.000185013 | ≥0.005 and positive L95 |

The observed JPEG statistic reaches only **4.16% of its required 0.010 magnitude**.

The JPEG advantage over JPEG2000 reaches 2.75% of its required difference. The JPEG advantage over RGB reaches 9.73%.

**P7 fails decisively.**

### 3.6 Split-conformal ordering sets

Both registered significance levels reproduce identical sets because the calibration quantile is zero.

| Family | Alpha | \(\hat q\) | Mean coverage | Minimum scene coverage | Mean set size | Empty rate |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 0.10 | 0 | 97.253418% | 91.113281% | 0.981384 | 1.861572% |
| Fixed | 0.20 | 0 | 97.253418% | 91.113281% | 0.981384 | 1.861572% |
| Mixed | 0.10 | 0 | 96.911621% | 89.941406% | 0.976501 | 2.349854% |
| Mixed | 0.20 | 0 | 96.911621% | 89.941406% | 0.976501 | 2.349854% |

The mean size below one arises from empty prediction sets. The procedure effectively retains unanimous predictions and returns empty sets for disagreement.

**Statistical qualification:** `analyze_r39_p1.py:296` flattens correlated phase-fact calibration scores from eight scenes. The empirical coverage values are reproducible. A finite-sample guarantee for independent unseen physical scenes is unsupported by that pooled calibration construction.

### 3.7 Vertical controls and frozen VAE diagnostic

| Control | Mean absolute probability change | Mean accuracy | Majority-change frequency |
|---|---:|---:|---:|
| JPEG dy4 | 0.00616455 | 98.474121% | 0.439453% |
| JPEG dy8 | 0.00793457 | 98.065186% | 0.732422% |
| RGB dy4 | 0.00494385 | 98.937988% | 0.390625% |
| RGB dy8 | 0.00360107 | 99.011230% | 0.537109% |

| VAE arm | Reported \(VAE_S\) | Recomputed \(VAE_S\) | \(L1_0-L1_4\) |
|---|---:|---:|---:|
| JPEG | 1.761748 | **1.761748034** | −0.064327832 |
| JPEG2000 | 0.849915 | **0.849915193** | +0.050004932 |
| RGB | −0.000000 | **0.000000000** | −0.044451563 |

The complete eight-phase L1 profiles also reproduce.

```text
JPEG
5.9902  6.0565  6.0640  6.0621  6.0546  6.0673  6.0047  5.9577

JPEG2000
5.2559  5.1889  5.2176  5.2416  5.2059  5.1786  5.2396  5.1998

RGB
3.2442  3.2860  3.3229  3.2842  3.2887  3.3381  3.3175  3.3056
```

### 3.8 Numerical discrepancy summary

| Comparison | Maximum absolute discrepancy |
|---|---:|
| `results_summary.json`, independent numerical reconstruction | **\(1.1102230246251565\times10^{-16}\)** |
| Cross-codec numerical results | \(1.73\times10^{-18}\) |
| Vertical controls | 0 |
| Split-conformal metrics | 0 |
| VAE diagnostic | \(3.47\times10^{-17}\) |
| Codec-byte summary, matching all24 population | 0 |
| `eval_scene_summary.csv`, before six-decimal rounding | \(5.00\times10^{-7}\) |
| `eval_scene_summary.csv`, after prescribed rounding | **0** |
| `REPORT.md`, two-decimal percentage-point values | 0.004799 pp |
| `REPORT.md`, five-decimal interaction values | 0.000004987 |
| `REPORT.md`, six-decimal VAE interaction values | 0.000000193 |

The JSON comparison covered 292 independently reconstructed numeric entries and nine additional compute-reference fields verified against the ledger. Gate decisions, selected baseline names, booleans and bootstrap hash agree.

The reported numerical arithmetic is exceptionally consistent with the supplied CSVs.

**Confirmed Markdown formatting defects:**

- `REPORT.md:16` displays `+-0.80 pp`. Correct rendering is `−0.80 pp`.
- `REPORT.md:19` displays `+-0.85 pp`. Correct rendering is `−0.85 pp`.
- `REPORT.md:25–27` uses all24 useful-byte means under an eval16 heading.
- NVIDIA PID memory should read `N/A` instead of `−1 MiB`.

---

## 4. Material compliance defects and corrected sensitivity analysis

### 4.1 Binding binary-vote violation

The binding review at lines 1020–1034 defines

\[
A_{j,k}=\mathbf1[D_{j,k}(u)<D_{j,k}(v)].
\]

This assigns zero when the predicted depths are equal. The separate four-four ensemble tie rule assigns 0.5 expected error.

`run_r39_p1.py:311` introduces a third individual prediction value.

```python
v = np.where(du < dv, 1, np.where(du > dv, 0, 2))
```

The analysis subsequently assigns half a positive vote to individual `T` predictions.

I counted **69 individual JPEG prediction ties in eval16** and 61 in cal8. The practice also affects the multistep controls.

This discrepancy was already present in the original registration code. I found no evidence that it was introduced after observing outcomes.

Nevertheless, it materially changes primary statistics.

I repeated the entire analysis using the binding strict binary convention, including recalibration, baseline reselection, bootstrap and permutation.

| Gate | Published implementation | Strict binary reconstruction | Disposition |
|---|---:|---:|---|
| P1 | 27 facts, 0/16 | **26 facts, 0/16** | FAIL |
| P2 concordance | 0.474914 | **0.545486** | FAIL |
| P2 U95 | 0.634524 | **0.696337** | FAIL |
| P3 observed | 0.390625% | 0.390625% | FAIL |
| P3 factwise null | 0.022490% | 0.028750% | FAIL |
| P4 absolute reduction | 0.079346 pp | 0.097656 pp | FAIL |
| P4 relative reduction | 7.2626% | 8.7912% | FAIL |
| P5 gain | −0.801282 pp | −0.801282 pp | FAIL |
| P6 deterioration | −0.051880 pp | −0.073242 pp | PASS |
| P6 U95 | +0.018311 pp | +0.003052 pp | PASS |
| P7 JPEG \(S\) | 0.000415802 | 0.000396729 | FAIL |
| P8 selected multistep | 2-step Cal-Margin | **4-step Cal-Margin** | FAIL |
| P8 gain | −0.854701 pp | −0.702076 pp | FAIL |

A concrete example is `lectureroom_06`, fact 35, a horizontal transition with a 0.468451 m gap.

Its eight implemented phase-correct vote totals are:

```text
1, 2, 4, 4.5, 4.5, 4, 2, 3
```

The two 4.5 totals arise from individual predicted-depth ties. Under the binding binary rule they become four-four ensemble ties. The fact loses its qualifying correct majority and the scene loses its sole eligible mixed fact.

The original concordance for this scene was zero. Its removal, together with other individual-tie changes, materially alters the equal-scene average.

**The claimed direction of the weak point-estimate inversion is convention-dependent.** This finding alone precludes `VALID_WITH_MINOR_NOTES`.

### 4.2 Phase-label permutation breaks map coherence

The binding review requires phase-label permutation preserving individual maps and seed-column assignments.

The published analyzer generates separate phase permutations for every fact and seed column at `analyze_r39_p1.py:219–269`.

Consequently, two facts belonging to the same original depth map can receive different phase relabelings. This preserves their individual vote inventories but breaks their common map identity.

I implemented a second 10,000-replicate permutation using one phase permutation per scene and seed column, shared across all 128 facts.

| Convention | Permutation mean | P95 | Maximum | Plus-one p |
|---|---:|---:|---:|---:|
| Published factwise | 0.022490% | 0.097656% | 0.244141% | 0.00009999 |
| Whole-map preserving | 0.022705% | 0.097656% | 0.244141% | 0.00009999 |
| Strict binary and whole-map preserving | 0.028809% | 0.097656% | 0.244141% | 0.00009999 |

The formal defect matters for protocol compliance. Its numerical influence on the P3 disposition is negligible.

### 4.3 Randomized i.i.d. TTA control

`analyze_r39_p1.py:706` draws random phase assignments separately for each physical fact.

I verified that every one of the 128 scene-ensemble combinations in this construction draws from all eight phases for every seed column across its 128 facts. Its effective map inventory is therefore all 64 predictions per image.

The independent random-partition baseline remains a valid eight-prediction control.

I also reconstructed an image-coherent i.i.d. alternative with one shift per scene and seed.

| Random TTA variant | Full error | R80 |
|---|---:|---:|
| Published factwise | 1.531982% | 0.862332% |
| Image-coherent independent check | 1.544189% | 0.862332% |

The novelty exclusion survives intact.

---

## 5. Failure-case and scientific mechanism analysis

### 5.1 All 27 mixed-outcome evaluation facts

The following inventory uses the published convention. Values are zero-based fact indices, axis and absolute GT depth gap in metres. Bold entries are the eight recoverable high-confidence facts.

| Scene | Mixed facts | Fact index / axis / gap |
|---|---:|---|
| `lectureroom_10` | 3 | **40 H 0.608503**, 97 V 0.657964, 111 H 0.639308 |
| `office_01` | 1 | **55 H 1.991646** |
| `lectureroom_06` | 1 | 35 H 0.468451 |
| `corridor_07` | 1 | 73 H 2.935435 |
| `office_02` | 7 | **5 V 0.350723**, 15 V 1.741512, 18 V 1.766108, 36 H 0.428138, 49 V 0.706949, 58 V 0.387804, 109 H 0.366997 |
| `livingroom_04` | 5 | **11 V 1.364443**, **36 V 1.476208**, 54 H 1.227005, **75 V 1.509491**, 97 V 1.433278 |
| `kitchen_08` | 1 | 10 V 2.059046 |
| `lab_08` | 1 | 7 H 0.392200 |
| `livingroom_01` | 4 | 61 V 0.600781, **83 V 0.612040**, **106 H 0.452164**, 107 H 0.483421 |
| `factory_04` | 3 | 13 H 10.818191, 67 V 4.155719, 110 V 2.056399 |
| **Total** | **27** | **12 horizontal, 15 vertical** |

| Population | H / V | Minimum gap | Median gap | Maximum gap |
|---|---:|---:|---:|---:|
| All 2,048 facts | 884 / 1,164 | 0.300754 | 1.150650 | 17.579570 |
| Mixed 27 | 12 / 15 | 0.350723 | 0.706949 | 10.818191 |
| Recoverable 8 | 3 / 5 | 0.350723 | 0.988242 | 1.991646 |

The mixed population is sparse and concentrated. `office_02`, `livingroom_04` and `livingroom_01` alone contain 16 of the 27 facts.

The recorded depth gaps include substantial physical separations. A near-threshold GT depth-gap explanation is insufficient for all observed failures.

### 5.2 Eight recoverable high-confidence reversals

The following entries are the number of correct votes out of eight for phases \(j=0,\dots,7\), using the recorded half-vote convention.

| Scene / fact | Per-phase correct vote totals | \(C_f\) |
|---|---|---:|
| `lectureroom_10` #40 | 7, 4, 8, 8, 8, 4, 8, 1 | 0.9000 |
| `office_01` #55 | 8, 6, 6, 7, 3, 1, 0.5, 2.5 | 0.6563 |
| `office_02` #5 | 7, 3, 5, 7, 6, 6, 4, 1 | 0.5500 |
| `livingroom_04` #11 | 1.5, 0, 1.5, 8, 4, 3, 0, 4 | 0.8000 |
| `livingroom_04` #36 | 0, 4, 8, 8, 8, 8, 7, 3 | 0.7000 |
| `livingroom_04` #75 | 0, 0, 5, 6, 8, 5.5, 3.5, 2.5 | 0.4688 |
| `livingroom_01` #83 | 7, 7, 1, 0, 2, 5, 2.5, 3 | 0.5000 |
| `livingroom_01` #106 | 1, 4, 3, 1, 0, 7, 0, 0 | 0.3333 |

All eight identities survive the strict binary reconstruction.

They establish genuine instances of phase-dependent physical ordering reversal in the saved model predictions. Five of the eight have concordance above 0.5. Recoverability therefore provides limited support for a general confidence-ranking inversion.

Across the entire JPEG evaluation population:

- 36 facts have at least one high-confidence wrong phase.
- Eight also have a high-confidence correct phase.
- Sixteen are wrong at every fixed-phase majority.
- Fourteen are high-confidence wrong at every fixed phase.

Persistent failure accounts for a substantial fraction of the high-confidence error population.

### 5.3 Why Cal-Margin collapses selective error

The primary JPEG ensemble contains 16,384 phase-fact decisions.

Of these, **16,079 are unanimous**. Vote confidence has poor resolution within this large top-confidence group. The raw confidence ranking therefore relies extensively on deterministic hash tie-breaking.

| Quantity | Fixed raw | Cal-Iso | Cal-Margin |
|---|---:|---:|---:|
| Retained phase-fact decisions | 13,104 | 13,104 | 13,104 |
| Retained error equivalents | 125 | 125 | **7** |
| Distinct facts contributing retained errors | 26 | 26 | **1** |
| R80 | 0.953907% | 0.953907% | **0.053419%** |

The independently fitted standardized logistic coefficients were:

| Feature | Coefficient |
|---|---:|
| Vote confidence | +0.226486 |
| Absolute predicted depth margin | **+5.428291** |
| Intercept | +10.169197 |

The empirical normalized depth-margin distributions explain the improvement.

| Population | Median absolute margin |
|---|---:|
| Wrong fixed-phase decisions | 0.008435 |
| Correct fixed-phase decisions | 0.266515 |

Ranking by predicted absolute margin alone produces **0.061050%** R80. Almost all the improvement is already explained by the margin feature.

Cal-Iso cannot distinguish the many unanimous decisions. Cal-Margin ranks them using accessible depth-output information.

#### The seven surviving Cal-Margin errors

All seven belong to **`lab_08`, fact 102**.

| Attribute | Value |
|---|---|
| Axis | Horizontal |
| Reference transition | (299, 389) |
| Endpoint \(u\) | (299, 385) |
| Endpoint \(v\) | (299, 393) |
| GT depth \(u\) | 3.969271 m |
| GT depth \(v\) | 2.999452 m |
| GT gap | 0.969820 m |
| True ordering label | 0 |
| All 64 JPEG votes | 1 |
| Incorrect retained phases | 0–6 |

Its eight absolute fixed margins are:

```text
0.09360  0.13006  0.12151  0.15784
0.13713  0.13182  0.09239  0.07998
```

This is a systematic, confidently incorrect geometric prediction. Recombining the same 64 binary votes cannot correct it.

#### Why 2-step Cal-Margin and DAV2 reach zero

| Arm | Full error equivalents | Maximum wrong margin | Minimum retained margin | R80 |
|---|---:|---:|---:|---:|
| DDIM 2-step Cal-Margin | 34 | 0.07561 | 0.09361 | **0%** |
| DAV2 JPEG | 32 | 0.08883 | 0.09879 | **0%** |

Both methods exclude every observed wrong or tied evaluation decision at the registered coverage.

The result is an empirical selective-ranking success on this pilot. It provides no guarantee of zero error on new scenes. Their respective full-coverage errors remain 1.660156% and 1.562500%.

### 5.4 Is the JPEG–VAE micro-effect genuine?

**The saved evidence supports a small, repeatable codec-origin sensitivity. The proposed JPEG-specific causal mechanism remains unestablished.**

I conducted additional descriptive robustness checks on the already available evaluation records. These checks do not replace the preregistered gates.

#### Numerical and boundary sensitivity

For the JPEG ordering interaction, only **41 of 2,048 facts** have nonzero \(d_0d_8\). Twenty-five contribute positively and sixteen negatively.

The result is sparse, but the positive mean survives removing each evaluation scene individually. The minimum leave-one-scene-out JPEG \(S\) is +0.000276693.

| Minimum endpoint border | Retained evaluation facts | JPEG ordering \(S\), pooled | JPEG \(VAE_S\), pooled |
|---|---:|---:|---:|
| Registered 32 px | 2,048 | 0.000415802 | 1.761748 |
| 64 px | 1,616 | 0.000352916 | 1.766461 |
| 96 px | 1,214 | 0.000440821 | 1.777963 |
| 128 px | 632 | 0.000358485 | 1.860841 |

The persistence at wider margins argues against an explanation entirely attributable to direct endpoint sampling within reflected boundary regions.

I also identified two evaluation scenes where the highest-fitting JPEG quality changes between codec origins:

- `lectureroom_01` — quality 13 → 12.
- `office_02` — quality 14 → 15.

Restricting the descriptive analysis to the other fourteen scenes gives JPEG \(S=0.000370571\) and \(VAE_S=1.808183\). The signal survives that restriction.

#### VAE control interpretation

The independently recomputed scene-level JPEG VAE interaction exceeds the JPEG2000 interaction in all sixteen evaluation scenes.

For RGB, the origin-zero and origin-four VAE diagnostic values are identical at model phases 4, 8 and 12 for all 2,048 evaluation facts. The resulting RGB \(d_8\) is exactly zero under algebraically grouped subtraction.

The JSON residual of approximately \(-1.39\times10^{-19}\) is floating-point cancellation.

The RGB control has an important structural limitation. Reflection shift followed by inverse shift changes the outer image boundary, and subsequent positive model shifts can remove that changed region. Thus the zero RGB VAE interaction is partly built into the geometry of the control.

The VAE signal also uses squared pixel-L1 interaction units. Its magnitude cannot be directly compared to the dimensionless correctness-product statistic.

Most importantly, the empirical fact-level correlation between the JPEG VAE interaction product and JPEG ordering interaction product is only **0.01004**. The corresponding JPEG2000 correlation is **0.00082**.

The records establish VAE reconstruction sensitivity to shifted codec inputs. They provide little direct evidence that this sensitivity mediates the observed ordinal failures.

#### Scientific claim boundary

The defensible interpretation is:

> Under the frozen VGA iBims-1 pilot, equal-byte lossy compression and integer input shifts produced measurable changes in VAE reconstruction error and occasional changes in physical depth-ordering predictions. JPEG showed a small positive replicated codec-origin interaction relative to the RGB diagnostic. The JPEG interaction failed its preregistered magnitude and JPEG2000-specificity requirements. The experiment did not establish confidence inversion, causal VAE mediation or operational superiority.

A numerical rounding artifact alone cannot explain the JPEG and JPEG2000 VAE statistics. Remaining explanations include compression distortion, grid alignment, image-boundary propagation, content-dependent quality selection and downstream model sensitivity.

The experiment cannot isolate these mechanisms conclusively.

---

## 6. Binding wording and next-step constraints

### 6.1 Permitted wording for `R39_summary_zh.md` and `STATUS.md`

Recommended Chinese summary:

> **R39-P1：预注册门槛失败，1/8 通过，仅 P6 通过，归档并停止推进。** 独立审计从原始 CSV 复算了全部主要统计量、基线、20,000 次场景级配对 bootstrap 和 10,000 次置换检验，原实现数值复现至浮点精度。审计发现单次预测深度相等时的投票处理与绑定定义不一致，且原置换未保持整张预测图的相位标签一致性。按严格二值投票重新计算后，混合结果事实由 27 个变为 26 个，置信度一致性由 0.4749 变为 0.5455，最终仍仅 P6 通过。JPEG 存在微弱的编码网格与输入相位相关现象，但未达到预注册效应量及 JPEG2000 对照要求，未证实置信度反转或 VAE 因果机制。简单预测深度间隔校准已显著优于相位混合方案。59 个未使用场景继续封存。

### 6.2 Prohibited claims

The following claims must be excluded from the scientific record:

- A verified diffusion confidence-inversion mechanism.
- A successful JPEG–VAE phase-locking causal demonstration.
- A passed P7 based solely on the positive JPEG-minus-RGB lower bound.
- Novel Latin-square TTA methodology.
- Operational superiority over ordinary augmentation, calibrated fixed inference, multistep inference, DAV2 or alternative equal-byte codecs.
- A general zero-error guarantee for calibrated two-step DDIM or DAV2.
- Guaranteed unseen-scene conformal coverage.
- Fully verified all-attempts accelerator expenditure.
- Independently verified NVIDIA PID peak memory.
- Completely clean preregistration provenance without mentioning the Stage 0 tolerance and stale runner hash.
- Completion of an independently immutable publication record while the results remain untracked.

### 6.3 Binding disposition

| Action | Decision |
|---|---|
| Preserve original raw CSVs and negative results | **REQUIRED** |
| Record the strict-vote sensitivity analysis separately | **REQUIRED** |
| Preserve original registration and historical runner hashes | **REQUIRED** |
| Correct reporting and accounting qualifications | **REQUIRED** |
| Continue R39-P1 as an advancing candidate | **PROHIBITED** |
| Open sealed59 to rescue statistical support | **PROHIBITED** |
| Relax gates or redefine eligible facts retrospectively | **PROHIBITED** |
| Additional GPU executions under this audit | **NOT AUTHORIZED** |

---

## Final binding decision

**Forensic audit:** `INVALID_BUG_FOUND`

**Numerical reproducibility:** `PASS`

**Holdout integrity:** `PASS_ON_AVAILABLE_EVIDENCE`

**Original implementation:** `FAIL_PREREG_GATES (1/8 PASSED)`

**Strict binding-rule reconstruction:** `FAIL_PREREG_GATES (1/8 PASSED)`

**Scientific disposition: `ARCHIVE / DO NOT ADVANCE`**

The negative advancement decision is robust. The statistical implementation defect changes scientifically meaningful quantities, including the direction of the confidence-concordance point estimate, while leaving every gate's pass/fail status unchanged.