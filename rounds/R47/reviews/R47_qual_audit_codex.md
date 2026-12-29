# R47-QUAL-AUDIT — Independent forensic pre-unseal audit

## Binding verdict — **NO-GO**

**R48-C1 is denied authorization to unseal ALOI-CONFIRM.**

The submitted package passes its cryptographic integrity checks, but fails executable qualification. I independently reproduced production startup failures, incorrect numerical boundary decisions, inadequate custody enforcement, and incomplete scientific replay.

The submitted `12/12 PASS` synthetic receipt does not establish readiness for the irreversible confirmation run.

| Audit item | Result |
|---|---|
| Package integrity | **PASS — 11/11** |
| Governing document hashes | **PASS — 5/5** |
| DINO model/configuration/processor hashes | **PASS — 3/3** |
| CALIB transport parameters | **PASS** |
| Binding patches | **3 PASS, 13 FAIL_BLOCKER** |
| Production authorization | **DENIED** |
| ALOI-CONFIRM custody during this audit | **SEALED** |
| Audit GPU consumption | **0.0 GPU-min** |
| Repository modifications | **None** |

I did not read, stat, list, or open the protected CONFIRM images or manifest. I executed no Git commands, production launch, real inference, or GPU workload.

---

## 1. Integrity and governing hierarchy

### 1.1 Exact audited versions

**Preregistration SHA-256**

```text
a36c35d8998b12b9e74019fb5aad73d4171825d63ccf2be44da0adc341e3816f
```

**Package ledger SHA-256**

```text
ea048474158d8901c0bb013aef161815fac5fb9b31b3631fbcf3e9238ad6d3fd
```

Both match their prospective queue registrations. **Neither digest receives release approval.**

### 1.2 Package verification

Every ledger entry matched its recorded byte length and complete SHA-256 digest.

| Artifact | Bytes | Result |
|---|---:|---|
| `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md` | 30,579 | PASS |
| `QUALIFICATION_REPORT.md` | 11,798 | PASS |
| `calib_transport_bundle.json` | 3,861 | PASS |
| `confirm_core.py` | 45,111 | PASS |
| `open_audit_confirm.c` | 11,170 | PASS |
| `open_audit_confirm.so` | 21,280 | PASS |
| `replay_r47_confirm.py` | 26,310 | PASS |
| `run_r47_confirm.py` | 66,595 | PASS |
| `supervisor_r47_confirm.py` | 25,772 | PASS |
| `synthetic_qualification_results.json` | 2,890 | PASS |
| `test_r47_synthetic_fixtures.py` | 23,456 | PASS |

All Python files compiled in memory. The C source passed `gcc -fsyntax-only -Wall -Wextra -Werror`.

I repeated the package integrity verification at the end of the audit.

### 1.3 Governing documents

| Document | Recomputed SHA-256 | Result |
|---|---|---|
| R28 adversarial review | `a94d92744abc02d55cb37e27ee564b8dc69c95b5266ad9ec9cc85e54eb85c949` | PASS |
| R28 S2 amendment | `0430bcf1b14b3229617ae27fc5458920e25451e21d17977334aab347150f0600` | PASS |
| R28 C1 independent audit | `cd464ff56589ceb203736968d737eb21ee7d35befee172eee319b2b1739dc463` | PASS |
| R46 independent audit | `5ae030946d638814225bd800a7e11256831f146e445ddee2a25a2d5b122856f0` | PASS |
| R46-C1 audit amendment | `2b33685cb07604205f2fcab88ecfe731a0671bd205af2e94345c65421d6c4ec8` | PASS |

---

## 2. Binding Patch 1–16 scorecard

The assessment applies to the complete executable contract, including failure handling and evidence preservation.

| Patch | Verdict | Independent finding |
|---|---|---|
| **1** | **PASS** | Governing hierarchy, administrative disclosures, exact-M1 diagnostic and anti-rescue rules preserved. |
| **2** | **FAIL_BLOCKER** | Firewall defaults to allowing unrecognized paths. Production imports fail. Mount isolation and manifest validation are incomplete. |
| **3** | **FAIL_BLOCKER** | Optical formulas largely agree with R46. Production runtime is broken under the firewall, runtime digests are incomplete, and clean parity is fabricated as unity. |
| **4** | **FAIL_BLOCKER** | Factorial and bootstrap structure correct. Fit diagnostics, nonfinite handling and production-to-replay numerical agreement fail qualification. |
| **5** | **FAIL_BLOCKER** | Exact optical arithmetic passes. Production verdict propagation permits execution failures to escape precedence. |
| **6** | **FAIL_BLOCKER** | Ordinary enumeration reproduces. Exact D ties fail, feedback charging is incomplete, and required likelihood evidence is absent. |
| **7** | **FAIL_BLOCKER** | Signed decomposition reproduces. Required denominator failures can crash, be misclassified, or suppress unaffected intervals. |
| **8** | **FAIL_BLOCKER** | Matched-policy formulas and packet framing pass. Complete schedule reconstruction, RS accounting and wire-to-gate verification are missing. |
| **9** | **PASS** | All 12 combinations independently verified against the seven registered outcomes. |
| **10** | **FAIL_BLOCKER** | Frozen route and transported parameters pass. Policy freeze lacks timely immutable authentication and complete replay. |
| **11** | **FAIL_BLOCKER** | All six inequalities exist. A reproducible slope-rounding counterexample defeats the strict denominator guard. |
| **12** | **PASS** | P2 thresholds, P3 null ratio and unfiltered paired linear NI are implemented and independently reproduced. |
| **13** | **FAIL_BLOCKER** | Pure precedence function works, but production custody, replay, failure and missing-value handling are disconnected. |
| **14** | **FAIL_BLOCKER** | Prospective limits and quota arithmetic exist. Published launch command, live watchdog, lifetime VRAM, failure receipts and attempt enforcement are insufficient. |
| **15** | **FAIL_BLOCKER** | File-count arithmetic is plausible. Mandatory scientific exports and exhaustive disk replay are absent. |
| **16** | **FAIL_BLOCKER** | Submitted tests pass their own assertions while omitting production-only paths and several mandatory adversarial cases. |

---

## 3. Independent hostile verification results

### 3.1 CALIB transport bundle — PASS

I inspected the entire JSON structure and independently reconstructed its contents from the authorized R46-C1 CSV and NPZ.

| Verification | Result |
|---|---|
| `r46_betas.csv` digest and length | Exact |
| `aloi_calib_r46_spacing60_per_object.npz` digest and length | Exact |
| Transported betas | **30/30 exactly equal** |
| FA, CP and hybrid calibration utilities | **24/24 exactly equal** |
| `110` calibration action differences | Exact |
| `101` calibration action differences | Exact |
| Primary static action | `AAB` |
| Frozen route | `FFCFFCC` |
| Images, image payloads or feature tensors | **Zero** |

The independently reconstructed route is

```text
[false, false, false, true, false, false, true, true]
```

It agrees with `confirm_core.py:78–79` and `calib_transport_bundle.json:109–136`.

### 3.2 Optical arithmetic and bootstrap — PASS

I independently regenerated the registered `(20000,100)` little-endian int32 bootstrap matrix.

```text
5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba
```

The exact eligibility tests produced the required decisions.

| Exact test | Result |
|---|---|
| `3306/36000` | Reject |
| `3307/36000` | Accept |
| `8707/36000` | Accept |
| `8708/36000` | Reject |
| Absolute shift exactly `1/10` | Accept shift criterion |
| Absolute shift `3601/36000` | Reject shift criterion |
| Two-way and three-way tie example | Exact `5/12` |

The optical arithmetic itself is sound.

### 3.3 Independent channel enumeration

I reconstructed the multinomial probabilities using integer weights, independently aggregated Six-Stat and D states, and reconstructed conditional shuffle and Rep-5 decisions.

| H | Histograms | Six states | Full regime accuracy | Six regime accuracy |
|---:|---:|---:|---:|---:|
| 4 | 330 | 329 | 0.743652344 | 0.740356445 |
| 8 | 6,435 | 6,105 | 0.825058007 | 0.784055608 |
| 16 | 245,157 | 194,769 | 0.907321394 | 0.781696528 |

The ordinary non-tied policy calculations agree to approximately `4.3e-15` or better in the tested case. The Rep-5 majority error is correctly calculated as `0.05792`.

An exact-tie counterexample fails, documented in P0-07 below.

### 3.4 Track 1 exhaustive decision table — PASS

Independent enumeration of all 12 combinations produced exactly seven distinct registered outcomes.

| Gate A | Gate B | Codec PASS | Codec FAIL |
|---|---|---|---|
| PASS | Full | Full transfer | Policy and mechanism, codec failure |
| PASS | Suppression | Policy and suppression | Policy and suppression |
| PASS | Failed | Policy only | Policy only |
| FAIL | Full | Mechanism without policy | Mechanism without policy |
| FAIL | Suppression | Suppression only | Suppression only |
| FAIL | Failed | Phase-B failure | Phase-B failure |

`confirm_core.py:752–767` passes.

### 3.5 Historical CALIB mathematical reconstruction

Applying the R47 core to the authorized R46 unit records reproduced the following historical values.

| Quantity | Recomputed |
|---|---:|
| L2 T | 0.2926955444 |
| R | 0.0644923896 |
| A | 0.1239966110 |
| B | 0.1042065438 |
| R′ | 0.0807193554 |
| A′ | 0.2020968817 |
| B′ | 0.0098793073 |
| J | −0.0943272365 |
| Telescoping error | 0.0 |
| L3 invalid bootstrap maximum | 1 |
| M1 invalid bootstrap maximum | 283 |
| Hybrid Full−Static | 0.0080648619 |
| Hybrid Full−Six | 0.0026385424 |
| D retention | 0.9770744688 |
| D linear NI margin | 0.0002183519 |

I independently reconstructed the paired NI interval using direct object-index resampling. Endpoint discrepancy was approximately `5.1e-18`.

A deliberately perturbed case containing **9,824 nonpositive Full-gain draws** retained the complete bootstrap distribution and correctly failed P3 with a null ratio.

These are CALIB and synthetic verification results only.

### 3.6 Production tensor and numerical checks

I independently exercised the relevant PyTorch tensor operations on CPU with CUDA hidden.

| Operation | Observed result |
|---|---|
| Distance tensor | `(3,100,24,100,24)`, float64 |
| Receiver scores | `(7200,100)`, float64 |
| Fractional accuracy | float64 |
| Frame utilities | `(3,100,24)`, float64 |
| Log-opinion pooling | float64 |
| Late-probability pooling | float64 |

I found no intrinsic shape or mixed-dtype error in the inspected production scoring expressions at `run_r47_confirm.py:343–466,588–606`.

The three checkpoint digests independently matched the registration.

Actual CUDA inference, CUDA memory behavior, live GPU handshake and real-image parity remain **NOT_RUN**. The observed production import failure prevents qualification before those stages.

### 3.7 Packet and trace checks

I independently verified 7,200 synthetic packets, including every header, sequence number, payload length and CRC32. Eight corruption cases were rejected.

The registered trace generator produced:

- 576,000 paired channel slots.
- 552,000 completed interleaved frames.
- 72,000 flush-packet positions.
- 451,584 transmitted bits per burst.

Independent reconstruction of every effective mask agreed with the registered causal mask formula.

The regenerated uint8 trace digest was:

```text
6c707a1a91ac68d964ec6b38f2a64010a3e58f9578d43547232e472afd20a5e3
```

The submitted replay never independently regenerates and compares this trace.

---

## 4. Binding P0 blockers

All file references below are relative to `experiments/R47-QUAL_aloi_confirm_preunseal/` unless otherwise indicated.

### P0-01 — Published production command fails before the runner starts

**Evidence**

- `QUALIFICATION_REPORT.md:52–61`
- `supervisor_r47_confirm.py:255–261,272–279,330–355`
- `supervisor_r47_confirm.py:226–230`

The published `--out-root` is relative. The supervisor constructs a relative attempt directory and then sets that directory as the child working directory.

Consequently, the mount receipt redirection resolves as:

```text
<attempt-dir>/experiments/R48-C1_aloi_confirm_oneshot/<attempt-id>/mount_receipt.txt
```

The nested directory does not exist. With `set -e`, the isolation shell exits before executing the runner.

I reproduced the generated path using a fully mocked mount builder.

The synthetic tests use absolute temporary paths and miss this defect.

**Required correction:** Canonicalize all production paths before creating the attempt, changing directories, constructing the mount script or exporting firewall permissions. Requalify the exact published command with substitute fixtures.

### P0-02 — Production firewall blocks required Hugging Face imports

**Evidence**

- `open_audit_confirm.c:90–100,141–193`
- `run_r47_confirm.py:184–188`
- `supervisor_r47_confirm.py:311–328`

**Reproduced using the submitted `.so` and configured frozen Python runtime**, with CUDA hidden and no dataset access.

The interposer emitted `BLOCKED_EACCES` for legitimate runtime files including:

```text
safetensors-0.8.0.dist-info/METADATA
huggingface_hub/utils/_safetensors.py
```

The import terminated with `PermissionError` on `_safetensors.py`.

The actual frozen packages reside under `var_comm_runtime_20261010/assets/frozen_namespace_v1/`, outside the registered runtime prefixes.

The synthetic runner skips the production Transformers import.

**Required correction:** Bind and authenticate the actual runtime dependencies. Qualify the production import chain under the final firewall with zero unexpected denials. Avoid granting broad access to unrelated cache or dataset trees.

### P0-03 — Access control is not deny-by-default

**Evidence**

- `open_audit_confirm.c:103–139,141–193,195–203`
- `supervisor_r47_confirm.py:136–150,185–228,486–488`

`classify_path()` returns unrestricted, unlogged access for unrecognized paths.

My dummy-path `openat64` tests reproduced direct denials for CALIB, COIL-100 and LibriSpeech. However, the following historical names reached ordinary filesystem lookup without `EACCES`:

```text
COCO, MSNBC, StatsBomb, FEVER, MassBank, Fluvius,
ETOPO, CORD-v2, PDEBench, iBims-1
```

An arbitrary unapproved `.pt` path and an unmonitored parent-traversal path also escaped classification.

Additional failures:

- Lexical concatenation does not guarantee canonical containment or prevent link-based aliases.
- Audit records describe attempted opens before successful completion.
- The logger ignores write failures and truncates long records.
- The verifier accepts unexpected non-CALIB access records.
- The replay subprocess does not explicitly preserve the external audit FD at `run_r47_confirm.py:1064–1067`.

I supplied a synthetic 7,200-entry log containing traversal paths and invalid operation names. The supervisor returned `VALID_SUPERVISED_CONFIRMATION`.

**Required correction:** Enforce an actual allowlist at the filesystem boundary, retain complete independently protected logs, verify successful authorized accesses against the exact expected set, and reject malformed or unexpected records.

### P0-04 — Physical isolation and manifest identity checks are incomplete

**Evidence**

- `supervisor_r47_confirm.py:178–231,285–308,486–488`
- `run_r47_confirm.py:148–151,190–206,235–250`

The generated production mount script binds the manifest read-only. It does not establish the promised read-only binds for the image directory, model directory, source directory or transport bundle.

The receipt acceptance condition only searches for `tmpfs` and `ALOI_CALIB`. Missing mandatory mounts or incorrect permissions can pass that test.

The supervisor also hashes the manifest before entering the isolated child, without comparing it against the independently preserved historical digest.

**Path-resolution finding:** I checked all 7,200 authorized CALIB manifest records. Their schema confirms that stripping the split prefix before joining with `confirm_dir` is correct. I found no double-prefix defect in `run_r47_confirm.py:241–243`.

The remaining validation deficiencies are substantive:

- No independent rank reconstruction.
- No `class_idx == ci` assertion.
- No canonical object-directory and filename comparison.
- Missing `angle_deg` is silently accepted through a default.
- No complete authenticated manifest identity check.
- No guaranteed one-to-one canonical physical-file mapping.

**Required correction:** Validate the complete historical schema and digest inside the authorized execution boundary. Verify every required mount and its effective access mode before releasing any image read.

### P0-05 — Inference evidence and runtime binding are incomplete

**Evidence**

- `run_r47_confirm.py:157–166,191–212,230–233,304–328,1036–1045`

The padding, PIL bicubic resize, optical tuples, CUDA key formulas, geometric shifts, degraded parity seeds, TF32-off settings and `0.995` degraded parity abort are present.

However:

- Runtime versions are recorded without the required immutable runtime digests.
- Model parameter dtype is not explicitly verified.
- `gal_parity_cos = np.ones(64)` at line 308 produces an artificial perfect clean-gallery parity statistic.
- The summary presents that artificial value as a measured parity result.
- The production import chain is unqualified.

**Required correction:** Record the genuine live-gallery provenance or perform an actual defined parity comparison. Authenticate the complete runtime, verify actual inference precision, and preserve per-sample parity evidence.

### P0-06 — Beta fitting can falsely converge or fail the registered replay tolerance

**Evidence**

- `confirm_core.py:386–444`
- `run_r47_confirm.py:421–444,649–660,701–718,774–790`
- `replay_r47_confirm.py:173–179,206–215,239–243`

The expected CSV arithmetic is correct:

```text
45 × (4 × 4 + 2 × 4) + 30 = 1,110 rows
```

Four defects remain.

1. A NaN-containing synthetic score matrix produced `INTERIOR_CONVERGED` with NaN gradient and NLL.
2. Production uses Brent fitting while CPU replay uses a Newton implementation with a gradient-based stopping criterion.
3. INT8 failed-fit status is not incorporated into `any_failed_beta_fit`.
4. Alternative fixed-gamma diagnostics use only mask `4` while declaring observations from masks `1,2,4`.

I reproduced fit discrepancies exceeding the required absolute tolerance on ordinary synthetic `(7200,100)` score matrices.

| Numerical comparison | Observed discrepancy |
|---|---:|
| Independent NumPy Brent versus submitted Newton | `1.144e-12` |
| PyTorch CPU gradient/Brent versus submitted Newton | Up to `1.840e-12` |
| Permitted | `1.000e-12` |

The synthetic pipeline uses the same CPU fitter for generation and replay, concealing this difference.

**Required correction:** Establish a verified common numerical fitting contract, reject nonfinite inputs and outputs, capture all failed fits, and verify every reported fit field and observation set. Preserve the registered tolerance.

### P0-07 — Exact D tie-breaking and feedback accounting fail

**Evidence**

- `confirm_core.py:217–220,245–289`
- `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md:94–98`
- `run_r47_confirm.py:868–882,953–984`

For `H=16` and calibration differences `[-1,+1]`, D state zero has exactly equal E/O likelihoods by symmetry. The registered tie rule must choose AAA.

Floating aggregation instead produced:

```text
P(D=0 | E) = 0.07475713646721303
P(D=0 | O) = 0.07475713646721278
```

That rounding difference reverses the action.

| D action rate | Independent exact result | Submitted core |
|---|---:|---:|
| E | 0.1402953199 | 0.0655381834 |
| O | 0.9344618166 | 0.8597046801 |

The resulting D discrepancy is approximately `0.0747571`. Rep-5 rates differ by approximately `0.0661`.

The registration also lacks complete explicit feedback charge accounting, and the exports omit the full zero-gain/shuffle evidence across the registered analyses.

**Required correction:** Make mathematical ties deterministic under the stated rule, verify likelihood symmetry with exact controls, and explicitly register and export feedback mapping, five transmitted bits, posterior redecision and applicable resource accounting.

### P0-08 — Denominator failures violate the binding precedence rules

**Evidence**

- `confirm_core.py:508–546,558–571,604–636,649–684,713–734`
- `run_r47_confirm.py:683–686,814,839–855,901–907,987–1006`

Independent hostile cases established:

| Injected condition | Submitted behavior |
|---|---|
| One seed with zero calibration `u1` | Gate A can retain `valid_denom=True` and a null per-seed result |
| Zero INT8 calibration `u1` | Gate C becomes a scientific failure without global Priority 2 |
| Zero Gate B point denominator | Returns a shortened dictionary lacking `T` and other required fields |
| One invalid `0_I` bootstrap draw | All decomposition CIs become null, including unaffected T and J |
| Invalid interleaver denominator | Direct unguarded division |
| Invalid required calibration combined with optical failure | Can reach Priority 3 |

The shortened Gate B dictionary is immediately dereferenced at `run_r47_confirm.py:843`, producing a runtime failure instead of the registered disposition.

**Required correction:** Collect every required calibration, seed, evaluation, codec and bootstrap denominator failure before issuing a verdict. Preserve a complete result schema, retain unaffected estimates and intervals, and propagate every required L2 failure to Priority 2.

### P0-09 — Codec schedule and wire-to-Gate-C replay are incomplete

**Evidence**

- `confirm_core.py:81–89,471–502,706–748`
- `run_r47_confirm.py:729–779,884–913`
- `replay_r47_confirm.py:148–193,282–315,328–337`

The FP32-matched policy fidelity calculation and INT8-calibrated Full−Six calculation are correctly distinguished.

The complete communication contract remains unimplemented.

- The runner serializes individual feature vectors, but does not reconstruct and verify the complete transmitted interleaver schedules.
- `PKT_CODEC_FLUSH` is defined but never used to serialize the three flush packets.
- The 451,584-bit value is calculated from constants.
- The 1,536-bit RS padding is asserted in prose and a constant without source-dimension and three-transmitted-block reconciliation.
- The replayer reconstructs INT8 evaluation utilities but takes calibration utilities used for Gate C directly from the public NPZ.
- It does not independently regenerate trace masks or validate all packet-to-slot assignments.
- It compares the Gate C Boolean without comparing the actual fidelity and advantage estimates and CI endpoints.

The historical RS framing at `experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py:2893–2904` requires 4,608 source payload bits plus 1,536 padding bits per transmitted block, with three transmitted blocks explicitly charged.

**Required correction:** Reconstruct both complete schedules from persisted bytes, verify every boundary and flush position, derive calibration and evaluation policies from reconstructed evidence, and compare all Gate C numerical and discrete outputs.

### P0-10 — Calibration policy freeze is neither immutable nor completely verified

**Evidence**

- `run_r47_confirm.py:630–638,662–725,780–790,809–832,1055–1062`
- `replay_r47_confirm.py:264–280`

The primary `FFCFFCC` route is correctly independent of the refitted route.

The receipt is written before the principal policy-scoring section, but:

- Evaluation utilities and optical diagnostics already exist.
- The receipt is written through ordinary overwrite-capable `write_text`.
- Its digest is generated only at the final ledger stage.
- The supervisor does not independently attest its creation time and content.
- The receipt omits the complete seed-specific and codec decision freezes.
- Replay verifies selected calibration differences and the refitted route, without verifying all frozen rates and decisions.

I found no demonstrated evaluation-driven route selection in the primary code. The missing evidence prevents certification of the required separation.

**Required correction:** Establish an independently timestamped, immutable, hashed calibration-only freeze covering every fitted policy before evaluation-side analysis. Verify every applicable rate, decision and policy identity during replay.

### P0-11 — T2-P1 strict slope guard can accept equality

**Evidence**

- `confirm_core.py:329–350,792–808`

All six strict endpoint comparisons are present. Independently injected equality cases for each comparison correctly failed.

The slope calculation uses subtraction of two previously evaluated action differences. This introduces cancellation at the denominator threshold.

A reproducible counterexample is:

```python
u = np.array([
    0., 2e-12, 2e-12, 3e-12,
    2e-12, 3e-12, .01, .0100000000005
])
```

For pair `110`, direct evaluation of the registered slope gives exactly `[1e-12, 1e-12]`.

The submitted function returns:

```text
[1.0000002416978498e-12, 1.000000295408483e-12]
valid = True
```

Equality must fail.

**Required correction:** Calculate the registered slope directly from the complementary-mask utility vector. Requalify equality and adjacent floating-point boundary cases.

### P0-12 — Master verdict is disconnected from actual execution integrity

**Evidence**

- `confirm_core.py:365–380,919–984`
- `run_r47_confirm.py:986–1006,1030–1069`
- `replay_r47_confirm.py:321–337`
- `supervisor_r47_confirm.py:124–174,488–534`

The pure master function correctly handled all eight custody/execution/optical Boolean combinations I tested.

The production wiring defeats that precedence:

- The runner hardcodes `custody_and_resource_ok=True`.
- Replay independently hardcodes the same value.
- The scientific verdict and ledger are finalized before replay and supervisor completion.
- Replay exceptions leave the earlier scientific verdict on disk.
- Supervisor classification collapses all nonzero children into `INVALID_OR_KILL_STOP`, including parity and execution failures.
- An execution-invalid master decision does not itself force unsuccessful runner termination.
- `find_unexpected_nonfinite` ignores arbitrary `None` values and NumPy arrays. Its `allowed_null_keys` parameter is unused.

I also reproduced acceptance of a codec fidelity lower endpoint approximately `5e-13` above `−0.005`, violating the declared `1e-12` strict-comparison margin at `confirm_core.py:740`.

**Required correction:** A single final adjudication must consume actual custody, monitor, execution, completeness and replay results. Preserve immutable provisional evidence separately. Enforce schema-aware intentional nulls, finite numerical validation and consistent strict margins.

### P0-13 — Stage deadlines and failure-path accounting are unsound

**Evidence**

- `supervisor_r47_confirm.py:378–405,409–438,440–484,499–528`
- `run_r47_confirm.py:208–228,588–596,793–797,1064–1069`

I executed the actual supervisor polling loop in memory with mocked process, time and filesystem inputs.

| Mocked condition | Observed behavior |
|---|---|
| S1 missing at 360.5 seconds | Correctly killed |
| S1 marker first observed at 360.5 seconds | **Accepted** |
| All four markers first observed at 1469.9 seconds | **Accepted** |
| Handshake `nvidia-smi` timeout | Exception escaped final receipt path |

The supervisor records newly observed markers before checking their deadline. It does not subsequently validate their actual completion times.

Other defects include:

- Missing final enforcement of elapsed time including teardown.
- No complete synchronized lifetime GPU-memory receipt after final scoring.
- No reliable closure for handshake, process-launch or post-exit query exceptions.
- Unbounded `proc.wait()` in an exceptional path.
- No measured work-unit admission forecast against remaining stage time.
- Synthetic verdict evaluation accepts NaN handshake drop and NaN monitoring gap.

The registered 15-second handshake acknowledgement windows also require qualification against the actual polling and query timeout behavior.

**Required correction:** Enforce monotonic stage deadlines before accepting completion, independently supervise shutdown, capture synchronized lifetime peaks, and guarantee final failure receipts and charges for every exit path.

### P0-14 — One-shot authorization and runtime forecast are insufficient

**Evidence**

- `QUEUE.json:7–51,6998–7004,7067–7099`
- `supervisor_r47_confirm.py:234–261,281–308,339–341`
- `QUALIFICATION_REPORT.md:52–61`
- `PREREGISTRATION_R48_ALOI_CONFIRM_v2.md:168–181`

The proposed cumulative limits are correctly registered:

| Limit | Registered |
|---|---:|
| S1 | 360 s |
| S2 | 660 s |
| S3 | 1,180 s |
| S4 | 1,320 s |
| S5 | 1,500 s |
| GPU budget | 25.0 min |
| Shutdown margin | 30 s |
| VRAM | 16,384 MiB |

The quota arithmetic reconciles:

```text
149.3828 + 29.8631 = 179.2459 GPU-min
360 − 179.2459     = 180.7541 GPU-min remaining
180.7541 − 25      = 155.7541 GPU-min remaining after maximum charge
```

The top-level itemized breakdown still omits R46, although the task entry and overall total include it.

Operational blockers remain:

- No enforceable single-attempt consumption record or exclusive launch lock.
- An environment token substitutes for verification of the exact independent approval.
- The supervisor records source hashes without enforcing equality to the approved ledger.
- Production arguments permit wall-cap overrides and forwarding runner flags, including replay suppression.
- No enforced live rolling-budget admission check.
- No complete failure/exposure accounting mechanism.
- No affirmative idle A800 qualification before launch.
- The 95-second S1 forecast contradicts the cited historical timing. R46 already required 93.61 seconds for model loading and handshake, followed by 70.84 seconds for PNG verification, before the newly required full live gallery extraction.

The existing raw score payload alone is approximately 10.138 GB. The principal listed numerical and wire payloads total at least 10.217 GB before additional missing evidence.

The storage forecast is plausible in scale. The complete revised execution-time forecast remains unqualified.

### P0-15 — S5 export and replay are materially incomplete

**Evidence**

- `confirm_core.py:177–242`
- `run_r47_confirm.py:613–628,803–832,868–882,1010–1067`
- `replay_r47_confirm.py:92–146,195–256,264–280,301–408`

The archive design does yield the claimed `53 + 15` file count. File counts alone cannot establish losslessness or scientific completeness.

Missing or incompletely authenticated evidence includes:

- Histogram-level likelihoods and aggregation maps.
- Posterior action tables and shuffle weights.
- Complete registered \(g_2,g_3,\kappa_3\) evidence and identity checks.
- Explicit object/view identities and reduction-order records.
- All failed-fit and denominator diagnostics.
- Full policy freezes and authorization receipts.
- Final supervisor evidence within the independently verified artifact set.

The standalone replay has material coverage gaps.

| Claimed coverage | Actual implementation |
|---|---|
| All 1,110 beta records | Checks count, refits selected L2/60 and INT8 FA records |
| All control scores | Spot-checks seed 2401 for two receivers |
| All calibration/evaluation utilities | Selected evaluation arrays |
| Horizon scaling | Histogram count and Full identification accuracy |
| All decomposition CIs | Selected columns |
| All two-axis fields | Selected numerical fields, incomplete row keys |
| Exact-M1 diagnostic | No complete independent comparison |
| Auxiliary zero-shot result | No independent reconstruction |
| Complete Gate C | Selected vector/frame checks and verdict Boolean |
| Complete master evidence | Selected decision fields with hardcoded custody |
| Exact trace identities | Uses stored traces without independent regeneration |

For example, the `w` field, route field, several root values, multiple CI endpoints and individual fitted status fields are outside the explicit replay comparison.

`required_files.issubset(...)` and the raw count check also fail to establish exact archive key equality.

**Required correction:** Define an exhaustive expected-key schema and replay every registered numerical, categorical and count field from the finalized evidence. Require absolute discrepancies at most `1e-12` and exact equality for discrete records.

### P0-16 — Synthetic qualification does not cover the actual release risks

**Evidence**

- `test_r47_synthetic_fixtures.py:132–155,175–199,204–247,252–275,280–289,292–347`
- `synthetic_qualification_results.json:1–83`

The supplied receipt genuinely contains 12 passing entries, reports 0.0 GPU-min and declares CONFIRM unopened.

Its coverage is inadequate:

- T08 injects final verdict flags instead of exercising actual deadline races.
- T09 accepts generic nonzero exits without proving each failure arose from the required access-control decision.
- T10 uses absolute temporary roots and an alternative CPU-only inference path.
- T11 uses synthetic parity numbers and expects the supervisor's generic kill classification.
- T12 tests selected corruption cases while leaving unchecked numerical and categorical fields unchallenged.
- Missing-fit and invalid L2 denominator paths are insufficiently exercised.
- The suite deletes its temporary evidence at line 335.
- The summary's GPU and seal declarations are assigned constants at lines 342–343.

I deliberately did not rerun the submitted live suite. Its current implementation references real protected locations and writes the repository qualification receipt, both incompatible with this audit's custody restrictions.

The live qualification must be redesigned around exclusively synthetic physical paths and independently retained receipts.

---

## 5. Mandatory requalification conditions

A subsequent release review requires all of the following:

1. Correct the production launch, runtime firewall, physical isolation and exact manifest validation.
2. Correct numerical ties, strict boundaries, failed fits, normalization and master-verdict propagation.
3. Establish immutable calibration freezes and enforceable one-shot authorization.
4. Complete byte-level schedule reconciliation, feedback charging and analytical RS accounting.
5. Complete S5 evidence exports and exhaustive independent disk replay.
6. Requalify actual watchdog behavior, failure receipts, synchronized memory peaks and conservative measured runtime.
7. Execute hostile synthetic qualification against the final production code paths without accessing protected CONFIRM material.
8. Issue a new preregistration digest, ledger digest and prospective queue binding, followed by a fresh independent release audit.

The scientific thresholds must remain frozen throughout remediation.

---

## 6. Final binding disposition

| Decision | Binding status |
|---|---|
| R47-QUAL executable acceptance | **FAIL_BLOCKER** |
| R48-C1 prospective release | **NO-GO** |
| Production launch permission | **DENIED** |
| ALOI-CONFIRM unsealing | **PROHIBITED** |
| Registered queue state | Retain `blocked_pending_r47_xhigh_go` |
| Scientific confirmation | **NOT_RUN** |
| Consumed confirmation attempts during this audit | **0** |

The package contains substantial valid mathematical work. Its present execution and evidence guarantees remain insufficient for a one-shot irreversible experiment.

**Preserve the seal. Require remediation and independent requalification before any R48-C1 confirmation access.**