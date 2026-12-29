# R49-QUAL3-AUDIT — Independent pre-unseal stop-loss audit

Binding verdict — NO-GO

**R49-C1 remains prohibited. Keep `ALOI-CONFIRM` sealed.**

The submitted package contains substantial, genuine remediation. However, **8 of 19 P0 items pass and 11 remain blocking under the requested acceptance standard.** I reproduced multiple independent defects, including a verdict-changing numerical counterexample and an exhaustive replay that accepts contradictory custody evidence.

The most consequential findings are:

- All 2,400 evaluation PNGs are decoded before calibration freeze.
- Gate C can apply different policies from the authenticated freeze and reverse its verdict.
- Production authorization accepts the qualification report itself as independent approval.
- The claimed 24,000-burst byte-level verification executes only five reference bursts.
- A modified in-memory archive containing empty custody logs, failed parity, a VRAM breach and invalid accounting passed exhaustive replay with `max_err=0`.

No production experiment was launched.

---

## 1. Integrity and holdout isolation

### Pinned artifact verification

All four supplied reference digests match the files on disk exactly.

| Artifact | Independently computed SHA-256 | Result |
|---|---|---|
| R47-QUAL ledger | `ea048474158d8901c0bb013aef161815fac5fb9b31b3631fbcf3e9238ad6d3fd` | PASS |
| R48-QUAL2 ledger | `652a98c9ffffdac7db3e8851bde6f8a9a0849da1d3b3f324e10c88c7234c704d` | PASS |
| R49-QUAL3 ledger | `7509f9f607d08a9404a7a7f79cbd9939deaf5525496e47cc343e4ce8b441387a` | PASS |
| R49 preregistration v4 | `75b282cae2b4905c9862fea2a88b21dd7ab75340ee7880d02533ba6076662059` | PASS |

Additional verification completed:

- R47 and R48 each passed **11/11 SHA-256 and byte-count checks**. Both audit amendments exist.
- R49 passed **11/11 SHA-256 and byte-count checks**, with exactly 12 directory entries including the ledger and zero `__pycache__`.
- All nine governing-document hashes and eight executable-artifact hashes in v4 match.
- All five full-length hashes in `QUALIFICATION_REPORT.md` match.
- Every complete digest examined is 64 lowercase hexadecimal characters.
- The sealed-manifest digest in v4 agrees with the historical record at `rounds/R28/reviews/R28_audit_C1_codex.md:42`. The sealed manifest itself was excluded from verification.
- Both R46 source artifact digests in the transport bundle match. All 30 transported beta values and three calibration utility vectors agree with the historical exports.

### Isolation attestation

| Boundary | Audit result |
|---|---|
| Sealed confirmation PNG access | **Zero** |
| Sealed manifest access or metadata inspection | **Zero** |
| Production authorization or lock acquisition | **Zero** |
| Confirmation attempts consumed by this audit | **0** |
| GPU charge | **0.0 GPU-min** |
| Worktree or retained-receipt modifications | **None** |
| Python verification runtime | Frozen Python 3.10.12, `-I -B`, CUDA hidden |

All hostile archive mutations were performed through in-memory file representations. The original T09 ledger and package ledger remained unchanged.

Two environment limitations apply. `/tmp` is mounted read-only, preventing a clean linked `.so` rebuild, and `nvidia-smi` could not communicate with the NVIDIA driver. I performed the remaining compiler, binary, CPU model, parser and synthetic checks independently. Neither unavailable check is represented as a live production pass.

---

## 2. Complete closure matrix

File abbreviations below refer to the target package.

- **S** — `supervisor_r49_confirm.py`
- **R** — `run_r49_confirm.py`
- **C** — `confirm_core_v3.py`
- **E** — `replay_r49_confirm.py`
- **F** — `open_audit_confirm_v3.c`
- **T** — `test_r49_qual3.py`
- **V** — `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md`

| Item | Status | Decisive evidence |
|---|---|---|
| P0-01 | PASS | S:566–610, 614–623 and T:381–404. Retained relative-root attempt resolves to the correct absolute directories. |
| P0-02 | PASS | S:757–784 and F:266–291. Frozen HF processor, model and CPU inference succeeded under the submitted interposer with temporary-directory handling adapted to the read-only sandbox. |
| P0-03 | **FAIL_BLOCKER** | F:249–320, 398–464 and S:208–290, 755–809. An unapproved synthetic fixture was successfully read through `freopen` without an audit record. Audit FD remains child-controlled. |
| P0-04 | **FAIL_BLOCKER** | S:156–205, 423–468, 815–833. Pre-exec barrier and nesting repaired, but an unrelated RO filesystem at the required mountpoint still passes. R:344–346, 461–493 correctly implements single-buffer authentication and inode uniqueness. |
| P0-05 | PASS | R:417–459, 495–521, 547–569. Three checkpoint hashes verified, actual FP32 model loaded, clean comparison implemented. Real confirmation-image inference remains NOT_RUN. |
| P0-06 | PASS | C:709–762, R:206–208, 247–249, 270–272, E:201–203, 231–233, 428–430. Exactly one authoritative solver. All four prior fixtures reproduced with zero same-input solver drift. |
| P0-07 | **FAIL_BLOCKER** | C:363–372, 423–428, 489–503. Integer likelihoods are correct, but rational inputs are rounded through binary64 and upstream action arithmetic reverses exact ties. |
| P0-08 | **FAIL_BLOCKER** | C:579–648, 1094–1147 and R:1035–1042. Seed propagation and division guards repaired. Auxiliary null permissions remain excessively broad, and object-array complex nonfinites escape validation. |
| P0-09 | **FAIL_BLOCKER** | C:929–1019, R:1106–1108, E:383–454. Genuine FA and CP reconstruction, but only five reference bursts, self-comparing payload assignments and arithmetic schedule totals. |
| P0-10 | **FAIL_BLOCKER** | R:461–493, 571–574, 829–907, 1156–1161 and C:1283–1305. All evaluation PNGs are decoded before freeze. Gate C recomputes potentially different policies afterward. |
| P0-11 | PASS | C:520–573, 1412–1427. Direct complementary-mask slopes, collapsed intervals, operational domain and all six equality boundaries verified. |
| P0-12 | **FAIL_BLOCKER** | S:1029–1064 and E:628–640 correctly use replayed results. However, the incomplete null schema, Gate C freeze mismatch and unchecked execution evidence still permit unsound adjudication. |
| P0-13 | **FAIL_BLOCKER** | S:30, 585–726, 968–1011, 1033–1045, 1074–1143. Clock, marker checks and replay timeout repaired. Lock-consuming setup and finalization exceptions still escape guaranteed accounting. |
| P0-14 | **FAIL_BLOCKER** | S:113–132, 481–536, 585–593, 728–757, 889–951. Unauthenticated approval, substring verdict parser, unchecked GPU mapping, malformed-row handling and incomplete queue charging. |
| P0-15 | **FAIL_BLOCKER** | E:112–152, 286–317, 643–664, 747–766. A reledgered, contradictory archive passed complete replay with zero numerical error. |
| P0-16 | **FAIL_BLOCKER** | T:249–250, 278–288, 341–377, 439–442, 522–524. Missing advertised late-S4 and live replay-timeout tests, insufficient production coverage and optional raw retention. |
| P0-17 | PASS | C:175–199, R:1144–1149, E:549–557 and historical `run_r28_c1.py:711–719`. All 36 diagnostic rows independently reconstructed. |
| P0-18 | PASS | V:14–35, 61 and `QUALIFICATION_REPORT.md:4–10`. Every eligible full digest verified against disk. |
| P0-19 | PASS | S:50–63, 93–100, 625–632, R:47–55, E:40–48, T:30–48. AST inspection found no module-level protected dataset or manifest resolution. |
| P1 | ADVISORY | `-I -B` and clean package verified. C:506–517 corrects chained pair ties. Complete native CUDA and library provenance remains outstanding. |
| P2 | PASS | T:388–412, 526–542. Supervised attempt and external replay durations are reported separately. |

---

## 3. Live independent replay and retained archive

### Unmodified replay

Executed directly from the worktree root.

```bash
export CUDA_VISIBLE_DEVICES=""
export TMPDIR=/tmp

PY=<FROZEN_RUNTIME>/envs/frozen_visual_py310/bin/python
T=experiments/R49-QUAL3_aloi_confirm_final_lock
A=<PRIVATE_CACHE>/r49_qual3_retained_receipts/20261229T144230Z-pid3380824
I=R49-SYNTH-20261229T144333Z-pid3384932

time "$PY" -I -B "$T/replay_r49_confirm.py" \
  --attempt-dir "$A/rel_out_t09/$I" \
  --raw-dir "$A/rel_raw_t09/$I"
```

Actual output:

```text
EXHAUSTIVE_FULL_TREE_REPLAY_PASS: max_err=0.000e+00 <= 1.0e-12 | raw_files=54 | beta_rows=1110 | bursts=24000 | g2g3_rows=36 | twoaxis_rows=270 | chain=9

real    3m42.314s
user    9m47.035s
sys     0m53.585s
```

**Measured wall time was 222.314 seconds. Exit code was zero.**

### Independent archive reconciliation

| Evidence | Result |
|---|---:|
| Raw numerical files | 54/54 |
| Wire and metadata files | 15/15 |
| Independently verified aggregate bytes | 10,219,554,826 |
| Public child artifacts | 10 |
| Additional child stage markers | 4 |
| Supervisor files including ledger | 11 |
| Final public ledger entries | **20** |
| Supervisor chain entries | 9 |
| Beta rows | 1,110 × 16 columns |
| Decomposition rows | 3 × 39 columns |
| Two-axis rows | 270 × 26 columns |
| Public NPZ arrays | 160 + 288 = **448** |
| Bootstrap draws | 20,000 |
| Paired trace slots | 576,000 |

The 20-entry ledger contradicts V:100 and `QUALIFICATION_REPORT.md:30`, which claim an exact 18-entry ledger. E:12 advertises 450 public NPZ arrays, while the two retained public NPZs contain 448.

The actual archive hashes agree with the qualification summary.

| Artifact | SHA-256 |
|---|---|
| Final adjudication | `42424cbdc8a02e5a7c1b43a030cd24cdfbb2caca2cdef7c6cf8e2cf0ea1ea2e4` |
| Public ledger | `a0d4ddaa176cf14088b8e297d68fbbaacdfd444f9fc5d5426e5b642daa43e23e` |
| Mount receipt | `acdd329cb14379b375cd9aa6185ced4d733a5495905fea75b7f2b5aec25cf2ea` |
| Supervisor chain | `423aafb5ad25a0c5872599c8599b10738a26e029994879d897249b1781a4af98` |
| Calibration freeze | `fdca63e2f5d5249b811c241841439324a31264e921f979f1c0a09a2b0afab301` |
| Beta CSV | `557d04a2c2058c53996812431764be7bffae2ff9bff43ca212d15b347cb72342` |

Both frozen files have exact mode `0444`.

The retained mount receipt at lines 102–107 contains a genuine RO custody tmpfs, five RO input mounts and nested transport mount ID `4766` under code mount ID `4765`.

### Independent numerical reconstruction

I independently regenerated the bootstrap matrix and paired channel traces, loaded the raw scores and reconstructed selected utilities without using the submitted replay calculations.

| Quantity | Independent result |
|---|---:|
| Synthetic Acc1 | `19863/108000 = 2207/12000` |
| L2 seed 2401 FA triple beta | `72.83189063569183` |
| Object 0 corresponding evaluation utility | `2.6516558720374257` |
| Maximum 36-row incremental diagnostic error | `9.99201e-16` |
| Maximum independently sampled FA/CP wire-score error | `2.22045e-16` |
| Interleaver latency break-even | `−0.020067888641267136` |
| Maximum uncoded object utility reconstruction error | `4.44089e-16` |
| Maximum interleaved object utility reconstruction error | `0` |

The bootstrap and trace digests match their registered values exactly.

```text
5b8c66920d5ba0503a6b1c04814c78c467d3adc54354a6aa3a8fe6a22e79dfba
6c707a1a91ac68d964ec6b38f2a64010a3e58f9578d43547232e472afd20a5e3
```

The original T09 synthetic evidence is internally consistent. Its successful reconstruction does not establish production soundness.

---

## 4. Decisive hostile counterexamples

### 4.1 P0-10 — Evaluation PNG access before freeze

**Evidence: R:461–493, 571–574, 898–919.**

The production S1 loop explicitly iterates over all 72 views of every object.

```python
for vi in range(72):
    ...
    with open(rp, "rb") as f:
        st = os.fstat(f.fileno())
        raw = f.read()
    ...
    with Image.open(io.BytesIO(raw)) as im:
        ...
        arr144 = np.asarray(im, dtype=np.uint8)
```

It subsequently pads and resizes every image into `imgs_128`.

R:573 then copies the entire evaluation split into `eval_x_u8` before S1 completes.

The freeze is created at R:898–900 and acknowledged at R:902–907.

Therefore:

| Production operation | Before freeze |
|---|---:|
| Evaluation PNG opens | 2,400 |
| Evaluation PNG decodes | 2,400 |
| Evaluation padding/resizing | 2,400 |
| Evaluation uint8 extraction into dedicated array | 2,400 |
| Evaluation DINOv2 inference | 0 |
| Degraded evaluation parity inference | 0 |

The previous inference-order defect has been corrected. The stronger zero-evaluation-opening and decoding requirement fails unequivocally.

### 4.2 New P0 — Gate C reverses the authenticated policy outcome

**Evidence: R:829–845, 893–895, 1156–1161; C:1283–1305; E:504–506, 573.**

The freeze computes pooled calibration utilities with:

```python
cal.mean(axis=(0, 1))
```

Gate C instead receives:

```python
cal.mean(axis=0)
```

and computes another `.mean(axis=0)` internally.

These reduction orders can produce different binary64 decisions. Gate C then recomputes the policy instead of consuming the attested policy.

I reproduced a complete verdict reversal using the registered `H=16`, pair `110`, weight `0.23` and 20,000 bootstrap draws.

```python
v = np.array([0., 1., 1., 1.01, 1., 1.02, 1.01, 1.172])
cal = np.tile(v, (5, 100, 1))
ev = np.tile([0., 1., 1., 2., 1., 2., 2., 3.], (100, 1))

h16 = cc.build_horizon_tables(16)
bw = cc.build_r28_bootstrap_matrix()[0]

def dc(z):
    z = z / z[[1, 2, 4]].mean()
    return cc.P_ENV @ cc.action_diffs(z, .23, "110")[0]

frozen = cc.exact_policy_rates(h16, dc(cal.mean((0, 1))))
gate = cc.evaluate_track1_gate_c_codec(
    cal.mean(0), ev, cal.mean(0), ev, h16, bw
)
```

| Quantity | Authenticated freeze | Gate C recomputation |
|---|---:|---:|
| `dc_E` | −0.03537499999999574 | −0.035375000000000885 |
| `dc_O` | 0.03537500000000628 | 0.035374999999998866 |
| Full rate E | 0.1011539272 | 0.0842032843 |
| Six rate E | 0.2347943443 | 0.2018125996 |
| INT8 Full−Six | **−0.003085987111** | **+0.003085987111** |
| Gate C | **FAIL** | **PASS** |

The recomputed confidence interval was:

```text
[0.003085987110902799, 0.0030859871109032433]
```

Both codec inputs were identical, giving zero fidelity loss.

This is a direct scientific verdict-changing counterexample. The replayer repeats the same discrepancy, so ordinary runner/replayer agreement cannot detect it.

**Required correction:** Compute each authoritative policy once, freeze it and apply those exact frozen actions throughout evaluation and bootstrap. Explicitly compare evaluation-consumed actions with the attested actions.

---

### 4.3 P0-07 — Exact integer likelihoods, inexact action inputs

**Evidence: C:314–394, 415–485, 489–503.**

Independent integer multinomial enumeration reproduced the likelihood aggregation.

| H | Histograms | Six states | Reduced rational buckets |
|---:|---:|---:|---:|
| 4 | 330 | 329 | 25 |
| 8 | 6,435 | 6,105 | 131 |
| 16 | 245,157 | 194,769 | 2,931 |

The original four counterexamples pass.

| `dc` | Full, Six, D and Rep-5 maximum rate error | Six decision digest |
|---|---:|---|
| `[-1,1]` | 0 | Exact |
| `[-1,3]` | 0 | Exact |
| `[-9,1]` | 0 | Exact |
| `[-1,33]` | 0 | Exact |

The independently reconstructed conditional-mixture operator differed by at most `6.94e-18`. Rep-5 majority error is correctly `181/3125`.

However, C:424–425 applies:

```python
f0 = Fraction(float(dc[0]))
f1 = Fraction(float(dc[1]))
```

This permanently loses the original rational value before comparison.

#### Additional rational counterexamples

| Input | Maximum observed errors against exact rational enumeration |
|---|---|
| `[-1, Fraction(1,3)]` | D `0.1181675691`, Rep-5 `0.1044790379` |
| `[-1, Fraction(1,9)]` | Full `0.0357259570`, Six `0.0213827215`, D `0.1555865976`, Q `0.0279688827` |
| `[-1, 1−2⁻⁶⁰]` with exact Fraction | Full `0.0169506428`, Six `0.0329817447`, D `0.0747571365`, Rep-5 `0.0660972698` |
| `[-1, Fraction(1,33)]` | No material error |

The `1/9` and ultra-near-tie cases also changed the Six decision SHA.

#### Production-type binary64 counterexample

Even without supplying Fraction inputs, the upstream arithmetic can reverse a mathematical tie.

```python
u = np.array([0., .5, .25, .55, .25, .25, .90625, .90625])
dc = cc.P_ENV @ cc.action_diffs(u, .20, "110")[0]
```

Exact arithmetic over the supplied binary64 values gives opposite equal differences. Their sum is exactly zero.

Submitted floating arithmetic gives:

```text
dc_E = -0.006250000000000016
dc_O =  0.006249999999999978
sum  = -3.8163916471489756e-17
```

The implementation selects `AAB`. The registered equality rule requires `AAA`.

The claim in V:78 of zero tie flips for any rational calibration difference is false.

---

### 4.4 P0-09 — The all-burst verifier contains tautological checks

**Evidence: C:971–1002.**

The byte-level reference verifier runs once per seed.

```python
ref_b = verify_24slot_interleaver_wire_schedule(
    cams[0, 0], traces_l2[si, 0, 0, 0]
)
```

The purported remaining payload verification includes:

```python
int_cam0 = cams[:, :, :23, 0, :]
...
np.array_equal(int_cam0, cams[:, :, :23, 0, :])
```

The same pattern appears for cameras 1 and 2.

The implementation compares each slice with its own source. The effective-mask check compares two equivalent expressions derived directly from the same trace array.

Live instrumentation established:

| Probe | Observed |
|---|---:|
| Byte-level reference calls | **5** |
| Total packets passed through the schedule serializer | **723** |
| Claimed verified bursts | 24,000 |
| Final decoded payload byte modified | Zero reported payload mismatches |
| Invalid final trace mask `255` | Identical successful schedule receipt |

The decoded-payload mutation changed the aggregate payload digest. The verifier still reported zero assignment mismatches.

#### Genuine successful codec checks

I independently checked:

- All 72,000 persisted calibration/evaluation packet headers and CRCs.
- Corruptions at offsets `0, 4, 5, 6, 8, 12, 16, 834, 2823377, 5644799`, all rejected.
- Metadata byte changes at offsets `0, 3072, 6143`, all changing the expected digest.
- All 1,500 distinct 72-packet physical schedules and their 24,000 paired episode assignments.
- Correct camera roll, payload identity, sequence numbers, CRCs and flush positions `2,69,70`.

The independent reconstruction confirms the intended totals:

```text
24,000 bursts
576,000 slots
552,000 completed frames
72,000 flush packet positions
1,656,000 data packet positions
451,584 bits per burst
```

E:390–450 genuinely reconstructs both INT8 receivers from the persisted wire streams.

The blocking defect is the submitted verifier’s insufficient coverage and its unsupported attestation.

---

### 4.5 P0-15 — Contradictory finalized evidence passes exhaustive replay

This is the strongest independent custody-replay counterexample.

**Evidence: E:112–152, 286–317, 643–664, 747–766.**

I presented the actual replayer with a read-only, in-memory representation of T09 containing the following changes. I recomputed the represented public ledger, matching the threat model used by T:445–460.

| Represented artifact | Mutation |
|---|---|
| `FINAL_ADJUDICATION.json` | `child_returncode=11`, `vram_breach=true`, `total_gpu_min=999` |
| `compute_charge_receipt.json` | `gpu_minutes=-99` |
| `replayed_scientific_objects.json` | Gate B L2 classification changed to `BOGUS` |
| `clean_gallery_parity_64.json` | Minimum cosine set to zero |
| `provisional_summary.json` | L2 degraded parity failed, cosine zero |
| `confirm_decomp.csv` | Three copies of the L2 row, replacing L3 and M1 |
| `external_open_audit.log` | Empty |
| `mount_receipt.txt` | Empty |

The scientific raw files and original supervisor chain were unchanged.

**Actual replay result:**

```text
EXHAUSTIVE_FULL_TREE_REPLAY_PASS: max_err=0.000e+00 <= 1.0e-12 | raw_files=54 | beta_rows=1110 | bursts=24000 | g2g3_rows=36 | twoaxis_rows=270 | chain=9
```

Measured wall time was **153.170 seconds**.

The failure mechanisms are independently identifiable:

1. E:292–298 constructs the expected supervisor ledger keys from whatever files currently exist.
2. E:307–317 reads the summary without exhaustively validating parity, execution invariants, runtime identity and resource evidence.
3. E:645–648 verifies three decomposition rows without enforcing unique `L2/L3/M1` membership.
4. E:748–766 trusts supplied custody and execution booleans when recomputing the master decision.
5. The finalized supervisor payload is never exhaustively compared with the chain’s `SUPERVISOR_COMPLETE` payload.
6. Stored replayed scientific objects and compute-charge contents are not independently reconciled.

Additional chain probes established that a correctly rehashed chain **without `REPLAY_VERIFIED`** passes. A duplicate freeze attestation appended after S4 also passes. A missing S4 event is correctly rejected.

#### What full-tree comparison genuinely repairs

I mutated every scalar leaf independently and directly exercised `assert_tree_equal`.

| Tree | Mutations detected |
|---|---:|
| Provisional scientific results | 750/750 |
| Calibration freeze | 5,380/5,380 |
| Incremental diagnostics | 288/288 |

The comparator itself works well. The replay boundary excludes critical evidence and permits internally contradictory records.

---

## 5. Firewall, mount isolation and authorization

### 5.1 P0-03 — Interposer verification

GCC syntax checking and assembly generation succeeded with `-O2 -Wall -Wextra -Werror -fPIC`. All 19 generated local/public function identities and their inspected external call sequences matched the submitted ELF. The six exported interception symbols matched.

A clean linked binary comparison remained **NOT_RUN** because `/tmp` is read-only.

#### Live constructor and interception tests

| Probe | Observed result |
|---|---|
| Missing audit FD, `/bin/true` | `−6` |
| Non-numeric FD | `−6` |
| Negative FD | `−6` |
| Closed FD | `−6` |
| Valid FD | `0` |
| Read-only audit sink, first logged write | `−6` |
| `O_DIRECTORY` | Allowed |
| RO `O_TMPFILE` | `EACCES` |
| Relative authorized `openat` | Correct fixture bytes |
| Parent traversal | `EACCES` |
| Symlink escape | `EACCES` |
| Symlink followed by `..` | `EACCES` |
| Unresolved-tail `..` | `EACCES` |
| `open`, `open64`, `fopen`, `fopen64`, Python `io.open` on forbidden fixture | `EACCES` |
| Oversized pathname | 4,095-byte record including `[TRUNCATED]` |
| `freopen` on forbidden fixture | **Successful unlogged read** |
| `creat`, `unlink`, `rename` on nonexistent synthetic paths | Kernel `ENOENT`, no interposer denial |
| Unapproved fixture metadata access | Successful |

The `freopen` test returned byte `78`, the first byte of the retained synthetic forbidden fixture.

Normal subprocess and shell execution remained possible. A harmless subprocess with a separately supplied environment also executed successfully. Direct syscall coverage, process-environment enforcement and full kernel-level containment are absent from this library.

The namespace does meaningfully hide mounted targets. I found no evidence that ordinary intercepted path operations defeat a genuine RO tmpfs. The reproduced bypass concerns an unapproved file outside the mounted exclusions, which directly contradicts the claimed default-deny guarantee.

Separately, S:755–809 passes the writable append descriptor to the child. The sibling mount does not revoke that already-open descriptor or authenticate the provenance of lines written to it.

#### Open-log exact-set tests

The original T09 log contains 169 records, eight distinct authorized PNGs and zero blocked records.

Independent 7,200-name synthetic tests correctly rejected forged names, duplicate PNGs, unexpected files, malformed lines and custody-directory paths. Duplicate and forged reads were also rejected under early execution failure.

However:

- An empty log passes in early-execution-failure mode.
- A PNG-only log with all mandatory non-PNG access evidence omitted passes.
- A syntactically valid incomplete final record is not reliably distinguished from a complete one after S:1012 calls `.splitlines()`.

The log verifies selected reported events. It cannot establish that all actual filesystem accesses were captured.

### 5.2 P0-04 — Pre-exec mount barrier

The command sequence at S:437–468 correctly mounts enclosing code before nested transport, waits for verification and only then enables `LD_PRELOAD` and executes the runner.

The retained synthetic mount parser tests produced:

| Mount fixture | Result |
|---|---|
| Authentic T09 receipt | Accepted |
| Incorrect nested transport parent | Rejected |
| RW mount with RO superblock | Rejected |
| Correct pathname, unrelated RO tmpfs and wrong filesystem root | **Accepted** |

S:175–180 parses `root_sub`, filesystem type and mount IDs. S:190–196 checks only the RO option for required binds.

The required bind source, device and root identity are never authenticated. This leaves a specific R48 blocker open.

The immutable production manifest buffer and physical inode uniqueness logic at R:344–346 and 461–493 are correctly structured. Actual protected-image validation remains NOT_RUN.

### 5.3 P0-14 — Authorization parser

**Evidence: S:481–536.**

The authorization checks contain zero Python `assert` statements, which is an improvement.

The decisive verdict parser remains a substring test.

I exercised the actual authorization function with an in-memory authorized queue and mocked idle A800 identity, using the genuine package hashes.

**The target package’s own `QUALIFICATION_REPORT.md` was accepted as the independent audit report.**

Its descriptive text contains the approval phrase. The verifier accepts any qualifying worktree-relative file and never requires the registered independent audit-report location or an independently authenticated approval authority.

The predicate also accepted a negative sentence declining to issue an affirmative verdict and a quoted affirmative verdict. An explicit negative verdict was rejected.

Further failures:

- A different UUID in the represented approval was ignored.
- A nonfinite `"NaN"` used-quota field passed the remaining-quota comparison.
- The queue's registered package and preregistration digest fields are not independently compared against the approval.
- `R49_SUPERVISOR_TOKEN` is checked against a file in the child-writable directory. This establishes equality of supplied values, without independently establishing supervisor provenance.
- R:307–312 resolves supplied production paths before its token check at R:327–329.

### 5.4 Critical shared-A800 exclusivity finding

**Evidence: S:113–132, 527–535, 728–757, 889–951.**

The actual process query requests `pid,used_gpu_memory`. It does not request the process name.

Consequently, `[Not Found]` displayed in a separate `process_name` column does not itself establish an idle GPU. If the corresponding PID and memory remain numeric, this implementation will correctly reject that process.

The parser nevertheless has serious gaps.

| Mocked `nvidia-smi` response | Actual authorization behavior |
|---|---|
| Empty process output | Accepted |
| `222, 2400` | Rejected |
| `[Not Found], 4000` | **Accepted** |
| `222, [Not Found]` | Unhandled `ValueError` |
| Three-column unexpected row | **Accepted** |
| Two GPU identity rows with `--gpu-index 0,1` | **Accepted using first identity** |
| Mismatched approved UUID | **Accepted** |

The GPU identity query reads only the first returned line. The process query silently ignores malformed rows. Later, the supervisor passes the unvalidated index string directly into `CUDA_VISIBLE_DEVICES`.

There is no independently verified binding between the approved UUID, selected NVML device, CUDA logical device zero and monitored process. S:728 captures a second snapshot without re-enforcing exclusivity. Subsequent polling primarily checks the matched PID.

**Operational implication:** If all available A800s have numeric foreign compute PIDs, production must remain blocked. No process should be discounted because its name is unavailable across container boundaries.

Live GPU occupancy and UUID mapping were **NOT_RUN** here because the driver was unavailable. The parser defects were independently reproduced using fixtures.

---

## 6. Numerical and statistical audit

### P0-06 — Canonical Brent solver

I reconstructed the prior balanced `(7200,100)` elevated-logit fixtures using:

\[
s=\frac{\log(99h/(7200-h))}{b_*}.
\]

| Correct maxima | Target beta | Canonical result | Same-input replay error |
|---:|---:|---:|---:|
| 73 | 70 | 69.99999999994799 | 0 |
| 74 | 70 | 70.0000000000073 | 0 |
| 100 | 70 | 69.99999999999865 | 0 |
| 73 | 99.999999999 | 100.0, upper bound | 0 |

Additional probes passed for lower and upper boundaries, flat scores, monotone scores, NaN, positive infinity, negative infinity and empty observations.

One important production qualification remains. Perturbing a single score by `1e-15` in the first fixture changed the fitted beta by approximately `7.00e-10`. A negative perturbation in the final fixture changed its upper-bound classification to interior convergence.

The canonical solver eliminates the prior dual-implementation discrepancy. Identical authoritative score inputs remain essential. Production GPU INT8 score generation versus CPU wire reconstruction has not been qualified under these ill-conditioned cases.

### P0-08 — Denominators and nonfinite validation

| Hostile case | Observed |
|---|---|
| One seed has one invalid bootstrap denominator | `valid_denom=False`, count `1` |
| One seed has zero calibration denominator | Rejected |
| One seed has zero evaluation denominator | Rejected |
| One seed has NaN singleton denominator | Rejected |
| Invalid `0_I` draw | Affected intervals null, unaffected intervals preserved |
| Zero INT8 calibration denominator | Rejected |
| Zero interleaver denominator | Rejected |
| `0_D` denominator zero, negative or `1e-12` | Guarded |
| Nested tuple infinity and object-array NaN/None | Detected |
| Primary L2 null CI | Detected |
| Legitimate M1 undefined control | Accepted |
| Unaffected M1 `T_ci95` changed to null during an unrelated invalid control | **Accepted** |
| M1 categorical classification changed to null under invalid denominator | **Accepted** |
| Object array containing complex NaN | **Accepted** |

C:617–618 provides a blanket null exemption beneath auxiliary invalid-denominator contexts. It does not restrict the permission to the specific dependent quantities.

C:632–648 also misses complex scalar nonfinites nested inside object arrays.

The real seed-propagation correction is successful. The advertised path-specific schema remains incomplete.

### Scientific lock and historical parity

I independently verified the following definitions against the R28 registration and R46 amendments.

- Exact eligibility endpoints `3307/36000` and `8707/36000` accepted, adjacent exterior counts rejected.
- Exact `3600/36000` calibration shift accepted, `3601/36000` rejected.
- Fractional classification tie example equals `5/12`.
- Track 1's six Gate A criteria and ordered/reversed Gate B definitions are preserved.
- Gate C fidelity tests at `−0.005 + 5e-13` and `−0.005 + 2e-12` respectively rejected and accepted through the actual gate function.
- Seven Track 1 classifications cover all twelve valid combinations.
- All six Track 2 switching-inequality equality cases failed as required.
- Zero Full gain produced null D retention and failed P3.
- All eight custody/execution/eligibility precedence combinations produced the expected level.
- Non-chained pair selection returned `101` for the registered chained near-tie.

Historical R46 object-record reconstruction produced:

| Metric | Recomputed |
|---|---:|
| L2 Gate B T | 0.292695544370 |
| L2 Gate B J | −0.094327236498 |
| L2 / L3 / M1 maximum invalid bootstrap counts | 0 / 1 / 283 |
| Track 2 Full−Static | 0.008064861907 |
| Track 2 Full−Six | 0.002638542363 |
| D retention | 0.977074468848 |
| NI95 margin | 0.000218351852 |

An independent direct-index paired bootstrap reconstruction of the NI95 interval agreed within `1.74e-18`.

The restored R28 incremental formulas at C:175–199 agree with historical `experiments/R28-C1_aloi_phaseb_dinov2/run_r28_c1.py:711–719`.

\[
g_2=\frac{u_2-u_1}{u_1},\qquad
g_3=\frac{u_3-u_2}{u_1},\qquad
\kappa_3=1-2g_2+g_3.
\]

The baseline analytical RS accounting also reconciles to `13,824` payload bits plus `4,608` padding bits, totaling `18,432` wire bits.

---

## 7. Production-only DINOv2 and preprocessing audit

The frozen model artifacts were independently verified.

| Artifact | SHA-256 |
|---|---|
| `model.safetensors` | `7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362` |
| `config.json` | `6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0` |
| `preprocessor_config.json` | `14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828` |

Actual offline CPU model loading and inference under the submitted interposer succeeded with:

- PyTorch `2.11.0+cu128`
- Transformers `5.12.1`
- `Dinov2WithRegistersModel`
- All model parameters FP32
- Processor output shape `[1,3,224,224]`
- CLS output shape `[1,768]`

The input was a generated blank image. No holdout material was involved. The import probe required explicitly setting Python’s temporary-directory selection because the sandbox provides no writable temporary filesystem.

### Source comparison

R:426–459, 487–545, 547–575, 593–641, 725–730 and 917–970 agree in their principal geometry and inference definitions with:

- `experiments/R46-C1_aloi_calib_remediation_lock/run_r46_c1.py:181–206,211–257,269–337,342–386,667–683`
- `experiments/R32-C1_dinov2_aloi_preproc_qual/run_r32_c1.py:315–363,646–667`

Verified definitions include the 24-pixel vertical padding, PIL bicubic resize, antialiased 256-pixel interpolation, centered 224-pixel crop, ImageNet normalization, CLS normalization, optical degradation parameters and split-specific seeds.

The 60° query and common-pose gallery shifts `(0,4,8)` on the 24-view subgrid correspond to `(0,12,24)` on the original 72-view grid. The wrong-pose shifts and `0_D/0_I` controls are preserved.

Outstanding production risks include:

- R:426–429 disables TF32 but does not explicitly enforce deterministic CUDA algorithms.
- R:557–568 records clean comparison metrics without an explicit finite-value or minimum-cosine acceptance check.
- Synthetic parity at R:384–398 and 939–951 is generated fixture evidence.
- Real CUDA inference, deterministic repeatability, memory admission, degraded-image parity and live GPU production replay remain **NOT_RUN**.

No real-weight confirmation-quality claim is justified by the synthetic qualification.

---

## 8. Lifecycle, accounting and qualification coverage

### P0-13 — Failure closure

The following checks passed:

- `BOOT_T0` starts before heavy imports.
- S1 at exactly 420 seconds accepted.
- S1 at 420.0001 seconds rejected.
- A late child timestamp rejected.
- S4 observed after 1,240 seconds rejected.
- Missing S4 on successful child exit rejected.
- Nonfinite handshake drop, maximum monitoring gap and memory peak rejected.
- Retained T08 VRAM injection produced RC 11, Priority 1 and a charge receipt.
- Both retained T10 execution failures produced RC 10 and Priority 2.

All five retained attempt ledgers and supervisor chains examined reconciled.

However, the global lifecycle claim remains false.

S:587–593 acquires and writes the irreversible consumption lock. The main `try` begins at S:726.

I exercised setup in memory using virtual directories and a mock lock. Supplying identical output and raw roots produced:

```text
LOCK
write
FileExistsError
```

The failure occurs at S:610 because `raw_dir == att_dir`. No finalization handler has started.

Other unclosed cases include:

- No supervisor SIGTERM handler guaranteeing finalization.
- Unprotected JSON parsing in the finalizer at S:1033–1039.
- Final wall accounting at S:1074 preceding receipt hashing, final JSON writes and ledger creation.
- Replay timeout covers the direct subprocess without independently supervising its complete worker lifetime.
- No transactional update of `QUEUE.json` by the supervisor.

The registered lock’s fixed location and `O_CREAT|O_EXCL` semantics are correct for competing creators. They do not solve the surrounding authorization, failure-accounting or stale-consumption governance problems.

### Measured admission headroom

| Scenario | Estimated cumulative finish | Remaining wall budget |
|---|---:|---:|
| S4 cap + submitted 84.76 s replay | 1,324.760 s | 175.240 s |
| S4 cap + independently measured replay | **1,462.314 s** | **37.686 s** |
| Same measurement with 30 s shutdown reserve | — | **7.686 s** |

The independent replay measurement leaves very little margin for monitoring, finalization and teardown at the S4 cap.

S:978–983 uses a ten-second replay reserve, while the registered shutdown margin is thirty seconds. The submitted 175-second worst-case headroom characterization is unsupported.

### P0-16 — Test-suite completeness

Several qualification tests are genuine and useful. The retained T09 archive is intact.

The suite nevertheless contains these material gaps:

| Evidence | Defect |
|---|---|
| T:249–250 | Tests arithmetic expressions instead of invoking the actual Gate C implementation. |
| T:278–288 | Compares the same solver with itself on a copied input. |
| T:310–337 | Accepts the schedule verifier’s self-reported coverage. |
| T:341–377 | No live successful-exit late-S4 marker race or complete production authorization test. |
| T:381–412 | Eight-image synthetic fixture does not exercise production PNG partitioning or real CUDA execution. |
| T:439–442 | Advertised live replay-timeout test is only a comment. |
| T:445–520 | Tamper tests omit contradictory charge, custody, parity, replay-object and duplicate-row cases. |
| T:522–524 | Raw T09 retention still depends on `--keep-t09-raw`. |

The existing directory is preserved by the timestamped creation logic, which is a genuine improvement.

---

## 9. Binding remediation requirements

Before reconsidering an irreversible confirmation launch:

1. **Enforce the evaluation access boundary.** Defer evaluation PNG opening, decoding, preprocessing and inference until authenticated freeze completion. Independently attest the phase-specific access sequence.

2. **Guarantee policy identity.** Use one authoritative reduction order and consume the frozen calibration decisions directly. Add the reproduced Gate C verdict-reversal fixture.

3. **Repair exact decision arithmetic.** Preserve rational inputs through the decisive comparison and define exact handling of upstream utility differences and weights.

4. **Complete custody enforcement.** Authenticate effective mount sources, independently protect audit evidence and establish filesystem-enforced containment for unapproved resources.

5. **Complete byte-level schedule verification.** Validate actual reconstructed packet assignments across every physical schedule and all paired episode masks.

6. **Establish exhaustive finalized replay.** Enforce a fixed versioned inventory, independently reconcile supervisor chain payloads, replayed objects, execution evidence, parity, charge, monitoring and unique CSV identities.

7. **Establish genuine independent authorization.** Authenticate the designated approval authority and exact report, bind registered queue digests, enforce finite quota arithmetic, verify exactly one owned GPU UUID and fail closed on ambiguous process enumeration.

8. **Close the entire lifecycle.** Validate setup before consumption, supervise failure paths through teardown, preserve charges and qualify conservative end-to-end timing.

9. **Requalify prospectively.** Preserve the current package and archive as immutable audit evidence. Issue new digests for the corrected package and conduct another independent pre-unseal review.

### Final disposition

| Decision | Binding status |
|---|---|
| R49-QUAL3 executable acceptance | **FAIL_BLOCKER** |
| R49-C1 production authorization | **NO-GO** |
| Holdout unsealing | **PROHIBITED** |
| Queue disposition | Retain `blocked_pending_r49_qual3_xhigh_go` |
| Scientific confirmation | **NOT_RUN** |
| Confirmation attempts consumed by audit | **0** |
| Audit GPU charge | **0.0 GPU-min** |

This report is delivered inline under the mandatory read-only constraints. No worktree report, commit, push, queue transition or production consumption record was created.