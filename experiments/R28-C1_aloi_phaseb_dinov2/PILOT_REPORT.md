# R28-C1 · Stage-3 Phase-B Out-of-Dataset Validation — `KILL_STOP_RESOURCE_BREACH` at `S1`

**Verdict:** `KILL_STOP_RESOURCE_BREACH` (Section 7 mapping: `INVALID_OR_KILL_STOP`)  
**Stop Stage:** `S1`  
**ALOI-CONFIRM Custody Status:** **100% SEALED & UNOPENED** (`confirm_unlocked = False`; verified in `access_receipts.jsonl`)  
**Locked Confirmation Holdouts Opened:** `0/18` (strictly sealed)  
**Post-Kill Continuation / Uncharged Retries:** **ZERO** (hard-stopped immediately upon `S1` breach per Section 6)

## 1. Exact Breach & Root-Cause Accounting

| Metric | Observed | Binding Cap | Compliant |
|---|---:|---:|---|
| `S1` in-process cumulative monotonic wall | `85.0786 s` | `<= 60.000 s` | **BREACH (+25.0786 s)** |
| External supervisor total elapsed wall (incl. teardown) | `99.0417 s` (`0.027512` A800 GPU-h) | `S1 <= 60.000 s` / `S5 <= 720.000 s` | **BREACH AT S1** |
| `peak_allocated_gib` (lifetime max, GPU 1) | `0.3225 GiB` | `<= 16.000 GiB` | PASS |
| `peak_reserved_gib` (lifetime max, GPU 1) | `0.3340 GiB` | `<= 16.000 GiB` | PASS |
| `ALOI-CONFIRM` access | `0` reads (`DENIED_PRE_S2_CONFIRM_SEALED` selftest only) | Sealed until S2 PASS | PASS |
| Locked holdouts touched | `0 / 18` | `0 / 18` | PASS |

### Forensic Timeline (from `access_receipts.jsonl` & `compute_charge.jsonl`)
1. `0.000 s -> 0.144 s`: External monotonic clock started in `run_r28_c1_supervisor.py` before pilot imports; `run_r28_c1.py` launched on `CUDA_VISIBLE_DEVICES=1`.
2. **`0.144 s -> 67.042 s` (`66.898 s`, CPU `~11 s`)**: Cold PFS filesystem latency importing `numpy`, `scipy`, `PIL`, `threadpoolctl`, `torch`, and `transformers` (`AutoModel`, `AutoImageProcessor`) + `torch.cuda.init()` + `torch.cuda.set_per_process_memory_fraction(0.185, device=0)`. **This single import block alone exceeded the `60.000 s` cumulative `S1` deadline by `+7.042 s` before the first S1 verification check executed.**
3. `67.042 s -> 70.592 s` (`3.550 s`):
   - Pre-S2 CONFIRM firewall guard verified (`DENIED_PRE_S2_CONFIRM_SEALED`).
   - `DINOv2-wReg-B` `model.safetensors` SHA-256 verified (`7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362`).
   - `aloi_calib_manifest.json` SHA-256 verified (`ca5fcbf25a73fb752c3d750d58b1cdbca5f449b308b87a49d4ae441b0c9bb331`) and deterministic SHA-256 rank split verified.
   - 100 stratified `ALOI-CALIB` images verified for exact byte length and SHA-256.
4. `70.592 s -> 85.079 s` (`14.487 s`): `DINOv2-wReg-B` loaded locally onto GPU 1 (`0.3225 GiB` allocated / `0.3340 GiB` reserved), and the clean 8-image preprocessing equivalence check threw a secondary implementation error (`ValueError: Clean equiv failed: 0.9880949258804321` vs `>= 0.995` threshold between `AutoImageProcessor` FP32 PIL-bicubic and GPU `F.interpolate(bicubic, antialias=True)` BF16 on black-padded `ALOI-CALIB` images).
5. `85.079 s -> 99.042 s` (`13.963 s`): Process teardown inside `run_r28_c1_supervisor.py`.

## 2. Why Zero Retries Were Executed

Per `R28_adversarial_review.md` Section 6 and `R28_S2_amendment_codex.md`:
- Stage deadlines (`S1 <= 60.000 s`, `S2 <= 180.000 s`, `S3 <= 435.000 s`, `S4 <= 650.000 s`, `S5 <= 720.000 s`) are **strictly inclusive and cumulative across all attempts**.
- Because Attempt 1 already consumed `85.0786 s` in `S1` (`99.0417 s` external supervisor elapsed), any subsequent attempt would cumulatively exceed `60.000 s` for `S1`.
- *"No post-kill diagnostic continuation, second allocation, retrospective cap adjustment or uncharged retry. Any actual resource breach yields `KILL_STOP_RESOURCE_BREACH`."*

Consequently, execution was halted immediately with zero further GPU allocations, leaving `ALOI-CONFIRM` and all `18` locked holdouts completely untouched and preserving `0.027512` A800 GPU-hours charged against the `0.2000` A800 GPU-hour R28 authorization.

## 3. R26 Administrative Closures (Bound into Registration)

- **P1-2 (`CLOSED_BY_RESTRICTED_CLAIM`)**: Cooperative `RS(3,1)` remains strictly an analytical upper bound excluding inter-camera payload exchange, synchronization, and associated latency.
- **P2-2 (`CLOSED_BY_DISCLOSURE`)**: R25's `83.83%` L1 probe receipt remains unavailable; R26's `84.54%` is a separately charged replacement measurement (`0.71` pp discrepancy); `PHASE_A_MIXED` retained.
