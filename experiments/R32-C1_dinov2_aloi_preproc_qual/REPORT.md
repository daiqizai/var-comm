# R32-C1 Experiment Report — `DINOv2-wReg-B` `ALOI-CALIB`-Only Preprocessing Qualification & Reference Throughput

- **Experiment ID**: `R32-C1` (Authorized by [R32_adversarial_review.md](../../rounds/R32/reviews/R32_adversarial_review.md) Section 1.2)
- **Supervisor Final Verdict**: **`VALID_QUALIFICATION_COMPLETE`** (Single attempt, `0` retries; **`ALOI-CONFIRM` 100% SEALED**; `0 / 18` locked holdouts touched; NO Law 22/24A transfer verdict claimed)
- **Resource Charge (External Supervisor)**: **`219.5371 s` (`3.65895 / 5.000` GPU-min)** on 1 A800 GPU, `1.62302 / 10.0` CPU core-min, `1,678.6 / 12,288` MiB external peak host RSS, `0` MiB network transfer.
  - **In-Process Lifetime Monotonic CUDA Peaks**: `peak_allocated = 1.038 GiB`, `peak_reserved = 1.600 GiB` (cap `16.0 GiB` each).
  - **Transparent External-GPU-Monitor Caveat**: `external_device_monitor.jsonl` polled `nvidia-smi --query-compute-apps=pid,used_gpu_memory` continuously (`800+` ticks) but matched `0.0 MiB` because container PIDs differ from host-namespace PIDs reported by `nvidia-smi`; GPU VRAM compliance therefore rests on in-process monotonic lifetime CUDA allocator receipts (`torch.cuda.set_per_process_memory_fraction(0.185)` hard cap + exception-safe peak queries) rather than external `nvidia-smi` PID matching.
- **OS-Level Custody & Isolation (`S1`)**: Executed inside Linux `unshare -m -n` private mount + empty network namespace (verified directly via `/proc/self/mountinfo`: `ALOI_CONFIRM`, `aloi_view` archive dir, `rounds/R28/manifests`, `COIL`, and all other dataset dirs overmounted with empty read-only `tmpfs`, leaving ONLY a read-only bind-mount of `aloi_calib_manifest.json`; proxy socket `<LOCAL_PROXY>` refused by empty network namespace) PLUS external C `LD_PRELOAD` `open_audit.so` writing directly to supervisor-owned FD `9` (`external_open_audit.log`: **`0` blocked opens, `0` forbidden/CONFIRM pattern matches**).

---

## 1. `S1` Startup & Heavy-Library Attribution (`91.05 s / 120.0 s` hard cap)

| S1 Component | Measured Time (s) | Share of S1 | Verified Identity / Check |
|---|---:|---:|---|
| Interpreter entry | `0.392` | `0.4%` | Python `3.10.12` |
| `import numpy` (`2.2.6`) | `1.407` | `1.5%` | Single-threaded BLAS (`1`) |
| `import PIL` (`12.2.0`) | `0.343` | `0.4%` | — |
| **`import torch` (`2.11.0+cu128`)** | **`22.668`** | **`24.9%`** | `torch.set_num_threads(1)` |
| **`import transformers` (`5.12.1`)** | **`62.226`** | **`68.3%`** | Offline enforced |
| Kernel mount/net custody check | `0.040` | `<0.1%` | All 5 `/proc/self/mountinfo` + net checks PASS |
| CUDA init (TF32 disabled) | `0.616` | `0.7%` | `allow_tf32=False` (matmul & cuDNN), `highest` |
| SHA-256 verify (`aloi_calib_manifest` + `model.safetensors`) | `0.772` | `0.8%` | Exact R28 digests matched |
| `AutoModel` load (`Dinov2WithRegistersModel`) | `2.468` | `2.7%` | `0.323 GiB` alloc / `0.373 GiB` resv |
| `AutoImageProcessor` load (`BitImageProcessor`) | `0.023` | `<0.1%` | `resample=3` (PIL bicubic), `shortest_edge=256`, `crop=224` |
| **Total `S1` Cumulative** | **`91.048`** | **`100%`** | **`PASS` (`<= 105 s` soft / `120 s` hard)** |

**Diagnosis of R28 `S1` Timeout**: `93.2%` (`84.89 s`) of startup time was purely Python/PFS imports (`import transformers` = `62.23 s`, `import torch` = `22.67 s`), proving R28's `60 s` `S1` cap was structurally unreachable on cold PFS before inference even started.

---

## 2. `S2` Controlled 2×2 Factorial Root-Cause Isolation (`64` `CALIB` Images: Ranks `1..16` × Views `{2, 20, 38, 56}`)

- **Exact R28 First-8 Stratum Reproduction (`view_idx=2, ranks 0..7`)**:
  - `A (HF+FP32)` vs `D (Torch+BF16)`: `min_cos = 0.988020` (reproduces R28's `0.988095 < 0.995`!)
  - `A (HF+FP32)` vs `C (Torch+FP32)`: `min_cos = 0.989970` (**ALREADY FAILS `< 0.995` in pure FP32!**)
  - `A (HF+FP32)` vs `B (HF+BF16)`: **`min_cos = 0.998122`** (`PASS >= 0.995`!)
  - `C (Torch+FP32)` vs `D (Torch+BF16)`: **`min_cos = 0.998978`** (`PASS >= 0.995`!)

- **Full 64-Image Factorial Matrix (`20,000` Paired Object-Cluster Bootstrap Draws, `PCG64 seed = 3201`, Linear 2.5th–97.5th pct)**:

| Contrast (Threshold) | Min Cos | P05 Cos | Median Cos | Mean Cos `[95% Obj CI]` | Mean Gap (`1−cos`) | Fails | Qualified |
|---|---:|---:|---:|---|---:|---:|---|
| **`Clean A (HF+FP32) vs B (HF+BF16)` (`0.995`)** — *Precision* | **0.996610** | 0.997990 | 0.999575 | `0.999354 [0.999085, 0.999584]` | `0.000646` | **`0/64`** | **PASS** |
| **`Clean A (HF+FP32) vs C (Torch+FP32)` (`0.995`)** — *Preproc* | **0.974377** | 0.988676 | 0.997582 | `0.996136 [0.994217, 0.997662]` | **`0.003864`** | **`15/64`** | **FAIL** |
| **`Clean A (HF+FP32) vs D (Torch+BF16)` (`0.995`)** — *Combined* | **0.974625** | 0.988064 | 0.997825 | `0.996010 [0.994090, 0.997598]` | **`0.003990`** | **`15/64`** | **FAIL** |
| `Clean C (Torch+FP32) vs D (Torch+BF16)` (`0.995`) — *Precision* | 0.998268 | 0.998975 | 0.999685 | `0.999572 [0.999420, 0.999706]` | `0.000428` | `0/64` | PASS |
| `Clean A vs D_gpu128` (`0.995`) — *GPU-128 control* | 0.950338 | 0.981067 | 0.995164 | `0.992458 [0.988529, 0.995385]` | `0.007542` | `31/64` | FAIL |
| `Clean D vs D_gpu128` (`0.998`) — *PIL vs GPU 128 grid* | 0.983022 | 0.988908 | 0.997807 | `0.996326 [0.994637, 0.997720]` | `0.003674` | `34/64` | FAIL |
| `M1 A_f32 vs B_f32` (`0.995`) — *M1 Precision (float ref)* | 0.999737 | 0.999775 | 0.999860 | `0.999854 [0.999838, 0.999867]` | `0.000146` | `0/64` | PASS |
| `M1 A_f32 vs D` (`0.995`) — *M1 Combined (float ref)* | 0.997065 | 0.997405 | 0.998882 | `0.998714 [0.998537, 0.998887]` | `0.001286` | `0/64` | PASS |
| `M1 A_pil vs D` (`0.995`) — *M1 Combined (PIL ref)* | 0.999152 | 0.999349 | 0.999631 | `0.999592 [0.999550, 0.999632]` | `0.000408` | `0/64` | PASS |
| `M1 A_f32 vs A_pil` (`0.995`) — *Float vs uint8-rounded HF ref* | 0.995011 | 0.996837 | 0.998551 | `0.998361 [0.998142, 0.998579]` | `0.001639` | `0/64` | PASS |

- **Precision-by-Processor Interaction** `(1 - cos(A,B)) - (1 - cos(C,D))`: Clean = `+0.000218 [+0.000105, +0.000373]`; M1 float = `-1.51e-6 [-9.23e-6, +6.80e-6]`; M1 PIL = `+1.16e-6 [-6.95e-6, +9.33e-6]`.
- **Root-Cause Conclusion**: The `R28` `0.9881 < 0.995` clean equivalence failure is **overwhelmingly caused by downstream preprocessing (`Torch F.interpolate(bicubic, antialias=True).clamp(0,1)` vs `HF BitImageProcessor` PIL bicubic, `mean_gap = 0.003864`, `15/64` failures, `6.0×` larger than BF16 precision `0.000646`)** — NOT `BF16` autocast (`B = HF+BF16` passes **`64/64` clean & `64/64` M1**)! Both `Torch+FP32 (C)` and `Torch+BF16 (D)` are **disqualified** as drop-in replacements for canonical `BitImageProcessor` on clean ALOI images (and `GPU-128` fails `31/64` & `34/64`).

---

## 3. `S3` Full `7,200`-Image `ALOI-CALIB` Canonical `HF-FP32` Reference Throughput (`COMPLETE` in `108.09 s`)

| S3 Sub-Stage (`batch_size = 64`, `113` batches, `7,200` images) | Elapsed (s) | Effective Throughput |
|---|---:|---:|
| Disk read + `7,200` full SHA-256 verification | `50.159` | `143.5 img/s` |
| PIL decode + `192×192` black pad + `128×128` PIL bicubic | `17.356` | `414.8 img/s` |
| `HF BitImageProcessor` (1 CPU core) + H2D transfer | `18.749` | `384.0 img/s` |
| Synchronized `DINOv2-wReg-B` `FP32` (TF32-off) GPU inference | `21.692` | `331.9 img/s` |
| Output `.npy` serialization (`22.12 MB`, SHA `4c2b8219...`) | `0.062` | — |
| **Total `S3` End-to-End** (`slowest full batch = 1.274 s`) | **`108.087`** | **`66.61 img/s` (`178.04 img/s` HF+infer)** |

- **Projected Full R28 `S2` Extraction Workload (`218,400` forwards)**: Pure canonical `HF-FP32` (1 CPU core) projects **`658.0 s`** GPU inference + **`568.7 s`** CPU `BitImageProcessor` = **`1,226.7 s` (`20.4` GPU-min)**, confirming `R32-REV`'s warning that R28's `180 s` S2 cap was structurally infeasible for canonical reference extraction!

---

## 4. `S4` Separate CPU Independent Diagnostic Replay — `PASS`

Executed as an independent CPU-only process (`replay_r32_c1_from_disk.py`, `0.78 s` wall, strictly inside `300 s` cap):
- Reconstructed all `18` pairwise contrasts (`64` images each), all `20,000`-draw `PCG64(3201)` object-cluster CIs, all interaction terms, and all discrete qualification decisions from `s2_cls_vectors.npz` & `s2_per_image.csv`: **`max_abs_diff = 0.000e+00 <= 1e-12`**, `0` discrete mismatches!
- Verified `external_open_audit.log`: **`0` blocked opens, `0` forbidden/CONFIRM matches**.
