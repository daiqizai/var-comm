# R46-V0: Frozen VAR-d16 Codebook Binary-Index Geometry, RSGP Reassignment, Per-Scale Entropy & BPSK/AWGN Hard-vs-MMSE Decomposition (0.0 GPU-min, Pure CPU)

- **Track**: Auxiliary `~20%` VAR Soft-RX Track (Instance C Directive Section 三.6; directly answers `R45-AUDIT` Sections 18.5 & 19 with `0.0` GPU minutes).
- **Source Artifact**: Frozen `VAR-d16` VQ-VAE checkpoint (`vae_ch160v4096z32.pth`, `quantize.embedding.weight` shape `(4096, 32)`, `quantize.ema_vocab_hit_SV` shape `(10, 4096)`).
- **Scope Caveat**: Embedding-space MSE and ImageNet training EMA marginal entropies are **codebook-level** diagnostics, not downstream pixel/semantic readability measurements. No `COCO` holdout image or GPU inference was used.

---

## 1. Per-Scale Marginal Entropy & Honest 432-Channel-Use FEC Budget (`r46_v0_scale_entropies.csv`)

From `quantize.ema_vocab_hit_SV` across all 10 scales (`4,096` codes = `12` fixed bits/token):

| Scale (1-based) | Grid (`tok`) | Fixed Bits | Marginal Entropy $H_s$ (b/tok) | Marginal Redundancy (b/tok, %) | Max Lossless FEC Rate $R_{\max}=H_s/12$ | Effective Vocab $2^{H_s}$ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `1×1` (1) | 12 | `7.9862` | `4.0138` (`33.45%`) | `0.6655` | `253.6` |
| 2 | `2×2` (4) | 48 | `9.7393` | `2.2607` (`18.84%`) | `0.8116` | `854.7` |
| 3 | `3×3` (9) | 108 | `10.9534` | `1.0466` (`8.72%`) | `0.9128` | `1,983.0` |
| 4 | `4×4` (16) | 192 | `11.6447` | `0.3553` (`2.96%`) | `0.9704` | `3,201.8` |
| 5 | `5×5` (25) | 300 | `11.5893` | `0.4107` (`3.42%`) | `0.9658` | `3,081.3` |
| **6** | **`6×6` (36)** | **432** | **`11.8036`** | **`0.1964` (`1.64%`)** | **`0.9836`** | **`3,574.8`** |
| 7 | `8×8` (64) | 768 | `11.9359` | `0.0641` (`0.53%`) | `0.9947` | `3,918.0` |
| 8 | `10×10` (100) | 1,200 | `11.9136` | `0.0864` (`0.72%`) | `0.9928` | `3,857.8` |
| 9 | `13×13` (169) | 2,028 | `11.8607` | `0.1393` (`1.16%`) | `0.9884` | `3,718.9` |
| 10 | `16×16` (256) | 3,072 | `11.6124` | `0.3876` (`3.23%`) | `0.9677` | `3,131.1` |

**Implication for future protocol design (answering `R45-AUDIT` §18.5)**: At Scale 6 (`36` tokens = `432` bits), marginal token-frequency compression frees only **`1.64%` (`7.07` bits out of `432`)**. Any future matched-channel-use (`432` binary channel uses) FEC baseline with genuine coding redundancy (e.g., `R=1/2` or `R=2/3` Polar-SCL / LDPC) MUST explicitly specify payload reduction (fewer scales/tokens or bit-level truncation) or exploit **autoregressive conditional entropy** $H(X_6 \mid X_{1..5}) < H(X_6)$ via arithmetic coding, and charge any codebook/mapping metadata honestly.

---

## 2. Exact Walsh–Hadamard Codebook Binary-Index Geometry (`r46_v0_codebook_bsc_geometry.csv`)

Using the exact orthonormal Walsh–Hadamard transform (zero Monte Carlo error across all $4,096^2 = 16,777,216$ pairs; verified against direct 1-bit flip formula to `<= 1e-11`), exact analytical random pairwise squared-L2 distance is **`1.251042`** (50-seed empirical `1.251114 ± 0.001594`):

| Zero-Extra-Bit Index Assignment | 1-Bit $d_1^2$ (Unif) | % of Random | 1-Bit Cosine | 1-Bit $d_1^2$ (Scale-6 Prior) | Exact BSC(`0.05`) Unif / S6-W | Exact BSC(`0.10`) Unif |
|---|---:|---:|---:|---:|---:|---:|
| **`native_0_4095`** (Frozen VAR-d16) | **`1.2487`** | **`99.81%`** | **`+0.0016`** | `1.1542` | `0.5742 / 0.5307` | `0.8967` |
| `pca_tree_12lvl` (`0.81 s` CPU) | `1.0748` | `85.91%` | `+0.1428` | `0.9790` | `0.5060 / 0.4618` | `0.8085` |
| `rsgp_knn16_12lvl` (`4.26 s` CPU) | `1.0769` | `86.08%` | `+0.1445` | `0.9904` | `0.5073 / 0.4669` | `0.8106` |
| **`pca_tree_2opt`** (`+7.9 s` CPU) | **`1.0198`** | **`81.51%`** | **`+0.1858`** | **`0.9443`** | **`0.4869 / 0.4505`** | **`0.7870`** |
| `rsgp_knn16_2opt` (`+7.8 s` CPU) | `1.0223` | `81.71%` | `+0.1852` | `0.9454` | `0.4881 / 0.4511` | `0.7888` |

**Direct answer to `R45-AUDIT` §19**:
1. Frozen `VAR-d16`'s native `0..4095` binary index assignment truly has **effectively zero binary-index geometry** (`99.81%` of random, `cos1 = +0.0016`, $z = -1.49$ vs 50 random permutations).
2. A shared static bijection (`PCA-tree + 2-opt` or `RSGP + 2-opt`, **0 extra transmitted bits**, fixed `4,096`-entry lookup table) reduces 1-bit flip squared-L2 distortion by **`-18.3%`** (`1.2487 → 1.0198`) and BSC(`0.05`) distortion by **`-15.2%`** (`0.5742 → 0.4869`).

---

## 3. Matched BPSK/AWGN Hard vs MAP vs Exact Bayesian MMSE (`r46_v0_awgn_hard_vs_mmse.csv`)

Paired `4,096`-token Scale-6 prior draws with identical BPSK symbols and paired Gaussian noise (`seed=4602`, 12 channel uses/token):

| SNR (dB) | BPSK BER | Hard Native | Hard RSGP-2opt | Hard PCA-2opt | MAP Native (Emp) | MMSE Native (Unif / Emp) | MMSE RSGP-2opt (Emp) | MMSE PCA-2opt (Emp) | Total Gain vs Hard Native | Extra Index Gain on Top of MMSE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `-2.0` | `0.1306` | `0.9387` | `0.8437` | `0.8477` | `0.7928` | `0.4921 / 0.4853` | `0.4524` | `0.4469` | **`-52.4%`** | **`-7.9%`** |
| `0.0` | `0.0786` | `0.7236` | `0.6257` | `0.6273` | `0.6350` | `0.4207 / 0.4088` | `0.3650` | `0.3611` | **`-50.1%`** | **`-11.7%`** |
| `+2.0` | `0.0375` | `0.4309` | `0.3537` | `0.3577` | `0.3892` | `0.2799 / 0.2671` | `0.2277` | `0.2244` | **`-47.9%`** | **`-16.0%`** |
| `+4.0` | `0.0125` | `0.1629` | `0.1334` | `0.1292` | `0.1503` | `0.1172 / 0.1111` | `0.0930` | `0.0897` | **`-44.9%`** | **`-19.3%`** |

**Scientific takeaway**:
- **Bayesian soft-MMSE reception** (`-38%` to `-48%` MSE on native indices) and **zero-bit index-assignment geometry** (`PCA-tree/RSGP + 2-opt`) are **genuinely additive**, NOT redundant: adding `PCA-2opt` on top of exact Bayesian MMSE yields an additional **`-7.9%` to `-19.3%`** embedding-MSE reduction at `0` extra channel bits (`-44.9%` to `-52.4%` combined over Hard Native).
- Per Instance C Directive Section 三.6, this auxiliary diagnostic stays strictly CPU-only (`0.0` GPU-min) until main-track `ALOI-CONFIRM` go/no-go is settled.
