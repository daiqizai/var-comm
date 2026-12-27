Track 1 is complete. Both models trained for 4,000 steps, and all six channel profiles were evaluated across 374 held-out images. Peak GPU memory reservation was **6.65 GiB**.

**Deliverables**
- [Scientific report](tracks/track1_vecflow/report.md)
- [Complete structured JSON](results/track1_vecflow.json)
- [Analytical experiment](tracks/track1_vecflow/part1a_analytical.py)
- [Image experiment](tracks/track1_vecflow/run_track1_vecflow.py)
- [Reproduction script](tracks/track1_vecflow/reproduce.sh)

**Rayleigh-averaged results**

| Method | PSNR ↑ | LPIPS ↓ | DINO ↑ |
|---|---:|---:|---:|
| ScalarFlow Direct | 17.387 | 0.3583 | 0.3012 |
| VecFlow NFE 4 | 17.962 | 0.3383 | 0.3172 |
| VecFlow NFE 1 | 18.750 | 0.3927 | 0.3342 |
| VecFlow η = 0.5 | 18.554 | 0.3473 | 0.3355 |

VecFlow NFE 4 improved PSNR over direct ScalarFlow by **0.575 dB** (95% CI 0.510–0.643).

The analytical experiment establishes an important qualification. Exact posterior sampling is order-invariant in distribution. Deterministic flows can preserve the target distribution while producing different reconstruction errors. Approximate stochastic commits showed substantially larger paired output differences, although their Rayleigh PSNR order difference was statistically inconclusive.

The real-image stochastic decoder uses train-calibrated Gaussian residuals with additional calibration overhead. The report documents this approximation and the single-training-seed limitation.

Verification passed for **38,148 image outputs and 5,536 bootstrap intervals**.