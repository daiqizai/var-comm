**Track 5 complete.** All four experiments ran on GPU 3, covering 1,866 transmissions. Peak per-process PyTorch reservation was 5.46 GiB. The cached reproduction produced a byte-identical JSON artifact.

| Experiment | Baseline PSNR | CodecPilot PSNR | Improvement |
|---|---:|---:|---:|
| 5A Continuous phase | 19.37 | **25.82** | +6.45 dB |
| 5B Joint gain and phase | 10.75 | **24.54** | +13.79 dB |
| 5C Impulse rejection | 23.28 | **24.10** | +0.82 dB |
| 5D VecFlow quarter-turn | 10.16 | **13.21** | +3.04 dB |
| 5D VecFlow continuous | 10.18 | **12.65** | +2.47 dB |

**5A is the strongest result.** Matched half-turn errors fell from 31.80% to 0.91%, block accuracy reached 98.42%, and the PSNR improvement over CopulaPilot was +6.45 dB [5.68, 7.23] at 95% confidence.

Cross-backbone transfer was partial. The blind VecFlow cascade remained 5.68–6.23 dB below oracle phase recovery. Its two-evaluation η blend shares the first velocity evaluation.

All five requested image metrics and paired bootstrap intervals are included. The matched 5A comparison excludes Track 3’s additional 512-pixel Kodak crop.

- [Scientific report](tracks/track5_codecpilot_clincher/report.md)
- [Complete JSON results](results/track5_codecpilot_clincher.json)
- [Reproduction script](tracks/track5_codecpilot_clincher/reproduce.sh)

No shared or previous-track code was modified.