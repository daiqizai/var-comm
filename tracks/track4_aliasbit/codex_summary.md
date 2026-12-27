Track 4 is complete. All 282 configurations and 105,468 image reconstructions passed the results audit.

- [Scientific report](tracks/track4_aliasbit/report.md)
- [Structured JSON results](results/track4_aliasbit.json)
- [Theory and MaxCut implementation](tracks/track4_aliasbit/part4a_theory_and_cut.py)
- [Evaluation implementation](tracks/track4_aliasbit/run_track4_aliasbit.py)

**Key findings**

| AWGN metric | B=4 | B=6 |
|---|---:|---:|
| AliasBit CutRatio@Top1% | 52.88% | 52.89% |
| RandomHash CutRatio@Top1% | 50.17% | 50.09% |
| Continuous PSNR | 15.290 dB | 15.771 dB |
| AliasBit JointFT PSNR | 12.965 dB | 12.982 dB |
| AliasBit JointFT MAP PSNR | 14.041 dB | 14.029 dB |

The conditional-risk identity matched exact enumeration within \(5.4\times10^{-15}\). AliasBit improved embedding MSE over RandomHash in every evaluation cell. **Continuous regression won PSNR, SSIM, MS-SSIM and LPIPS in all 54 dataset/channel/SNR cells.**

The mismatch control retained most of its embedding advantage, leaving the proposed encoder-specific causal mechanism unproven.

Peak evaluation GPU memory was 6,780 MiB. Maximum transmit-power deviation was \(2.98\times10^{-7}\). Shared source files remained untouched.