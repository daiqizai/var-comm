Completed Track 2. All five models trained for 4,500 steps each and were evaluated across 237 pairs, four datasets, and six channel conditions.

**Key findings**

- EqualEnergy_TDMA won PSNR in all 24 dataset–channel combinations.
- MomentMAC_Full beat unstructured PIT in pooled PSNR at 5–20 dB AWGN with 95% confidence intervals excluding zero. PIT won under Rayleigh fading.
- Full reduced pixel BindingGap against LocalQuad in all six pooled conditions, but only the 0 dB improvement excluded zero. Identity separation remains inconclusive.
- Noiseless algebraic recovery succeeded. Square projection matrices require additional constraints to resolve coordinate-level sign ambiguities.

At 10 dB AWGN, Full achieved **17.65 dB PSNR and 61.2% pair identity accuracy**, versus TDMA’s **20.61 dB and 98.7%**.

**Deliverables**

- [Scientific report](tracks/track2_momentmac/report.md)
- [Structured JSON results](results/track2_momentmac.json)
- [Algebraic verification](tracks/track2_momentmac/part2a_algebraic_check.py)
- [Reproducible benchmark](tracks/track2_momentmac/run_track2_momentmac.py)

All 150 report rows were cross-checked against the JSON. The experiment used one training seed, with uncertainty estimated by paired bootstrap over collisions.