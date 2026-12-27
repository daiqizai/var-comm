**Track 3 complete.** All 52 experimental conditions and 332 method-condition results passed verification.

- [Scientific report](tracks/track3_copulapilot/report.md)
- [Complete JSON results](results/track3_copulapilot.json)
- [Reproduction script](tracks/track3_copulapilot/reproduce32.sh)

| Discrete receiver | Block accuracy | Exact tuple | PSNR |
|---|---:|---:|---:|
| MarginalPilot | 69.28% | 29.30% | 16.26 dB |
| CopulaPilot Full | 76.93% | 71.51% | 21.61 dB |
| Supervised | 92.25% | 76.08% | 23.47 dB |
| Cycle consistency | 98.07% | 95.13% | 25.89 dB |

**Cross-image shuffling confirmed the dependence benefit.** Marginal predictions remained identical. Full’s block advantage reversed from +7.65 to −8.08 percentage points. Dependency-only relative accuracy collapsed from 68.19% to 2.16%, slightly above the 1.56% chance benchmark.

Continuous refinement improved precision within 10° from 15.03% to 53.31%, although half-turn ambiguities worsened absolute phase RMSE.

The frozen 32-channel codec produces 1,024 and 4,096 complex symbols per quadrant at the two resolutions. I preserved that geometry and separately evaluated the requested 256-symbol diagnostic.