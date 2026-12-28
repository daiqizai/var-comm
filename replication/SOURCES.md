# Input provenance

The three motion sources and the companion link archive are attributed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The release contains transformed inputs. The original providers neither selected the comparisons nor endorsed the conclusions. Preserve credits, license links and the transformation record when redistributing derived measurements.

* O. Banos, R. Garcia and A. Saez, [MHEALTH](https://doi.org/10.24432/C5TW22), UCI Machine Learning Repository, 2014. The original data were windowed into 400-millisecond limb features and an auxiliary chest target, shifted by 200 milliseconds.
* A. Reiss, [PAMAP2 Physical Activity Monitoring](https://doi.org/10.24432/C5NW2H), UCI Machine Learning Repository, 2012. Protocol participants 101 through 109 were retained. Segment breaks and limited forward filling affect input sensors only. This input was previously recovered from a partly downloaded official archive and checked against independent mirrors. Exact provenance and per-file checks are recorded in [the preceding source log](basis/receiver_memory_84_96/SOURCES.md). The evidence is in basis/receiver_memory_84_96/pam85/evidence.
* B. Barshan and K. Altun, [Daily and Sports Activities](https://doi.org/10.24432/C5C59F), UCI Machine Learning Repository, 2010. The [official ZIP](https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip) has 170,800,010 bytes and SHA-256 f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e. The extraction script checks 9,120 files of 125 rows by 45 columns, uses right leg, right arm and torso accelerations and concatenates only within the same participant and activity in numerical order. Jumps are Euclidean norms of six limb channels. The shuffled diagnostic uses seed 9807. Script output includes the digests and jump table. Numerical order is assumed and the experiment has no activity transitions.
* J. Dubrulle, [experiment archive](https://doi.org/10.5281/zenodo.24248281) associated with [Dubrulle et al., Sensors, 2026](https://doi.org/10.3390/s26227222). The preserved shared, wall_shared and attempts arrays in basis/receiver_memory_84_96/late58/evidence encode link, segment, retry and wall-clock evidence. Reproduction starts at those derived arrays. It re-integrates the virtual deadlines and verifies first and fourth calibration references. No new radio trace was captured.

To examine DSADS extraction in a fresh folder after obtaining the original archive, run the following from this directory. Array contents are the meaningful comparison if ZIP metadata differs.

```bash
python3 -B tools/extract98.py /path/to/dsads.zip dsads_rebuilt
diff trial/dsads98/evidence/input.sha256 dsads_rebuilt/input.sha256
diff trial/dsads98/evidence/jumps.csv dsads_rebuilt/jumps.csv
```

The same frozen development transforms and decision learning pipeline are applied separately on each source. Sensor units and activity sets need not match between sources. The transfer experiment uses only the earlier two domains and maps their decision outputs to eight groups. The cross-fitted proxy is a prediction of the added features from the old fields and the sender's action. It is not trained on auxiliary measurements of the held-out participants.
