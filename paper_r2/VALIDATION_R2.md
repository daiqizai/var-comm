# R2 validation record

## Document builds

The CPU-only build used the requested offline compile-tex wrapper with --keep-logs -r 3 -C for each source. IEEEtran.cls and IEEEtran.bst were copied from the previous manuscript. Both layouts use the same body, generated rows and references. Anonymous authorship is a placeholder for review.

| Document | Pages | TeX errors | Undefined references or citations | Overfull boxes | Rebuilt pages matching at 144 dpi |
|---|---:|---:|---:|---:|---:|
| main_double.pdf | 16 | 0 | 0 | 0 | 16 |
| main_single.pdf | 33 | 0 | 0 | 0 | 33 |
| response_to_reviewers_r2.pdf | 6 | 0 | 0 | 0 | 6 |

The final-pass logs contain no LaTeX warnings, missing characters or oversized floats. The first unreferenced pass may report loose spacing before cross-references resolve. Both BibTeX logs complete without warnings. PDF text extraction finds all five table headings, six numbered figure captions, Appendix A and the final bibliography entry [49] in each manuscript. No text block exceeds the media box. The response contains M1–M8, the six M5 subpoints, all fifteen minor comments, the narrative response and eight direct answers. The two descriptive manuscript filenames are byte copies of the main PDFs.

## Evidence checks

- All 16 R2 inputs with the original _r2.json suffix in data were copied from the designated exports. The additional legacy_integer_phase.json preserves the earlier 1,024-RE integer comparison separately from the R2 continuous grid. The two Highway extracts and the ParkJoy examples are plot inputs.
- The corpus has 132 distinct RGB hashes across 40 fit, 20 calibration and 72 evaluation clips. The summed export count is 1,610,136 neural and 425,144 conventional frame records. It includes reused and matched records. The independent sampling unit for inference is the clip.
- Both matched policies were checked across 78 contrast, regime and endpoint combinations including the secondary DAVIS window. For each, regenerated hierarchical bootstrap limits, exact sign counts, Holm probabilities and balanced crossed REML estimates matched the export. Numerical tolerances for floating statistics were 1e-10 absolute. The seed was 20261216 with 20,000 draws per estimate.
- The R2 analysis defines primary families in its analysis code. The matched Frozen analysis extends the initial Prog export. No independently dated preregistration is asserted. The match is based on measured cohort charges and can give IR a larger grant. The empirical price test is descriptive.
- The continuous and legacy integer grids gave 156 and 308 winning points out of 494 each. All 988 decisions were checked against the strict hold and log-loss thresholds and charge residuals below 1e-8 RE. The all-frame diagnostic reproduced 13/18 and 1/18 PSNR sign agreements and 10/18 and 17/18 hold agreements for Frozen and Prog respectively.
- Independent enumeration reproduced all 78 states, 1,248 transitions and the clean-suffix recovery histogram. The 100,000-step result and the 489,840 calibration trials are read from the frozen audits. The 20,240 exact canonical checks comprise 3,360 full, 560 alternating and 16,320 tuned-codec checks. They include a same-GPU precision comparison. The 115,200 feedback frames pool four tag widths.
- All six original PDFs match the supplied figure manifest. A portable replay using the saved numerical inputs, Highway histories and ParkJoy pictures passed the text overlap and clipping checks and reproduced the SHA-256 hash of every original PDF in memory. The original plotting scripts, figure manifest and PDF, PNG and SVG files passed the preexisting checksum list.

## Clean extraction

The archive was extracted into a fresh subdirectory. Its internal SHA256SUMS was checked before and after regenerating all tables, the Markdown-derived response, test results and the figure hash comparisons. The offline script then rebuilt all three PDFs using the included sources. PyMuPDF 1.26.5 rasterized the originals and rebuilds at 144 dpi. All 55 page pixel hashes matched. Source verification used Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.9 and Pillow 12.2.0.

Run sha256sum -c SHA256SUMS from the delivery directory to verify the complete delivery, including the ZIP. The internal archive manifest covers its own build inputs, including generated text files. Each manifest omits itself. See README_R2.md for build options.

This validation covers document reproduction, figure and table construction and specified numerical checks. It relies on the supplied experimental measurements. No new GPU runs, codec training, longer DAVIS sequences, physical radio experiments or public repository uploads were performed.
