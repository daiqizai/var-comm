# S²-PLH · R2 manuscript source

The two IEEE layouts use one paper_body.tex, references.bib and five generated tables. The response is edited in RESPONSE_TO_REVIEWERS_R2.md and typeset by make_response.py. REPORT_R2_zh.md is the executive report. Author information was omitted for anonymous review.

## Offline build

Extract the archive to a new directory and run these commands there. The included table rows, response TeX and six PDF figures suffice for a document build. No experiment tree or Python packages are needed for this step.

~~~bash
sha256sum -c SHA256SUMS
bash build_r2.sh
~~~

Set COMPILE_TEX to the absolute path of the offline compile-tex wrapper if it is outside PATH. The wrapper must have a populated TeX resource cache. Each document uses the following command pattern.

~~~bash
compile-tex --keep-logs -r 3 -C main_double.tex
compile-tex --keep-logs -r 3 -C main_single.tex
compile-tex --keep-logs -r 3 -C response_to_reviewers_r2.tex
~~~

The build script copies both manuscript PDFs to their descriptive filenames. The source archive carries no compiler binaries. PDF timestamps and IDs can vary across runs.

## Analysis and figure reproduction

The optional full check uses Python 3.10 and the versions in requirements.txt. Set PYTHON to a compatible interpreter. The script disables GPU visibility. It reads the included inputs from data and writes tables and response TeX in the extracted tree. The figure replay draws into memory. It never replaces the supplied figures.

~~~bash
bash build_r2.sh --derive --check-figures
sha256sum -c SHA256SUMS
~~~

- derive_tables_r2.py regenerates all rows and layouts, full panel TSVs and data/cohorts.csv. The source calculation integrates log rate over the common support of the mean quality curves with SciPy PCHIP. The TSV files retain TeX notation and extra rows omitted in print. The CSV preserves unrounded estimates. Empty cells denote unavailable metrics.
- verify_r2.py and inference_r2.py recompute the two matched families from individual clip-seed records, including the secondary DAVIS window, using the original PCG64 seed and sampling order. They check both phase grids and sign diagnostics, enumerate the protocol quotient, verify hardware and frame totals, and compare supplied PDF hashes.
- replay_figures.py adapts the plotting sources to relative input paths. The Highway extract and ParkJoy images replace dependencies on external run folders. PDF byte matching requires the recorded Matplotlib, font and compression environment. The supplied PDFs are definitive for typesetting. The original figure manifest records upstream paths for provenance.
- The primary wireless export is results_pareto_r2.json. S2_PLH_Frozen is Frozen and S2_PLH is Prog. Their respective IR comparators are A3_Matched_Frozen and A3_Matched. Both comparators use the frozen checkpoint. PLH_NoRescue and Oracle use Prog. The B prefix in B8/B10 denotes blockage. B2 through B6 are conventional policies.
- Theorem 1 uses equal expected charge. The empirical study permits an excess for IR. The legacy_integer_phase.json file preserves the earlier fixed-offset sensitivity calculation. The R2 continuous grid is theorem1_phase_r2.json. The empirical price calculation for all 18 cohorts is in theorem1_frozen_vs_prog_r2.json and emp.tsv. The all-frame margin uses observed outcomes and is diagnostic.
- Corpus membership and RGB hashes are in corpus_manifest_r2.json. The original ten Xiph names are listed in Appendix A. The original DAVIS subset was the first ten entries from each of the test and external sources in manifest order. All twelve HD clips were retained.

This package supports document builds, table derivation, paired inference, the stated verification checks and figure reconstruction from measured inputs. The original wireless trials, learned models, raw video collections and training software are separate research assets. No public hosting is implied.
