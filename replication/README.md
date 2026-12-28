# Replication · The Cost of a Single Fallback Decision in One-Shot Source Coding

This directory contains code, inputs, fitted-policy evaluations and mathematical checks for the current paper. The versioned snapshot under [basis](basis/) is an unmodified earlier study with two sources. Its earlier drafts and figures are retained for provenance. Use [results.csv](results.csv) and the current manuscript for the three-source results.

## Revision 2

The new [extension](extension/README.md) contains the uniform delivery curve, the fixed-slot experiments, a stronger six-predictor comparison and a separate [C++17 receiver](extension/decoder/receiver.hpp). The original 130 empirical tables and 14 theory tables retain the previous layout. The extension adds ten empirical tables, nine analytical tables and three decoder checks including one timing table. Figures 1, 3 and 4 use the parent tools. Figure 2 uses extension/tools/plot.py. The manuscript source archive also includes all four vector figures and the new result extracts.

## Quick start

Run from this directory on Python 3.10 or later with assertions enabled.

```bash
python3 -B verify.py
bash validate.sh
```

The first command needs only the standard library. It verifies the manifest, independently parses 460 four-bit codebooks on 29,440 inputs, reconciles the six initial prices with test counts, checks the packet summaries and recomputes all 14 new theory tables in a temporary directory. The second also runs the archived checks and the nine new analytical tables and reconciles per-person, per-link and aggregate results for the extension. Neither fits classifiers. Files in math/tables/price.csv marked as exceptions and positive slack in math/tables/single.csv document the deliberately retained failure of copying the lone-row optimizer. The new proof uses pooled promotions.

## Full experiment

A reference environment used Linux on x86-64, Python 3.10.12, GNU g++ 13.3.0 with C++17, and [requirements.txt](requirements.txt). Set up a virtual environment with sufficient space. The installation step may contact a package index. The computations themselves are offline. No GPU is used.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
VAR_PY="$PWD/.venv/bin/python" bash reproduce.sh
```

A new reproduction.* directory receives intermediates, tables, summaries and the three original figures. The script also runs the extension, the independent inversion checks and the fourth figure. The source classifier and forest jobs are compute-intensive. The reference run used 12 concurrent single-thread folds for the main stage. Machine load affects the elapsed time. The full run starts from derived participant windows and link evidence. It reconstructs the calendar integration and codebooks, trains the packet and auxiliary models and evaluates the discrete tasks. Results can vary across numerical libraries and architectures. The final comparison is intentionally byte-strict for all 127 deterministic CSV files. The three clock tables are checked for workload and ordered timing quantiles. A failed comparison retains both folders.

For only the revision 2 additions see [the extension procedure](extension/README.md). For just the small task and figures in a configured environment, use a fresh directory. The following example leaves the archived tables intact.

```bash
export VAR_PY="$PWD/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
d="$(mktemp -d)"
"$VAR_PY" -B tools/stage.py basis/receiver_memory_84_96 "$d"
cp -r trial/dsads98/evidence/. "$d/dsads98/evidence/"
bash tools/testmore.sh "$d" basis
diff -qr trial/discrete102/tables "$d/discrete102/tables"
MPLCONFIGDIR="$d/mpl" "$VAR_PY" -B tools/plots.py trial math "$d/figs"
```

## Reading the results

* [MAP.md](MAP.md) links each result to a script and table. The packet measurement unit is per 1,000 total source ticks. The four-bit studies use probabilities over the candidate windows only. They are different tasks.
* [SOURCES.md](SOURCES.md) records input attribution, transformations, licenses and upstream boundaries. [VALIDATION.md](VALIDATION.md) records checks and limitations.
* [protocols](protocols/) preserves the internal plan, subsequent analytic changes and explicitly exploratory studies. These are internal timestamps. They are not a public registration.
* [tools/cold.sh](tools/cold.sh) stages a fresh executable tree. [tools/stage.py](tools/stage.py) adds the third source to the preserved trial code and runs only local proxy fits for that source. [tools/controls.py](tools/controls.py) and [tools/host.cpp](tools/host.cpp) are copied into its extra99 directory for execution. The C++ paths are relative to that staged tree.
* [basis/receiver_memory_84_96/SOURCES.md](basis/receiver_memory_84_96/SOURCES.md) gives acquisition details for the original studies. Auxiliary analyses in that historical snapshot are optional. This release does not include a pretrained model binary or the raw wireless log ingestion pipeline.

## Software attribution and disclosure

OpenAI Codex (GPT-6) assisted with the study design, derivations, code, testing, data analysis, literature checks, figures and writing. The authors should verify the mathematics, citations and claims before submission. The scientific-visualization skill informed the design and validation of the figures. For the skill library see T. Kassis, V. Agarwal, Y. He, D. Patel and A. M. Brueckner, [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://doi.org/10.48550/arXiv.2609.00065), 2026. Figures were generated with Matplotlib from the released tables. No external model generated experimental observations.
