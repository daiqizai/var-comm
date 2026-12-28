SHELL := /bin/bash
.DEFAULT_GOAL := help
-include config.local.mk

PYTHON ?= $(if $(wildcard .venv/bin/python),$(CURDIR)/.venv/bin/python,python3)
export VAR_PY := $(if $(findstring /,$(PYTHON)),$(abspath $(PYTHON)),$(PYTHON))
export PYTHONDONTWRITEBYTECODE := 1
BUILD := $(CURDIR)/.build
export MPLCONFIGDIR := $(BUILD)/matplotlib

.PHONY: help smoke check theory validate decoder reproduce replay figures paper notes notes-pdf

help:
	@echo 'make smoke       Check exact examples and the four manuscript extracts (stdlib)'
	@echo 'make check       Also recompute theory tables, verify packet evidence and test C++'
	@echo 'make theory      Recompute the twenty-one finite-size result files'
	@echo 'make validate    Check the bundled numerical results without fitting classifiers'
	@echo 'make decoder     Build and test the standalone eight-byte receiver'
	@echo 'make reproduce   Refit all packet models and compare with the reference results'
	@echo 'make replay      Refit only the fixed-slot experiment'
	@echo 'make figures     Draw all five figures in .build/figs'
	@echo 'make paper       Compile both article formats in .build/paper'
	@echo 'make notes       Rebuild the Chinese PDF and interactive HTML in .build (FONT_DIR required)'
	@echo 'make notes-pdf   Also test the offline demo in Chromium and print the replay PDF'

smoke:
	"$(VAR_PY)" -B checks/smoke.py

theory:
	"$(VAR_PY)" -B checks/reproduce.py

validate:
	bash replication/validate.sh

decoder:
	bash replication/extension/decoder/validate.sh

check: smoke theory validate decoder

reproduce: smoke
	bash replication/reproduce.sh

replay:
	bash replication/extension/rerun.sh

figures:
	@mkdir -p "$(BUILD)/figs"
	"$(VAR_PY)" -B proofs/plot_four_words.py "$(BUILD)/figs"
	"$(VAR_PY)" -B replication/tools/plots.py replication/trial replication/math "$(BUILD)/figs"
	"$(VAR_PY)" -B replication/extension/tools/plot.py "$(BUILD)/figs"

paper: export SOURCE_DATE_EPOCH ?= 1798300800
paper:
	@mkdir -p "$(BUILD)/paper"
	@set -eu; cd proofs; for doc in reading review; do \
	    if command -v latexmk >/dev/null; then \
	        latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$(BUILD)/paper" "$$doc.tex"; \
	    elif command -v pdflatex >/dev/null; then \
	        for pass in 1 2 3; do pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$(BUILD)/paper" "$$doc.tex"; done; \
	    else \
	        tectonic $(TECTONIC_FLAGS) --keep-logs --outdir "$(BUILD)/paper" "$$doc.tex"; \
	    fi; \
	    test -s "$(BUILD)/paper/$$doc.pdf"; \
	    if grep -E 'Overfull|undefined references|Citation .*undefined|Missing character' "$(BUILD)/paper/$$doc.log"; then exit 1; fi; \
	done

notes:
	@test -n "$(FONT_DIR)" || { echo 'Set FONT_DIR to the directory containing z430.ttf and z680.ttf.'; exit 1; }
	@mkdir -p "$(BUILD)"
	"$(VAR_PY)" -B brief/make.py "$(FONT_DIR)" "$(BUILD)/note.pdf"
	"$(VAR_PY)" -B brief/replay/generate.py replication/extension "$(FONT_DIR)" "$(BUILD)/replay.html"

notes-pdf: notes
	"$(VAR_PY)" -B brief/replay/check.py "$(BUILD)/replay.html" "$(BUILD)/replay.pdf" "$(BUILD)/browser"
