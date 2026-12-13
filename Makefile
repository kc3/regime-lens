.PHONY: test lint reproduce-phase0 reproduce-phase0-paper \
	reproduce-phase1-b5 reproduce-phase1-b7 reproduce-phase1-b9 reproduce-phase1-b7-lstm \
	reproduce-phase1 summarize-phase1

test:
	uv run pytest -q

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

# Train, probe and regenerate report figures for Phase 0 (~15 min on 2 CPU cores).
reproduce-phase0:
	uv run regime-lens train --config configs/phase0.yaml
	uv run regime-lens probe --config configs/phase0.yaml
	uv run regime-lens figures --config configs/phase0.yaml --out report/figures/phase0
	mkdir -p report/phase0 && cp runs/phase0/train_metrics.json runs/phase0/probe_metrics.json report/phase0/

# Paper-faithful training setup (Shai et al. 2024, App. A.6): 1e6 SGD steps. GPU recommended.
reproduce-phase0-paper:
	uv run regime-lens train --config configs/phase0_paper.yaml
	uv run regime-lens probe --config configs/phase0_paper.yaml
	uv run regime-lens figures --config configs/phase0_paper.yaml --out report/figures/phase0_paper
	mkdir -p report/phase0_paper && cp runs/phase0_paper/train_metrics.json runs/phase0_paper/probe_metrics.json report/phase0_paper/

# Phase 1: train, probe, steer and regenerate figures for one configuration. GPU recommended.
define run_phase1
	uv run regime-lens train --config configs/$(1).yaml
	uv run regime-lens probe --config configs/$(1).yaml
	uv run regime-lens steer --config configs/$(1).yaml
	uv run regime-lens figures --config configs/$(1).yaml --out report/figures/$(1)
	mkdir -p report/$(1) && cp runs/$(1)/train_metrics.json runs/$(1)/probe_metrics.json runs/$(1)/steer_metrics.json report/$(1)/
endef

reproduce-phase1-b5:
	$(call run_phase1,phase1_b5)

reproduce-phase1-b7:
	$(call run_phase1,phase1_b7)

reproduce-phase1-b9:
	$(call run_phase1,phase1_b9)

reproduce-phase1-b7-lstm:
	$(call run_phase1,phase1_b7_lstm)

# All Phase 1 runs, one at a time (do not use -j: the runs share one GPU).
reproduce-phase1:
	$(MAKE) reproduce-phase1-b5
	$(MAKE) reproduce-phase1-b7
	$(MAKE) reproduce-phase1-b9
	$(MAKE) reproduce-phase1-b7-lstm
	$(MAKE) summarize-phase1

# Compare the committed Phase 1 metrics across runs (no training).
summarize-phase1:
	uv run regime-lens summarize --out report/figures/phase1_summary \
		--reports report/phase1_b5 report/phase1_b7 report/phase1_b9 report/phase1_b7_lstm
