.PHONY: test lint reproduce-phase0 reproduce-phase0-paper \
	reproduce-phase1-b5 reproduce-phase1-b7 reproduce-phase1-b9 reproduce-phase1-b7-lstm \
	reproduce-phase1 summarize-phase1 reproduce-phase1-seeds analyse-phase1-seeds \
	phase2-baselines phase2-train phase2-power phase2-validate \
	phase2-test phase2-figures phase2-web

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

# Repeat every Phase 1 configuration with further training seeds, one complete seed at a time.
# Runs whose metrics are already in report/phase1_seeds/ are skipped, so the target can be resumed.
SEEDS ?= 1 2 3 4
reproduce-phase1-seeds:
	@set -e; for s in $(SEEDS); do for c in phase1_b5 phase1_b7 phase1_b9 phase1_b7_lstm; do \
		run=runs/$${c}_s$$s; rep=report/phase1_seeds/$${c}_s$$s; \
		if [ -f $$rep/steer_metrics.json ]; then echo "skip $$rep"; continue; fi; \
		echo "== $$c seed $$s"; \
		uv run regime-lens train --config configs/$$c.yaml --run $$run --set seed=$$s; \
		uv run regime-lens probe --config configs/$$c.yaml --run $$run --set seed=$$s; \
		uv run regime-lens steer --config configs/$$c.yaml --run $$run --set seed=$$s; \
		mkdir -p $$rep; \
		cp $$run/train_metrics.json $$run/probe_metrics.json $$rep/; \
		cp $$run/steer_metrics.json $$rep/; \
	done; done
	$(MAKE) analyse-phase1-seeds

analyse-phase1-seeds:
	uv run regime-lens seeds --out report/figures/phase1_seeds

# Phase 2: download the market series (Yahoo files are saved by hand) and fit the regime HMMs.
phase2-baselines:
	uv run regime-lens data
	uv run regime-lens baselines --out report/phase2_baselines

# Phase 2 networks: every variant and seed, one at a time. Finished runs are skipped. GPU recommended.
phase2-train:
	uv run regime-lens market-train --config configs/phase2_gpt.yaml
	uv run regime-lens market-train --config configs/phase2_lstm.yaml

# Detectable gain of the headline tests. Uses no test-period returns.
phase2-power:
	uv run regime-lens market-power --config configs/phase2_gpt.yaml
	uv run regime-lens market-power --config configs/phase2_lstm.yaml
	mkdir -p report/phase2
	cp runs/phase2_gpt/power.json report/phase2/power_gpt.json
	cp runs/phase2_lstm/power.json report/phase2/power_lstm.json

# Score the validation period (1990-1999); the test period needs an explicit --period test.
phase2-validate:
	uv run regime-lens market-evaluate --config configs/phase2_gpt.yaml
	uv run regime-lens market-evaluate --config configs/phase2_lstm.yaml
	uv run regime-lens market-summary --out report/phase2

# Score the test period (2000-2026). The analysis is frozen: later changes are exploratory.
phase2-test:
	uv run regime-lens market-evaluate --config configs/phase2_gpt.yaml --period test
	uv run regime-lens market-evaluate --config configs/phase2_lstm.yaml --period test
	uv run regime-lens market-summary --period test --out report/phase2
	cp runs/phase2_gpt/evaluation_test.json report/phase2/evaluation_test_gpt.json
	cp runs/phase2_lstm/evaluation_test.json report/phase2/evaluation_test_lstm.json
	uv run regime-lens market-figures --run runs/phase2_gpt

phase2-figures:
	uv run regime-lens market-figures

# Export the US market's daily regime beliefs for web/index.html. Requires the trained networks.
phase2-web:
	uv run regime-lens market-web
