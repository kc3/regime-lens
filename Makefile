.PHONY: test lint reproduce-phase0 reproduce-phase0-paper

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
