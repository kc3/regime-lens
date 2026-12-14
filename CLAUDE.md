# Regime Lens — working notes for Claude Code

Design, hypotheses and phase plans: `docs/DESIGN.md`. Read §5–6 before starting a phase.

## Commands

- `uv sync` — install. Python ≥ 3.11.
- `make test` — unit tests + end-to-end smoke run (CPU, ~20 s). Must pass before every commit.
- `make lint` — `ruff check` + `ruff format --check`. Must pass before every commit.
- `uv run regime-lens {train,probe,steer,figures} --config configs/<exp>.yaml [--set key=value ...]`
- `make reproduce-<exp>` — full run for an experiment; copies metrics to `report/<exp>/`.

## Hardware

- This machine has an NVIDIA GPU (CUDA, under WSL). Full runs go on the GPU with
  `train.compile: reduce-overhead` (≈5× faster than eager for these small models).
- Every new experiment config gets a tiny CPU smoke variant exercised by `tests/`.
- Check `nvidia-smi` before starting a long run; don't start two GPU runs at once.

## Conventions

- Results are only claimed from committed files in `report/<exp>/` and `report/figures/<exp>/`.
- Every probe result is reported next to its controls: untrained network, shuffled targets,
  n-token-window beliefs. Report beyond-window R², not just plain R².
- Exact metrics (enumeration) where feasible; otherwise Monte Carlo estimates with confidence
  intervals, labelled as such.
- Fixed seeds. Do not change an existing config in a way that alters committed results; add a
  new config instead.
- Time-series data (Phase 2): split by time, fit everything (tokenizer, HMM, scalers) on the
  training period only.

## Documentation style (public repo)

- README is a reference document for a peer engineer: neutral tone, no tutorial voice.
- No timelines, schedules or effort estimates in any committed file.
- Keep `docs/DESIGN.md` in sync when the implementation deviates from it.

## Git

- Small, focused commits with descriptive messages. Push to `main` after tests and lint pass.
