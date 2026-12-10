# Regime Lens

**Do small transformers learn market-regime beliefs, and can we read them out?**

Computational mechanics predicts that a next-token predictor trained on data from a hidden
Markov model must track the *belief state*: the posterior over hidden states given the history.
[Shai et al. (NeurIPS 2024)](https://arxiv.org/abs/2405.15943) showed transformers embed this
belief geometry linearly in their residual stream. This project reproduces that result with
stricter controls, then asks whether it carries over to market regimes, where the classical
answer is a regime-switching HMM.

Full design, hypotheses and reading list: [`docs/DESIGN.md`](docs/DESIGN.md).

| Phase | Question | Status |
|---|---|---|
| 0 | Reproduce Mess3 belief geometry | ✅ Done |
| 1 | Synthetic regime-switching returns with exact ground-truth beliefs | Next |
| 2 | Real market returns vs. a fitted HMM and GARCH | Planned |

## Phase 0 result: the fractal is in the residual stream

![Belief geometry](report/figures/phase0/belief_geometry.png)

A 4-layer, 200k-parameter transformer trained on the Mess3 process reaches the Bayes-optimal
predictor to within an **exact KL of 1.6 × 10⁻⁴ nats/token**, computed by enumerating all
3¹⁰ sequences. A linear probe on the concatenated residual stream recovers the fractal belief
geometry on held-out sequences. The same probe on an untrained network produces only a blur.

### Why plain R² isn't enough

On Mess3, plain R² hits a ceiling. The belief implied by only the **last 3 tokens** already
explains 99.0% of belief variance, and an *untrained* network scores R² = 0.987. A headline
like "R² = 0.9998" therefore says little on its own.

The metric that separates the models is **beyond-window R²**: the share of the belief variance
that a short token window *misses* which the probe recovers.

![Probe R² by layer](report/figures/phase0/probe_r2_by_layer.png)

| Representation | Plain R² | Beyond-3-token-window R² |
|---|---|---|
| 3-token window (no model) | 0.990 | 0 by definition |
| Untrained network, all layers | 0.987 | **−0.30** (worse than the window) |
| Trained, final layer only | 0.999 | **0.93** |
| Trained, all layers concatenated | 0.9998 | **0.98** |
| Shuffled-target control | 0.009 | — |

The trained network represents belief information that depends on more than the last few
tokens, and it is linearly decodable. The untrained network's high plain R² comes from random
features of the last couple of tokens.

![Training](report/figures/phase0/training.png)

Validation loss is reported as a **paired gap**: the model and the Bayes filter scored on the
same sequences. Comparing against the population optimum instead lets sampling noise push the
model "below optimal", an easy artefact to fall for.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
make test               # unit tests + an end-to-end smoke run (~20 s on CPU)
make reproduce-phase0   # train + probe + figures (~13 min on 2 CPU cores, faster on a GPU)
```

Results are deterministic for a given seed and hardware. Metrics land in `runs/phase0/`, and
the committed copies are in `report/`.

> **GPU note:** on Linux/WSL, the default PyPI `torch` wheel includes CUDA. On native Windows,
> install a CUDA build with
> `uv pip install torch --index-url https://download.pytorch.org/whl/cu126` after `uv sync`.

## Layout

```
src/regime_lens/
  processes/   hmm.py (generic edge-emitting HMM, exact belief filter, enumeration,
               n-token window control) · mess3.py
  models/      gpt.py — small plain-PyTorch GPT with a residual-stream cache and
               intervention hooks (for the Phase 1 causal test)
  train.py     next-token training with paired-gap validation
  probe.py     ridge probes per layer + random-init, shuffled and window controls,
               beyond-window R², exact KL to Bayes-optimal
  figures.py   report figures
configs/       one YAML per experiment
tests/         belief filter vs. brute-force Bayes, sampler statistics, causal masking,
               end-to-end smoke run
```

## Design choices

- **Exact ground truth, exact optimality.** Beliefs come from the forward filter, which is
  checked against brute-force summation over hidden paths. Optimal loss and KL are computed by
  enumeration, not sampling.
- **Controls before claims.** Every probe is reported next to an untrained network, a
  shuffled-target probe and an n-token-window baseline. This guards against the
  "simplex-shaped point cloud" illusion
  ([Levinson 2026](https://arxiv.org/abs/2604.02685)).
- **Plain PyTorch model.** No TransformerLens dependency: every probed activation is visible
  in ~100 lines.

## License

MIT
