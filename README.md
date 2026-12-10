# Regime Lens

[![CI](https://github.com/kc3/regime-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/kc3/regime-lens/actions/workflows/ci.yml)

Regime Lens measures whether small transformers trained on next-token prediction represent the
Bayesian belief state of the hidden Markov process that generated their data, and whether that
result extends to regime-switching models of market returns. It builds on
[Shai et al. (NeurIPS 2024)](https://arxiv.org/abs/2405.15943), adding stricter controls and
exact optimality measures, with a causal test planned for Phase 1.

Design, hypotheses and references: [`docs/DESIGN.md`](docs/DESIGN.md).

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | Mess3 process: reproduce belief-state geometry in the residual stream | Complete |
| 1 | Synthetic 3-regime return process with exact beliefs; causal steering test | Not started |
| 2 | Daily returns for ~50 liquid ETFs; comparison with fitted HMM and GARCH baselines | Not started |

## Phase 0 results

**Setup.** Mess3 process (Marzen & Crutchfield, 2017) with x = 0.05, α = 0.85, which matches the
transition matrices in Shai et al., Appendix A.3. The model is a 4-layer decoder-only transformer
(d_model = 64, 1 head, d_mlp = 256, context 10, 201k parameters) trained for 20k steps on freshly
sampled sequences. Probes are ridge regressions from residual-stream activations to the exact
belief state; metrics are computed on 5,000 held-out sequences.

Training differs from the paper's setup (Appendix A.6: ReLU, one 8-dimensional head per layer,
SGD at lr 0.01, batch 64, 10⁶ steps). This run uses GELU, one 64-dimensional head and AdamW with
cosine decay for 2 × 10⁴ steps. The paper's setup is provided as `configs/phase0_paper.yaml`.

**Predictive optimality.** Expected KL(Bayes-optimal ‖ model) = **1.6 × 10⁻⁴ nats/token**,
computed exactly over all 3¹⁰ input sequences.

**Belief-state decoding.**

| Representation | R² | Beyond-window R² (3 tokens) |
|---|---|---|
| Belief from last 3 tokens only (no model) | 0.990 | 0 (by definition) |
| Untrained network, all layers concatenated | 0.987 | −0.30 |
| Trained network, final layer | 0.999 | 0.93 |
| Trained network, all layers concatenated | 0.9998 | 0.98 |
| Shuffled-target probe | 0.009 | n/a |

Plain R² does not separate trained from untrained networks on this process: a 3-token window
already accounts for 99.0% of belief variance. The reported discriminating metric is
beyond-window R² (see [Method](#method)). The trained network linearly encodes 93–98% of the
belief variance that a 3-token window misses; the untrained network encodes none of it.

![Belief geometry over all 53,171 length-10 sequences not used to fit the probe: ground truth, trained-network probe, untrained-network probe](report/figures/phase0/belief_geometry.png)

![Probe R² and beyond-window R² by layer, trained vs. untrained](report/figures/phase0/probe_r2_by_layer.png)

![Validation gap to the Bayes filter during training; exact KL by context position](report/figures/phase0/training.png)

Full metrics: [`report/phase0/`](report/phase0/).

### Training setup comparison

The same evaluation was run on a model trained with the paper's setup
(`configs/phase0_paper.yaml`: ReLU, one 8-dimensional head per layer, SGD at lr 0.01, batch 64,
10⁶ steps). Beyond-window R² (3 tokens), held-out sequences:

| Representation | Fast setup (AdamW, 2 × 10⁴ steps) | Paper setup (SGD, 10⁶ steps) |
|---|---|---|
| block0 | 0.866 | 0.648 |
| block1 | 0.905 | 0.835 |
| block2 | 0.907 | 0.886 |
| block3 (final) | 0.928 | 0.927 |
| All layers concatenated | 0.976 | 0.991 |
| Untrained network, all layers | −0.30 | −0.93 |
| Exact KL(Bayes-optimal ‖ model), nats/token | 1.6 × 10⁻⁴ | 1.4 × 10⁻⁴ |

Both setups reach near-optimal prediction and the same final-layer decoding. With the paper
setup, the concatenated probe leaves 0.9% of beyond-window belief variance unexplained versus
2.4%. The gain comes from earlier layers carrying more complementary information, consistent
with Shai et al., Section 3.3. Each setup was trained with a single seed, so differences of this
size are indicative rather than established.

Figures: [`report/figures/phase0_paper/`](report/figures/phase0_paper/). Metrics:
[`report/phase0_paper/`](report/phase0_paper/).

## Method

- **Ground truth.** Belief states come from the exact forward filter of the generating HMM.
  Tests check the filter against brute-force summation over hidden-state paths.
- **Optimality.** Optimal loss and KL to the Bayes-optimal predictor are computed by enumerating
  every input sequence, not by sampling. Validation loss is reported as a paired gap: model loss
  minus Bayes-filter loss on the same sequences.
- **Probes.** Standardised ridge regression from each layer's residual stream, and from all
  layers concatenated, to the belief vector. The regularisation strength is chosen by
  cross-validation. Train and test sets are split by sequence.
- **Controls.** Each probe is reported alongside (a) the same probe on an untrained network of
  identical architecture, (b) a probe fitted to shuffled targets and (c) the belief computed from
  only the last *n* tokens (n = 1, 2, 3).
- **Beyond-window R².** 1 − Σ‖η − η̂‖² / Σ‖η − η⁽ⁿ⁾‖², where η is the true belief, η̂ the probe
  output and η⁽ⁿ⁾ the belief from the last *n* tokens. It is scored only at positions with more
  than *n* tokens of context.

## Repository structure

```
src/regime_lens/
  processes/hmm.py    Edge-emitting HMM: sampling, exact belief filter, sequence enumeration,
                      optimal loss by position, n-token-window beliefs
  processes/mess3.py  Mess3 process
  models/gpt.py       Decoder-only transformer with residual-stream cache and intervention hooks
  train.py            Training loop with paired-gap validation
  probe.py            Probes, controls, beyond-window R², exact KL to Bayes-optimal
  figures.py          Report figures
  cli.py              Command-line entry point
configs/              Experiment configurations (YAML)
report/               Committed metrics and figures, one directory per run
tests/                Unit tests and an end-to-end smoke test
docs/DESIGN.md        Design document
```

## Usage

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). A GPU is optional; Phase 0 runs on CPU.

```bash
uv sync
make test                 # unit tests and end-to-end smoke run (~20 s, CPU)
make reproduce-phase0     # train, probe and regenerate figures (~13 min on 2 CPU cores)
make reproduce-phase0-paper  # paper training setup: 10⁶ SGD steps (~35 min on a laptop GPU; ~4 h on CPU)
```

The CLI exposes each stage separately. Config values can be overridden with `--set`:

```bash
uv run regime-lens train   --config configs/phase0.yaml [--set train.steps=5000]
uv run regime-lens probe   --config configs/phase0.yaml
uv run regime-lens figures --config configs/phase0.yaml --out report/figures/phase0
```

Run outputs (checkpoint, metrics, probe predictions) are written to `runs/<experiment>/`, which
is not tracked. Results are deterministic for a fixed seed and hardware.

On native Windows, the PyPI `torch` wheel is CPU-only. For CUDA, run
`uv pip install torch --index-url https://download.pytorch.org/whl/cu126` after `uv sync`.

## Testing

`pytest` covers the belief filter (against brute-force Bayes), sampler statistics, sequence
enumeration, n-token-window beliefs, causal masking, interventions, and an end-to-end
train → probe → figures run. CI runs `ruff` and the full test suite on every push and pull request.

## References

- Shai et al., *Transformers Represent Belief State Geometry in their Residual Stream*, NeurIPS 2024. [arXiv:2405.15943](https://arxiv.org/abs/2405.15943)
- Piotrowski et al., *Constrained Belief Updates Explain Geometric Structures in Transformer Representations*, ICML 2025. [arXiv:2502.01954](https://arxiv.org/abs/2502.01954)
- Levinson, *Finding Belief Geometries with Sparse Autoencoders*, 2026. [arXiv:2604.02685](https://arxiv.org/abs/2604.02685)
- Marzen & Crutchfield, *Nearly Maximally Predictive Features and Their Dimensions*, Physical Review E, 2017.

The full reading list is in [`docs/DESIGN.md`](docs/DESIGN.md).

## License

MIT
