# Regime Lens

[![CI](https://github.com/kc3/regime-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/kc3/regime-lens/actions/workflows/ci.yml)

Regime Lens measures whether small transformers trained on next-token prediction represent the
Bayesian belief state of the hidden Markov process that generated their data, and whether that
result extends to regime-switching models of market returns. It builds on
[Shai et al. (NeurIPS 2024)](https://arxiv.org/abs/2405.15943), adding stricter controls and
optimality measures against the exact Bayes filter, and a causal steering test.

Design, hypotheses and references: [`docs/DESIGN.md`](docs/DESIGN.md).

## Status

| Phase | Scope | Status |
|---|---|---|
| 0 | Mess3 process: reproduce belief-state geometry in the residual stream | Complete |
| 1 | Synthetic 3-regime return process with exact beliefs; causal steering test | Complete |
| 2 | Daily returns of twelve market series from 1926; comparison with fitted HMM and GARCH baselines | Complete; H4 not supported |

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

## Phase 1 results

**Setup.** A 3-regime Gaussian HMM of daily returns (calm, volatile, crisis; σ = 0.6%, 1.2%, 3.0%)
with sticky transitions (diagonal 0.995, 0.98, 0.97). Parameters are set by hand at magnitudes
typical of models fitted to S&P 500 returns; they are not fitted here. Returns are tokenized into
B ∈ {5, 7, 9} quantile bins, which induces an exact token-level HMM with T⁽ᵇ⁾ = A · diag(E[:, b]).
The transformer has the Phase 0 architecture with context 256 (217k parameters). The LSTM has 2
layers of width 116 (219k parameters). Each model is trained for 30k steps of batch size 128 on
freshly sampled sequences. The tables below describe one run per configuration (seed 0);
[Replication across seeds](#replication-across-seeds) gives the variation over five. Enumeration is
infeasible at this context length, so all metrics are
Monte Carlo estimates on held-out sequences; brackets are 95% confidence intervals. Probe and KL
metrics in the tables use positions with more than 10 tokens of context.

**Predictive optimality.** KL(Bayes-optimal ‖ predictor), 10⁻⁴ nats/token, 4,096 sequences:

| Predictor | B = 5 | B = 7 | B = 9 | B = 7, LSTM |
|---|---|---|---|---|
| Model | 0.91 [0.89, 0.93] | 1.32 [1.29, 1.36] | 0.69 [0.67, 0.71] | 0.076 [0.074, 0.077] |
| Optimal given last 20 tokens | 16.7 | 14.0 | 11.7 | 14.0 |
| Optimal given last 10 tokens | 71.6 | 74.0 | 72.2 | 74.0 |
| No context (stationary distribution) | 533 | 777 | 940 | 777 |

**Belief-state decoding (H2).** Probes are scored on 1,000 held-out sequences.

| Representation | B = 5 | B = 7 | B = 9 | B = 7, LSTM |
|---|---|---|---|---|
| *R²* | | | | |
| Belief from last 10 tokens (no model) | 0.763 | 0.821 | 0.853 | 0.821 |
| Belief from last 20 tokens (no model) | 0.937 | 0.964 | 0.975 | 0.964 |
| Shuffled-target probe | −0.003 | 0.021 | 0.006 | 0.024 |
| Untrained network, all layers | 0.568 | 0.520 | 0.515 | 0.768 |
| Trained network, final layer | 0.990 | 0.991 | 0.993 | 0.9997 |
| Trained network, all layers | 0.996 | 0.997 | 0.998 | 0.9998 |
| *Beyond-window R² (10 tokens)* | | | | |
| Untrained network, all layers | −0.82 | −1.68 | −2.31 | −0.30 |
| Trained network, final layer | 0.957 [0.956, 0.958] | 0.948 [0.946, 0.950] | 0.953 [0.952, 0.954] | 0.999 |
| Trained network, all layers | 0.985 [0.984, 0.986] | 0.980 [0.979, 0.981] | 0.989 [0.988, 0.989] | 0.999 |
| *Beyond-window R² (20 tokens)* | | | | |
| Trained network, all layers | 0.945 [0.942, 0.947] | 0.904 [0.899, 0.909] | 0.936 [0.932, 0.939] | 0.996 |

H2 is supported at every B: the all-layer probe exceeds the 10-token window control by 0.15–0.23
R², against a falsification threshold of 0.05. (A 20-token window leaves less than 0.05 R² to gain
at B = 7 and 9, so that control is read through beyond-window R².) No effect of B on
decoding is detected across seeds.

![Belief geometry at B = 7: ground truth, trained-network probe, untrained-network probe, 10-token window](report/figures/phase1_b7/belief_geometry.png)

![Probe R² and beyond-window R² by layer at B = 7](report/figures/phase1_b7/probe_r2_by_layer.png)

**Causal steering (H3).** The activation at one position and layer is shifted towards a target
belief taken from another held-out sequence, and the next-token distribution is compared with the
one the belief equations assign to the target. The table gives relative KL at full strength (δ = 1):
KL(target ‖ steered) / KL(target ‖ unsteered), where 1 means no effect and 0 an exact match.

| Steering direction | B = 5 | B = 7 | B = 9 | B = 7, LSTM |
|---|---|---|---|---|
| *Final layer* | | | | |
| Probe pseudo-inverse | 0.993 | 0.997 | 0.982 | 1.000 |
| Belief → activation regression | 0.028 [0.025, 0.030] | 0.037 [0.034, 0.039] | 0.042 [0.039, 0.045] | 0.002 |
| Random, norm matched to regression | 0.609 | 0.650 | 0.615 | 1.012 |
| *Preceding layer* | | | | |
| Belief → activation regression | 0.200 | 0.121 | 0.026 | 0.654 |
| Random, norm matched to regression | 0.888 | 0.896 | 0.849 | 0.994 |

The outcome depends on the steering direction:

- **Probe pseudo-inverse**, the form specified in the original design, has almost no effect. It
  moves the probe's reading to the target by construction, but with a shift of about 1–4% of the
  activation norm, along directions nearly orthogonal to those in which activations vary with the
  belief (largest cosine 0.12–0.18 in the transformers). H3 is not supported in this form.
- **Belief → activation regression** moves predictions to the target as the update equations
  require: the achieved probability shift is 0.97–1.02 of the predicted one at the final layer
  across all 20 runs.
  This direction was added to the design before any steering results were computed. In this form
  H3 is supported at the final layer. At the preceding transformer layer the effect is always
  larger than the random control but varies widely between training runs.

Two limits apply. The final layer feeds the readout directly, so it is the least demanding test;
effects weaken towards the input (relative KL 0.84–0.87 at block0), where the shifted position can
still be overridden by unmodified earlier positions. Large random shifts at the final transformer
layer also lower the KL to 0.61–0.65, so the regression result should be read against that control.

![Steering curves by layer at B = 7](report/figures/phase1_b7/steering.png)

**Architecture ablation.** The LSTM matched in parameter count recovers the same belief geometry and
is closer to the Bayes-optimal predictor: across five seeds its KL is 8.4 times lower (95% CI 5.2 to
13.5). A plausible reason, not tested here, is that a recurrent update has the same form as the belief
filter, whereas the transformer must approximate it by attending over the context.

![Comparison across runs: belief decoding, predictive optimality, steering](report/figures/phase1_summary/summary.png)

The intervals in the tables above cover evaluation sampling only, not variation between training
runs.

### Replication across seeds

Every configuration was trained with five seeds (the run above is seed 0). Seeds change the
initialisation, the training sequences and the sequences used for probing; the process and the
sequences used for KL and steering estimates are fixed. Values are means with 95% t-intervals over
runs; KL and steering values at the regression direction use geometric means.

| Metric | B = 5 | B = 7 | B = 9 | B = 7, LSTM |
|---|---|---|---|---|
| KL(Bayes-optimal ‖ model), 10⁻⁴ nats/token | 0.89 [0.75, 1.07] | 1.04 [0.69, 1.56] | 1.00 [0.64, 1.57] | 0.12 [0.08, 0.19] |
| All-layer R² minus 10-token window R² | 0.228 [0.223, 0.233] | 0.174 [0.172, 0.176] | 0.144 [0.143, 0.146] | 0.177 [0.174, 0.180] |
| Beyond-window R² (10 tokens), trained | 0.985 [0.981, 0.989] | 0.982 [0.974, 0.991] | 0.983 [0.974, 0.993] | 0.999 [0.999, 0.999] |
| Beyond-window R² (10 tokens), untrained | −0.90 [−0.96, −0.83] | −1.66 [−1.71, −1.61] | −2.29 [−2.38, −2.20] | −0.32 [−0.37, −0.26] |
| *Relative KL after steering (δ = 1)* | | | | |
| Final layer, probe pseudo-inverse | 0.992 [0.991, 0.994] | 0.986 [0.976, 0.996] | 0.984 [0.979, 0.989] | 0.999 [0.999, 1.000] |
| Final layer, regression | 0.032 [0.022, 0.048] | 0.042 [0.031, 0.056] | 0.033 [0.024, 0.047] | 0.0018 [0.0017, 0.0020] |
| Final layer, random | 0.609 [0.597, 0.621] | 0.616 [0.590, 0.642] | 0.615 [0.603, 0.626] | 1.01 [1.00, 1.02] |
| Preceding layer, regression | 0.21 [0.10, 0.47] | 0.17 [0.03, 0.81] | 0.05 [0.01, 0.29] | 0.60 [0.51, 0.71] |
| Preceding layer, random | 0.896 [0.874, 0.918] | 0.905 [0.884, 0.926] | 0.863 [0.825, 0.900] | 0.994 [0.993, 0.995] |

Twelve comparisons were fixed before the additional seeds were run (Welch tests, Holm-adjusted):

- **LSTM vs. transformer, B = 7.** The LSTM has lower KL (ratio 0.12 [0.07, 0.19], adjusted
  p < 0.001) and lower relative KL after final-layer steering (ratio 0.044 [0.033, 0.059], adjusted
  p < 0.001). Its higher beyond-window R² (difference 0.017 [0.008, 0.025]) does not pass the
  adjusted threshold (p = 0.065).
- **B = 5, 7, 9.** None of the nine comparisons of KL (as a share of the KL of the no-context
  predictor), beyond-window R² or final-layer steering is significant after adjustment (smallest
  adjusted p = 0.42). With five seeds only large differences are detectable, so this does not
  establish that B has no effect.

H2 and both H3 outcomes hold in all 20 runs.

![Variation across five training seeds: KL to Bayes-optimal, beyond-window R², final-layer steering](report/figures/phase1_seeds/seeds.png)

Metrics: [`phase1_b5`](report/phase1_b5/), [`phase1_b7`](report/phase1_b7/),
[`phase1_b9`](report/phase1_b9/), [`phase1_b7_lstm`](report/phase1_b7_lstm/), [`phase1_seeds`](report/phase1_seeds/). Figures:
[`report/figures/`](report/figures/).

## Phase 2 results

**H4 is not supported.** On 2000–2026 data, the trained transformer's regime readout improves
20-day volatility forecasts by no more than the readout of an untrained network does. It tracks the
posterior of a fitted HMM, and its next-token distribution carries volatility information that
neither the HMM nor recent volatility has, but the three-regime readout does not capture it.

**Setup.** Daily log returns of twelve series, the longest from 1926: the US stock market, five US
industry portfolios, gold miners, the 10-year Treasury, gold and the dollar index (*trained*), plus
developed ex-US and emerging markets (*transfer*, never used to train a network). Returns are
tokenized into 7 quantile bins per series. Networks have the Phase 1 architectures and are
pretrained on sequences simulated from HMMs fitted to the trained series, then trained on real
data; five seeds each. Training data end in 1989, 1990–1999 is used for model selection and
2000-01-01 to 2026-10-30 for the test. Forecasts are pooled ridge regressions on standardised log
volatility over the next 20 days. Losses are averaged over seeds, series and five equally weighted
asset groups for each date before testing.

**Protocol.** The analysis was frozen in commit `1133350` before any test-period return was scored,
and the test period was evaluated once. Three parts of the design were changed after seeing
validation-period results and before the freeze: the recent-volatility test and the
untrained-network condition were added, and one probe shared by all series was replaced by one per
series. Reasons are given in [`docs/DESIGN.md`](docs/DESIGN.md).

**Headline tests.** The network's readout is the three-regime belief decoded by a linear probe. A
test passes only if adding it improves on the baseline *and* on the same model built from untrained
networks (one-sided p < 0.05 and a 95% interval above zero for both). Values are reductions in
forecast MSE.

| Transformer readout added to | Gain over baseline | Gain over untrained network | Passed |
|---|---|---|---|
| HMM posterior (H4) | 1.4% [0.8, 1.9] | −0.0% [−2.3, 2.2] | No |
| Recent volatility (trailing 1, 5 and 22 days) | 2.5% [1.2, 3.7] | −1.5% [−3.0, −0.0] | No |

Without the untrained-network condition both tests would have passed. A random network already mixes
recent returns, and an imprecise probe passes some of that on. In the power analysis, on 1980–1999
errors, gains of 2.4% (H4) and 1.7% (recent volatility) are detected in 80% of simulated histories.
The LSTM also fails both tests.

![Forecast gain of each readout over its baseline and over an untrained network](report/figures/phase2/gains.png)

**Secondary tests.** 5 of 24 pass after Holm adjustment, under the same two conditions:

| Transformer readout | Added to | Series | Gain over baseline | Gain over untrained network |
|---|---|---|---|---|
| Variance implied by the next-token distribution | HMM | All trained | 21.7% [18.7, 24.7] | 21.7% [18.7, 24.6] |
| Variance implied by the next-token distribution | Recent volatility | All trained | 5.0% [0.9, 8.2] | 5.0% [1.0, 8.2] |
| Final-layer activations | HMM | All trained | 25.0% [19.9, 29.7] | 18.7% [15.5, 21.8] |
| Regime belief | HMM | Treasury | 5.6% [3.9, 7.2] | 6.4% [3.7, 9.0] |
| Regime belief | HMM | Gold | 2.4% [0.9, 4.0] | 9.3% [4.9, 13.3] |

The HMM posterior is a weak volatility baseline (MSE 0.455, against 0.322 for recent volatility and
for GARCH), so the second row is the most informative. That gain is not uniform: on days when the US
market was between a peak and the following low, adding this readout raised its forecast error
(0.66 to 0.71). The regime belief does not pass against any alternative HMM, GARCH, or on the
transfer series.

**Next-token prediction.** The transformer has a lower next-token loss than every baseline
(difference in 10⁻³ nats/token; all Holm-adjusted p < 0.001): GARCH 8.1, pooled token HMM 7.4, EM
token HMM 14.6, token HMM refitted every January 15.9, token HMM 23.0. Simulated pretraining helps:
training on real data only is worse by 6.2, and pretraining alone by 10.3.

**Regime tracking.** Agreement with the HMM's filtered posterior, which is itself a model estimate
and not ground truth. Means over series and seeds:

| Representation | R², trained series | Beyond-window R² (10 days) | R², transfer series | Beyond-window R² (10 days) |
|---|---|---|---|---|
| Belief from last 10 days (no model) | 0.909 | 0 (by definition) | 0.759 | 0 (by definition) |
| Belief from last 20 days (no model) | 0.991 | n/a | 0.909 | n/a |
| Shuffled-target probe | −0.27 | −15.5 | −0.14 | −5.3 |
| Untrained transformer | 0.28 | −7.9 | 0.15 | −3.8 |
| Trained transformer | 0.945 | 0.26 | 0.743 | −0.55 |
| Untrained LSTM | 0.83 | −0.99 | 0.63 | −0.82 |
| Trained LSTM | 0.965 | 0.52 | 0.894 | 0.42 |

Tracking varies by market. The transformer recovers more than a 10-day window does for US equities,
gold, the dollar and developed markets, but less for gold miners, the Treasury and emerging
markets. Averaged over either group of series, no network matches a
20-day window.

![Regime tracking by market: R² and beyond-window R²](report/figures/phase2/tracking.png)

**Declines and recoveries** (descriptive). US market falls of at least 20% from a previous high.
The signal is on when the transformer's crisis belief exceeds 0.5, and calm is the first day that
starts 20 consecutive days below 0.5. Delays are in trading days.

| Peak | Low | Fall | First on, after peak | Share of decline on | Calm, after low | Old high regained, after low |
|---|---|---|---|---|---|---|
| 2000-03-24 | 2002-10-09 | 49% | 3 | 31% | 52 | 1,017 |
| 2007-10-09 | 2009-03-09 | 55% | 33 | 42% | 63 | 750 |
| 2018-09-20 | 2018-12-24 | 20% | 28 | 11% | 11 | 81 |
| 2020-02-19 | 2020-03-23 | 34% | 9 | 65% | 91 | 94 |
| 2021-11-08 | 2022-10-14 | 26% | 19 | 54% | 28 | 296 |

The signal first appears before the low in every case, but it switches on and off during long
declines. It is on for 3.8% of days outside these episodes (HMM: 4.7%). The HMM's timing is nearly
the same, as expected of a probe fitted to it, so there is no evidence of earlier warning. Regimes
are ordered by volatility: calm means lower volatility, not higher prices. The share of each decline
was computed after the test evaluation and is exploratory.

![Crisis-regime belief of the transformer and the HMM through each US decline](report/figures/phase2/declines.png)

**Interactive page.** [kc3.github.io/regime-lens](https://kc3.github.io/regime-lens/) animates the daily beliefs of the
transformer, the HMM and an untrained network for the US market on the probability simplex, by
decline or over the whole test period. The source is in [`web/`](web/): a static page without
dependencies that also opens directly from a local copy of the repository.

Metrics: [`report/phase2/`](report/phase2/) (test, validation and power), with data hashes, coverage
and fitted HMMs in [`report/phase2_baselines/`](report/phase2_baselines/). Prices and returns are
not redistributed.

## Future work

Options suggested by the Phase 2 results, including networks that learn their own regimes, are in
[`docs/DESIGN.md`](docs/DESIGN.md) §9.

## Method

- **Ground truth.** Belief states come from the exact forward filter of the generating HMM.
  Tests check the filter against brute-force summation over hidden-state paths.
- **Optimality.** In Phase 0, optimal loss and KL to the Bayes-optimal predictor are computed by
  enumerating every input sequence. In Phase 1 they are Monte Carlo estimates: contexts are sampled,
  and the KL over the next token is computed in closed form given each context. Confidence intervals
  use one value per sequence, because positions within a sequence are correlated. Validation loss is reported as a paired gap: model loss
  minus Bayes-filter loss on the same sequences.
- **Probes.** Standardised ridge regression from each layer's residual stream, and from all
  layers concatenated, to the belief vector. The regularisation strength is chosen by
  cross-validation. Train and test sets are split by sequence.
- **Controls.** Each probe is reported alongside (a) the same probe on an untrained network of
  identical architecture, (b) a probe fitted to shuffled targets and (c) the belief computed from
  only the last *n* tokens (n = 1, 2, 3 in Phase 0; 1, 2, 5, 10, 20 in Phase 1).
- **Beyond-window R².** 1 − Σ‖η − η̂‖² / Σ‖η − η⁽ⁿ⁾‖², where η is the true belief, η̂ the probe
  output and η⁽ⁿ⁾ the belief from the last *n* tokens. It is scored only at positions with more
  than *n* tokens of context. Phase 1 intervals are bootstrapped over sequences.
- **Steering.** With the probe written as η̂ = W h + b, the activation h is shifted by
  δ · D (η_target − η̂) at one position. D is either the pseudo-inverse W⁺ or the least-squares map
  from beliefs to activations fitted on the probe's training set. The reference distribution is
  P(x | η) = η T⁽ˣ⁾ 𝟙 at η = η̂ + δ (η_target − η̂), projected onto the simplex by clipping and
  renormalising. Each direction is paired with a random direction of equal norm. Simplex-vertex
  targets are reported in the metrics files.

## Repository structure

```
src/regime_lens/
  processes/hmm.py    Edge-emitting HMM: sampling, exact belief filter, sequence enumeration,
                      optimal loss by position, n-token-window beliefs
  processes/mess3.py  Mess3 process
  processes/regime_hmm.py  Gaussian regime-switching returns and the induced token-level HMM
  tokenize.py         Quantile tokenizer
  models/gpt.py       Decoder-only transformer with residual-stream cache and intervention hooks
  models/lstm.py      Stacked LSTM with the same interface
  metrics.py          Monte Carlo optimality metrics and confidence intervals
  train.py            Training loop with paired-gap validation
  probe.py            Probes, controls, beyond-window R², exact KL to Bayes-optimal
  steer.py            Causal steering test
  figures.py          Report figures
  summarize.py        Comparison across Phase 1 runs
  seeds.py            Variation and comparisons across training seeds
  data/               Market data download, parsing, time splits and the guarded test period
  baselines/          Regime HMMs fitted to returns or tokens, and GARCH
  processes/mixture.py  Mixture of token HMMs used for simulated pretraining
  train_market.py     Phase 2 training: simulated, real, and simulated then real
  forecast.py         Volatility targets, ridge forecasts and forecast-comparison tests
  evaluate_market.py  Phase 2 evaluation: headline and secondary tests, probes, event study
  events.py           Market declines, recoveries and crisis-belief timing
  power.py            Detectable gain of the headline tests
  market_figures.py   Phase 2 figures from the committed results
  web.py              Data export for the interactive page
  cli.py              Command-line entry point
configs/              Experiment configurations (YAML)
report/               Committed metrics and figures, one directory per run
tests/                Unit tests and an end-to-end smoke test
web/                  Interactive page: regime beliefs on the simplex, 2000–2026
docs/DESIGN.md        Design document
```

## Usage

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Phase 0 runs on CPU; a GPU is recommended for
Phases 1 and 2.

```bash
uv sync
make test                 # unit tests and end-to-end smoke run (~20 s, CPU)
make reproduce-phase0     # train, probe and regenerate figures (~13 min on 2 CPU cores)
make reproduce-phase0-paper  # paper training setup: 10⁶ SGD steps (~35 min on a laptop GPU; ~4 h on CPU)
make reproduce-phase1     # all four Phase 1 runs, sequentially (~105 min on a laptop GPU)
make summarize-phase1     # rebuild the cross-run comparison from committed metrics
make reproduce-phase1-seeds  # seeds 1–4 of every Phase 1 run; resumable (~7 h on a laptop GPU)
make analyse-phase1-seeds    # rebuild the across-seed analysis from committed metrics
```

Phase 2:

```bash
make phase2-baselines     # download market data and fit the HMMs
make phase2-train         # all variants and seeds, both architectures; resumable
make phase2-power         # detectable gain of the headline tests
make phase2-validate      # score 1990–1999
make phase2-test          # score 2000–2026
make phase2-figures       # rebuild the figures from committed results
make phase2-web           # rebuild the data of the interactive page
```

`make phase2-baselines` downloads from the Kenneth French Data Library, FRED and the Bank of
England. The GLD and VEIEX files come from Yahoo Finance, which refuses scripted downloads; save them
by hand as `data/raw/GLD.json` and `data/raw/VEIEX.json`. Hashes of the files used are in
`report/phase2_baselines/data.json`; providers revise their data, so later downloads may differ.

Single Phase 1 runs: `make reproduce-phase1-{b5,b7,b9,b7-lstm}`.

The CLI exposes each stage separately. Config values can be overridden with `--set`:

```bash
uv run regime-lens train   --config configs/phase0.yaml [--set train.steps=5000]
uv run regime-lens probe   --config configs/phase0.yaml
uv run regime-lens figures --config configs/phase0.yaml --out report/figures/phase0
uv run regime-lens steer   --config configs/phase1_b7.yaml   # Phase 1; requires train and probe
```

Run outputs (checkpoint, metrics, probe predictions) are written to `runs/<experiment>/`, which
is not tracked. Results are deterministic for a fixed seed and hardware.

On native Windows, the PyPI `torch` wheel is CPU-only. For CUDA, run
`uv pip install torch --index-url https://download.pytorch.org/whl/cu126` after `uv sync`.

## Testing

`pytest` covers the belief filter (against brute-force Bayes), sampler statistics, sequence
enumeration, n-token-window beliefs, the tokenizer, causal masking and interventions. Monte Carlo
estimators are checked against exact enumeration on Mess3. End-to-end runs cover Phase 0 and, with
`configs/phase1_smoke.yaml`, the full Phase 1 pipeline for both architectures. Phase 2 tests run the
pipeline on generated returns, check that no tokenizer, fit, feature or readout depends on later days,
and check the forecast tests on planted signals and noise. CI runs `ruff` and the full test suite on every push and pull request.

## References

- Shai et al., *Transformers Represent Belief State Geometry in their Residual Stream*, NeurIPS 2024. [arXiv:2405.15943](https://arxiv.org/abs/2405.15943)
- Piotrowski et al., *Constrained Belief Updates Explain Geometric Structures in Transformer Representations*, ICML 2025. [arXiv:2502.01954](https://arxiv.org/abs/2502.01954)
- Levinson, *Finding Belief Geometries with Sparse Autoencoders*, 2026. [arXiv:2604.02685](https://arxiv.org/abs/2604.02685)
- Marzen & Crutchfield, *Nearly Maximally Predictive Features and Their Dimensions*, Physical Review E, 2017.

The full reading list is in [`docs/DESIGN.md`](docs/DESIGN.md).

## License

MIT
