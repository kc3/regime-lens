# Regime Lens — Design Doc

**Do small transformers learn market-regime beliefs, and can we read them out?**

Status: Phases 0, 1 and 2 complete; H4 not supported. Interactive page published · Dec 2026
Data: synthetic processes and public market data only

---

## 1. Summary

Computational mechanics predicts that a next-token predictor trained on data from a hidden Markov model (HMM) must track the *belief state*, the posterior over hidden states given the history. Recent work shows transformers linearly embed this belief geometry in their residual stream.

Regime Lens tests that claim in three escalating settings:

1. **Reproduce** the Mess3 result (toy HMM, fractal belief geometry).
2. **Transfer** to a synthetic regime-switching return process with exact ground-truth beliefs.
3. **Apply** to real market returns, where there is no ground truth, and compare against a fitted HMM and observable future volatility.

The deliverable is a public repo, a reproducible report, and an interactive page that shows the model's regime belief moving through 2008 and 2020 on a probability simplex.

## 2. Hypotheses

| ID | Hypothesis | Falsified if |
|---|---|---|
| H1 | Mess3: residual stream linearly encodes the belief simplex | Held-out probe R² < 0.9, or no better than random-init control |
| H2 | Synthetic regimes: residual stream linearly encodes the exact 3-regime posterior | Probe beats the 10-token (Markov-order) belief control by < 0.05 R² |
| H3 | The encoding is **causal**, not just decodable | Steering along the belief direction does not shift next-token distribution as the update equations predict |
| H4 | Real data: readout tracks the fitted-HMM posterior and carries information about future realized volatility | Readout adds no predictive power for 20-day forward realized vol beyond the HMM posterior, or no more than an untrained network's readout (a second headline test against recent volatility is in §5, Phase 2) |

H4 is allowed to fail. "The transformer learned nothing the HMM didn't already have" is a valid, publishable result if it's tested rigorously.

## 3. Non-goals

- No trading signals, backtests or alpha claims.
- No large-model work (production-LLM in-context probing is a stretch goal only; see §9).

## 4. Background (the math you need)

**Edge-emitting HMM.** Hidden states S, tokens X, and for each token x a substochastic matrix T⁽ˣ⁾ with T⁽ˣ⁾ᵢⱼ = P(next state j, emit x | state i). Σₓ T⁽ˣ⁾ is row-stochastic.

**Belief update (forward filter).** With belief η as a row vector:

η′ = η T⁽ˣ⁾ / (η T⁽ˣ⁾ 𝟙)

**Mixed-state presentation (MSP).** The set of all reachable η is the belief geometry. For Mess3 it's a fractal inside the 2-simplex. An optimal predictor must distinguish every point in it, because next-token probabilities are linear in η: P(x | η) = η T⁽ˣ⁾ 𝟙.

**Prediction being tested.** There exists an affine map W such that W·h_t ≈ η_t, where h_t is the residual-stream activation at position t (one layer, or several layers concatenated).

**Regime model for returns.** K = 3 regimes (calm, volatile, crisis) with a Markov transition matrix A. Regime k emits returns r ~ N(μₖ, σₖ²). Returns are tokenized into B quantile bins, so each regime gets a discrete emission vector Eₖ,ᵦ = P(bin b | regime k). This defines an *exact* discrete HMM over tokens:

T⁽ᵇ⁾ = A · diag(E[:, b])

> **Key design point:** compute ground-truth beliefs from the *tokenized* sequence, not the continuous returns. The model only ever sees tokens, so that's the optimal belief it could possibly hold.

## 5. Phases

### Phase 0 — Reproduce Mess3

- Implement Mess3 with the paper's (x, α) parameters (check the appendices of Shai et al. 2024 and Piotrowski et al. 2025).
- Model: small GPT. Piotrowski et al. use d_model = 64, d_ff = 256, 1–2 heads; start there with 4 layers.
- Train on next-token cross-entropy until loss is within ~1% of the process entropy rate (computed analytically from the MSP).
- Probe every layer plus a concatenation of all layers. Plot the projected activations next to the ground-truth simplex, coloured by belief (RGB = η).
- **Exit criterion:** the fractal is visibly recovered and held-out R² ≥ 0.9.

### Phase 1 — Synthetic regime switching

- Generator: 3-regime Gaussian HMM, with parameters set by hand at magnitudes typical of HMMs fitted to S&P 500 daily returns (no market data is used in this phase). Sticky transitions (diagonal ≈ 0.97–0.995).
- Tokenizer: B ∈ {5, 7, 9} quantile bins fitted on the training data. Ablate B.
- Context length: 256 tokens. Regimes persist for weeks, so short contexts can't identify them.
- Ground truth: exact token-level forward filter (§4).
- Optimality: enumeration is infeasible at this context length, so optimal loss and KL to the Bayes-optimal predictor are Monte Carlo estimates with 95% confidence intervals over independent sequences (`metrics.method: monte_carlo`). Optimal predictors restricted to the last n tokens give the reference scale.
- **Controls (essential):**
  - *Random-init network*: same architecture, untrained.
  - *Markov-order-n belief*: the posterior computed from only the last n tokens (n = 1, 2, 5, 10, 20). H2 is scored against n = 10; a 20-token window leaves less than 0.05 R² to gain at B = 7 and 9, so it is read through beyond-window R². If the probe fits these as well as the full belief, the model is acting as an n-gram rather than a belief tracker.
  - *Shuffled-target control*: probe trained on permuted beliefs.
- **Architecture ablation:** train an LSTM of matched parameter count at B = 7. Riechers et al. 2025 report the same geometry across RNNs, LSTMs and transformers, so this is a cheap replication.
- **Causal test (H3):** add δ·W⁺(η_target − η_current) to the residual stream at the best layer, then compare the model's next-token distribution with the theoretical η_target T⁽ˣ⁾ 𝟙. Report the KL divergence as a function of δ.
  - One position per sequence is steered, at every layer, with η_current taken as the probe's reading. Targets are beliefs reached by other held-out sequences; simplex vertices are reported separately.
  - A second direction is tested alongside W⁺: the least-squares map from beliefs to activations. W⁺ is the smallest shift that changes the probe's reading, which need not be a direction the network uses. Each direction has a random control of equal norm.
- **Outcome:** H2 is supported at every B. H3 is not supported for the W⁺ direction, which leaves predictions almost unchanged, and is supported for the regression direction at the final layer; at the preceding layer its strength varies between training runs. Decodability along the probe direction is therefore not evidence of causal use. Numbers are in the README.
- **Replication:** five training seeds per configuration, with the between-configuration comparisons fixed before seeds 1–4 were run. H2 and both H3 outcomes hold in every run. The LSTM is closer to Bayes-optimal than the matched transformer; no effect of B is detected.

### Phase 2 — Real market data

**Data:** daily log returns of twelve series (`configs/phase2_data.yaml`).

| Series | Source | From | Role |
|---|---|---|---|
| US stock market; five US industry portfolios | Kenneth French Data Library | 1926 | trained |
| US gold-mining stocks | Kenneth French Data Library | 1963 | trained |
| US 10-year Treasury (par bond repriced at daily yields) | FRED `DGS10` | 1962 | trained |
| Gold, spot | Bank of England `XUDLGPD` to May 2017, then the GLD fund | 1979 | trained |
| US dollar index | FRED `DTWEXM` to 2019, then `DTWEXAFEGS` | 1973 | trained |
| Developed markets excluding the US | Kenneth French Data Library | 1990 | transfer |
| Emerging markets | VEIEX fund | 1994 | transfer |

- *Trained* series are used to train the network. *Transfer* series start too late for that: only
  their bin edges, HMM and scaling are fitted, on data before 2000, and they test whether regime
  tracking carries over to unseen markets.
- Each series has its own tokenizer (B = 7), so a token means "relative move size".
- The six US equity series are highly correlated, so training and the primary test weight the five
  groups (US equities, gold miners, bonds, gold, dollar) equally.
- Raw files are not committed. URLs, SHA-256 hashes and coverage are in
  `report/phase2_baselines/data.json`.

*Deviation from the original design:* about 50 ETFs from 1993 were planned. Long-history series
replace them so that the 2000-02, 2008, 2020 and 2022 episodes are all out of sample.

**Training variants:** simulated data from the fitted token HMMs only (`sim`), real data only
(`real`), and simulated followed by real (`sim_real`, the main model). The first two separate what
the HMM prior contributes from what real data contributes.

**Split by time, never randomly:** train ≤ 1989, validation 1990–1999, test 2000 onwards. The panel
loader removes test days unless they are explicitly requested.

**Baselines:**
- Gaussian HMM (3 states) per series, fitted with `hmmlearn` on the training period. Posteriors are filtered with a separate forward pass, because `hmmlearn` returns smoothed ones, which use future data.
- The same HMM run on *tokenized* returns (a fair comparison with the transformer), and an HMM fitted by EM on the tokens directly.
- GARCH(1,1) for the volatility-forecast comparison.

**Evaluations:**
- Next-token NLL on the test period: transformer vs. token-HMM.
- Probe the transformer's residual stream for the HMM's filtered posterior and report R². Labels are aligned up to permutation (sort regimes by σ). Each series has its own probe, fitted on that series' fitting period (pre-2000 for transfer series), because each series has its own HMM. *Deviation:* one probe shared by all series was tried first and replaced after validation-period results: it could not reproduce ten different posteriors, and its errors carried volatility information into the forecast tests.
- **Headline tests:** predict 20-day forward realized vol with and without the network's readout (the probe's 3-regime belief, main model `sim_real`), on the trained series of the test period.
  1. *H4:* HMM posterior plus readout vs. the HMM posterior alone.
  2. *Recent volatility:* trailing 1-, 5- and 22-day volatility (HAR) plus readout vs. trailing volatility alone.

  Each passes only if both conditions hold:
  - *Improves on the baseline:* the one-sided Clark–West p-value is below 0.05 and the 95% block-bootstrap interval of the out-of-sample R² gain lies above zero.
  - *Improves on an untrained network:* the same baseline plus the readout of untrained networks (same architecture, seeds and probe procedure) has a higher loss, with a one-sided p-value below 0.05 for the daily loss difference (Newey–West) and a 95% interval of the R² gain above zero.

  Results are reported with and without the second condition. H4 is judged by test 1 alone. The network is described as useful for volatility forecasting only if both pass; because both are required, they need no multiplicity correction.

  *Deviation from the original design:* the untrained-network condition was added after validation-period results and before any test-period evaluation. On 1990–1999 untrained transformers passed both tests under the first condition alone, by a wider margin than the trained ones: a random network already mixes recent returns, and an imprecise probe passes that on.

  *Deviation from the original design:* test 2 was added after validation-period results and before any test-period evaluation. On 1990–1999 the HMM posterior forecasts volatility worse than trailing volatility does (standardized MSE 0.55 vs. 0.39), so improving on the HMM alone would be weak evidence. Clark–West replaces Diebold–Mariano because the compared forecasts are nested.
- **Secondary tests** (main model, Holm-adjusted as one family; each needs both conditions above, with the larger of the two p-values as its p-value):
  - against each headline baseline: the variance implied by the network's next-token distribution (R2); ridge on final-layer activations (R3); the probe readout on the transfer series, on the US market alone and on each group alone; the LSTM's probe readout;
  - the probe readout against other baselines: the token HMM fitted by EM, the HMM refitted every January on all earlier data, the HMM on continuous returns, and GARCH.
- **Frozen analysis:** the headline tests, the secondary family, the configs and the code that computes them were fixed before any test-period return was scored. The test period is evaluated once; anything added afterwards is labelled exploratory. Detectable gains (80% power, both conditions) are 2.4% for H4 and 1.7% for the recent-volatility test, assuming errors like those of 1980–1999 (`report/phase2/power_gpt.json`). Validation-period results are in `report/phase2/summary_val.json`; they also guided model selection and the design, so they are not evidence.
- **Result:** neither headline test passes on 2000–2026. The readout improves on both baselines but not on an untrained network's readout (gain over it: −0.0% [−2.3, 2.2] for H4, −1.5% [−3.0, −0.0] for recent volatility). The variance implied by the next-token distribution, a secondary readout, adds 5.0% [0.9, 8.2] to recent volatility. Full results are in the README and `report/phase2/`.
- **Source changes** (descriptive): the headline comparisons for gold and the dollar index are also reported separately before and after their data source changes.
- **Next-token comparisons** form a separate Holm family: two-sided tests of the daily NLL difference between the main model and every other variant, the HMMs (fixed, EM, pooled, refitted yearly) and GARCH.
- **Power:** before the test period is opened, pre-2000 forecast errors are resampled in 250-day blocks to the length of the test period, with a gain of known size planted in them (`power.py`). The smallest gain detected in 80% of histories is reported beside the results; a null result for a smaller gain is inconclusive.
- **Event study** (descriptive, no significance claims; `events.py`). An episode is a fall of at least 20% from a previous high, lasting until that high is regained, with dates computed from each series' own total return. For the main model, the HMMs and untrained networks it reports:
  - *entry:* trading days from the peak until the crisis belief first exceeds 0.5;
  - *calm:* trading days from the trough until it stays below 0.5 for 20 days, beside the date the old high was regained;
  - *false alarms:* share of days outside episodes with a crisis belief above 0.5;
  - volatility-forecast error on decline, recovery and other days.

  Regimes are ordered by volatility, so calm means lower volatility, not higher prices. Episodes are known only with hindsight and are never model inputs. A series that stays below an old high for many years counts as one episode, which hides later falls within it; the US market is therefore the main case. The probe is fitted to the HMM posterior, so similar timing is not independent evidence.

## 6. Probing methodology

- **Activations:** collect `resid_post` at every layer and position via the model's own residual-stream cache (`GPT.forward(..., cache=True)`). *Implementation note: a small plain-PyTorch GPT replaced TransformerLens so every probed activation is explicit and CI stays light.*
- **Memory at long context:** Phase 1 probes are fitted on 64 random positions per training sequence and scored on all positions of the test sequences.
- **Probe:** ridge regression from activations to η (K-dim, simplex-constrained post hoc by clipping and renormalizing). Choose λ by validation.
- **Metrics:** R², RMSE, and mean KL(η_true ‖ η_probe).
- **Positions:** discard the first ~10 positions when reporting headline numbers. Beliefs haven't synchronized yet there, and including them inflates the variance explained by trivial structure. Report the full curve over positions separately.
- **Pitfall to guard against:** a simplex-shaped point cloud is not proof of belief encoding, because features can tile a simplex without the mixture coordinates being predictive (Levinson 2026). The Markov-order control and the causal test (H3) are the defence against this.

## 7. System design

```
regime-lens/
  src/regime_lens/
    processes/      # mess3.py, regime_hmm.py — generators + exact belief filters
    tokenize.py     # quantile binning (per-asset tokenizers in Phase 2)
    models/         # gpt.py (plain PyTorch, residual cache + interventions), lstm.py
    train.py        # YAML config–driven training loop
    probe.py        # activation capture, ridge probes, controls
    metrics.py      # Monte Carlo optimality metrics, confidence intervals
    steer.py        # causal interventions (H3)
    figures.py      # per-run figures
    summarize.py    # comparison across Phase 1 runs
    seeds.py        # variation across training seeds
    baselines/      # hmm.py, garch.py, fit.py
    data/           # market data download, parsing, splits
    train_market.py, evaluate_market.py, forecast.py, power.py, events.py, market_figures.py
                    # Phase 2 training, evaluation, tests, power, event study, figures
  configs/          # phase0.yaml, phase1_*.yaml, phase2_*.yaml
  notebooks/        # analysis + figures only; no logic
  tests/
  report/           # generated figures + REPORT.md
  web/              # static interactive page (simplex animation)
```

**Stack:** Python 3.11+, uv, PyTorch, scikit-learn, hmmlearn, arch (GARCH), numpy/pandas, matplotlib/plotly, YAML configs. Experiment tracking via JSON metrics per run (W&B optional later).

**Compute:** models are tiny (<5M parameters). Phase 0–1 run on a laptop GPU or Colab. Use one spot `g5.xlarge` in a dedicated AWS account only if sweeps are needed, with a hard budget alarm at $25.

**Deployment:** static site on GitHub Pages, with an animation of the belief trajectory on the simplex, a date slider, and toggles for transformer, HMM and untrained network. No backend; all outputs are precomputed. *Implementation note: the page (`web/`) is plain HTML, CSS and JavaScript instead of plotly, so it has no dependencies and opens from disk. `web.py` exports its data and checks them against the committed evaluation. GitHub Pages replaces the S3 and CloudFront hosting planned originally; `.github/workflows/pages.yml` publishes `web/` on changes to it.*

**Tests (CI with GitHub Actions):**
- The belief filter matches a brute-force Bayes computation on short sequences.
- Simulated sequences have empirical token frequencies matching the stationary distribution.
- Tokenizer round-trip and no look-ahead (quantiles fitted on train only).
- Smoke run: 50 training steps plus a probe on a tiny config, finishing in under 2 minutes on CPU.

**Reproducibility:** fixed seeds, pinned `uv.lock`, one `make reproduce-phase{0,1,2}` target per phase, and data snapshot hashes recorded in the report.

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Real data too small or noisy for the transformer to beat the HMM | Expected outcome; the rigour of the comparison is the result. Pooling + sim-to-real gives it a fair chance |
| Regime label switching between HMM fits | Sort regimes by σ; report permutation-invariant metrics |
| Look-ahead leakage (tokenizer, HMM fit, normalization) | Fit everything on train only; a CI test asserts this |
| Probe succeeds trivially (n-gram structure) | Markov-order controls and the causal test are required, not optional |
| Scope creep into LLM-scale probing | Fenced off as a stretch goal (§9) |

## 9. Future work and stretch goals

**Following Phase 2.** The regime readout was fitted to imitate the HMM, so it could at best match it; the network's own next-token distribution carried more volatility information. Options, in no order:

1. **Next-token readout, ensembled.** Use the variance implied by the next-token distribution, averaged over seeds before scoring. Phase 2 averaged losses over seeds; the loss of an averaged forecast is never larger than the average loss.
2. **Train for the forecast target.** Add auxiliary heads for realized volatility over 1, 5 and 20 days, since next-day prediction and 20-day volatility are different objectives.
3. **Richer inputs.** Return magnitudes alongside (or instead of) 7 quantile bins, which merge moderate and extreme moves, and same-day moves of other markets. Phase 2 forecasts were weakest in US declines.
4. **More series and walk-forward training.** Train on more markets and refit over time. The yearly refitted HMM did slightly worse than the fixed one, so the benefit is uncertain.
5. **Learned regimes.** Force the next-token prediction through a small set of learned states, so the network defines its own regimes instead of being probed for the HMM's. This revisits H4 without the imitation ceiling.

Any of these must be developed without the 2000–2026 data, which the Phase 2 test has used. Confirmation needs series not used so far, with the analysis fixed in advance, or data after 2026-10-30. A stronger baseline is also needed: recent volatility and GARCH combined, as well as an untrained network.

**Stretch goals.**

- **LLM in-context version:** prompt an open model (e.g. Gemma or Llama) with tokenized return sequences and probe for the regime posterior, following Balcells et al. 2026 and Dai et al. 2025.
- **Factored processes:** a volatility regime × trend regime product process, to test whether the model learns orthogonal subspaces (Shai et al. 2026).
- **Regime-change ICL:** compare with the theory in Dudley et al. 2026.

## 10. Reading list (2024–2026)

**Core (read in this order)**

1. Shai, Marzen, Teixeira, Gietelink Oldenziel, Riechers — *Transformers Represent Belief State Geometry in their Residual Stream*. NeurIPS 2024. https://arxiv.org/abs/2405.15943
2. Piotrowski, Riechers, Filan, Shai — *Constrained Belief Updates Explain Geometric Structures in Transformer Representations*. ICML 2025. https://arxiv.org/abs/2502.01954
3. Riechers, Elliott, Shai — *Neural Networks Leverage Nominally Quantum and Post-Quantum Representations*. 2025. https://arxiv.org/abs/2507.07432
4. Balcells, Lee, Rastogi, Riechers, Shai, Poncini — *Large Language Models Develop Belief State Geometry In-Context*. NeurIPS 2026. https://arxiv.org/abs/2609.17376

**Extensions**

5. Shai et al. — *Transformers Learn Factored Representations*. 2026. https://arxiv.org/abs/2602.02385
6. Dai, Gao, Sattar, Dean, Sun — *Pre-trained Large Language Models Learn Hidden Markov Models In-context*. NeurIPS 2025. https://arxiv.org/abs/2506.07298
7. Dai, Gao, Sattar, Sun, Dean — *Extracting Algorithms in Pre-trained LLMs: A Case on Hidden Markov Models*. 2026. https://arxiv.org/abs/2607.22646
8. Sarfati, Bigelow, Wurgaft, Merullo, Geiger, Lewis, McGrath, Lubana — *The Shape of Beliefs: Geometry, Dynamics, and Interventions along Representation Manifolds of Language Models' Posteriors*. 2026. https://arxiv.org/abs/2602.02315
9. Bigelow et al. — *Stories in Space: In-Context Learning Trajectories in Conceptual Belief Space*. 2026. https://arxiv.org/abs/2605.12412
10. Levinson — *Finding Belief Geometries with Sparse Autoencoders*. 2026. https://arxiv.org/abs/2604.02685 (cautionary: tiling artifacts vs. real belief encoding)

**Adjacent (ICL, regimes, architecture)**

11. Dudley, Bi, Liu, Oymak — *In-Context Learning Under Regime Change*. ICML 2026. https://arxiv.org/abs/2604.16988
12. Edelman, Edelman, Goel, Malach, Tsilivis — *The Evolution of Statistical Induction Heads: In-Context Learning Markov Chains*. 2024. https://arxiv.org/abs/2402.11004
13. *Distinct Mechanisms Underlying In-Context Learning in Transformers*. 2026. https://arxiv.org/abs/2604.12151
14. Hu et al. — *The Belief State Transformer*. ICLR 2025. https://arxiv.org/abs/2410.23506 (code: https://github.com/microsoft/BST)
15. Ansari et al. — *Chronos: Learning the Language of Time Series*. 2024. https://arxiv.org/abs/2403.07815 (tokenizing real-valued series)

**Blog / talks**

- Simplex progress report (July 2025): https://www.lesswrong.com/posts/fhkurwqhjZopx8DKK/simplex-progress-report-july-2025

**Classical background (pre-2024, for the theory)**

- Shalizi & Crutchfield (2001), *Computational Mechanics: Pattern and Prediction, Structure and Simplicity*
- Marzen & Crutchfield (2017), source of the Mess3 process
- Hamilton (1989), *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle* (Markov-switching models)
