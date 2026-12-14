"""Phase 2 training: simulated pretraining, real-data training, and validation-based selection.

Variants (DESIGN.md §5): ``sim`` (simulated sequences only), ``real`` (real windows only) and
``sim_real`` (real windows, starting from the ``sim`` checkpoint of the same seed). Validation is
the 1990-1999 period of the trained series; nothing here can see the test period.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from regime_lens.baselines.fit import load_fitted
from regime_lens.config import load_config
from regime_lens.data.panel import MarketSeries, load_panel, load_spec, trained
from regime_lens.metrics import kl_divergence, mean_ci, model_probs
from regime_lens.models import build_model
from regime_lens.processes.mixture import HMMMixture
from regime_lens.train import load_model, lr_at
from regime_lens.utils import get_device, set_seed


def group_weights(panel: dict[str, MarketSeries]) -> np.ndarray:
    """Equal weight per group, split equally between the series of a group."""
    groups = [s.group for s in panel.values()]
    return np.array([1 / groups.count(g) / len(set(groups)) for g in groups])


def real_batches(panel: dict, n: int, n_ctx: int, rng: np.random.Generator, device):
    """Endless (inputs, targets): random windows that lie inside each series' fitting period."""
    sequences = [s.tokens[s.fit_mask] for s in panel.values()]
    if min(map(len, sequences)) <= n_ctx:
        raise ValueError("a series' fitting period is shorter than one training window")
    weights, offsets = group_weights(panel), np.arange(n_ctx + 1)
    while True:
        which = rng.choice(len(sequences), size=n, p=weights)
        batch = np.empty((n, n_ctx + 1), dtype=np.int64)
        for k in np.unique(which):
            rows = np.flatnonzero(which == k)
            start = rng.integers(0, len(sequences[k]) - n_ctx, size=len(rows))
            batch[rows] = sequences[k][start[:, None] + offsets]
        t = torch.from_numpy(batch).to(device)
        yield t[:, :-1], t[:, 1:]


def rolling_windows(n_days: int, n_ctx: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows covering days 0..n_days-1, and which positions each one contributes.

    Every day is read once, from the window giving it at least ``n_ctx - stride`` days of context
    (or all available history near the start of the series).
    """
    if n_days < n_ctx:
        raise ValueError("series shorter than one window")
    if not 0 < stride < n_ctx:
        raise ValueError("stride must be positive and shorter than the window")
    starts = np.arange(0, n_days - n_ctx + 1, stride)
    if starts[-1] != n_days - n_ctx:
        starts = np.r_[starts, n_days - n_ctx]
    index = starts[:, None] + np.arange(n_ctx)
    keep = np.zeros(index.shape, dtype=bool)
    covered = 0
    for row, start in enumerate(starts):
        keep[row, covered - start :] = True
        covered = start + n_ctx
    return index, keep


def series_probs(model, tokens: np.ndarray, stride: int | None = None) -> np.ndarray:
    """P(token of day t+1 | tokens up to day t) for every day t, (n_days, V).

    The default stride gives every day at least three quarters of the model's context.
    """
    n_ctx = model.cfg.n_ctx
    index, keep = rolling_windows(len(tokens), n_ctx, stride or n_ctx // 4)
    return model_probs(model, tokens[index])[keep]


def validation_nll(model, panel: dict[str, MarketSeries]) -> dict[str, float]:
    """Mean next-token NLL over the days after each series' fitting period."""
    out = {}
    for name, s in panel.items():
        first = int(s.fit_mask.sum())
        # History before the validation period serves as context only.
        tokens = s.tokens[max(0, first - model.cfg.n_ctx) :]
        offset = len(s) - len(tokens)
        p = series_probs(model, tokens)
        target = np.arange(first, len(s))
        out[name] = float(-np.log(p[target - 1 - offset, s.tokens[target]]).mean())
    return out


def _save(model, arch: str, out: Path, metrics: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    # Written last: its presence marks a finished run.
    spec = {"arch": arch, **model.cfg.to_dict()}
    torch.save({"state_dict": model.state_dict(), "model_cfg": spec}, out / "model.pt")


def _step(step_model, opt, x, y, clip: float = 1.0) -> torch.Tensor:
    logits, _ = step_model(x)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(step_model.parameters(), clip)
    opt.step()
    return loss


def pretrain(cfg: dict, mixture: HMMMixture, seed: int, out: Path) -> None:
    """Train on simulated sequences and measure the distance to the exact optimum."""
    tc, device = cfg["pretrain"], get_device()
    set_seed(seed)
    model = build_model({"vocab_size": mixture.n_tokens, **cfg["model"]}).to(device)
    n_ctx = model.cfg.n_ctx
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=0.0)
    compile_mode = tc.get("compile") if device.type == "cuda" else None
    if compile_mode:
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    step_model = torch.compile(model, mode=compile_mode) if compile_mode else model

    rng, t0, step, history = np.random.default_rng(seed), time.time(), 0, []
    chunk = tc["batch_size"] * tc["sample_chunk"]
    while step < tc["steps"]:
        tokens = torch.from_numpy(mixture.sample_tokens(chunk, n_ctx + 1, rng)).to(device)
        for b in tokens.split(tc["batch_size"]):
            if step == tc["steps"]:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, tc["steps"], tc["lr"], tc["warmup"])
            loss = _step(step_model, opt, b[:, :-1], b[:, 1:])
            if step % tc["log_every"] == 0:
                history.append({"step": step, "train_loss": loss.item()})
                rate = (time.time() - t0) / (step + 1) * 1000
                print(f"sim s{seed} step {step:6d} loss {loss.item():.4f} ({rate:.0f} ms/step)")
            step += 1

    model.eval()
    held_out = mixture.sample_tokens(tc["eval_seqs"], n_ctx, np.random.default_rng(30_000))
    p = mixture.optimal_probs(held_out)
    late = slice(cfg["min_position"], None)
    pooled = np.einsum("k,kv->v", mixture.weights, [c.stationary @ c.E for c in mixture.components])
    metrics = {
        "seed": seed,
        "n_params": sum(q.numel() for q in model.parameters()),
        "kl_to_optimal": mean_ci(kl_divergence(p, model_probs(model, held_out))[:, late].mean(1)),
        "kl_no_context": mean_ci(kl_divergence(p, pooled)[:, late].mean(1)),
        "seconds": time.time() - t0,
        "history": history,
    }
    _save(model, cfg["model"]["arch"], out, metrics)
    print(f"sim s{seed}: KL to optimal {metrics['kl_to_optimal']['mean']:.2e} nats/token")


def train_real(
    cfg: dict, panel: dict, seed: int, out: Path, lr: float, weight_decay: float, init: Path | None
) -> float:
    """Train on real windows, keeping the weights with the lowest validation NLL."""
    tc, device = cfg["finetune"], get_device()
    set_seed(seed)
    if init is None:
        n_bins = next(iter(panel.values())).n_bins
        model = build_model({"vocab_size": n_bins, **cfg["model"]}).to(device)
    else:
        model = load_model(init, device).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    data = real_batches(
        panel, tc["batch_size"], model.cfg.n_ctx, np.random.default_rng(seed + 77), device
    )
    weights = group_weights(panel)
    best, best_step, best_state, history, t0 = np.inf, 0, None, [], time.time()
    for step in range(tc["steps"] + 1):
        if step % tc["eval_every"] == 0:
            model.eval()
            by_series = validation_nll(model, panel)
            model.train()
            score = float(weights @ np.array(list(by_series.values())))
            history.append({"step": step, "val_nll": score})
            if score < best:
                best, best_step, best_series = score, step, by_series
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif step - best_step >= tc["patience"]:
                break
        if step == tc["steps"]:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc["steps"], lr, tc["warmup"])
        loss = _step(model, opt, *next(data))
        if step % tc["eval_every"] == 0:
            history[-1]["train_loss"] = loss.item()
    model.load_state_dict(best_state)
    metrics = {
        "seed": seed,
        "lr": lr,
        "weight_decay": weight_decay,
        "init": str(init) if init else None,
        "best_step": best_step,
        "val_nll": best,
        "val_nll_by_series": best_series,
        "seconds": time.time() - t0,
        "history": history,
    }
    _save(model.eval(), cfg["model"]["arch"], out, metrics)
    print(f"{out.name}: val NLL {best:.4f} at step {best_step} (stopped at {step})")
    return best


def run_market_training(config: str | Path, overrides: dict | None = None) -> Path:
    """All variants and seeds of one architecture. Finished runs are skipped, so it can resume."""
    cfg = load_config(config, overrides)
    spec = load_spec(cfg["data"]) if isinstance(cfg["data"], str) else cfg["data"]
    root = Path(cfg["output_dir"])
    panel = load_panel(spec)  # no test days
    fitted = load_fitted(cfg["baselines"], panel)
    train_panel = trained(panel)
    mixture = HMMMixture([fitted[n].token for n in train_panel], group_weights(train_panel))

    def done(path: Path) -> bool:
        return (path / "model.pt").exists()

    for seed in cfg["seeds"]:
        if not done(root / f"sim_s{seed}"):
            pretrain(cfg, mixture, seed, root / f"sim_s{seed}")

    def init_for(variant: str, seed: int) -> Path | None:
        return root / f"sim_s{seed}" if variant == "sim_real" else None

    grid = list(itertools.product(cfg["finetune"]["lr"], cfg["finetune"]["weight_decay"]))
    first, chosen = cfg["seeds"][0], {}
    for variant in ("real", "sim_real"):
        scores = {}
        for lr, wd in grid:
            out = root / "tune" / f"{variant}_lr{lr:g}_wd{wd:g}"
            if not done(out):
                train_real(cfg, train_panel, first, out, lr, wd, init_for(variant, first))
            scores[lr, wd] = json.loads((out / "train_metrics.json").read_text())["val_nll"]
        lr, wd = min(scores, key=scores.get)
        chosen[variant] = {
            "lr": lr,
            "weight_decay": wd,
            "grid": [{"lr": a, "weight_decay": b, "val_nll": v} for (a, b), v in scores.items()],
        }
        for seed in cfg["seeds"]:
            out = root / f"{variant}_s{seed}"
            if not done(out):
                train_real(cfg, train_panel, seed, out, lr, wd, init_for(variant, seed))
    (root / "selection.json").write_text(json.dumps(chosen, indent=2))
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    return root
