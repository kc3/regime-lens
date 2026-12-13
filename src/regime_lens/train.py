"""Train a small transformer on next-token prediction over an HMM process."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from regime_lens.config import build_process, load_config
from regime_lens.metrics import mc_optimal_loss, metrics_method
from regime_lens.models import build_model
from regime_lens.utils import get_device, set_seed


def lr_at(step: int, total: int, base: float, warmup: int, schedule: str = "cosine") -> float:
    if schedule == "constant":
        return base
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def batches(process, n: int, n_ctx: int, rng: np.random.Generator, device, chunk: int = 1):
    """Endless (inputs, targets) batches of fresh sequences, sampled ``chunk`` batches at a time."""
    while True:
        tokens = process.sample_tokens(n * chunk, n_ctx + 1, rng)
        for t in torch.from_numpy(tokens).to(device).split(n):
            yield t[:, :-1], t[:, 1:]


def make_optimizer(model: torch.nn.Module, tc: dict) -> torch.optim.Optimizer:
    name = tc.get("optimizer", "adamw")
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    raise ValueError(f"unknown optimizer {name!r}")


def train(config_path: str | Path, overrides: dict | None = None) -> Path:
    cfg = load_config(config_path, overrides)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = get_device()

    process = build_process(cfg["process"])
    model_spec = {"vocab_size": process.n_tokens, **cfg["model"]}
    model = build_model(model_spec).to(device)
    mcfg = model.cfg
    tc = cfg["train"]
    opt = make_optimizer(model, tc)
    # Optional torch.compile. For small models the step is dominated by kernel-launch overhead;
    # "reduce-overhead" also captures CUDA graphs, which removes most of it on a GPU.
    # Only applied on CUDA: on CPU it adds ~30 s of warm-up and no speedup.
    compile_mode = tc.get("compile") if device.type == "cuda" else None
    if compile_mode:
        # Keep Triton's current FP-fusion default explicitly (silences a deprecation warning).
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    step_model = torch.compile(model, mode=compile_mode) if compile_mode else model
    schedule = tc.get("schedule", "cosine")

    if metrics_method(cfg) == "exact":
        optimal = process.optimal_loss_by_position(mcfg.n_ctx + 1)[1:].tolist()
        optimal_mean, optimal_mc = float(np.mean(optimal)), None
    else:
        optimal_mc = mc_optimal_loss(
            process, mcfg.n_ctx, cfg["metrics"]["n_seq"], np.random.default_rng(20_000)
        )
        optimal, optimal_mean = optimal_mc["by_position"], optimal_mc["mean"]
    # Validation set with exact beliefs, so we can score the Bayes-optimal predictor on the
    # *same* sequences. The paired gap (model - Bayes) removes sampling noise from the
    # comparison; an unpaired comparison against the population optimum can even go negative.
    val_tokens, val_beliefs = process.sample(
        tc["val_size"], mcfg.n_ctx + 1, np.random.default_rng(10_000)
    )
    val_t = torch.from_numpy(val_tokens).to(device)
    val_x, val_y = val_t[:, :-1], val_t[:, 1:]
    bayes_p = process.next_token_probs(val_beliefs[:, :-1])  # (n, L, V)
    bayes_val = float(-np.log(np.take_along_axis(bayes_p, val_tokens[:, 1:, None], -1)).mean())

    history = []
    t0 = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} params={n_params:,} optimal_loss={optimal_mean:.4f} nats")
    data = batches(
        process, tc["batch_size"], mcfg.n_ctx, rng, device, chunk=tc.get("sample_chunk", 1)
    )
    for step in range(tc["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc["steps"], tc["lr"], tc.get("warmup", 0), schedule)
        x, y = next(data)
        logits, _ = step_model(x)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if tc.get("grad_clip", 1.0):
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.0))
        opt.step()

        if step % tc["eval_every"] == 0 or step == tc["steps"] - 1:
            model.eval()
            with torch.no_grad():
                val = model.loss(val_x, val_y).item()
            model.train()
            history.append(
                {
                    "step": step,
                    "train_loss": loss.item(),
                    "val_loss": val,
                    "paired_gap": val - bayes_val,
                }
            )
            print(
                f"step {step:6d}  train {loss.item():.4f}  val {val:.4f}  "
                f"gap vs Bayes on same seqs {val - bayes_val:+.5f}  ({time.time() - t0:.0f}s, "
                f"{(time.time() - t0) / (step + 1) * 1000:.1f} ms/step)"
            )

    model.eval()
    with torch.no_grad():
        logits, _ = model(val_x)
        per_pos = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), val_y, reduction="none"
        ).mean(0)
    arch = cfg["model"].get("arch", "gpt")
    torch.save(
        {"state_dict": model.state_dict(), "model_cfg": {"arch": arch, **mcfg.to_dict()}},
        out / "model.pt",
    )
    metrics = {
        "optimal_loss": optimal_mean,
        "optimal_loss_by_position": optimal,
        "final_val_loss": history[-1]["val_loss"],
        "bayes_val_loss": bayes_val,
        "final_paired_gap": history[-1]["paired_gap"],
        "val_loss_by_position": per_pos.cpu().tolist(),
        "n_params": n_params,
        "train_seconds": time.time() - t0,
        "history": history,
    }
    if optimal_mc:
        metrics["optimal_loss_mc"] = optimal_mc
    tokenizer = getattr(process, "tokenizer", None)
    if tokenizer is not None:
        metrics["tokenizer_edges"] = tokenizer.edges.tolist()
        metrics["emission_matrix"] = process.E.tolist()
    (out / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"saved to {out}  paired gap to Bayes-optimal: {metrics['final_paired_gap']:+.5f} nats")
    return out


def load_model(run_dir: str | Path, device=None) -> torch.nn.Module:
    ckpt = torch.load(Path(run_dir) / "model.pt", map_location=device or "cpu")
    model = build_model(ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()
