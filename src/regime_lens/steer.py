"""Causal test (H3): move the belief inside the residual stream and check the prediction follows.

At one position t of each held-out sequence, the activation h at one layer is shifted by

    delta * D (eta_target - eta_hat),    eta_hat = W h + b  (the probe's reading)

and the model's next-token distribution is compared with the one the belief equations predict,
P(x | eta(delta)) = eta(delta) T[x] 1 with eta(delta) = eta_hat + delta (eta_target - eta_hat).

Two choices of D are tested. ``pinv`` is the pseudo-inverse of the probe, the smallest shift that
makes the probe read the target. ``encoder`` is the least-squares map from beliefs to activations.
Each is paired with a random direction of the same norm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from regime_lens.config import build_process, load_config
from regime_lens.metrics import kl_divergence, mean_ci, ratio_ci
from regime_lens.train import load_model
from regime_lens.utils import get_device, set_seed


def add_at(positions: torch.Tensor, shift: torch.Tensor):
    """Intervention adding ``shift[i]`` to sequence i at ``positions[i]`` only."""

    def hook(h: torch.Tensor) -> torch.Tensor:
        h = h.clone()
        h[torch.arange(len(h), device=h.device), positions] += shift.to(h.dtype)
        return h

    return hook


@torch.no_grad()
def run_at(
    model,
    tokens: np.ndarray,
    positions: np.ndarray,
    layer: str | None = None,
    shift: np.ndarray | None = None,
    batch_size: int = 512,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Next-token probabilities (n, V) and activations {layer: (n, d)} at ``positions``."""
    device = next(model.parameters()).device
    probs, acts = [], {}
    for i in range(0, len(tokens), batch_size):
        sl = slice(i, i + batch_size)
        pos = torch.from_numpy(positions[sl]).to(device)
        hooks = None
        if layer is not None:
            hooks = {layer: add_at(pos, torch.from_numpy(shift[sl]).to(device))}
        logits, resid = model(
            torch.from_numpy(tokens[sl]).to(device), cache=True, interventions=hooks
        )
        row = torch.arange(len(pos), device=device)
        probs.append(torch.softmax(logits[row, pos].double(), -1).cpu().numpy())
        for k, v in resid.items():
            acts.setdefault(k, []).append(v[row, pos].double().cpu().numpy())
    return np.concatenate(probs), {k: np.concatenate(v) for k, v in acts.items()}


def to_simplex(eta: np.ndarray) -> np.ndarray:
    eta = np.clip(eta, 0.0, None)
    return eta / eta.sum(-1, keepdims=True)


def steering_curve(model, process, tokens, positions, layer, maps, target, deltas, rng, **kw):
    """Metrics per direction and delta for one layer and one set of target beliefs (n, K)."""
    base, acts = run_at(model, tokens, positions, **kw)
    h = acts[layer]
    W, b, M = (maps[f"{layer}/{k}"] for k in ("W", "b", "M"))
    read = h @ W.T + b
    step = target - read
    shifts = {"pinv": step @ np.linalg.pinv(W, rcond=1e-6).T, "encoder": step @ M.T}
    for name in list(shifts):
        u = rng.normal(size=h.shape)
        u *= np.linalg.norm(shifts[name], axis=1, keepdims=True) / np.linalg.norm(
            u, axis=1, keepdims=True
        )
        shifts[f"random_{name}"] = u
    p0 = process.next_token_probs(to_simplex(read))
    out: dict = {
        "activation_norm": float(np.linalg.norm(h, axis=1).mean()),
        "deltas": list(deltas),
    }
    for name, shift in shifts.items():
        rows = []
        for d in deltas:
            theory = process.next_token_probs(to_simplex(read + d * step))
            steered = (
                base if d == 0 else run_at(model, tokens, positions, layer, d * shift, **kw)[0]
            )
            kl, kl0 = kl_divergence(theory, steered), kl_divergence(theory, base)
            row = {
                "delta": d,
                "kl": mean_ci(kl),
                "kl_unsteered": mean_ci(kl0),
                "relative_kl": ratio_ci(kl, kl0),
            }
            if d != 0:
                # Least-squares slope of the achieved on the predicted probability shift.
                want, got = theory - p0, steered - base
                row["shift_slope"] = ratio_ci((want * got).sum(1), (want**2).sum(1))
            rows.append(row)
        out[name] = {"shift_norm": float(np.linalg.norm(shift, axis=1).mean()), "curve": rows}
    return out


def run_steer(
    config_path: str | Path, run_dir: str | Path | None = None, overrides: dict | None = None
) -> dict:
    cfg = load_config(config_path, overrides)
    run_dir = Path(run_dir or cfg["output_dir"])
    sc, pc = cfg["steer"], cfg["probe"]
    set_seed(cfg["seed"])
    device = get_device()
    process = build_process(cfg["process"])
    model = load_model(run_dir, device).to(device)
    maps = dict(np.load(run_dir / "probe_maps.npz"))
    probes = json.loads((run_dir / "probe_metrics.json").read_text())["probes"]

    L, K, n, min_pos = model.cfg.n_ctx, process.n_states, sc["n_seq"], pc["min_position"]
    rng = np.random.default_rng(40_000)  # fresh sequences: none were used to fit the probes
    tokens, _ = process.sample(n, L, rng)
    positions = rng.integers(min_pos, L, size=n)
    # Reachable targets: beliefs from an independent set of sequences at random positions.
    _, donors = process.sample(n, L, rng)
    targets = {
        "reachable": donors[np.arange(n), rng.integers(min_pos, L, size=n)],
        "vertex": np.eye(K)[rng.integers(K, size=n)],
    }

    order = f"order_{sc['reference_order']}"
    layers = model.layer_names(model.cfg.n_layers)
    best = max(layers, key=lambda k: probes[k]["beyond_window_r2"][order])
    result: dict = {
        "method": "monte_carlo",
        "n_sequences": n,
        "min_position": min_pos,
        "best_layer": best,
        "best_layer_criterion": f"highest beyond-window R2 ({order})",
        "targets": {},
    }
    for tname, target in targets.items():
        result["targets"][tname] = {}
        for layer in layers:
            r = steering_curve(
                model, process, tokens, positions, layer, maps, target, sc["deltas"], rng,
                batch_size=sc.get("batch_size", 512),
            )  # fmt: skip
            result["targets"][tname][layer] = r
            if 1.0 in sc["deltas"]:
                i = sc["deltas"].index(1.0)
                print(
                    f"{tname:>9s} {layer:>7s}  relative KL at delta=1:  "
                    + "  ".join(
                        f"{k}={r[k]['curve'][i]['relative_kl']['value']:.3f}"
                        for k in ("pinv", "random_pinv", "encoder", "random_encoder")
                    )
                )
    print(f"best layer by beyond-window R2: {best}")
    (run_dir / "steer_metrics.json").write_text(json.dumps(result, indent=2))
    return result
