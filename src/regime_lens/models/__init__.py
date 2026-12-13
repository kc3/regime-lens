"""Sequence models sharing one interface: ``forward(tokens, cache, interventions)``."""

from __future__ import annotations

from regime_lens.models.gpt import GPT, GPTConfig
from regime_lens.models.lstm import LSTM, LSTMConfig

ARCHS = {"gpt": (GPT, GPTConfig), "lstm": (LSTM, LSTMConfig)}


def build_model(spec: dict) -> GPT | LSTM:
    """Build from a config dict; ``arch`` defaults to ``gpt`` (Phase 0 configs and checkpoints)."""
    spec = dict(spec)
    arch = spec.pop("arch", "gpt")
    if arch not in ARCHS:
        raise ValueError(f"unknown model.arch {arch!r}; expected one of {sorted(ARCHS)}")
    model_cls, cfg_cls = ARCHS[arch]
    return model_cls(cfg_cls(**spec))
