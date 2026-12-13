"""Stacked LSTM with the same interface as ``GPT`` (cache + interventions).

Cached activations are the embedding and each layer's output h_t. An intervention on a layer
changes what the layers above and the readout receive; it does not enter that layer's own
recurrence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from regime_lens.models.gpt import Intervention


@dataclass
class LSTMConfig:
    vocab_size: int = 5
    n_ctx: int = 256  # sequence length used for training and evaluation
    d_model: int = 116
    n_layers: int = 2

    def to_dict(self) -> dict:
        return asdict(self)


class LSTM(nn.Module):
    def __init__(self, cfg: LSTMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            nn.LSTM(cfg.d_model, cfg.d_model, batch_first=True) for _ in range(cfg.n_layers)
        )
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab_size)

    @staticmethod
    def layer_names(n_layers: int) -> list[str]:
        return ["embed"] + [f"lstm{i}" for i in range(n_layers)]

    def forward(
        self,
        tokens: torch.Tensor,
        cache: bool = False,
        interventions: dict[str, Intervention] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        interventions = interventions or {}
        names = self.layer_names(self.cfg.n_layers)
        resid: dict[str, torch.Tensor] = {}
        x = interventions.get(names[0], lambda h: h)(self.tok_emb(tokens))
        if cache:
            resid[names[0]] = x
        for name, layer in zip(names[1:], self.layers, strict=True):
            x, _ = layer(x)
            x = interventions.get(name, lambda h: h)(x)
            if cache:
                resid[name] = x
        return self.unembed(x), resid

    def loss(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits, _ = self(tokens)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
