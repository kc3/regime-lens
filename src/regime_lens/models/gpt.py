"""A small decoder-only transformer with an explicit residual-stream cache.

Kept deliberately plain (no TransformerLens dependency) so every activation we probe is
obvious from the code. ``forward(..., cache=True)`` returns the residual stream after the
embedding and after every block; ``interventions`` lets you add a vector to the residual
stream at a given layer (used for the causal steering test).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIVATIONS = {"gelu": nn.GELU, "relu": nn.ReLU}


@dataclass
class GPTConfig:
    vocab_size: int = 3
    n_ctx: int = 10
    d_model: int = 64
    n_layers: int = 4
    n_heads: int = 1
    d_mlp: int = 256
    d_head: int | None = None  # defaults to d_model // n_heads
    act_fn: str = "gelu"  # "gelu" or "relu"
    layer_norm: bool = True

    def __post_init__(self) -> None:
        if self.d_head is None:
            assert self.d_model % self.n_heads == 0
            self.d_head = self.d_model // self.n_heads
        if self.act_fn not in ACTIVATIONS:
            raise ValueError(f"act_fn must be one of {sorted(ACTIVATIONS)}")

    def to_dict(self) -> dict:
        return asdict(self)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.d_attn = cfg.n_heads * cfg.d_head
        self.qkv = nn.Linear(cfg.d_model, 3 * self.d_attn)
        self.out = nn.Linear(self.d_attn, cfg.d_model)
        mask = torch.tril(torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).split(self.d_attn, dim=-1)
        q, k, v = (t.view(B, L, self.n_heads, self.d_head).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        att = att.masked_fill(~self.mask[:L, :L], float("-inf")).softmax(dim=-1)
        y = (att @ v).transpose(1, 2).reshape(B, L, self.d_attn)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        norm = nn.LayerNorm if cfg.layer_norm else (lambda d: nn.Identity())
        self.ln1, self.ln2 = norm(cfg.d_model), norm(cfg.d_model)
        self.attn = Attention(cfg)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_mlp),
            ACTIVATIONS[cfg.act_fn](),
            nn.Linear(cfg.d_mlp, cfg.d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


Intervention = Callable[[torch.Tensor], torch.Tensor]


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_f = nn.LayerNorm(cfg.d_model) if cfg.layer_norm else nn.Identity()
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab_size)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @staticmethod
    def layer_names(n_layers: int) -> list[str]:
        return ["embed"] + [f"block{i}" for i in range(n_layers)]

    def forward(
        self,
        tokens: torch.Tensor,
        cache: bool = False,
        interventions: dict[str, Intervention] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        interventions = interventions or {}
        names = self.layer_names(self.cfg.n_layers)
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        resid: dict[str, torch.Tensor] = {}
        x = interventions.get(names[0], lambda h: h)(x)
        if cache:
            resid[names[0]] = x
        for name, block in zip(names[1:], self.blocks, strict=True):
            x = block(x)
            x = interventions.get(name, lambda h: h)(x)
            if cache:
                resid[name] = x
        return self.unembed(self.ln_f(x)), resid

    def loss(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits, _ = self(tokens)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
