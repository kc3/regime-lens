"""YAML config loading with dotted-key overrides."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from regime_lens.processes.hmm import HMMProcess
from regime_lens.processes.mess3 import mess3
from regime_lens.processes.regime_hmm import regime_hmm


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    cfg = copy.deepcopy(cfg)
    for key, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    return cfg


def build_process(spec: dict) -> HMMProcess:
    spec = dict(spec)
    name = spec.pop("name")
    if name == "mess3":
        return mess3(**spec)
    if name == "regime_hmm":
        return regime_hmm(**spec)
    raise ValueError(f"unknown process {name!r}")
