"""The Mess3 process (Marzen & Crutchfield, 2017).

A 3-state, 3-token edge-emitting HMM whose mixed-state presentation is a fractal in the
2-simplex. Shai et al. (2024) use x = 0.05, alpha = 0.85.
"""

from __future__ import annotations

import numpy as np

from regime_lens.processes.hmm import HMMProcess


def mess3(x: float = 0.05, alpha: float = 0.85) -> HMMProcess:
    if not (0 < x < 0.5 and 0 < alpha < 1):
        raise ValueError("need 0 < x < 0.5 and 0 < alpha < 1")
    beta = (1.0 - alpha) / 2.0
    y = 1.0 - 2.0 * x
    T = np.empty((3, 3, 3))
    for tok in range(3):
        for i in range(3):
            for j in range(3):
                emit = alpha if tok == j else beta  # token "points at" a target state
                trans = y if i == j else x
                T[tok, i, j] = emit * trans
    return HMMProcess(T=T, name=f"mess3(x={x},alpha={alpha})")
