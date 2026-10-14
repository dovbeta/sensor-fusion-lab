"""Reproducible random number streams.

One experiment has one integer seed. Each consumer of randomness (the random
scenario generator now; each simulated sensor later) gets its *own* stream,
derived from that seed and a stable name. Adding a new sensor therefore does
not change the numbers drawn by the scenario generator or by other sensors.

The derivation uses NumPy's ``SeedSequence`` with a ``spawn_key`` computed from
the name via CRC32 (stable across processes and Python versions, unlike the
built-in ``hash``).
"""

from __future__ import annotations

import zlib

import numpy as np

MAX_SEED = 2**32 - 1


def component_rng(seed: int, component: str) -> np.random.Generator:
    """Return an independent, reproducible generator for ``component``."""
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in [0, {MAX_SEED}], got {seed}")
    key = zlib.crc32(component.encode("utf-8"))
    sequence = np.random.SeedSequence(entropy=seed, spawn_key=(key,))
    return np.random.Generator(np.random.PCG64(sequence))
