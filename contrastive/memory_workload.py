"""Deterministic seed-125 eight-step workload with recurring entity identities."""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

import numpy as np

from .pairs import Pair


def seed125_workload(
    steps: int = 8,
    batch_size: int = 256,
    left_dim: int = 8,
    right_dim: int = 6,
    seed: int = 125,
) -> list[list[Pair]]:
    """Create the fixed acceptance workload.

    Occurrence IDs are unique per (step, row).  Entity IDs repeat at the same
    row across steps, so every later anchor has explicit historical candidates
    that must be excluded.  All vectors are drawn from one seeded stream in a
    fixed order.
    """
    if steps < 1 or batch_size < 1 or left_dim < 1 or right_dim < 1:
        raise ValueError("positive workload dimensions required")
    rng = np.random.default_rng(seed)
    left_vectors = rng.normal(size=(steps * batch_size, left_dim))
    right_vectors = rng.normal(size=(steps * batch_size, right_dim))
    batches: list[list[Pair]] = []
    for step in range(steps):
        batch: list[Pair] = []
        for row in range(batch_size):
            index = step * batch_size + row
            batch.append(
                Pair(
                    occurrence=f"seed125-s{step + 1:02d}-o{row:03d}",
                    # Same entity at the same row in every step, but a distinct
                    # occurrence and independently drawn feature vector.
                    left_id=f"seed125-image-{row:03d}",
                    right_id=f"seed125-text-{row:03d}",
                    left=tuple(float(x) for x in left_vectors[index]),
                    right=tuple(float(x) for x in right_vectors[index]),
                )
            )
        batches.append(batch)
    return batches


def workload_fingerprint(batches: Sequence[Sequence[Pair]]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(
        [
            [
                {
                    "occurrence": p.occurrence,
                    "left_id": p.left_id,
                    "right_id": p.right_id,
                    "left": list(p.left),
                    "right": list(p.right),
                }
                for p in batch
            ]
            for batch in batches
        ],
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8"))
    return h.hexdigest()
