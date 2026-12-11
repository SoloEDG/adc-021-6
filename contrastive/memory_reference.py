"""Single-process semantic reference with a complete historical archive.

The reference implements exactly the same memory order, exclusion masks,
online-only backward pass and reference EMA as the distributed engine.  Unlike
the production bounded bank, its archive retains every step's raw vectors,
every reference parameter version and every entered candidate vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .memory import (
    MemoryBank,
    MemoryStep,
    VisibleMemory,
    build_entry,
    candidate_manifest,
    exclusion_manifest,
    mix_reference,
)
from .memory_objective import memory_anchor_loss
from .state import State, commit
from .towers import encode, pullback


@dataclass
class ReferenceStep:
    step: int
    state: State
    reference_params_after: dict
    reference_params_at_entry: dict
    entry: MemoryStep
    visible: VisibleMemory
    loss: float
    gradients: dict
    scale_gradient: float
    exclusions: list[dict]
    candidates: dict


@dataclass
class FullReferenceArchive:
    raw_left: list[np.ndarray] = field(default_factory=list)
    raw_right: list[np.ndarray] = field(default_factory=list)
    reference_versions: dict[int, dict] = field(default_factory=dict)
    entries: list[MemoryStep] = field(default_factory=list)


@dataclass
class ReferenceRun:
    trajectory: list[ReferenceStep]
    archive: FullReferenceArchive
    final_state: State
    final_reference_params: dict
    bank: MemoryBank
    retention: float
    capacity: int


def run_reference_memory(
    batches: Sequence[Sequence],
    *,
    seed: int = 125,
    hidden: int = 32,
    embedding: int = 16,
    retention: float = 0.9,
    capacity: int = 4,
) -> ReferenceRun:
    if not batches:
        raise ValueError("reference requires at least one step")
    first = batches[0][0]
    left_dim = len(first.left)
    right_dim = len(first.right)
    state = State.fresh(left_dim, right_dim, hidden, embedding, seed=seed)
    reference_params = {k: v.copy() for k, v in state.params.items()}
    bank = MemoryBank(capacity=capacity)
    archive = FullReferenceArchive()
    archive.reference_versions[0] = {k: v.copy() for k, v in reference_params.items()}
    trajectory: list[ReferenceStep] = []

    for step_number, batch in enumerate(batches, start=1):
        pairs = list(batch)
        n = len(pairs)
        if n < 1:
            raise ValueError("reference batches must be nonempty")
        left_x = np.asarray([p.left for p in pairs], dtype=np.float64).reshape(n, left_dim)
        right_x = np.asarray([p.right for p in pairs], dtype=np.float64).reshape(n, right_dim)

        visible = bank.visible(embedding_dim=embedding)

        online_left, left_cache = encode(left_x, state.params, "left")
        online_right, right_cache = encode(right_x, state.params, "right")
        entry_left, _ = encode(left_x, reference_params, "left")
        entry_right, _ = encode(right_x, reference_params, "right")

        loss, grad_left, grad_right, scale_gradient = memory_anchor_loss(
            online_left,
            online_right,
            np.arange(n, dtype=np.int64),
            state.log_scale,
            memory_left=visible.left,
            memory_right=visible.right,
            anchor_left_ids=[p.left_id for p in pairs],
            anchor_right_ids=[p.right_id for p in pairs],
            memory_left_ids=visible.left_ids,
            memory_right_ids=visible.right_ids,
        )

        gradients = pullback(grad_left, left_cache, state.params, "left")
        gradients.update(pullback(grad_right, right_cache, state.params, "right"))
        updated = commit(state, gradients, scale_gradient)

        reference_at_entry = {k: v.copy() for k, v in reference_params.items()}
        new_reference = mix_reference(reference_params, updated.params, retention)
        entry = build_entry(
            step_number,
            pairs,
            entry_left,
            entry_right,
            reference_at_entry,
            state.step,
        )
        bank.add(step_number, entry)

        archive.raw_left.append(left_x.copy())
        archive.raw_right.append(right_x.copy())
        archive.reference_versions[step_number] = {
            k: v.copy() for k, v in new_reference.items()
        }
        archive.entries.append(entry)

        trajectory.append(
            ReferenceStep(
                step=step_number,
                state=updated,
                reference_params_after=new_reference,
                reference_params_at_entry=reference_at_entry,
                entry=entry,
                visible=visible,
                loss=float(loss),
                gradients=gradients,
                scale_gradient=float(scale_gradient),
                exclusions=exclusion_manifest(pairs, visible),
                candidates=candidate_manifest(step_number, pairs, visible),
            )
        )

        state = updated
        reference_params = new_reference

    return ReferenceRun(
        trajectory=trajectory,
        archive=archive,
        final_state=state,
        final_reference_params=reference_params,
        bank=bank,
        retention=retention,
        capacity=capacity,
    )
