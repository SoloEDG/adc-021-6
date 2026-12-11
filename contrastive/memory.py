"""Explicit-history candidate memory for distributed two-tower contrastive training.

The memory bank is authoritative for effective step order.  A memory step is
only created after a complete successful online update and its fixed vectors are
the normalized outputs of the reference tower at entry time.  The bank retains
the most recent ``capacity`` successfully entered logical training steps.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Iterable, Optional, Sequence

import numpy as np

MEMORY_CAPACITY = 4


def params_fingerprint(params: dict) -> str:
    """Stable fingerprint for float64 parameter dictionaries."""
    digest = hashlib.sha256()
    for name in sorted(params):
        array = np.asarray(params[name], dtype=np.float64)
        digest.update(name.encode("utf-8"))
        digest.update(repr(array.shape).encode("utf-8"))
        digest.update(array.dtype.str.encode("utf-8"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def mix_reference(old_reference: dict, new_online: dict, retention: float) -> dict:
    """Mix old reference parameters with the newly committed online parameters.

    ``retention`` is the coefficient applied to the old reference tower.  Thus
    ``rho=1`` freezes the reference and ``rho=0`` copies the new online tower.
    """
    if not isinstance(retention, (int, float, np.floating)) or not np.isfinite(float(retention)):
        raise ValueError("reference retention must be a finite number")
    retention = float(retention)
    if not 0.0 <= retention <= 1.0:
        raise ValueError("reference retention must lie in [0, 1]")
    if set(old_reference) != set(new_online):
        raise ValueError("reference/online parameter keys differ")
    mixed = {}
    for name in old_reference:
        old = np.asarray(old_reference[name], dtype=np.float64)
        new = np.asarray(new_online[name], dtype=np.float64)
        if old.shape != new.shape:
            raise ValueError(f"reference/online shape mismatch for {name}")
        mixed[name] = retention * old + (1.0 - retention) * new
        if not np.isfinite(mixed[name]).all():
            raise ValueError("nonfinite mixed reference parameters")
    return mixed


@dataclass(frozen=True, eq=False)
class MemoryRecord:
    """One immutable historical occurrence and its fixed reference vectors."""

    step: int
    occurrence: str
    left_id: str
    right_id: str
    left_vector: np.ndarray
    right_vector: np.ndarray

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(str(self.step).encode())
        for value in (self.occurrence, self.left_id, self.right_id):
            h.update(value.encode("utf-8"))
            h.update(b"\0")
        h.update(np.asarray(self.left_vector, dtype=np.float64).tobytes(order="C"))
        h.update(np.asarray(self.right_vector, dtype=np.float64).tobytes(order="C"))
        return h.hexdigest()


@dataclass(frozen=True, eq=False)
class MemoryStep:
    """All 256 (or batch-sized) candidates entered at one successful step."""

    step: int
    ref_version: int
    ref_fingerprint: str
    records: tuple[MemoryRecord, ...]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(f"step={self.step};ref_version={self.ref_version};ref={self.ref_fingerprint};n={len(self.records)}".encode())
        for record in self.records:
            h.update(record.fingerprint().encode())
        return h.hexdigest()

    def left_arrays(self) -> np.ndarray:
        if not self.records:
            raise ValueError("memory step has no records")
        return np.stack([np.asarray(r.left_vector, dtype=np.float64) for r in self.records], axis=0)

    def right_arrays(self) -> np.ndarray:
        if not self.records:
            raise ValueError("memory step has no records")
        return np.stack([np.asarray(r.right_vector, dtype=np.float64) for r in self.records], axis=0)


@dataclass(frozen=True)
class VisibleMemory:
    """Side-specific candidate arrays in the only legal effective order."""

    steps: tuple[int, ...]
    record_steps: np.ndarray
    occurrences: tuple[str, ...]
    left_ids: tuple[str, ...]
    right_ids: tuple[str, ...]
    left: np.ndarray
    right: np.ndarray

    def __len__(self) -> int:
        return len(self.occurrences)

    def candidate_id(self, side: str, index: int) -> str:
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        return f"memory:{side}:step{self.record_steps[index]:03d}:{self.occurrences[index]}"


class MemoryBank:
    """Ordered, bounded, idempotent memory of successfully entered steps."""

    def __init__(self, capacity: int = MEMORY_CAPACITY):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("memory capacity must be a positive integer")
        self.capacity = capacity
        self._steps: dict[int, MemoryStep] = {}
        self._order: list[int] = []

    @property
    def order(self) -> tuple[int, ...]:
        return tuple(self._order)

    @property
    def confirmed_through(self) -> int:
        return self._order[-1] if self._order else 0

    def __len__(self) -> int:
        return sum(len(step.records) for step in self._steps.values())

    def values(self) -> tuple[MemoryStep, ...]:
        return tuple(self._steps[s] for s in self._order)

    def get(self, step: int) -> MemoryStep:
        return self._steps[step]

    def add(self, step: int, entry: MemoryStep) -> tuple[MemoryStep, bool]:
        """Confirm ``step``.

        A retry of an already confirmed logical step returns the stored entry
        and ``False``; it never appends a second copy.  A conflicting payload
        for the same step is rejected.
        """
        if not isinstance(step, int) or step < 1:
            raise ValueError("memory step must be a positive integer")
        if not isinstance(entry, MemoryStep) or entry.step != step:
            raise ValueError("memory entry/step mismatch")
        existing = self._steps.get(step)
        if existing is not None:
            if existing.fingerprint() != entry.fingerprint():
                raise ValueError(f"conflicting retry for memory step {step}")
            return existing, False
        if self._order and step != self._order[-1] + 1:
            raise ValueError(
                f"memory steps must enter contiguously: last={self._order[-1]}, requested={step}"
            )
        self._steps[step] = entry
        self._order.append(step)
        while len(self._order) > self.capacity:
            evicted = self._order.pop(0)
            del self._steps[evicted]
        return entry, True

    def visible(self, embedding_dim: Optional[int] = None) -> VisibleMemory:
        if not self._order:
            dim = embedding_dim if embedding_dim is not None else 0
            empty = np.empty((0, dim), dtype=np.float64)
            return VisibleMemory((), np.zeros(0, dtype=np.int64), (), (), (), empty, empty.copy())
        records = [record for step in self._order for record in self._steps[step].records]
        left = np.stack([r.left_vector for r in records], axis=0).astype(np.float64, copy=False)
        right = np.stack([r.right_vector for r in records], axis=0).astype(np.float64, copy=False)
        return VisibleMemory(
            steps=tuple(self._order),
            record_steps=np.asarray([r.step for r in records], dtype=np.int64),
            occurrences=tuple(r.occurrence for r in records),
            left_ids=tuple(r.left_id for r in records),
            right_ids=tuple(r.right_id for r in records),
            left=left,
            right=right,
        )


def build_entry(
    step: int,
    pairs: Sequence,
    reference_left: np.ndarray,
    reference_right: np.ndarray,
    reference_params: dict,
    reference_version: int,
) -> MemoryStep:
    """Build the immutable entry from reference vectors produced at entry."""
    left = np.asarray(reference_left, dtype=np.float64)
    right = np.asarray(reference_right, dtype=np.float64)
    if len(pairs) == 0 or left.ndim != 2 or right.ndim != 2:
        raise ValueError("nonempty reference entry arrays required")
    if left.shape[0] != len(pairs) or right.shape[0] != len(pairs):
        raise ValueError("reference vector row count does not match pairs")
    if left.shape[1] != right.shape[1] or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("invalid fixed reference vectors")
    if not isinstance(reference_version, int) or reference_version < 0:
        raise ValueError("invalid reference version")
    records = tuple(
        MemoryRecord(
            step=step,
            occurrence=p.occurrence,
            left_id=p.left_id,
            right_id=p.right_id,
            left_vector=left[i].copy(),
            right_vector=right[i].copy(),
        )
        for i, p in enumerate(pairs)
    )
    return MemoryStep(
        step=step,
        ref_version=reference_version,
        ref_fingerprint=params_fingerprint(reference_params),
        records=records,
    )


def exclusion_manifest(pairs: Sequence, visible: VisibleMemory) -> list[dict]:
    """List exactly which historical candidates are hidden from each anchor."""
    manifest = []
    for i, pair in enumerate(pairs):
        right_hits = [
            j for j, entity_id in enumerate(visible.right_ids) if entity_id == pair.right_id
        ]
        left_hits = [
            j for j, entity_id in enumerate(visible.left_ids) if entity_id == pair.left_id
        ]
        manifest.append(
            {
                "anchor_index": i,
                "occurrence": pair.occurrence,
                "anchor_left_id": pair.left_id,
                "anchor_right_id": pair.right_id,
                "exclude_memory_right_candidates": [
                    visible.candidate_id("right", j) for j in right_hits
                ],
                "exclude_memory_left_candidates": [
                    visible.candidate_id("left", j) for j in left_hits
                ],
                "excluded_right_count": len(right_hits),
                "excluded_left_count": len(left_hits),
            }
        )
    return manifest


def candidate_manifest(step: int, pairs: Sequence, visible: VisibleMemory) -> dict:
    """Return the complete side-specific candidate identities for one step."""
    return {
        "training_step": step,
        "current_right_candidates": [
            {
                "index": i,
                "candidate_id": f"current:right:step{step:03d}:{p.occurrence}",
                "source": "current_batch",
                "source_step": step,
                "occurrence": p.occurrence,
                "entity_id": p.right_id,
            }
            for i, p in enumerate(pairs)
        ],
        "current_left_candidates": [
            {
                "index": i,
                "candidate_id": f"current:left:step{step:03d}:{p.occurrence}",
                "source": "current_batch",
                "source_step": step,
                "occurrence": p.occurrence,
                "entity_id": p.left_id,
            }
            for i, p in enumerate(pairs)
        ],
        "memory_right_candidates": [
            {
                "index": j,
                "candidate_id": visible.candidate_id("right", j),
                "source": "memory",
                "source_step": int(visible.record_steps[j]),
                "occurrence": visible.occurrences[j],
                "entity_id": visible.right_ids[j],
            }
            for j in range(len(visible))
        ],
        "memory_left_candidates": [
            {
                "index": j,
                "candidate_id": visible.candidate_id("left", j),
                "source": "memory",
                "source_step": int(visible.record_steps[j]),
                "occurrence": visible.occurrences[j],
                "entity_id": visible.left_ids[j],
            }
            for j in range(len(visible))
        ],
    }


def memory_identity_report(bank: MemoryBank) -> dict:
    return {
        "capacity": bank.capacity,
        "effective_order": list(bank.order),
        "confirmed_through": bank.confirmed_through,
        "steps": [
            {
                "step": step.step,
                "ref_version": step.ref_version,
                "ref_fingerprint": step.ref_fingerprint,
                "fingerprint": step.fingerprint(),
                "record_count": len(step.records),
                "occurrences": [r.occurrence for r in step.records],
                "left_ids": [r.left_id for r in step.records],
                "right_ids": [r.right_id for r in step.records],
            }
            for step in bank.values()
        ],
    }
