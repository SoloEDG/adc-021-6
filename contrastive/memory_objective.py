"""Memory-augmented occurrence-diagonal symmetric contrastive objective.

The current batch supplies both anchors and online candidates.  Fixed memory
vectors are additional candidates.  For each anchor, memory candidates carrying
the same opposite-side entity identity as the anchor's current positive partner
are masked out.  Memory vectors are constants: no derivative is returned for
them and the online towers are the only parameters receiving gradients.

The loss normalization remains over the N current occurrences in each
direction (the same public denominator as the batch-only objective).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .objective import anchor_loss


def _softmax_gradients(
    anchor: np.ndarray,
    candidate: np.ndarray,
    positive_columns: np.ndarray,
    excluded: np.ndarray,
    scale: float,
    normalization: int,
):
    """Compute one direction's CE and feature derivatives.

    Returns loss contribution (already divided by ``2*N`` at caller level via
    normalization), gradient wrt anchors, gradient wrt all candidates, and
    log-scale gradient contribution.
    """
    k = anchor.shape[0]
    c = candidate.shape[0]
    if excluded.shape != (k, c):
        raise ValueError("exclusion mask shape mismatch")
    if not np.isfinite(scale) or not -12.0 <= np.log(scale) <= 12.0:
        # Callers pass exp(log_scale); validate through log scale outside where
        # the public range check is retained.  This branch keeps the helper
        # safe if scale itself is unexpectedly extreme.
        raise ValueError("invalid inverse temperature")

    dots = anchor @ candidate.T
    scores = dots * scale
    masked = scores.copy()
    masked[excluded] = -np.inf

    peak = masked.max(axis=1, keepdims=True)
    if not np.isfinite(peak).all():
        raise ValueError("an anchor has no legal candidate")
    exp = np.exp(masked - peak)
    denominator = exp.sum(axis=1, keepdims=True)
    probability = exp / denominator

    rows = np.arange(k)
    positive = np.asarray(positive_columns, dtype=np.int64)
    # Stable CE: log(sum exp) - positive logit.  Masked entries have exp=0.
    loss = float(
        (np.log(denominator[:, 0]) + peak[:, 0] - scores[rows, positive]).sum()
        / (2.0 * normalization)
    )

    target = probability.copy()
    target[rows, positive] -= 1.0
    derivative_logits = target / (2.0 * normalization)
    scale_gradient = float((derivative_logits * scores).sum())

    anchor_gradient = derivative_logits @ candidate * scale
    candidate_gradient = derivative_logits.T @ anchor * scale
    if not np.isfinite(anchor_gradient).all() or not np.isfinite(candidate_gradient).all():
        raise ValueError("nonfinite memory objective gradient")
    return loss, anchor_gradient, candidate_gradient, scale_gradient


def memory_anchor_loss(
    current_left: np.ndarray,
    current_right: np.ndarray,
    indices: np.ndarray,
    log_scale: float,
    *,
    memory_left: np.ndarray | None = None,
    memory_right: np.ndarray | None = None,
    anchor_left_ids: Sequence[str] | None = None,
    anchor_right_ids: Sequence[str] | None = None,
    memory_left_ids: Sequence[str] | None = None,
    memory_right_ids: Sequence[str] | None = None,
    exclude_same_identity: bool = True,
):
    """Compute distributed-safe memory-augmented loss and current-feature grads.

    ``indices`` are global rows of the full current feature matrices owned by
    this process.  ``anchor_*_ids`` are the identities of those local anchors
    in ``indices`` order.  In the single-process reference these are all rows.
    """
    left = np.asarray(current_left, dtype=np.float64)
    right = np.asarray(current_right, dtype=np.float64)
    ix = np.asarray(indices, dtype=np.int64)
    n = len(left)
    if n != len(right) or n < 1 or left.shape[1] != right.shape[1]:
        raise ValueError("current left/right feature shape mismatch")
    if len(ix) == 0:
        # A zero-shard worker still participates, but has no anchor contribution.
        return 0.0, np.zeros_like(left), np.zeros_like(right), 0.0
    if len(np.unique(ix)) != len(ix) or np.any(ix < 0) or np.any(ix >= n):
        raise ValueError("invalid unique local anchor indices")
    if not np.isfinite(log_scale) or not -12 <= log_scale <= 12:
        raise ValueError("log scale outside supported range")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("nonfinite current features")

    has_memory = memory_left is not None or memory_right is not None
    if has_memory:
        if memory_left is None or memory_right is None:
            raise ValueError("both memory sides must be supplied together")
        mem_l = np.asarray(memory_left, dtype=np.float64)
        mem_r = np.asarray(memory_right, dtype=np.float64)
        if mem_l.ndim != 2 or mem_r.ndim != 2 or mem_l.shape[1] != left.shape[1] or mem_r.shape[1] != left.shape[1]:
            raise ValueError("memory feature shape mismatch")
        if not np.isfinite(mem_l).all() or not np.isfinite(mem_r).all():
            raise ValueError("nonfinite fixed memory vectors")
        if anchor_left_ids is None or anchor_right_ids is None:
            raise ValueError("anchor identities required for memory exclusion")
        if memory_left_ids is None or memory_right_ids is None:
            raise ValueError("memory identities required for exclusion")
        if len(anchor_left_ids) != len(ix) or len(anchor_right_ids) != len(ix):
            raise ValueError("anchor identity count differs from anchor count")
        if len(memory_left_ids) != len(mem_l) or len(memory_right_ids) != len(mem_r):
            raise ValueError("memory identity count differs from vector count")
    else:
        mem_l = np.empty((0, left.shape[1]), dtype=np.float64)
        mem_r = np.empty((0, left.shape[1]), dtype=np.float64)
        memory_left_ids = ()
        memory_right_ids = ()

    # With no history the new objective is exactly the published baseline.
    if len(mem_r) == 0 and len(mem_l) == 0:
        return anchor_loss(left, right, ix, log_scale)

    scale = float(np.exp(log_scale))
    ga = np.zeros_like(left)
    gb = np.zeros_like(right)
    total_loss = 0.0
    total_scale_gradient = 0.0
    k = len(ix)
    current_n = n

    # Direction 1: current left anchors query current right + memory right.
    right_candidates = np.concatenate([right, mem_r], axis=0)
    excluded_right = np.zeros((k, right_candidates.shape[0]), dtype=bool)
    if exclude_same_identity:
        for row, global_row in enumerate(ix):
            entity = anchor_right_ids[row]
            offset = n
            for j, memory_entity in enumerate(memory_right_ids):
                if memory_entity == entity:
                    excluded_right[row, offset + j] = True
    loss_f, ag_f, cg_f, gs_f = _softmax_gradients(
        left[ix], right_candidates, ix, excluded_right, scale, current_n
    )
    total_loss += loss_f
    total_scale_gradient += gs_f
    ga[ix] += ag_f
    gb[:n] += cg_f[:n]
    # cg_f[n:] is the derivative through constants; intentionally discarded.

    # Direction 2: current right anchors query current left + memory left.
    left_candidates = np.concatenate([left, mem_l], axis=0)
    excluded_left = np.zeros((k, left_candidates.shape[0]), dtype=bool)
    if exclude_same_identity:
        for row, global_row in enumerate(ix):
            entity = anchor_left_ids[row]
            offset = n
            for j, memory_entity in enumerate(memory_left_ids):
                if memory_entity == entity:
                    excluded_left[row, offset + j] = True
    loss_r, ag_r, cg_r, gs_r = _softmax_gradients(
        right[ix], left_candidates, ix, excluded_left, scale, current_n
    )
    total_loss += loss_r
    total_scale_gradient += gs_r
    gb[ix] += ag_r
    ga[:n] += cg_r[:n]
    # cg_r[n:] is the derivative through constants; intentionally discarded.

    if not np.isfinite(total_loss) or not np.isfinite(total_scale_gradient):
        raise ValueError("nonfinite memory objective result")
    return total_loss, ga, gb, total_scale_gradient
