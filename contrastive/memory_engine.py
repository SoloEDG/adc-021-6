"""Real three-or-more process engine for explicit candidate memory training."""

from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import os
import time
import tracemalloc
from typing import Optional, Sequence

import numpy as np

from .gradients import collect, owned, parameter_sum
from .memory import (
    MEMORY_CAPACITY,
    MemoryBank,
    MemoryStep,
    VisibleMemory,
    build_entry,
    candidate_manifest,
    exclusion_manifest,
    mix_reference,
)
from .memory_objective import memory_anchor_loss
from .pairs import Registry
from .schedule import balanced, shard
from .state import State, commit
from .towers import encode, pullback
from .transport import Session, worker_receive


class MemoryConfirmationError(RuntimeError):
    """Raised when an update is committed but its memory step is not confirmed."""


def _memory_worker(conn):
    # Tracing starts before the first received envelope so unpickled candidate
    # payloads are also inside the node's traced high-water interval.
    tracemalloc.start()
    node_peak_bytes = 0
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                return
            step, phase, payload = msg
            if phase != "memory_start":
                raise RuntimeError("expected memory_start")
            pairs, params, log_scale, reference_params, visible, crash = payload
            if crash:
                os._exit(23)

            left_dim = params["left_w1"].shape[0]
            right_dim = params["right_w1"].shape[0]
            left = np.asarray([p.left for p in pairs], dtype=np.float64).reshape(-1, left_dim)
            right = np.asarray([p.right for p in pairs], dtype=np.float64).reshape(-1, right_dim)

            # Online towers own the only activations retained for backprop.
            online_left, left_cache = encode(left, params, "left")
            online_right, right_cache = encode(right, params, "right")

            # Reference towers are forward-only and produce immutable entry
            # vectors using the reference version active at entry.
            ref_left, _ = encode(left, reference_params, "left")
            ref_right, _ = encode(right, reference_params, "right")

            conn.send(
                (
                    step,
                    "memory_features",
                    (online_left, online_right, ref_left, ref_right, os.getpid()),
                )
            )
            global_left, global_right, local_index = worker_receive(conn, step, "global")
            contribution = memory_anchor_loss(
                global_left,
                global_right,
                local_index,
                log_scale,
                memory_left=visible.left,
                memory_right=visible.right,
                anchor_left_ids=[p.left_id for p in pairs],
                anchor_right_ids=[p.right_id for p in pairs],
                memory_left_ids=visible.left_ids,
                memory_right_ids=visible.right_ids,
            )
            conn.send((step, "memory_contribution", contribution))

            owned_left_gradient, owned_right_gradient = worker_receive(
                conn, step, "owned_gradient"
            )
            gradients = pullback(owned_left_gradient, left_cache, params, "left")
            gradients.update(pullback(owned_right_gradient, right_cache, params, "right"))
            conn.send((step, "parameter_gradient", gradients))

            _, step_peak = tracemalloc.get_traced_memory()
            node_peak_bytes = max(node_peak_bytes, int(step_peak))
            conn.send(
                (
                    step,
                    "allocation_peak",
                    {
                        "step_peak_bytes": int(step_peak),
                        "node_peak_bytes": int(node_peak_bytes),
                    },
                )
            )

            del (
                pairs,
                params,
                reference_params,
                visible,
                payload,
                msg,
                left,
                right,
                online_left,
                online_right,
                ref_left,
                ref_right,
                left_cache,
                right_cache,
                global_left,
                global_right,
                local_index,
                contribution,
                owned_left_gradient,
                owned_right_gradient,
                gradients,
            )
            tracemalloc.reset_peak()
    except (EOFError, BrokenPipeError):
        pass
    finally:
        try:
            tracemalloc.stop()
        except RuntimeError:
            pass
        conn.close()


@dataclass
class MemoryStepResult:
    state: State
    reference_params: dict
    bank: MemoryBank
    entry: Optional[MemoryStep]
    visible: VisibleMemory
    report: dict
    exclusions: list[dict]
    candidates: dict


class MemoryTrainer:
    """Coordinator for distributed memory-augmented training.

    The coordinator owns the authoritative bounded :class:`MemoryBank`.  Worker
    processes encode their own current shards with both online and reference
    towers; only online activations survive for backward.
    """

    def __init__(
        self,
        world: int = 3,
        capacity: int = MEMORY_CAPACITY,
        retention: float = 0.9,
        timeout: float = 20.0,
    ):
        if not isinstance(world, int) or world < 1:
            raise ValueError("positive world required")
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("positive memory capacity required")
        if not isinstance(retention, (int, float)) or not 0.0 <= float(retention) <= 1.0:
            raise ValueError("retention must be in [0, 1]")
        self.world = world
        self.capacity = capacity
        self.retention = float(retention)
        self.timeout = timeout
        self._counter = 0
        self._workers: list[mp.Process] = []
        self._connections = []

    def _start(self) -> None:
        context = mp.get_context("spawn")
        for _ in range(self.world):
            parent, child = context.Pipe()
            process = context.Process(target=_memory_worker, args=(child,), daemon=True)
            process.start()
            child.close()
            self._workers.append(process)
            self._connections.append(parent)

    def close(self) -> None:
        for process in self._workers:
            if process.is_alive():
                process.terminate()
        for connection in self._connections:
            connection.close()
        for process in self._workers:
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join()
        self._workers = []
        self._connections = []

    def __enter__(self) -> "MemoryTrainer":
        self._start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def step(
        self,
        state: State,
        reference_params: dict,
        bank: MemoryBank,
        pairs: Sequence,
        counts: Optional[Sequence[int]] = None,
        crash_rank: Optional[int] = None,
        fail_after_update: bool = False,
    ) -> MemoryStepResult:
        registry = Registry()
        for pair in pairs:
            registry.add(pair)
        if len(registry) != len(pairs):
            raise ValueError("deduplicate retransmission before scheduling")

        n = len(pairs)
        if counts is None:
            counts = balanced(n, self.world)
        counts = [int(x) for x in counts]
        if len(counts) != self.world:
            raise ValueError("one count per worker")
        if any(x < 0 for x in counts) or sum(counts) != n:
            raise ValueError("shard counts must be nonnegative and cover every pair")

        pieces = shard(list(pairs), counts)
        embedding_dim = state.params["left_w2"].shape[1]
        visible = bank.visible(embedding_dim=embedding_dim)

        if n == 0:
            report = {
                "step": state.step,
                "skipped": True,
                "loss": 0.0,
                "worker_pids": [],
                "memory_order_before": list(bank.order),
                "memory_order_after": list(bank.order),
                "counts": counts,
            }
            return MemoryStepResult(
                state=state,
                reference_params=dict(reference_params),
                bank=bank,
                entry=None,
                visible=visible,
                report=report,
                exclusions=[],
                candidates=candidate_manifest(state.step, list(pairs), visible),
            )

        if bank.capacity != self.capacity:
            raise ValueError("trainer capacity does not match authoritative memory bank")
        if not self._workers:
            self._start()

        self._counter += 1
        session = Session(self._connections, self._counter, self.timeout)
        started = time.perf_counter()
        try:
            for rank, part in enumerate(pieces):
                session.send(
                    rank,
                    "memory_start",
                    (
                        part,
                        state.params,
                        state.log_scale,
                        reference_params,
                        visible,
                        rank == crash_rank,
                    ),
                )

            features = session.receive("memory_features")
            online_left = np.concatenate([item[0] for item in features], axis=0)
            online_right = np.concatenate([item[1] for item in features], axis=0)
            ref_left = np.concatenate([item[2] for item in features], axis=0)
            ref_right = np.concatenate([item[3] for item in features], axis=0)
            worker_pids = [int(item[4]) for item in features]

            local_indices = []
            offset = 0
            for rank, count in enumerate(counts):
                local = np.arange(offset, offset + count, dtype=np.int64)
                local_indices.append(local)
                offset += count
                session.send(rank, "global", (online_left, online_right, local))

            contributions = session.receive("memory_contribution")
            global_ga = collect([item[1] for item in contributions], n)
            global_gb = collect([item[2] for item in contributions], n)
            for rank, local in enumerate(local_indices):
                session.send(rank, "owned_gradient", (owned(global_ga, local), owned(global_gb, local)))

            parameter_pieces = session.receive("parameter_gradient")
            peak_payloads = session.receive("allocation_peak")

            gradients = parameter_sum(parameter_pieces, state.params)
            scale_gradient = sum(float(item[3]) for item in contributions)
            updated = commit(state, gradients, scale_gradient)

            # Reference advances only after a successful atomic online commit.
            new_reference = mix_reference(reference_params, updated.params, self.retention)
            logical_step = updated.step
            entry = build_entry(
                logical_step,
                list(pairs),
                ref_left,
                ref_right,
                reference_params,
                state.step,
            )

            if fail_after_update:
                # The online candidate exists only in local variables here.
                # Nothing durable or in the bank is confirmed; retrying the
                # same logical step must create at most one memory entry.
                raise MemoryConfirmationError("simulated memory confirmation failure")

            _, added = bank.add(logical_step, entry)
            exclusions = exclusion_manifest(list(pairs), visible)
            candidates = candidate_manifest(logical_step, list(pairs), visible)
            excluded_right = sum(item["excluded_right_count"] for item in exclusions)
            excluded_left = sum(item["excluded_left_count"] for item in exclusions)
            step_peaks = [int(item["step_peak_bytes"]) for item in peak_payloads]
            node_peaks = [int(item["node_peak_bytes"]) for item in peak_payloads]

            report = {
                "step": logical_step,
                "transport_step": self._counter,
                "skipped": False,
                "loss": float(sum(float(item[0]) for item in contributions)),
                "gradients": gradients,
                "scale_gradient": float(scale_gradient),
                "worker_pids": worker_pids,
                "worker_step_peak_bytes": step_peaks,
                "worker_node_peak_bytes": node_peaks,
                "worker_traced_peak_bytes": max(node_peaks),
                "wire_bytes_sent": session.bytes_sent,
                "seconds": time.perf_counter() - started,
                "counts": list(counts),
                "memory_order_before": list(visible.steps),
                "memory_order_after": list(bank.order),
                "memory_steps_visible": list(visible.steps),
                "visible_memory_records": len(visible),
                "candidate_counts": {
                    "current_left": n,
                    "current_right": n,
                    "memory_left": len(visible),
                    "memory_right": len(visible),
                    "total_left_candidates": n + len(visible),
                    "total_right_candidates": n + len(visible),
                },
                "excluded_memory_candidates": {
                    "right_direction": excluded_right,
                    "left_direction": excluded_left,
                },
                "memory_entry_added": added,
                "memory_entry_fingerprint": entry.fingerprint(),
                "reference_fingerprint_at_entry": entry.ref_fingerprint,
                "reference_retention": self.retention,
            }
            return MemoryStepResult(
                state=updated,
                reference_params=new_reference,
                bank=bank,
                entry=entry,
                visible=visible,
                report=report,
                exclusions=exclusions,
                candidates=candidates,
            )
        except BaseException:
            self.close()
            raise
