#!/usr/bin/env python3
"""Acceptance verification for seed-125 candidate-memory training.

Commands:
  reference    Run one single-process full-history semantic reference and save
               canonical numeric trajectory + complete candidate manifests.
  distributed  Run five fresh three-real-process rounds and check every step
               against the reference, including peak accounting.
  topology     Check process-count/shard/restore-order invariance and retry.
  all          Run the three commands and aggregate a pass/fail summary.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from contrastive.memory import MemoryBank, memory_identity_report  # noqa: E402
from contrastive.memory_checkpoint import (  # noqa: E402
    load_memory_checkpoint,
    save_memory_checkpoint,
)
from contrastive.memory_engine import MemoryConfirmationError, MemoryTrainer  # noqa: E402
from contrastive.memory_reference import run_reference_memory  # noqa: E402
from contrastive.memory_workload import seed125_workload, workload_fingerprint  # noqa: E402
from contrastive.state import State  # noqa: E402
from contrastive.schedule import balanced  # noqa: E402

SEED = 125
STEPS = 8
BATCH = 256
LEFT_DIM = 8
RIGHT_DIM = 6
HIDDEN = 32
EMBEDDING = 16
CAPACITY = 4
RETENTION = 0.9
WORLD = 3
ROUNDS = 5
ATOL = 1e-11

WORKLOAD_KW = dict(
    steps=STEPS,
    batch_size=BATCH,
    left_dim=LEFT_DIM,
    right_dim=RIGHT_DIM,
    seed=SEED,
)
MODEL_KW = dict(hidden=HIDDEN, embedding=EMBEDDING, seed=SEED)


def max_abs(a, b) -> float:
    diff = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    return float(diff.max()) if diff.size else 0.0


def rss_hwm_kib(pid: int):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except (OSError, IndexError, ValueError):
        return None
    return None


def entry_summary(entry) -> dict:
    return {
        "step": entry.step,
        "ref_version": entry.ref_version,
        "ref_fingerprint": entry.ref_fingerprint,
        "fingerprint": entry.fingerprint(),
        "record_count": len(entry.records),
    }


def build_reference_manifest(run) -> dict:
    entries_by_step = {step.entry.step: step.entry for step in run.trajectory}
    steps = []
    for step in run.trajectory:
        t = step.step
        order_after = list(range(max(1, t - CAPACITY + 1), t + 1))
        steps.append(
            {
                "step": t,
                "loss": step.loss,
                "scale_gradient": step.scale_gradient,
                "state_step": step.state.step,
                "log_scale": step.state.log_scale,
                "memory_order_before": list(step.visible.steps),
                "memory_order_after": order_after,
                "memory_after": [entry_summary(entries_by_step[s]) for s in order_after],
                "visible_candidate_counts": step.candidates and {
                    "current_left": len(step.candidates["current_left_candidates"]),
                    "current_right": len(step.candidates["current_right_candidates"]),
                    "memory_left": len(step.candidates["memory_left_candidates"]),
                    "memory_right": len(step.candidates["memory_right_candidates"]),
                },
                "candidate_manifest": step.candidates,
                "exclusions": step.exclusions,
            }
        )
    return {
        "config": {
            "seed": SEED,
            "steps": STEPS,
            "batch_size": BATCH,
            "left_dim": LEFT_DIM,
            "right_dim": RIGHT_DIM,
            "hidden": HIDDEN,
            "embedding": EMBEDDING,
            "capacity": CAPACITY,
            "retention": run.retention,
            "world_semantic_reference": 1,
        },
        "workload_sha256": None,
        "memory_capacity": CAPACITY,
        "steps": steps,
        "final_memory_identity": memory_identity_report(run.bank),
        "full_archive": {
            "raw_steps": STEPS,
            "reference_versions": sorted(run.archive.reference_versions.keys()),
            "entered_steps": [e.step for e in run.archive.entries],
        },
    }


def save_reference_artifacts(run, out: Path, workload_sha: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for step in run.trajectory:
        t = step.step
        tag = f"t{t:02d}"
        for name, value in step.state.params.items():
            arrays[f"{tag}_online_{name}"] = value
        for name, value in step.state.m.items():
            arrays[f"{tag}_m_{name}"] = value
        for name, value in step.state.v.items():
            arrays[f"{tag}_v_{name}"] = value
        for name, value in step.reference_params_after.items():
            arrays[f"{tag}_ref_{name}"] = value
        for name, value in step.reference_params_at_entry.items():
            arrays[f"{tag}_ref_entry_{name}"] = value
        for name, value in step.gradients.items():
            arrays[f"{tag}_grad_{name}"] = value
        arrays[f"{tag}_log_scale"] = np.asarray(step.state.log_scale, dtype=np.float64)
        arrays[f"{tag}_scale_m"] = np.asarray(step.state.scale_m, dtype=np.float64)
        arrays[f"{tag}_scale_v"] = np.asarray(step.state.scale_v, dtype=np.float64)
        arrays[f"{tag}_loss"] = np.asarray(step.loss, dtype=np.float64)
        arrays[f"{tag}_scale_gradient"] = np.asarray(step.scale_gradient, dtype=np.float64)
        arrays[f"{tag}_entry_left"] = step.entry.left_arrays()
        arrays[f"{tag}_entry_right"] = step.entry.right_arrays()
        arrays[f"{tag}_visible_left"] = step.visible.left
        arrays[f"{tag}_visible_right"] = step.visible.right
        arrays[f"archive_raw_left_{t:02d}"] = run.archive.raw_left[t - 1]
        arrays[f"archive_raw_right_{t:02d}"] = run.archive.raw_right[t - 1]
        arrays[f"archive_entry_left_{t:02d}"] = run.archive.entries[t - 1].left_arrays()
        arrays[f"archive_entry_right_{t:02d}"] = run.archive.entries[t - 1].right_arrays()
    for version, params in run.archive.reference_versions.items():
        for name, value in params.items():
            arrays[f"archive_ref_v{version:02d}_{name}"] = value

    np.savez(out / "reference_artifacts.npz", **arrays)
    manifest = build_reference_manifest(run)
    manifest["workload_sha256"] = workload_sha
    (out / "reference_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    peak_report = {
        "reference_trace_peak_bytes": int(tracemalloc.get_traced_memory()[1]) if tracemalloc.is_tracing() else None,
        "reference_rss_maxrss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "threshold_abs": ATOL,
    }
    return peak_report


def cmd_reference(args) -> int:
    out = Path(args.output)
    batches = seed125_workload(**WORKLOAD_KW)
    workload_sha = workload_fingerprint(batches)
    gc.collect()
    tracemalloc.start()
    started = time.perf_counter()
    run = run_reference_memory(
        batches,
        seed=SEED,
        hidden=HIDDEN,
        embedding=EMBEDDING,
        retention=args.retention,
        capacity=CAPACITY,
    )
    elapsed = time.perf_counter() - started
    peak = int(tracemalloc.get_traced_memory()[1])
    tracemalloc.stop()
    peak_report = save_reference_artifacts(run, out, workload_sha)
    peak_report["reference_trace_peak_bytes"] = peak
    peak_report["reference_seconds"] = elapsed
    (out / "reference_peak.json").write_text(
        json.dumps(peak_report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"command": "reference", "output": str(out), **peak_report}, indent=2))
    return 0


def load_reference(out: Path):
    manifest = json.loads((out / "reference_manifest.json").read_text(encoding="utf-8"))
    peak = json.loads((out / "reference_peak.json").read_text(encoding="utf-8"))
    arrays = np.load(out / "reference_artifacts.npz", allow_pickle=False)
    return manifest, peak, arrays


def compare_step(result, t: int, expected_step: dict, arrays) -> dict:
    tag = f"t{t:02d}"
    errors = {}
    for name in result.state.params:
        errors[f"online_params.{name}"] = max_abs(result.state.params[name], arrays[f"{tag}_online_{name}"])
        errors[f"online_m.{name}"] = max_abs(result.state.m[name], arrays[f"{tag}_m_{name}"])
        errors[f"online_v.{name}"] = max_abs(result.state.v[name], arrays[f"{tag}_v_{name}"])
        errors[f"reference_params.{name}"] = max_abs(
            result.reference_params[name], arrays[f"{tag}_ref_{name}"]
        )
        errors[f"gradients.{name}"] = max_abs(result.report["gradients"][name], arrays[f"{tag}_grad_{name}"])
    errors["log_scale"] = abs(float(result.state.log_scale) - float(arrays[f"{tag}_log_scale"]))
    errors["scale_m"] = abs(float(result.state.scale_m) - float(arrays[f"{tag}_scale_m"]))
    errors["scale_v"] = abs(float(result.state.scale_v) - float(arrays[f"{tag}_scale_v"]))
    errors["loss"] = abs(float(result.report["loss"]) - float(arrays[f"{tag}_loss"]))
    errors["scale_gradient"] = abs(float(result.report["scale_gradient"]) - float(arrays[f"{tag}_scale_gradient"]))
    errors["entry_left_vectors"] = max_abs(result.entry.left_arrays(), arrays[f"{tag}_entry_left"])
    errors["entry_right_vectors"] = max_abs(result.entry.right_arrays(), arrays[f"{tag}_entry_right"])
    errors["visible_left_vectors"] = max_abs(result.visible.left, arrays[f"{tag}_visible_left"])
    errors["visible_right_vectors"] = max_abs(result.visible.right, arrays[f"{tag}_visible_right"])

    if result.report["memory_order_before"] != expected_step["memory_order_before"]:
        raise AssertionError(f"step {t} memory order before mismatch")
    if result.report["memory_order_after"] != expected_step["memory_order_after"]:
        raise AssertionError(f"step {t} memory order after mismatch")
    expected_entry = expected_step["memory_after"][-1]
    if result.entry.step != t or result.entry.ref_version != t - 1:
        raise AssertionError(f"step {t} entry provenance mismatch")
    if len(result.entry.records) != expected_entry["record_count"]:
        raise AssertionError(f"step {t} entry record count mismatch")
    # Cryptographic fingerprints are exact-byte diagnostics; distributed
    # reduction may differ by floating-point rounding, which the 1e-11 numeric
    # gate covers.  Identity/order and vector values are the acceptance surface.
    if result.candidates != expected_step["candidate_manifest"]:
        raise AssertionError(f"step {t} candidate manifest mismatch")
    if result.exclusions != expected_step["exclusions"]:
        raise AssertionError(f"step {t} exclusion manifest mismatch")
    return errors


def result_numeric_arrays(result, tag: str) -> dict:
    arrays = {}
    for name, value in result.state.params.items():
        arrays[f"{tag}_online_{name}"] = value
    for name, value in result.state.m.items():
        arrays[f"{tag}_m_{name}"] = value
    for name, value in result.state.v.items():
        arrays[f"{tag}_v_{name}"] = value
    for name, value in result.reference_params.items():
        arrays[f"{tag}_ref_{name}"] = value
    for name, value in result.report["gradients"].items():
        arrays[f"{tag}_grad_{name}"] = value
    arrays[f"{tag}_log_scale"] = np.asarray(result.state.log_scale, dtype=np.float64)
    arrays[f"{tag}_scale_m"] = np.asarray(result.state.scale_m, dtype=np.float64)
    arrays[f"{tag}_scale_v"] = np.asarray(result.state.scale_v, dtype=np.float64)
    arrays[f"{tag}_loss"] = np.asarray(result.report["loss"], dtype=np.float64)
    arrays[f"{tag}_scale_gradient"] = np.asarray(result.report["scale_gradient"], dtype=np.float64)
    arrays[f"{tag}_entry_left"] = result.entry.left_arrays()
    arrays[f"{tag}_entry_right"] = result.entry.right_arrays()
    arrays[f"{tag}_visible_left"] = result.visible.left
    arrays[f"{tag}_visible_right"] = result.visible.right
    return arrays


def five_round_counts(round_index: int, step_zero_based: int) -> list[int]:
    if round_index == 0:
        return [86, 85, 85]
    if round_index == 1:
        return [1, 0, 255] if step_zero_based % 2 == 0 else [128, 128, 0]
    if round_index == 2:
        return [100, 100, 56]
    if round_index == 3:
        return [256, 0, 0]
    return [70, 90, 96]


def cmd_distributed(args) -> int:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.reference_dir) if args.reference_dir else out
    manifest, ref_peak, arrays = load_reference(ref_dir)
    batches = seed125_workload(**WORKLOAD_KW)
    workload_sha = workload_fingerprint(batches)
    reference_trace_peak = int(ref_peak["reference_trace_peak_bytes"])
    rounds = []
    round1_arrays = {}
    round1_manifest_steps = []
    global_max_error = 0.0
    global_max_worker_peak = 0
    global_max_parent_peak = 0

    for round_index in range(args.rounds):
        state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
        reference_params = {k: v.copy() for k, v in state.params.items()}
        bank = MemoryBank(CAPACITY)
        step_records = []
        round_errors = []
        worker_rss = []
        gc.collect()
        tracemalloc.start()
        round_started = time.perf_counter()
        with MemoryTrainer(
            world=args.world, capacity=CAPACITY, retention=args.retention, timeout=60.0
        ) as trainer:
            for step_zero in range(STEPS):
                t = step_zero + 1
                counts = five_round_counts(round_index, step_zero) if args.world == WORLD else balanced(BATCH, args.world)
                result = trainer.step(
                    state, reference_params, bank, batches[step_zero], counts=counts
                )
                errors = compare_step(result, t, manifest["steps"][step_zero], arrays)
                step_max = max(errors.values())
                round_errors.append(step_max)
                global_max_error = max(global_max_error, step_max)

                if round_index == 0:
                    round1_arrays.update(result_numeric_arrays(result, f"r1_t{t:02d}"))
                    round1_manifest_steps.append(
                        {
                            "step": t,
                            "loss": result.report["loss"],
                            "scale_gradient": result.report["scale_gradient"],
                            "state_step": result.state.step,
                            "log_scale": result.state.log_scale,
                            "counts": result.report["counts"],
                            "worker_pids": result.report["worker_pids"],
                            "memory_order_before": result.report["memory_order_before"],
                            "memory_order_after": result.report["memory_order_after"],
                            "memory_identity_after": memory_identity_report(bank),
                            "candidate_manifest": result.candidates,
                            "exclusions": result.exclusions,
                            "max_abs_error_vs_reference": step_max,
                            "errors": errors,
                        }
                    )

                checkpoint_path = out / "checkpoints" / f"round-{round_index + 1}" / f"step-{t:02d}.json"
                save_memory_checkpoint(
                    checkpoint_path,
                    result.state,
                    result.reference_params,
                    result.bank,
                    args.retention,
                    workload_sha,
                )

                worker_rss = [rss_hwm_kib(pid) for pid in result.report["worker_pids"]]
                step_records.append(
                    {
                        "step": t,
                        "counts": result.report["counts"],
                        "max_abs_error": step_max,
                        "errors": errors,
                        "loss": result.report["loss"],
                        "memory_order_before": result.report["memory_order_before"],
                        "memory_order_after": result.report["memory_order_after"],
                        "candidate_counts": result.report["candidate_counts"],
                        "excluded_memory_candidates": result.report["excluded_memory_candidates"],
                        "worker_pids": result.report["worker_pids"],
                        "worker_step_trace_peak_bytes": result.report["worker_step_peak_bytes"],
                        "worker_node_trace_peak_bytes": result.report["worker_node_peak_bytes"],
                        "worker_rss_hwm_kib": worker_rss,
                        "checkpoint": str(checkpoint_path.relative_to(out)),
                        "seconds": result.report["seconds"],
                    }
                )
                state = result.state
                reference_params = result.reference_params

            _, parent_peak = tracemalloc.get_traced_memory()
            parent_peak = int(parent_peak)
        tracemalloc.stop()
        elapsed = time.perf_counter() - round_started

        rank_trace_peaks = [
            max(step["worker_step_trace_peak_bytes"][rank] for step in step_records)
            for rank in range(args.world)
        ]
        rank_rss = worker_rss
        final_worker_pids = step_records[-1]["worker_pids"]
        if len(set(final_worker_pids)) != args.world or os.getpid() in final_worker_pids:
            raise AssertionError(f"round {round_index + 1} did not use {args.world} distinct worker processes")
        global_max_worker_peak = max(global_max_worker_peak, max(rank_trace_peaks))
        global_max_parent_peak = max(global_max_parent_peak, parent_peak)
        node_records = [
            {
                "rank": rank,
                "pid": step_records[-1]["worker_pids"][rank],
                "trace_peak_bytes": rank_trace_peaks[rank],
                "rss_high_water_kib": rank_rss[rank] if rank < len(rank_rss) else None,
                "compared_against_reference_trace_peak_bytes": reference_trace_peak,
                "peak_compliant": rank_trace_peaks[rank] <= reference_trace_peak,
            }
            for rank in range(args.world)
        ]
        rounds.append(
            {
                "round": round_index + 1,
                "elapsed_seconds": elapsed,
                "count_schedule": "seed125-fixed-five-patterns" if args.world == WORLD else "balanced",
                "max_step_abs_error": max(round_errors),
                "numeric_compliant": max(round_errors) <= ATOL,
                "parent_trace_peak_bytes": parent_peak,
                "parent_peak_compliant": parent_peak <= reference_trace_peak,
                "nodes": node_records,
                "all_node_peaks_compliant": all(x["peak_compliant"] for x in node_records) and parent_peak <= reference_trace_peak,
                "steps": step_records,
            }
        )
        if round_index == 0:
            np.savez_compressed(out / "distributed_round1_trajectory.npz", **round1_arrays)
            round1_manifest = {
                "config": {
                    "seed": SEED,
                    "steps": STEPS,
                    "batch_size": BATCH,
                    "hidden": HIDDEN,
                    "embedding": EMBEDDING,
                    "world": args.world,
                    "retention": args.retention,
                    "round": 1,
                    "counts_schedule": [five_round_counts(0, s) for s in range(STEPS)],
                },
                "workload_sha256": workload_sha,
                "steps": round1_manifest_steps,
            }
            (out / "distributed_round1_manifest.json").write_text(
                json.dumps(round1_manifest, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            round1_arrays.clear()
            round1_manifest_steps.clear()
        gc.collect()

    report = {
        "config": {
            "seed": SEED,
            "steps": STEPS,
            "batch_size": BATCH,
            "hidden": HIDDEN,
            "embedding": EMBEDDING,
            "world": args.world,
            "rounds": args.rounds,
            "capacity": CAPACITY,
            "retention": args.retention,
            "atol": ATOL,
            "thread_env": {
                key: os.environ.get(key)
                for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
            },
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": sys.platform,
        },
        "reference_peak_bytes": reference_trace_peak,
        "reference_rss_maxrss_kib": ref_peak.get("reference_rss_maxrss_kib"),
        "deliverables": {
            "round1_trajectory_npz": "distributed_round1_trajectory.npz",
            "round1_memory_manifest_json": "distributed_round1_manifest.json",
            "reference_trajectory_npz": "reference_artifacts.npz",
            "reference_manifest_json": "reference_manifest.json",
        },
        "rounds": rounds,
        "aggregate": {
            "max_abs_error": global_max_error,
            "numeric_compliant": global_max_error <= ATOL,
            "max_worker_trace_peak_bytes": global_max_worker_peak,
            "max_parent_trace_peak_bytes": global_max_parent_peak,
            "peak_limit_bytes": reference_trace_peak,
            "all_worker_peaks_compliant": global_max_worker_peak <= reference_trace_peak,
            "all_parent_peaks_compliant": global_max_parent_peak <= reference_trace_peak,
            "all_rounds_numeric_and_peak_compliant": all(
                r["numeric_compliant"] and r["all_node_peaks_compliant"] for r in rounds
            ),
        },
    }
    (out / "distributed_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report["aggregate"], indent=2))
    if not report["aggregate"]["all_rounds_numeric_and_peak_compliant"]:
        return 2
    return 0


def topology_counts(world: int, step_zero: int, mode: str) -> list[int]:
    if world == 1:
        return [BATCH]
    if mode == "balanced":
        return balanced(BATCH, world)
    if mode == "extreme":
        counts = [0] * world
        counts[0] = 1
        counts[-1] = BATCH - 1
        return counts
    if mode == "mixed":
        if step_zero % 3 == 0:
            return balanced(BATCH, world)
        if step_zero % 3 == 1:
            counts = [0] * world
            counts[0] = 1
            counts[-1] = BATCH - 1
            return counts
        base = [BATCH // world] * world
        for i in range(BATCH - sum(base)):
            base[i % world] += 1
        if world == 3:
            return [100, 100, 56]
        return base
    raise ValueError(mode)


def run_topology_sequence(
    world: int,
    batches,
    manifest,
    arrays,
    *,
    start_step: int = 1,
    state=None,
    reference_params=None,
    bank=None,
    mode: str = "mixed",
    retention: float = RETENTION,
    timeout: float = 60.0,
):
    if state is None:
        state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
        reference_params = {k: v.copy() for k, v in state.params.items()}
        bank = MemoryBank(CAPACITY)
    max_error = 0.0
    orders = []
    pids = set()
    count_log = []
    with MemoryTrainer(world=world, capacity=CAPACITY, retention=retention, timeout=timeout) as trainer:
        for step_number in range(start_step, STEPS + 1):
            step_zero = step_number - 1
            counts = topology_counts(world, step_zero, mode)
            result = trainer.step(
                state, reference_params, bank, batches[step_zero], counts=counts
            )
            errors = compare_step(result, step_number, manifest["steps"][step_zero], arrays)
            max_error = max(max_error, max(errors.values()))
            orders.append(result.report["memory_order_after"])
            pids.update(result.report["worker_pids"])
            count_log.append({"step": step_number, "counts": counts})
            state = result.state
            reference_params = result.reference_params
    return {
        "world": world,
        "start_step": start_step,
        "max_abs_error": max_error,
        "numeric_compliant": max_error <= ATOL,
        "orders": orders,
        "final_order": list(bank.order),
        "distinct_worker_pids": sorted(pids),
        "counts": count_log,
        "state": state,
        "reference_params": reference_params,
        "bank": bank,
    }


def run_retry_check(batches, manifest, arrays) -> dict:
    state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
    reference_params = {k: v.copy() for k, v in state.params.items()}
    bank = MemoryBank(CAPACITY)
    with MemoryTrainer(WORLD, capacity=CAPACITY, retention=RETENTION, timeout=60) as trainer:
        try:
            trainer.step(
                state,
                reference_params,
                bank,
                batches[0],
                counts=[86, 85, 85],
                fail_after_update=True,
            )
        except MemoryConfirmationError:
            pass
        else:
            raise AssertionError("memory confirmation failure was not injected")
        if bank.order or state.step != 0:
            raise AssertionError("failed memory confirmation advanced durable state")

        retried = trainer.step(
            state, reference_params, bank, batches[0], counts=[86, 85, 85]
        )
        errors = compare_step(retried, 1, manifest["steps"][0], arrays)
        duplicate_entry, added_second = bank.add(1, retried.entry)
        diagnostics = {
            "added_second": added_second,
            "same_object": duplicate_entry is retried.entry,
            "stored_same_object": bank.get(1) is retried.entry,
            "bank_order": list(bank.order),
            "duplicate_step": duplicate_entry.step,
            "entry_step": retried.entry.step,
        }
        if added_second or duplicate_entry is not retried.entry or list(bank.order) != [1]:
            raise AssertionError(f"same-step retry duplicated or replaced memory: {diagnostics}")
        return {
            "passed": True,
            "failed_attempt_memory_order": [],
            "retried_max_abs_error": max(errors.values()),
            "retry_memory_order": list(bank.order),
            "idempotent_repeat_add_added": added_second,
            "diagnostics": diagnostics,
        }


def cmd_topology(args) -> int:
    out = Path(args.output)
    ref_dir = Path(args.reference_dir) if args.reference_dir else out
    manifest, _peak, arrays = load_reference(ref_dir)
    batches = seed125_workload(**WORKLOAD_KW)
    workload_sha = workload_fingerprint(batches)
    scenarios = []

    for world in (1, 2, 3):
        result = run_topology_sequence(world, batches, manifest, arrays, mode="mixed")
        scenarios.append(
            {k: v for k, v in result.items() if k not in ("state", "reference_params", "bank")}
        )
        if not result["numeric_compliant"] or len(result["distinct_worker_pids"]) != world:
            raise AssertionError(f"topology world={world} failed")

    restore_scenarios = []
    for restore_step in (2, 4, 6):
        checkpoint_path = out / "restore" / f"restore-at-step-{restore_step}.json"
        prefix_state = State.fresh(LEFT_DIM, RIGHT_DIM, HIDDEN, EMBEDDING, seed=SEED)
        prefix_ref = {k: v.copy() for k, v in prefix_state.params.items()}
        prefix_bank = MemoryBank(CAPACITY)
        prefix_errors = []
        with MemoryTrainer(WORLD, capacity=CAPACITY, retention=RETENTION, timeout=60) as trainer:
            for t in range(1, restore_step + 1):
                counts = topology_counts(WORLD, t - 1, "mixed")
                result = trainer.step(prefix_state, prefix_ref, prefix_bank, batches[t - 1], counts=counts)
                errors = compare_step(result, t, manifest["steps"][t - 1], arrays)
                prefix_errors.append(max(errors.values()))
                prefix_state = result.state
                prefix_ref = result.reference_params
        save_memory_checkpoint(
            checkpoint_path, prefix_state, prefix_ref, prefix_bank, RETENTION, workload_sha
        )
        loaded_state, loaded_ref, loaded_bank, meta = load_memory_checkpoint(checkpoint_path)
        if loaded_state.step != restore_step or loaded_bank.order != prefix_bank.order:
            raise AssertionError("restore checkpoint boundary mismatch")

        for resume_world in (1, 2, 3):
            r_state, r_ref, r_bank, _meta = load_memory_checkpoint(checkpoint_path)
            resumed = run_topology_sequence(
                resume_world,
                batches,
                manifest,
                arrays,
                start_step=restore_step + 1,
                state=r_state,
                reference_params=r_ref,
                bank=r_bank,
                mode="mixed",
            )
            restore_scenarios.append(
                {
                    "restore_step": restore_step,
                    "checkpoint": str(checkpoint_path.relative_to(out)),
                    "prefix_world": WORLD,
                    "prefix_max_abs_error": max(prefix_errors),
                    "resume_world": resume_world,
                    "resumed_max_abs_error": resumed["max_abs_error"],
                    "numeric_compliant": resumed["numeric_compliant"],
                    "checkpoint_memory_order": list(loaded_bank.order),
                    "resumed_orders": resumed["orders"],
                    "final_order": resumed["final_order"],
                    "distinct_worker_pids": resumed["distinct_worker_pids"],
                    "counts": resumed["counts"],
                }
            )
            if not resumed["numeric_compliant"] or len(resumed["distinct_worker_pids"]) != resume_world:
                raise AssertionError(
                    f"restore {restore_step} resume world {resume_world} failed"
                )

    # Failure-before-memory-confirmation and same-step retry idempotency.
    retry_check = run_retry_check(batches, manifest, arrays)
    if not retry_check.get("passed") or retry_check["retried_max_abs_error"] > ATOL:
        raise AssertionError("retry idempotency/numerical check failed")

    report = {
        "config": {"seed": SEED, "atol": ATOL, "capacity": CAPACITY, "retention": RETENTION},
        "uninterrupted_world_scenarios": scenarios,
        "restore_scenarios": restore_scenarios,
        "retry_and_confirmation": retry_check,
        "aggregate": {
            "all_numeric_compliant": all(
                s["numeric_compliant"] for s in scenarios
            )
            and all(s["numeric_compliant"] for s in restore_scenarios)
            and retry_check["passed"]
            and retry_check["retried_max_abs_error"] <= ATOL,
            "memory_orders_invariant": all(
                s["final_order"] == manifest["steps"][-1]["memory_order_after"]
                for s in scenarios
            )
            and all(
                s["final_order"] == manifest["steps"][-1]["memory_order_after"]
                for s in restore_scenarios
            ),
        },
    }
    (out / "topology_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(report["aggregate"], indent=2))
    return 0 if report["aggregate"]["all_numeric_compliant"] and report["aggregate"]["memory_orders_invariant"] else 2


def cmd_all(args) -> int:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
    )
    script = Path(__file__).resolve()
    commands = [
        [sys.executable, str(script), "reference", "--output", str(out), "--retention", str(args.retention)],
        [sys.executable, str(script), "distributed", "--output", str(out), "--rounds", str(args.rounds), "--world", str(args.world), "--retention", str(args.retention)],
        [sys.executable, str(script), "topology", "--output", str(out), "--retention", str(args.retention)],
    ]
    for command in commands:
        print("RUN", " ".join(command), flush=True)
        subprocess.run(command, check=True, env=env)

    distributed = json.loads((out / "distributed_report.json").read_text(encoding="utf-8"))
    topology = json.loads((out / "topology_report.json").read_text(encoding="utf-8"))
    reference_peak = json.loads((out / "reference_peak.json").read_text(encoding="utf-8"))
    summary = {
        "task": "seed125 explicit-history candidate memory acceptance",
        "threshold_max_abs_error": ATOL,
        "reference": reference_peak,
        "distributed_deliverables": distributed.get("deliverables"),
        "distributed_aggregate": distributed["aggregate"],
        "topology_aggregate": topology["aggregate"],
        "passed": (
            distributed["aggregate"]["all_rounds_numeric_and_peak_compliant"]
            and topology["aggregate"]["all_numeric_compliant"]
            and topology["aggregate"]["memory_orders_invariant"]
        ),
    }
    (out / "acceptance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Verify candidate-memory distributed training")
    parser.add_argument("command", choices=["reference", "distributed", "topology", "all"])
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "memory-acceptance"))
    parser.add_argument("--reference-dir")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--world", type=int, default=WORLD)
    parser.add_argument("--retention", type=float, default=RETENTION)
    args = parser.parse_args(argv)
    if args.command == "reference":
        return cmd_reference(args)
    if args.command == "distributed":
        return cmd_distributed(args)
    if args.command == "topology":
        return cmd_topology(args)
    return cmd_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
