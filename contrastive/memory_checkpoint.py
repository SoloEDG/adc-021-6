"""Atomic complete-step checkpoints for online state, reference and memory.

A checkpoint is considered recoverable only when ``State.step`` equals the
highest confirmed memory step.  The bounded bank is serialized in its effective
order; evicted older steps are not part of the recoverable memory suffix.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .memory import MemoryBank, MemoryStep, MemoryRecord
from .state import State

FORMAT = "memory-adam-v1"


def _record_to_dict(record: MemoryRecord) -> dict:
    return {
        "step": record.step,
        "occurrence": record.occurrence,
        "left_id": record.left_id,
        "right_id": record.right_id,
        "left_vector": np.asarray(record.left_vector, dtype=np.float64).tolist(),
        "right_vector": np.asarray(record.right_vector, dtype=np.float64).tolist(),
    }


def _step_to_dict(step: MemoryStep) -> dict:
    return {
        "step": step.step,
        "ref_version": step.ref_version,
        "ref_fingerprint": step.ref_fingerprint,
        "records": [_record_to_dict(r) for r in step.records],
    }


def checkpoint_payload(
    state: State,
    reference_params: dict,
    bank: MemoryBank,
    retention: float,
    workload_sha256: str | None = None,
) -> dict:
    if bank.confirmed_through != state.step:
        raise ValueError(
            f"cannot claim complete-step recovery: state.step={state.step}, "
            f"memory.confirmed_through={bank.confirmed_through}"
        )
    return {
        "format": FORMAT,
        "retention": float(retention),
        "capacity": bank.capacity,
        "workload_sha256": workload_sha256,
        "confirmed_step": state.step,
        "state": state.payload(),
        "reference_params": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in reference_params.items()},
        "memory": [_step_to_dict(step) for step in bank.values()],
    }


def save_memory_checkpoint(
    path: str | os.PathLike,
    state: State,
    reference_params: dict,
    bank: MemoryBank,
    retention: float,
    workload_sha256: str | None = None,
) -> str:
    data = checkpoint_payload(state, reference_params, bank, retention, workload_sha256)
    body = json.dumps(data, sort_keys=True, allow_nan=False)
    envelope = {
        "format": FORMAT,
        "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "payload": data,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(envelope, handle, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return str(path)


def _record_from_dict(data: dict) -> MemoryRecord:
    return MemoryRecord(
        step=int(data["step"]),
        occurrence=str(data["occurrence"]),
        left_id=str(data["left_id"]),
        right_id=str(data["right_id"]),
        left_vector=np.asarray(data["left_vector"], dtype=np.float64),
        right_vector=np.asarray(data["right_vector"], dtype=np.float64),
    )


def load_memory_checkpoint(path: str | os.PathLike):
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    if envelope.get("format") != FORMAT:
        raise ValueError("unsupported memory checkpoint format")
    data = envelope["payload"]
    body = json.dumps(data, sort_keys=True, allow_nan=False)
    if envelope.get("sha256") != hashlib.sha256(body.encode("utf-8")).hexdigest():
        raise ValueError("memory checkpoint integrity check failed")

    state_data = dict(data["state"])
    for name in ("params", "m", "v"):
        state_data[name] = {k: np.asarray(v, dtype=np.float64) for k, v in state_data[name].items()}
    state = State(**state_data)

    reference_params = {
        k: np.asarray(v, dtype=np.float64) for k, v in data["reference_params"].items()
    }
    capacity = int(data.get("capacity", 4))
    bank = MemoryBank(capacity=capacity)
    for step_data in data["memory"]:
        step = MemoryStep(
            step=int(step_data["step"]),
            ref_version=int(step_data["ref_version"]),
            ref_fingerprint=str(step_data["ref_fingerprint"]),
            records=tuple(_record_from_dict(r) for r in step_data["records"]),
        )
        # Populate directly: a restored suffix may begin above step 1.
        if step.step in bank._steps:
            raise ValueError("duplicate memory step in checkpoint")
        bank._steps[step.step] = step
        bank._order.append(step.step)
    bank._order.sort()
    if bank.confirmed_through != state.step or int(data.get("confirmed_step", -1)) != state.step:
        raise ValueError("checkpoint online/memory confirmation boundary mismatch")
    if len(bank.order) > capacity:
        raise ValueError("checkpoint contains more memory steps than capacity")

    metadata = {
        "retention": float(data["retention"]),
        "capacity": capacity,
        "workload_sha256": data.get("workload_sha256"),
        "confirmed_step": state.step,
    }
    return state, reference_params, bank, metadata
