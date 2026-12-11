import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from contrastive.memory import MemoryBank, MemoryRecord, MemoryStep, mix_reference
from contrastive.memory_checkpoint import load_memory_checkpoint, save_memory_checkpoint
from contrastive.memory_engine import MemoryConfirmationError, MemoryTrainer
from contrastive.memory_objective import memory_anchor_loss
from contrastive.memory_reference import run_reference_memory
from contrastive.memory_workload import seed125_workload
from contrastive.state import State, commit


def tiny_workload(steps=2, batch=8):
    return seed125_workload(steps=steps, batch_size=batch, left_dim=4, right_dim=3, seed=125)


class MemorySemantics(unittest.TestCase):
    def test_reference_mix_retention(self):
        old = {"w": np.array([1.0, 2.0])}
        new = {"w": np.array([3.0, 4.0])}
        np.testing.assert_allclose(mix_reference(old, new, 0.9)["w"], [1.2, 2.2])
        np.testing.assert_allclose(mix_reference(old, new, 1.0)["w"], old["w"])
        np.testing.assert_allclose(mix_reference(old, new, 0.0)["w"], new["w"])
        with self.assertRaises(ValueError):
            mix_reference(old, new, 1.1)

    def test_bank_retains_four_and_is_idempotent(self):
        bank = MemoryBank(capacity=4)

        def entry(step):
            record = MemoryRecord(
                step=step,
                occurrence=f"o{step}",
                left_id=f"l{step}",
                right_id=f"r{step}",
                left_vector=np.array([float(step)]),
                right_vector=np.array([float(step) + 1.0]),
            )
            return MemoryStep(step, step - 1, "ref", (record,))

        for step in range(1, 6):
            bank.add(step, entry(step))
        self.assertEqual(bank.order, (2, 3, 4, 5))
        self.assertEqual(len(bank), 4)
        visible = bank.visible(embedding_dim=1)
        np.testing.assert_array_equal(visible.record_steps, [2, 3, 4, 5])

        stored, added = bank.add(5, entry(5))
        self.assertFalse(added)
        self.assertIs(stored, bank.get(5))
        conflicting = MemoryStep(
            5,
            4,
            "ref",
            (
                MemoryRecord(5, "o5", "l5", "r5", np.array([99.0]), np.array([6.0])),
            ),
        )
        with self.assertRaises(ValueError):
            bank.add(5, conflicting)

    def test_workload_repeats_entities_with_unique_occurrences(self):
        a = seed125_workload(steps=3, batch_size=4, seed=125)
        b = seed125_workload(steps=3, batch_size=4, seed=125)
        self.assertEqual([p.occurrence for p in a[0]], [p.occurrence for p in b[0]])
        self.assertEqual(a[0][0].left_id, a[1][0].left_id)
        self.assertEqual(a[0][0].right_id, a[2][0].right_id)
        occurrences = [p.occurrence for batch in a for p in batch]
        self.assertEqual(len(occurrences), len(set(occurrences)))

    def test_reference_orders_and_identity_exclusions(self):
        batches = tiny_workload(steps=3, batch=4)
        run = run_reference_memory(
            batches, seed=125, hidden=4, embedding=2, retention=0.9, capacity=2
        )
        self.assertEqual([list(s.visible.steps) for s in run.trajectory], [[], [1], [1, 2]])
        self.assertEqual(run.bank.order, (2, 3))
        for step in (1, 2, 3):
            expected_excluded = step - 1 if step <= 2 else 2
            record = run.trajectory[step - 1].exclusions[0]
            self.assertEqual(record["excluded_right_count"], expected_excluded)
            self.assertEqual(record["excluded_left_count"], expected_excluded)
        # The entry vectors are exactly those produced by the entry reference.
        first = run.trajectory[0]
        x = np.asarray([p.left for p in batches[0]])
        from contrastive.towers import encode

        expected_left, _ = encode(x, first.reference_params_at_entry, "left")
        np.testing.assert_allclose(first.entry.left_arrays(), expected_left, atol=0, rtol=0)

    def test_memory_objective_finite_difference_and_mask(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(3, 2))
        b = rng.normal(size=(3, 2))
        ml = rng.normal(size=(2, 2))
        mr = rng.normal(size=(2, 2))
        anchor_left = ["l0", "l1", "l2"]
        anchor_right = ["r0", "r1", "r2"]
        mem_left = ["l0", "lm"]
        mem_right = ["r0", "rm"]
        loss, ga, gb, gs = memory_anchor_loss(
            a, b, np.arange(3), 0.2,
            memory_left=ml, memory_right=mr,
            anchor_left_ids=anchor_left, anchor_right_ids=anchor_right,
            memory_left_ids=mem_left, memory_right_ids=mem_right,
        )
        for arr, grad, name in [(a, ga, "left"), (b, gb, "right")]:
            for index in np.ndindex(arr.shape):
                old = arr[index]
                arr[index] = old + 1e-6
                lp = memory_anchor_loss(
                    a, b, np.arange(3), 0.2,
                    memory_left=ml, memory_right=mr,
                    anchor_left_ids=anchor_left, anchor_right_ids=anchor_right,
                    memory_left_ids=mem_left, memory_right_ids=mem_right,
                )[0]
                arr[index] = old - 1e-6
                lm = memory_anchor_loss(
                    a, b, np.arange(3), 0.2,
                    memory_left=ml, memory_right=mr,
                    anchor_left_ids=anchor_left, anchor_right_ids=anchor_right,
                    memory_left_ids=mem_left, memory_right_ids=mem_right,
                )[0]
                arr[index] = old
                self.assertAlmostEqual(grad[index], (lp - lm) / 2e-6, places=6, msg=name)
        self.assertAlmostEqual(
            gs,
            (
                memory_anchor_loss(
                    a, b, np.arange(3), 0.2 + 1e-6,
                    memory_left=ml, memory_right=mr,
                    anchor_left_ids=anchor_left, anchor_right_ids=anchor_right,
                    memory_left_ids=mem_left, memory_right_ids=mem_right,
                )[0]
                - memory_anchor_loss(
                    a, b, np.arange(3), 0.2 - 1e-6,
                    memory_left=ml, memory_right=mr,
                    anchor_left_ids=anchor_left, anchor_right_ids=anchor_right,
                    memory_left_ids=mem_left, memory_right_ids=mem_right,
                )[0]
            ) / 2e-6,
            places=6,
        )
        unmasked = memory_anchor_loss(
            a, b, np.arange(3), 0.2,
            memory_left=ml, memory_right=mr,
            anchor_left_ids=anchor_left, anchor_right_ids=anchor_right,
            memory_left_ids=mem_left, memory_right_ids=mem_right,
            exclude_same_identity=False,
        )[0]
        self.assertNotAlmostEqual(loss, unmasked, places=6)

    def test_empty_batch_does_not_advance(self):
        state = State.fresh(4, 3, 5, 2, seed=125)
        before = state.fingerprint()
        ref = {k: v.copy() for k, v in state.params.items()}
        bank = MemoryBank(4)
        trainer = MemoryTrainer(3)
        result = trainer.step(state, ref, bank, [], counts=[0, 0, 0])
        self.assertEqual(state.fingerprint(), before)
        self.assertEqual(result.report["skipped"], True)
        self.assertEqual(bank.order, ())
        for k in state.params:
            np.testing.assert_array_equal(result.reference_params[k], ref[k])

    def test_distributed_matches_reference_small(self):
        batches = tiny_workload(steps=2, batch=8)
        expected = run_reference_memory(
            batches, seed=125, hidden=4, embedding=2, retention=0.9, capacity=4
        )
        state = State.fresh(4, 3, 4, 2, seed=125)
        ref = {k: v.copy() for k, v in state.params.items()}
        bank = MemoryBank(4)
        with MemoryTrainer(3, capacity=4, retention=0.9, timeout=30) as trainer:
            for t, batch in enumerate(batches):
                result = trainer.step(state, ref, bank, batch, counts=[3, 3, 2])
                exp = expected.trajectory[t]
                for k in state.params:
                    np.testing.assert_allclose(
                        result.state.params[k], exp.state.params[k], atol=1e-12, rtol=0
                    )
                    np.testing.assert_allclose(
                        result.reference_params[k], exp.reference_params_after[k], atol=1e-12, rtol=0
                    )
                    np.testing.assert_allclose(
                        result.report["gradients"][k], exp.gradients[k], atol=1e-12, rtol=0
                    )
                expected_order = [item.step for item in expected.trajectory[: t + 1]]
                self.assertEqual(result.report["memory_order_after"], expected_order)
                state = result.state
                ref = result.reference_params
        self.assertEqual(bank.order, (1, 2))

    def test_failed_confirmation_then_retry_is_single_entry(self):
        batches = tiny_workload(steps=1, batch=8)
        state = State.fresh(4, 3, 4, 2, seed=125)
        ref = {k: v.copy() for k, v in state.params.items()}
        bank = MemoryBank(4)
        with MemoryTrainer(3, capacity=4, retention=0.9, timeout=30) as trainer:
            with self.assertRaises(MemoryConfirmationError):
                trainer.step(state, ref, bank, batches[0], counts=[3, 3, 2], fail_after_update=True)
            self.assertEqual(state.step, 0)
            self.assertEqual(bank.order, ())
            result = trainer.step(state, ref, bank, batches[0], counts=[3, 3, 2])
            self.assertEqual(result.state.step, 1)
            self.assertEqual(bank.order, (1,))
            _, added = bank.add(1, result.entry)
            self.assertFalse(added)
            self.assertEqual(bank.order, (1,))

    def test_worker_crash_does_not_advance_and_retry(self):
        batches = tiny_workload(steps=1, batch=8)
        state = State.fresh(4, 3, 4, 2, seed=125)
        before = state.fingerprint()
        ref = {k: v.copy() for k, v in state.params.items()}
        bank = MemoryBank(4)
        with MemoryTrainer(3, capacity=4, retention=0.9, timeout=30) as trainer:
            with self.assertRaises(RuntimeError):
                trainer.step(state, ref, bank, batches[0], counts=[3, 3, 2], crash_rank=1)
            self.assertEqual(state.fingerprint(), before)
            self.assertEqual(bank.order, ())
            result = trainer.step(state, ref, bank, batches[0], counts=[3, 3, 2])
            self.assertEqual(result.state.step, 1)
            self.assertEqual(bank.order, (1,))
            self.assertEqual(len(set(result.report["worker_pids"])), 3)

    def test_memory_checkpoint_roundtrip_and_boundary(self):
        batches = tiny_workload(steps=2, batch=8)
        run = run_reference_memory(
            batches, seed=125, hidden=4, embedding=2, retention=0.95, capacity=4
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            save_memory_checkpoint(path, run.final_state, run.final_reference_params, run.bank, 0.95, "workload")
            state, ref, bank, meta = load_memory_checkpoint(path)
            self.assertEqual(state.fingerprint(), run.final_state.fingerprint())
            self.assertEqual(bank.order, run.bank.order)
            self.assertEqual(meta["retention"], 0.95)
            np.testing.assert_allclose(ref["left_w1"], run.final_reference_params["left_w1"])
            np.testing.assert_allclose(
                bank.get(2).records[0].left_vector,
                run.bank.get(2).records[0].left_vector,
                atol=0,
                rtol=0,
            )

            fresh = State.fresh(4, 3, 4, 2, seed=125)
            zero_grad = {k: np.zeros_like(v) for k, v in fresh.params.items()}
            advanced = commit(fresh, zero_grad, 0.0)
            empty_bank = MemoryBank(4)
            with self.assertRaises(ValueError):
                save_memory_checkpoint(Path(directory) / "bad.json", advanced, fresh.params, empty_bank, 0.9)


if __name__ == "__main__":
    unittest.main()
