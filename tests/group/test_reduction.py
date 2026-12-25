"""Real process groups, independent rows and rank-consistent rejection."""

from __future__ import annotations

import os
import sys
import time
import unittest
from array import array
from ctypes import c_double
from dataclasses import replace
from typing import TYPE_CHECKING

from harness import TIMEOUT, call_with_connections, launched

from elisa_le_distributed import ProcessGroup
from elisa_le_distributed.ridge import (
    ReductionCancelled,
    ReductionError,
    RidgePlan,
    _ridge,
    fit,
)
from group.test_collectives import collectively

if TYPE_CHECKING:
    from ctypes import Array


def lent(values: array[float]) -> tuple[Array[c_double] | None, int]:
    """`values` as a view that the library may write to."""
    return ((c_double * len(values)).from_buffer(values) if values else None), len(values)


PLAN = RidgePlan(2, 1, "encoder-a", "output-a", "v1", "batch-a")


def prior() -> tuple[array[float], array[float]]:
    return array("d", [2, 1, 3]), array("d", [1, -1])


def unwanted(upper: array[float], targets: array[float]) -> None:
    """An accumulator that no rank may reach."""
    raise AssertionError("a fit that was refused accumulated rows")


def worker(*, lose_worker: bool = False) -> None:
    with ProcessGroup.from_environment(timeout=TIMEOUT) as group:
        # Uneven shards, including an empty rank. The prior is nontrivial.
        def add(upper: array[float], targets: array[float]) -> None:
            if group.rank:
                _ridge.update(upper, targets, 2, array("d", [1, group.rank]) * group.rank,
                              array("d", [2]) * group.rank)

            if lose_worker and group.rank == 1:
                print("leaving after local accumulation", file=sys.stderr, flush=True)
                os._exit(33)

        timed = hasattr(time, "CLOCK_THREAD_CPUTIME_ID")
        # Only the last rank watches for cancellation. On three processes
        # the fifth vote is after the root has solved both tree levels.
        if group.size == 3:
            votes = 0

            def withdraw() -> bool:
                nonlocal votes
                votes += 1
                return votes == 5

            inputs = prior()
            with unittest.TestCase().assertRaises(ReductionCancelled):
                fit(group, PLAN, group.rank, *inputs, add, tree=True,
                    cancelled=withdraw if group.rank == 2 else None)
            unittest.TestCase().assertEqual(inputs, prior())

        candidate = fit(group, PLAN, group.rank, *prior(), add, measure_cpu=timed)
        paired = fit(group, PLAN, group.rank, *prior(), add, paired=True)
        tree = fit(group, PLAN, group.rank, *prior(), add, tree=True, measure_cpu=timed)
        if not group.is_root:
            assert candidate is None and paired is None and tree is None
            return
        assert candidate is not None and paired is not None and tree is not None
        for other in (tree, paired):
            unittest.TestCase().assertEqual(candidate.upper, other.upper)
            unittest.TestCase().assertEqual(candidate.targets, other.targets)
            unittest.TestCase().assertEqual(candidate.weights, other.weights)
        unittest.TestCase().assertEqual(sum(map(len, tree.tree_cpu_ns)), group.size - 1)
        if timed:
            assert candidate.reduction_cpu_ns is not None
            unittest.TestCase().assertGreaterEqual(candidate.reduction_cpu_ns, 0)
        upper, targets = prior()
        for rank in range(1, group.size):
            _ridge.update(upper, targets, 2, array("d", [1, rank]) * rank, array("d", [2]) * rank)
        weights = array("d", [0, 0])
        _ridge.solve(1, 2, upper, targets, weights)
        for actual, expected in ((candidate.upper, upper), (candidate.targets, targets),
                                 (candidate.weights, weights)):
            unittest.TestCase().assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                unittest.TestCase().assertAlmostEqual(left, right, places=12)


class ReductionTest(unittest.TestCase):
    def test_process_tree(self) -> None:
        for count in (1, 2, 3, 4, 5):
            with self.subTest(count=count):
                result = launched(count, "-c", "from group.test_reduction import worker; worker()")
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_new_group_after_worker_disappears(self) -> None:
        command = "from group.test_reduction import worker; "
        lost = launched(3, "-c", command + "worker(lose_worker=True)")
        self.assertNotEqual(lost.returncode, 0)
        self.assertIn("leaving after local accumulation", lost.stderr)
        # The new workers recreate the same prior and compare against one
        # serial update over each shard, including the interrupted shard.
        retry = launched(3, "-c", command + "worker()")
        self.assertEqual(retry.returncode, 0, retry.stderr)

    def test_tree_relay_and_recovery(self) -> None:
        def run(group: ProcessGroup) -> None:
            local = array("d", [group.rank]) * 262144
            incoming = array("d", [-1]) * len(local)
            call_with_connections(group, "elisa_group_tree", group._ring, 2, group._timeout, 2, *lent(local), *lent(incoming))
            if group.rank in (0, 4):
                self.assertEqual(incoming, array("d", [group.rank + 2]) * len(local))
            self.assertEqual(local[0], group.rank)

            def invalid(triangle: array[float], targets: array[float]) -> None:
                if group.rank == 5:
                    triangle[0] = 0.0

            with self.assertRaisesRegex(ReductionError, "incompatible"):
                fit(group, PLAN, group.rank, *prior(), invalid, tree=group.is_root)
            with self.assertRaisesRegex(ReductionError, "tree reduction"):
                fit(group, PLAN, group.rank, *prior(), invalid, tree=True)
            reference = fit(group, PLAN, group.rank, *prior(), lambda *_: None)
            result = fit(group, PLAN, group.rank, *prior(), lambda *_: None, tree=True)
            self.assertEqual(group.is_root, result is not None)
            if result is not None and reference is not None:
                self.assertEqual(result.weights, reference.weights)
                self.assertEqual(list(map(len, result.tree_cpu_ns)), [3, 0, 1, 0, 2, 0, 0])

        for local in (True, False):
            collectively(7, run, unix_sockets=local)

    def test_pair_failure_and_mode_mismatch_allow_retry(self) -> None:
        def run(group: ProcessGroup) -> None:
            def invalid(triangle: array[float], targets: array[float]) -> None:
                if group.rank == 1:
                    triangle[0] = 0.0

            with self.assertRaisesRegex(ReductionError, "incompatible"):
                fit(group, PLAN, group.rank, *prior(), invalid, paired=group.is_root)
            with self.assertRaisesRegex(ReductionError, "pair reduction"):
                fit(group, PLAN, group.rank, *prior(), invalid, paired=True)
            result = fit(group, PLAN, group.rank, *prior(), lambda *_: None, paired=True)
            self.assertEqual(group.is_root, result is not None)

        collectively(4, run, unix_sockets=False)

    def test_pair_transfer_exceeds_socket_buffers(self) -> None:
        def run(group: ProcessGroup) -> None:
            local = array("d", [group.rank]) * 262144
            right = array("d", [-1]) * (len(local) if group.rank in (0, 2) else 0)
            call_with_connections(group, "elisa_group_pair", group._ring, 2, group._timeout, *lent(local), *lent(right))
            self.assertEqual(right, array("d", [group.rank + 1]) * len(right))
            self.assertEqual(group.all_reduce_sum([group.rank]), (10.0,))

        collectively(5, run, unix_sockets=False)

    def test_mismatches_fail_on_every_rank_before_work(self) -> None:
        def run(group: ProcessGroup) -> None:
            for field, value in (("encoder", "b"), ("alphabet", "b"), ("version", "b"),
                                 ("batch", "b"), ("outputs", 2), ("width", 3),
                                 ("prior", None), ("precision", None), ("duplicate", None)):
                upper, targets = prior()
                plan, shard = PLAN, group.rank
                if group.rank:
                    if field == "prior":
                        targets[0] += 1
                    elif field == "precision":
                        upper = array("f", upper)
                    elif field == "duplicate":
                        shard = 0
                    else:
                        plan = replace(plan, **{field: value})
                with self.assertRaisesRegex(ReductionError, "incompatible"):
                    fit(group, plan, shard, upper, targets, unwanted)

        collectively(2, run)

    def test_failed_fit_does_not_change_prior_or_poison_retry(self) -> None:
        def run(group: ProcessGroup) -> None:
            upper, targets = prior()

            def fail(local: array[float], responses: array[float]) -> None:
                if group.rank == 1:
                    raise RuntimeError("cancelled")

            def invalid(local: array[float], responses: array[float]) -> None:
                if group.rank == 2:
                    responses[0] = float("nan")

            for callback, reason in ((fail, "accumulation"), (invalid, "reduction")):
                with self.assertRaisesRegex(ReductionError, reason):
                    fit(group, PLAN, group.rank, upper, targets, callback)
                self.assertEqual((upper, targets), prior())
            result = fit(group, PLAN, group.rank, upper, targets, lambda *_: None)
            self.assertEqual(group.is_root, result is not None)
            if result is not None:
                for before, after in zip(upper, result.upper):
                    self.assertAlmostEqual(before, after)

        collectively(3, run)

    def test_withdrawal_at_every_boundary_preserves_retry(self) -> None:
        def run(group: ProcessGroup) -> None:
            upper, targets = prior()
            additions = 0

            def append(factor: array[float], projected: array[float]) -> None:
                nonlocal additions
                additions += 1
                _ridge.update(factor, projected, 2, array("d", [1, group.rank]), array("d", [2]))

            for paired, tree, checkpoints in ((False, False, 3), (True, False, 4), (False, True, 5)):
                expected = fit(group, PLAN, group.rank, upper, targets, append, paired=paired, tree=tree)
                for boundary in range(1, checkpoints + 1):
                    additions = 0
                    votes = 0

                    def withdraw(boundary: int = boundary) -> bool:
                        nonlocal votes
                        votes += 1
                        return votes == boundary

                    with self.assertRaises(ReductionCancelled):
                        fit(group, PLAN, group.rank, upper, targets, append, paired=paired, tree=tree,
                            cancelled=withdraw if group.rank == 1 else None)
                    self.assertEqual(additions, int(boundary > 1))
                    self.assertEqual((upper, targets), prior())
                    actual = fit(group, PLAN, group.rank, upper, targets, append,
                                 cancelled=lambda: False, paired=paired, tree=tree)
                    self.assertEqual(actual, expected)

        collectively(3, run)

    def test_probe_failure_is_collective(self) -> None:
        def run(group: ProcessGroup) -> None:
            def broken() -> bool:
                raise RuntimeError("probe failed")

            def no_answer() -> bool:
                return None  # type: ignore[return-value]  # as a careless probe does

            for probe in (broken, no_answer):
                with self.assertRaisesRegex(ReductionError, "probe failed"):
                    fit(group, PLAN, group.rank, *prior(), unwanted,
                        cancelled=probe if group.is_root else None)
            self.assertEqual(group.all_reduce_sum([1]), (2.0,))

        collectively(2, run)
