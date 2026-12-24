"""What a shared network's checkpoint brings of a curvature, on the processor and on a GPU, and where a GPU can't go on along it."""
from __future__ import annotations

from pathlib import Path
import tempfile
from typing import TYPE_CHECKING
import unittest

from elisa_le_distributed import DataParallelNetwork, ProcessGroup
from data_parallel import scenario
from harness import TIMEOUT, block_device, free_port, in_threads

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn import BlockPause
    from elisa_le_distributed._types import BlockSettings

DEVICE = block_device()
STEPS = 20
CURVED = scenario.SETTINGS["gauss_newton"]
PLAIN: BlockSettings = {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.02}
AVERAGED: BlockSettings = {**PLAIN, "momentum": 0.5}
# The processor divides by a curvature with so little damping, also for a network on a GPU.
LITTLE_DAMPING: BlockSettings = {**CURVED, "damping_floor": 5e-4}


class ProcessorCurvatureTest(unittest.TestCase):
    device = "cpu"

    def outcomes(self, processes: int, calls: Sequence[BlockSettings], stops_before: int | None,
                 hook: Callable[[BlockPause], None] | None) -> list[object]:
        """What every process has after the calls: their losses and the network. Another network goes on where the training stops."""
        port = free_port()

        def run(rank: int) -> object:
            with ProcessGroup(rank, processes, port=port, timeout=TIMEOUT) as group:
                def made() -> DataParallelNetwork:
                    return DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=self.device,
                                                           seed=scenario.SEED, **scenario.OPTIONS)

                network, losses = made(), []
                for call, settings in enumerate(calls):
                    if call == stops_before:
                        network.checkpoint(path)
                        network = made()
                        network.resume(path)
                    losses.append(network.train_blocks(*scenario.frames(call * STEPS, STEPS), before_step=hook, **settings))
                return losses, network.state_dict()

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "training"
            return in_threads(processes, run)

    def test_training_goes_on_along_the_curvature_whoever_trains(self) -> None:
        """A single process with a hook trains without the library of shared blocks on a GPU."""
        fisher = scenario.SETTINGS["empirical_fisher"]
        for calls in ([CURVED, CURVED], [fisher, fisher], [CURVED, PLAIN, CURVED], [AVERAGED, CURVED, AVERAGED, CURVED]):
            for hook in (None, scenario.unmoved, scenario.halving):
                for processes in (1, 2):
                    with self.subTest(calls=[call.get("optimizer", "sgd") for call in calls], hook=hook, processes=processes):
                        stops = len(calls) // 2
                        self.assertEqual(self.outcomes(processes, calls, stops, hook), self.outcomes(processes, calls, None, hook))


@unittest.skipUnless(DEVICE, "needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class DeviceCurvatureTest(ProcessorCurvatureTest):
    device = DEVICE or "cpu"

    def refused(self, calls: Sequence[BlockSettings], stops_before: int, reason: str) -> None:
        for hook in (None, scenario.unmoved):
            for processes in (1, 2):
                with self.subTest(hook=hook, processes=processes):
                    for outcome in self.outcomes(processes, calls, stops_before, hook):
                        self.assertIsInstance(outcome, ValueError)
                        self.assertRegex(str(outcome), reason)

    def test_a_curvature_that_the_processor_has_is_not_left_out_of_a_checkpoint(self) -> None:
        self.refused([LITTLE_DAMPING, LITTLE_DAMPING], 1, "takes the curvature from the GPU, and with a damping_floor below 0.001")

    def test_a_curvature_on_the_gpu_is_not_left_for_one_on_the_processor(self) -> None:
        self.refused([CURVED, LITTLE_DAMPING], 1, "is on the GPU, which divides by it only with a damping_floor of 0.001 or more")

    def test_a_refused_floor_leaves_the_checkpoints_curvature_alone(self) -> None:
        inputs, targets = scenario.frames(0, STEPS)
        with tempfile.TemporaryDirectory() as folder, ProcessGroup(0, 1, port=free_port()) as group:
            whole, resumed = (DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=self.device,
                                                              seed=scenario.SEED, **scenario.OPTIONS) for _ in range(2))
            whole.train_blocks(inputs, targets, **CURVED)
            whole.checkpoint(Path(folder) / "training")
            resumed.resume(Path(folder) / "training")
            with self.assertRaisesRegex(ValueError, "damping_floor"):
                resumed.train_blocks(inputs, targets, **LITTLE_DAMPING)
            self.assertEqual(resumed.train_blocks(inputs, targets, **CURVED), whole.train_blocks(inputs, targets, **CURVED))
            self.assertEqual(resumed.state_dict(), whole.state_dict())

    def test_a_curvature_that_new_averages_took_the_place_of_is_missed(self) -> None:
        self.refused([CURVED, AVERAGED, CURVED], 1, "is lost, since the GPU made room for the averages of momentum or Adam")

    def test_a_resumed_network_may_go_on_with_new_averages_alone(self) -> None:
        for outcome in self.outcomes(1, [CURVED, AVERAGED, AVERAGED], 1, None):
            self.assertNotIsInstance(outcome, Exception)


if __name__ == "__main__":
    unittest.main()
