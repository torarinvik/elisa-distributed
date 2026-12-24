"""What a shared network's checkpoint brings of a curvature, on the processor and on a GPU."""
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
        """A single process on a GPU trains without the library of shared blocks."""
        fisher = scenario.SETTINGS["empirical_fisher"]
        for calls in ([CURVED, CURVED], [fisher, fisher], [CURVED, PLAIN, CURVED], [AVERAGED, CURVED, AVERAGED, CURVED],
                      [LITTLE_DAMPING, LITTLE_DAMPING], [CURVED, AVERAGED, CURVED]):
            for hook in (None, scenario.unmoved, scenario.halving):
                for processes in (1, 2):
                    with self.subTest(calls=[call.get("optimizer", "sgd") for call in calls], hook=hook, processes=processes):
                        stops = len(calls) // 2
                        self.assertEqual(self.outcomes(processes, calls, stops, hook), self.outcomes(processes, calls, None, hook))


@unittest.skipUnless(DEVICE, "needs a GPU: build the core library's Metal, CUDA or ROCm backend")
class DeviceCurvatureTest(ProcessorCurvatureTest):
    device = DEVICE or "cpu"


if __name__ == "__main__":
    unittest.main()
