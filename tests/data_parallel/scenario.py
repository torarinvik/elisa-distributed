"""One network's block learning, written once for a MultilayerGLE and a DataParallelNetwork alike.

The tests run it in one process on a MultilayerGLE, and through the
launcher on a DataParallelNetwork, and compare the losses of every block.
"""
from __future__ import annotations

from math import sin
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn import BlockPause, MultilayerGLE
    from elisa_le_distributed import DataParallelNetwork
    from elisa_le_distributed._types import BlockSettings, NetworkOptions

BATCH = 8
WIDTHS = (3, 10, 2)
SEED = 3
OPTIONS: NetworkOptions = {"activation": "tanh"}
# Twenty blocks of five steps, over two calls, so that the calibrated boundary's gains carry from call to call.
CALLS = (60, 40)
SETTINGS: dict[str, BlockSettings] = {
    # Plain steps with momentum, on the calibrated boundary.
    "momentum": {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.05, "momentum": 0.5},
    # Gauss-Newton steps, which probe every block and replay it under the trust region.
    "gauss_newton": {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.5, "optimizer": "gauss_newton",
                     "probe_every": 1, "trust": True},
    # Empirical Fisher steps, whose curvature folds the gradient the processes summed, with no probe.
    "empirical_fisher": {"block": 5, "dt": 0.1, "tau_m": 0.4, "tau_r": 0.3, "eta": 0.5,
                         "optimizer": "empirical_fisher", "probe_every": 1, "trust": True},
}


def frames(first: int, steps: int) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Inputs and targets for steps `first` to `first + steps` of every sample of the whole batch."""
    inputs = [[[sin(0.7 * step + 1.3 * sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
              for step in range(first, first + steps)]
    targets = [[[0.5 * sin(0.3 * step + 2.0 * sample + output) for output in range(WIDTHS[-1])]
                for sample in range(BATCH)] for step in range(first, first + steps)]
    return inputs, targets


def unmoved(pause: BlockPause) -> None:
    """A hook that changes nothing, which only Python can call."""


def trained(model: MultilayerGLE | DataParallelNetwork, settings: str, calls: Sequence[int] = CALLS, first: int = 0,
            after_call: Callable[[int], None] | None = None) -> dict[str, list[float]]:
    """Train `model` for the steps `calls` lists, from step `first` on, and return each block's loss and each
    call's. `after_call(number)` runs after each call. The processor's blocks do not pause to tell their losses, so
    there every block is a call."""
    blocks: list[float] = []
    returned: list[float] = []

    def seen(pause: BlockPause) -> None:
        if pause.kind == "gradient":
            blocks.append(pause.losses[0])

    for number, steps in enumerate(calls):
        if model.device == "cpu":
            length = SETTINGS[settings]["block"]
            found = [model.train_blocks(*frames(start, length), **SETTINGS[settings])
                     for start in range(first, first + steps, length)]
            blocks.extend(found)
            returned.append(sum(found) / len(found))
        else:
            inputs, targets = frames(first, steps)
            returned.append(model.train_blocks(inputs, targets, before_step=seen, **SETTINGS[settings]))
        first += steps
        if after_call is not None:
            after_call(number)
    return {"blocks": blocks, "returned": returned}
