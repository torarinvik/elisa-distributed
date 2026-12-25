"""One network's block learning, written once for a MultilayerGLE and a DataParallelNetwork alike.

The tests run it in one process on a MultilayerGLE, and through the
launcher on a DataParallelNetwork, and compare the losses of every block.
"""
from __future__ import annotations

from array import array
from math import sin
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elisa_learn import BlockPause, MultilayerGLE
    from elisa_le_distributed import DataParallelNetwork, ProcessGroup
    from elisa_le_distributed._types import BlockSettings, NetworkOptions
    from typing_extensions import Unpack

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
    """A hook that changes nothing."""


def halving(pause: BlockPause) -> None:
    """Halves every gradient that waits for its step."""
    if pause.kind == "gradient":
        pause.set_gradient([value / 2 for value in pause.gradient()])


def added_up(group: ProcessGroup, share: int, batch: int, gradient: array[float], calibration: array[float], loss: float) -> float:
    """The loss of the whole batch, of which this process has `share` samples. `gradient` and `calibration` become the group's."""
    neurons = len(calibration) // 3
    sums = array("d", [*(value * share for value in gradient), *calibration[:2 * neurons], loss * share])
    group.all_reduce_sum_into(sums)
    gradient[:] = array("f", [total / batch for total in sums[:len(gradient)]])
    products, squares = (array("f", sums[len(gradient) + first:len(gradient) + first + neurons]) for first in (0, neurons))
    gains = array("f", [product / square if square > 0 else gain
                        for product, square, gain in zip(products, squares, calibration[2 * neurons:])])
    running = products + squares if group.is_root else array("f", bytes(8 * neurons))
    calibration[:] = running + gains
    return sums[-1] / batch


def summed_in_python(network: DataParallelNetwork, inputs: list[list[list[float]]], targets: list[list[list[float]]],
                     **settings: Unpack[BlockSettings]) -> float:
    """What `network.train_blocks` does, with Python adding up each block's numbers: the reference for the library.

    Each process's gradient and loss are means over its own samples, so each counts by its number of samples. The calibrated
    boundary's running sums are sums over samples already. They stay whole on rank 0 and are zero elsewhere, so that the
    next block counts the earlier ones once.
    """
    own = slice(network.samples.start, network.samples.stop)

    def exchanged(pause: BlockPause) -> None:
        gradient = pause.gradient() if pause.kind != "replay" else array("f")
        calibration = pause.calibration() if pause.kind == "gradient" else array("f")
        pause.losses = [added_up(network.group, len(network.samples), network.batch, gradient, calibration, pause.losses[0])]
        if gradient:
            pause.set_gradient(gradient)
        if calibration:
            pause.set_calibration(calibration)

    return network.local.train_blocks([frame[own] for frame in inputs], [frame[own] for frame in targets], before_step=exchanged,
                                      first_sample=network.samples.start, whole_batch=network.batch, **settings)


def trained(model: MultilayerGLE | DataParallelNetwork, settings: str, calls: Sequence[int] = CALLS, first: int = 0,
            after_call: Callable[[int], None] | None = None) -> dict[str, list[float]]:
    """Train `model` for the steps `calls` lists, from step `first` on, and return each block's loss and each
    call's. `after_call(number)` runs after each call."""
    blocks: list[float] = []
    returned: list[float] = []

    def seen(pause: BlockPause) -> None:
        if pause.kind == "gradient":
            blocks.append(pause.losses[0])

    for number, steps in enumerate(calls):
        inputs, targets = frames(first, steps)
        returned.append(model.train_blocks(inputs, targets, before_step=seen, **SETTINGS[settings]))
        first += steps
        if after_call is not None:
            after_call(number)
    return {"blocks": blocks, "returned": returned}
