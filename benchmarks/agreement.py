"""How far the weights of a network that several processes train lie from those of one that a single process trains.

    python benchmarks/agreement.py --processes 2 4 8 --device cpu

Every kind of step begins with a new network and trains it for 24 blocks on made-up data, once in a single process and
once in every group. Networks train in FP32, whatever the device, so their last digits differ. This measures no time:
the processes of a group are threads of this program.

Steps along a curvature are taken with and without a trust region and a bound on each step, since both keep the steps
short, and what the last digits come to depends on that.

Each line of JSON gives, for one kind of step, the largest and the mean absolute difference of a weight over all groups
and networks, the largest weight, and how many of the trainings diverged. Those are in no other number.
"""
from __future__ import annotations

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import json
from random import Random
import socket
from typing import TYPE_CHECKING

from elisa_learn import available_devices

from elisa_le_distributed import DataParallelNetwork, ProcessGroup

if TYPE_CHECKING:
    from collections.abc import Iterator

    from elisa_le_distributed._types import BlockSettings

BATCH = 12
WIDTHS = (6, 20, 5)
BLOCK = 5
BLOCKS = 24
DYNAMICS: BlockSettings = {"block": BLOCK, "dt": .1, "tau_m": .4, "tau_r": .3}
PLAIN: dict[str, BlockSettings] = {
    "plain": {"eta": .05},
    "momentum": {"eta": .05, "momentum": .5},
    "adam": {"eta": .005, "optimizer": "adam"},
}
CURVED: dict[str, BlockSettings] = {
    "gauss_newton": {"eta": .5, "optimizer": "gauss_newton", "probe_every": 1, "damping": .1, "damping_floor": .01},
    "empirical_fisher": {"eta": .5, "optimizer": "empirical_fisher", "probe_every": 1, "damping": .1, "damping_floor": .01},
}
# On the processor alone: a GPU inverts the factors in single precision and needs a larger floor.
LITTLE_DAMPING: BlockSettings = {**CURVED["empirical_fisher"], "damping": 1e-5, "damping_floor": 1e-5}
STEP_BOUND = .005


def frames(random: Random, width: int) -> memoryview[float]:
    shape = BLOCK * BLOCKS, BATCH, width
    return memoryview(array("f", (random.uniform(-1, 1) for _ in range(shape[0] * BATCH * width)))).cast("B").cast("f", shape)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def trained(processes: int, settings: BlockSettings, seed: int, device: str) -> array[float]:
    """The weights that a new network has after its blocks, whose samples the processes share."""
    random, port = Random(seed), free_port()
    inputs, targets = frames(random, WIDTHS[0]), frames(random, WIDTHS[-1])

    def run(rank: int) -> array[float]:
        with ProcessGroup(rank, processes, port=port) as group:
            network = DataParallelNetwork.from_widths(BATCH, WIDTHS, group=group, device=device, seed=seed, activation="tanh")
            network.train_blocks(inputs, targets, **DYNAMICS, **settings)
            return array("d", (value for layer in network.state_dict()["layers"] for value in layer["weights"]))

    with ThreadPoolExecutor(processes) as pool:
        return next(iter(pool.map(run, range(processes))))


def kinds(device: str) -> Iterator[tuple[str, BlockSettings]]:
    """Every kind of step that the device can take, and its settings."""
    yield from PLAIN.items()
    curved = {**CURVED, "empirical_fisher, damping 1e-5": LITTLE_DAMPING} if device == "cpu" else CURVED
    for name, settings in curved.items():
        for trust in (True, False):
            for bound in (STEP_BOUND, None):
                yield f"{name}, trust {trust}, step bound {bound}", {**settings, "trust": trust, "step_bound": bound}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processes", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--networks", type=int, default=5, help="how many networks each kind of step trains")
    parser.add_argument("--device", default="cpu", choices=available_devices())
    chosen = parser.parse_args()
    for kind, settings in kinds(chosen.device):
        apart, largest, diverged = array("d"), 0., 0
        for seed in range(chosen.networks):
            try:
                alone, *others = [trained(processes, settings, seed, chosen.device) for processes in (1, *chosen.processes)]
            except FloatingPointError:
                diverged += 1
                continue
            largest = max(largest, *map(abs, alone))
            for other in others:
                apart.extend(abs(one - two) for one, two in zip(alone, other, strict=True))
        print(json.dumps({"steps": kind, "device": chosen.device, "processes": chosen.processes, "largest": max(apart, default=None),
                          "mean": sum(apart) / len(apart) if apart else None, "weight": largest, "diverged": diverged}), flush=True)


if __name__ == "__main__":
    main()
