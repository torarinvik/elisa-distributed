"""Train one network on a batch of signals shared out among processes, and print how its loss falls.

Each of the batch's streams carries two sine waves of its own phases, and
the network learns to output their product as the waves go by. Start the
script through the launcher, which runs one copy of it for each process:

    python -m elisa_le_distributed.launch --processes 2 examples/data_parallel.py --device auto

Each process trains on its share of the batch's streams and keeps a copy of
the network's parameters. After every block of steps the processes add up
their gradients, so every copy takes the same step. Rank 0 prints the loss
after each pass and the loss on streams the network has not seen, which
come out as a single process trained on the whole batch prints them, to the
digits shown, however many processes share the work.
"""
from __future__ import annotations

import argparse
from math import sin

from elisa_learn import available_devices
from elisa_le_distributed import DataParallelNetwork, ProcessGroup

BATCH = 16
STEPS = 400
PASSES = 4
TIME_STEP = 0.1
TIME_CONSTANT = 0.3


def streams(first_stream: int, steps: int) -> tuple[list[list[list[float]]], list[list[list[float]]]]:
    """Inputs and targets for `steps` steps of the batch's streams, numbered from `first_stream`: two waves in, their
    product out."""
    def waves(stream: int, step: int) -> tuple[float, float]:
        time = TIME_STEP * step
        return sin(1.1 * time + 0.7 * stream), sin(0.4 * time + 1.9 * stream)

    inputs = [[list(waves(first_stream + row, step)) for row in range(BATCH)] for step in range(steps)]
    targets = [[[first * second] for first, second in row] for row in inputs]
    return inputs, targets


def main(device: str) -> None:
    with ProcessGroup.from_environment() as group:
        network = DataParallelNetwork.from_widths(BATCH, (2, 24, 1), group=group, seed=7, device=device,
                                                  activation="tanh")
        inputs, targets = streams(0, STEPS)
        for number in range(PASSES):
            network.reset_state()
            loss = network.train_blocks(inputs, targets, block=20, dt=TIME_STEP, tau_m=TIME_CONSTANT, tau_r=TIME_CONSTANT,
                                        eta=0.02, momentum=0.5)
            if group.is_root:
                print(f"pass {number + 1}: training loss {loss:.4f}")
        network.reset_state()
        held_out = network.evaluate(*streams(BATCH, STEPS), dt=TIME_STEP, tau_m=TIME_CONSTANT, tau_r=TIME_CONSTANT)
        if group.is_root:
            print(f"trained on {network.device}")
            print(f"loss on unseen streams {held_out:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__ and __doc__.splitlines()[0])
    parser.add_argument("--device", choices=("auto", *available_devices()), default="auto",
                        help="what each process learns on; auto takes a GPU where there is one")
    main(parser.parse_args().device)
