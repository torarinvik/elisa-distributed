"""Train one network on a batch of signals shared out among processes, and print how its loss falls.

Each of the batch's streams carries two sine waves of its own phases, and
the network learns to output their product as the waves go by. Start the
script through the launcher, which runs one copy of it for each process:

    python -m elisa_le_distributed.launch --processes 2 examples/data_parallel.py --device metal

Each process trains on its share of the batch's streams and keeps a copy of
the network's parameters. After every block of steps the processes add up
their gradients, so every copy takes the same step. Rank 0 prints the loss
after each pass and the loss on streams the network has not seen, which
come out as a single process trained on the whole batch prints them, to the
digits shown, however many processes share the work.
"""
import argparse
from math import sin

from elisa_latent_equilibrium import available_devices
from elisa_le_distributed import DataParallelNetwork, ProcessGroup

BATCH = 16
STEPS = 400
PASSES = 4
SETTINGS = {"block": 20, "dt": 0.1, "tau_m": 0.3, "tau_r": 0.3, "eta": 0.02, "momentum": 0.5}
DYNAMICS = {name: SETTINGS[name] for name in ("dt", "tau_m", "tau_r")}


def streams(first_stream, steps):
    """Inputs and targets for `steps` steps of the batch's streams, numbered from `first_stream`: two waves in, their
    product out."""
    def waves(stream, step):
        time = SETTINGS["dt"] * step
        return sin(1.1 * time + 0.7 * stream), sin(0.4 * time + 1.9 * stream)

    inputs = [[list(waves(first_stream + row, step)) for row in range(BATCH)] for step in range(steps)]
    targets = [[[first * second] for first, second in row] for row in inputs]
    return inputs, targets


def main(device):
    with ProcessGroup.from_environment() as group:
        network = DataParallelNetwork.from_widths(BATCH, (2, 24, 1), group=group, seed=7, device=device,
                                                  activation="tanh")
        inputs, targets = streams(0, STEPS)
        for number in range(PASSES):
            network.reset_state()
            loss = network.train_blocks(inputs, targets, **SETTINGS)
            if group.is_root:
                print(f"pass {number + 1}: training loss {loss:.4f}")
        network.reset_state()
        held_out = network.evaluate(*streams(BATCH, STEPS), **DYNAMICS)
        if group.is_root:
            print(f"loss on unseen streams {held_out:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    gpus = [device for device in available_devices() if device != "cpu"]
    parser.add_argument("--device", choices=gpus, default=gpus[0] if gpus else None,
                        help="the GPU each process learns on; block learning needs one")
    arguments = parser.parse_args()
    if arguments.device is None:
        parser.error("block learning needs a GPU: build the core library's Metal, CUDA or ROCm backend")
    main(arguments.device)
