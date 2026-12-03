"""The distributed side of the DataParallelNetwork tests, run by the launcher:

    worker.py train SETTINGS DEVICE FOLDER    trains from scratch, saving after each call
    worker.py resume SETTINGS DEVICE FOLDER   loads FOLDER/first.json and trains the second call

Each process writes what it saw to FOLDER/<rank>.json: the losses, and a
fingerprint of its parameters, which every process should share.
"""
import hashlib
import json
from pathlib import Path
import sys

from data_parallel import scenario
from elisa_le_distributed import DataParallelNetwork, ProcessGroup


def fingerprint(network):
    layers = network.local.state_dict()["layers"]
    return hashlib.sha256(json.dumps([[layer["weights"], layer["bias"]] for layer in layers]).encode()).hexdigest()


def main(step, settings, device, folder):
    folder = Path(folder)
    with ProcessGroup.from_environment(timeout=120) as group:
        if step == "train":
            network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=device,
                                                      **scenario.OPTIONS)
            saved = ("first.json", "final.json")
            reported = scenario.trained(network, settings, after_call=lambda number: network.save(folder / saved[number]))
        else:
            network = DataParallelNetwork.load(folder / "first.json", group=group, device=device)
            reported = scenario.trained(network, settings, calls=scenario.CALLS[1:], first=scenario.CALLS[0])
        reported["parameters"] = fingerprint(network)
        reported["samples"] = [network.samples.start, network.samples.stop]
        (folder / f"{group.rank}.json").write_text(json.dumps(reported))


if __name__ == "__main__":
    main(*sys.argv[1:])
