"""The distributed side of the DataParallelNetwork tests, run by the launcher:

    worker.py train SETTINGS DEVICE FOLDER    trains from scratch, saving after each call
    worker.py resume SETTINGS DEVICE FOLDER   loads FOLDER/first.json and trains the second call
    worker.py python SETTINGS DEVICE FOLDER   trains with sums that Python takes, block by block
    worker.py hooked SETTINGS DEVICE FOLDER   trains in the library with a hook
    worker.py native SETTINGS DEVICE FOLDER   trains in the library, leaving a checkpoint after the first call
    worker.py checkpoint SETTINGS DEVICE FOLDER   goes on from that checkpoint

Each process writes what it saw to FOLDER/<rank>.json: the losses, and a
fingerprint of its parameters, which every process should share.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

from data_parallel import scenario
from elisa_le_distributed import DataParallelNetwork, ProcessGroup


def fingerprint(network: DataParallelNetwork) -> str:
    layers = network.local.state_dict()["layers"]
    return hashlib.sha256(json.dumps([[layer["weights"], layer["bias"]] for layer in layers]).encode()).hexdigest()


def main(step: str, settings: str, device: str, folder: Path) -> None:
    reported: dict[str, Any]
    with ProcessGroup.from_environment(timeout=120) as group:
        if step == "train":
            network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=device,
                                                      seed=scenario.SEED, **scenario.OPTIONS)
            saved = ("first.json", "final.json")
            reported = scenario.trained(network, settings, after_call=lambda number: network.save(folder / saved[number]))
        elif step in ("python", "hooked", "native", "checkpoint"):
            network = DataParallelNetwork.from_widths(scenario.BATCH, scenario.WIDTHS, group=group, device=device,
                                                      seed=scenario.SEED, **scenario.OPTIONS)
            left = step == "checkpoint"
            if left:
                network.resume(folder / "first.blocks")
            reported = {"returned": []}
            for number, first in enumerate((0, scenario.CALLS[0])):
                if left and number == 0:
                    continue
                inputs, targets = scenario.frames(first, scenario.CALLS[number])
                if step == "python":
                    loss = scenario.summed_in_python(network, inputs, targets, **scenario.SETTINGS[settings])
                else:
                    loss = network.train_blocks(inputs, targets, before_step=scenario.unmoved if step == "hooked" else None,
                                                **scenario.SETTINGS[settings])
                reported["returned"].append(loss)
                if step == "native" and number == 0:
                    network.checkpoint(folder / "first.blocks")
        else:
            network = DataParallelNetwork.load(folder / "first.json", group=group, device=device)
            reported = scenario.trained(network, settings, calls=scenario.CALLS[1:], first=scenario.CALLS[0])
        reported["parameters"] = fingerprint(network)
        reported["samples"] = [network.samples.start, network.samples.stop]
        (folder / f"{group.rank}.json").write_text(json.dumps(reported))


if __name__ == "__main__":
    step, settings, device, folder = sys.argv[1:]
    main(step, settings, device, Path(folder))
