"""How much sooner a fit ends when more processes share it, on made-up data.

    python benchmarks/scaling.py ridge --processes 1 2 4 8
    python benchmarks/scaling.py population --processes 1 2 4 8 --growing
    python benchmarks/scaling.py network --processes 1 2 4 --device cuda

`ridge` runs the native trainer, `build/ridge_train`, on a file of rows.
`population` fits an ensemble of networks, and `network` trains one network in
blocks, both through the launcher. All process counts get the same work, or with
`--growing` as much for each process: rows, networks, or samples of the batch.
Ridge fits run on the processor alone. The others also run on a GPU, which the
processes of one machine share when it has only one.

Where the system lets a program choose its processors, as Linux does, each
process gets a processor core of its own, and two threads of one core are never
both used; more processes than cores are refused. The counts take turns, round
after round, so that a machine that slows down slows them all.

Each run prints a line of JSON. `seconds` is what a user waits for: for
`ridge` the whole command, with reading the rows and starting the processes,
and for the others the fit alone. `cpu_seconds` is what all processes of the
run used together. `result` is a digest of the losses or of the checkpoint. A
population's does not depend on the number of processes. That of the other two
does in the last digits, so `difference` gives the largest absolute difference
of their weights from those of the first run.
"""
from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
from random import Random
import resource
import struct
import subprocess
import sys
import tempfile
import time
from typing import TYPE_CHECKING

from elisa_learn import available_devices
from elisa_learn.estimation import RidgeLearner

from elisa_le_distributed import DataParallelNetwork, DistributedPopulation, ProcessGroup

if TYPE_CHECKING:
    from elisa_le_distributed._types import Dynamics

RIDGE_PROGRAM = Path(__file__).resolve().parents[1] / "build" / "ridge_train"
PENALTY = .5
OUTPUTS = 8
# The file repeats this many different rows.
DIFFERENT_ROWS = 4096
BATCH = 16
STEPS = 200
WIDTHS = (16, 64, 64, 4)
DYNAMICS: Dynamics = {"dt": .2, "tau_m": .5, "tau_r": .5}


def cores() -> list[int]:
    """One processor of every core this program may use, or nothing where the system does not say."""
    if not hasattr(os, "sched_getaffinity"):
        return []
    first = {}
    for processor in sorted(os.sched_getaffinity(0)):
        siblings = Path(f"/sys/devices/system/cpu/cpu{processor}/topology/thread_siblings_list")
        first.setdefault(siblings.read_text() if siblings.exists() else str(processor), processor)
    return list(first.values())


def write_rows(path: Path, width: int, rows: int) -> None:
    random = Random(0)
    different = [array("d", [random.gauss(0, 1) for _ in range(width + OUTPUTS)]).tobytes()
                 for _ in range(min(rows, DIFFERENT_ROWS))]
    if sys.byteorder == "big":
        raise SystemExit("a rows file is little-endian, and so must be this machine")
    with path.open("wb") as file:
        file.write(b"ELROWS01" + struct.pack("<3Q", width, OUTPUTS, rows))
        whole, rest = divmod(rows, len(different))
        for _ in range(whole):
            file.write(b"".join(different))
        file.write(b"".join(different[:rest]))


def used() -> float:
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return children.ru_utime + children.ru_stime


def ridge(processes: int, rows: Path, checkpoint: Path) -> tuple[float, str, list[float]]:
    begun = time.perf_counter()
    subprocess.run([RIDGE_PROGRAM, rows, checkpoint, "--penalty", str(PENALTY), "--processes", str(processes)],
                   check=True)
    seconds = time.perf_counter() - begun
    weights = list(RidgeLearner.load(checkpoint).coefficients())
    return seconds, hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:16], weights


def launched(fit: str, processes: int, size: int, passes: int, device: str) -> tuple[float, str, list[float]]:
    """A fit by processes of this script, which the launcher starts."""
    command = [sys.executable, "-m", "elisa_le_distributed.launch", "--processes", str(processes), __file__,
               fit, "--process-of", str(size), "--passes", str(passes), "--device", device]
    finished = json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout)
    return finished["seconds"], finished["result"], finished["weights"]


def frames(batch: int, width: int) -> list[memoryview[float]]:
    """One made-up frame for every step, a row for every sample."""
    random = Random(width)
    steps = [array("f", [random.uniform(-1, 1) for _ in range(batch * width)]) for _ in range(STEPS)]
    return [memoryview(step).cast("B").cast("f", (batch, width)) for step in steps]


def process(fit: str, size: int, passes: int, device: str) -> None:
    """What each process of a launched fit does. Rank 0 prints how long the slowest one took."""
    with ProcessGroup.from_environment() as group:
        if own := cores():
            os.sched_setaffinity(0, {own[group.rank]})
        weights: list[float] = []
        batch = BATCH if fit == "population" else size
        inputs, targets = frames(batch, WIDTHS[0]), frames(batch, WIDTHS[-1])
        if fit == "population":
            members = DistributedPopulation.from_widths(size, BATCH, WIDTHS, group=group, device=device, seed=0,
                                                        activation="tanh")
            group.barrier()
            begun = time.perf_counter()
            losses: list[object] = list(members.fit([inputs] * size, [targets] * size, epochs=passes, eta=.001,
                                                    **DYNAMICS))
        else:
            network = DataParallelNetwork.from_widths(size, WIDTHS, group=group, device=device, seed=0,
                                                      activation="tanh")
            group.barrier()
            begun = time.perf_counter()
            losses = [network.train_blocks(inputs, targets, block=20, eta=.01, momentum=.5, **DYNAMICS)
                      for _ in range(passes)]
        group.barrier()
        seconds = time.perf_counter() - begun
        if fit == "network":
            weights = [value for layer in network.state_dict()["layers"] for value in layer["weights"]]
        if group.rank == 0:
            digest = hashlib.sha256(repr(losses).encode()).hexdigest()[:16]
            print(json.dumps({"seconds": seconds, "result": digest, "weights": weights}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fit", choices=("ridge", "population", "network"))
    parser.add_argument("--processes", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--growing", action="store_true", help="give each process this much work instead of all together")
    parser.add_argument("--width", type=int, default=256, help="the features of a ridge fit")
    parser.add_argument("--rows", type=int, default=131072, help="the rows of a ridge fit")
    parser.add_argument("--networks", type=int, default=32, help="the networks of a population")
    parser.add_argument("--passes", type=int, default=20, help="how often a population sees its data")
    parser.add_argument("--samples", type=int, default=64, help="the batch of the network")
    parser.add_argument("--device", default="cpu", choices=available_devices(), help="what networks learn on")
    parser.add_argument("--process-of", type=int, help=argparse.SUPPRESS)
    chosen = parser.parse_args()
    if chosen.process_of:
        process(chosen.fit, chosen.process_of, chosen.passes, chosen.device)
        return
    if chosen.fit == "ridge" and chosen.device != "cpu":
        parser.error("ridge fits run on the processor alone")
    own = cores()
    if own and max(chosen.processes) > len(own):
        parser.error(f"this program may use {len(own)} cores")
    first: list[float] = []
    with tempfile.TemporaryDirectory() as folder:
        for repeat in range(chosen.repeats):
            for processes in chosen.processes:
                work = processes if chosen.growing else 1
                if own:
                    os.sched_setaffinity(0, own[:processes])
                before = used()
                if chosen.fit == "ridge":
                    rows = Path(folder) / f"{chosen.rows * work}.rows"
                    if not rows.exists():
                        write_rows(rows, chosen.width, chosen.rows * work)
                    seconds, result, weights = ridge(processes, rows, Path(folder) / "fit.ridge")
                else:
                    size = chosen.networks if chosen.fit == "population" else chosen.samples
                    seconds, result, weights = launched(chosen.fit, processes, size * work, chosen.passes,
                                                        chosen.device)
                line = {"fit": chosen.fit, "device": chosen.device, "growing": chosen.growing,
                        "processes": processes, "repeat": repeat,
                        "seconds": round(seconds, 4), "cpu_seconds": round(used() - before, 3), "result": result}
                if weights and not chosen.growing:
                    first = first or weights
                    line["difference"] = max(abs(one - other) for one, other in zip(first, weights))
                print(json.dumps(line), flush=True)
        if own:
            os.sched_setaffinity(0, own)


if __name__ == "__main__":
    main()
