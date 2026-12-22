"""Run by the launcher as `native_worker.py CASE FOLDER`: fits of one DistributedPopulation, natively and in Python.
Each process writes what it reported to FOLDER/<rank>.json."""

import json
import os
import signal
import sys
import threading
from pathlib import Path
from random import Random
from typing import Any

from elisa_learn import DenseGLE, MultilayerGLE

from elisa_le_distributed import (
    DistributedPopulation,
    GroupError,
    ProcessGroup,
    _population,
)

COUNT, BATCH, WIDTHS, FRAMES = 5, 2, (3, 6, 2), 12
TIMING = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
CASES: tuple[dict[str, Any], ...] = (
    {}, {"optimizer": "adam", "eta": 0.01, "shuffle": True, "hold": 3, "seed": 8, "chunk_steps": 5},
    {"momentum": 0.5, "repeat": 3, "chunk_steps": 7, "held": True, "restore_best": True, "patience": 2},
)


def frames(seed: int, width: int) -> list[list[list[list[float]]]]:
    draw = Random(seed)
    return [[[[draw.uniform(-1, 1) for _ in range(width)] for _ in range(BATCH)] for _ in range(FRAMES)]
            for _ in range(COUNT)]


def carry_on(epoch: int, losses: tuple[float, ...]) -> None:
    """A callback, which only the loop in Python can call."""


def fitted(population: DistributedPopulation, case: dict[str, Any], **options: Any) -> tuple[Any, int]:
    """What a fit reports, and how many native calls it took."""
    settings = {**TIMING, "epochs": 12, "eta": 0.05, **case, **options}
    if settings.pop("held", False):
        settings["validation"] = frames(3, 3), frames(4, 2)
    calls = []
    taken = _population.taken_together

    def counted(*arguments: Any) -> Any:
        result = taken(*arguments)
        calls.append(result is not None)
        return result

    _population.taken_together = counted
    try:
        history = population.fit(frames(1, 3), frames(2, 2), **settings)
    finally:
        _population.taken_together = taken
    return [history, history.validation, history.best_epoch, population.state_dicts()], sum(calls)


def alike(group: ProcessGroup) -> dict[str, Any]:
    reports = []
    for case in CASES:
        fits = [fitted(DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5), case, **how)
                for how in ({}, {"callback": carry_on})]
        reports.append({"native": fits[0][0], "python": fits[1][0], "calls": [fits[0][1], fits[1][1]]})
    return {"cases": reports}


def mixed(group: ProcessGroup) -> dict[str, Any]:
    """Networks that only rank 0's share holds in a kind the library cannot mix, so no process may go native."""
    networks = [MultilayerGLE([DenseGLE.initialized(BATCH, 3, 2, seed=place, activation="tanh" if place == 0 else "logistic")])
                for place in range(COUNT)]
    population = DistributedPopulation.from_state_dicts([network.state_dict() for network in networks], group=group)
    report, calls = fitted(population, {})
    return {"report": report[:3], "calls": calls}


def withdrawn(group: ProcessGroup) -> dict[str, Any]:
    """One process is interrupted in a long fit, and the others learn of it."""
    population = DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5)
    if group.rank == 1:
        threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT)).start()
    try:
        fitted(population, {}, epochs=1_000_000)
    except (GroupError, KeyboardInterrupt) as error:
        return {"error": type(error).__name__, "message": str(error)}
    return {"error": None}


def different(group: ProcessGroup) -> dict[str, Any]:
    """The processes ask for different fits."""
    try:
        fitted(DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5), {}, epochs=12 + group.rank)
    except GroupError as error:
        return {"error": type(error).__name__, "message": str(error)}
    return {"error": None}


def diverging(group: ProcessGroup) -> dict[str, Any]:
    messages = []
    for how in ({}, {"callback": carry_on}):
        try:
            fitted(DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5), {}, epochs=400, eta=60.0, **how)
        except FloatingPointError as error:
            messages.append(str(error))
    return {"messages": messages}


if __name__ == "__main__":
    with ProcessGroup.from_environment(timeout=30) as members:
        case, folder = {"alike": alike, "mixed": mixed, "withdrawn": withdrawn, "different": different,
                        "diverging": diverging}[sys.argv[1]], Path(sys.argv[2])
        (folder / f"{members.rank}.json").write_text(json.dumps(case(members)))
