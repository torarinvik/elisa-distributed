"""Run by the launcher as `native_worker.py CASE FOLDER`: fits of one DistributedPopulation, natively and in Python.
Each process writes what it reported to FOLDER/<rank>.json."""

from __future__ import annotations

import ctypes
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from random import Random
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from elisa_learn import DenseGLE, GLEPopulation, HeldOutScore, MultilayerGLE, reduce_on_plateau

from harness import free_port

from elisa_le_distributed import (
    DistributedPopulation,
    GroupError,
    ProcessGroup,
    _population,
    _shared_fit,
    device_from_environment,
)
from elisa_le_distributed._population_library import population_library

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn.networks._dense_network import Fitted

    Losses = tuple[float, ...]

COUNT, BATCH, WIDTHS, FRAMES = 5, 2, (3, 6, 2), 12
# Where the arguments of `elisa_population_fit` have the losses, counted from 0.
LOSSES = 16
TIMING: dict[str, Any] = {"dt": 0.1, "tau_m": 0.4, "tau_r": 0.3}
CASES: tuple[dict[str, Any], ...] = (
    {}, {"optimizer": "adam", "eta": 0.01, "shuffle": True, "hold": 3, "seed": 8, "chunk_steps": 5},
    {"momentum": 0.5, "repeat": 3, "chunk_steps": 7, "held": True, "restore_best": True, "patience": 2},
)


def frames(seed: int, width: int) -> list[list[list[list[float]]]]:
    draw = Random(seed)
    return [[[[draw.uniform(-1, 1) for _ in range(width)] for _ in range(BATCH)] for _ in range(FRAMES)]
            for _ in range(COUNT)]


def carry_on(epoch: int, losses: tuple[float, ...]) -> None:
    """A callback that changes nothing."""


def first_weights(population: DistributedPopulation) -> list[float]:
    """A score that looks at the networks of this process."""
    return [state["layers"][0]["weights"][0] for state in population.state_dicts()]


def right_signs() -> HeldOutScore:
    """A score that the library works out: how near each network's answers come to frames of its own."""
    return HeldOutScore("mean_squared_error", frames(5, 3),
                        [[row for step in network for row in step] for network in frames(6, 2)])


# What may come between the passes. Each makes the settings anew, since a schedule remembers what it has seen.
WATCHED: dict[str, Callable[[], dict[str, Any]]] = {
    "callback": lambda: {"callback": carry_on},
    "score": lambda: {"score": first_weights, "restore_best": True},
    "held out": lambda: {"score": right_signs(), "patience": 4},
    "schedule": lambda: {"schedule": reduce_on_plateau(0.05, factor=0.5, patience=1)},
}


def fitted(population: DistributedPopulation, case: dict[str, Any], *, by_python: bool = False,
           **options: object) -> tuple[list[Any], int]:
    """What a fit reports, and how many native calls it took. Python takes the passes where a process says so."""
    settings: dict[str, Any] = {**TIMING, "epochs": 12, "eta": 0.05, **case, **options}
    if settings.pop("held", False):
        settings["validation"] = frames(3, 3), frames(4, 2)
    calls: list[bool] = []
    taken = _population.taken_together

    def counted(group: ProcessGroup, everyone: int, prepared: Callable[[], Callable[..., Fitted[Losses]] | None]
                ) -> Fitted[Losses] | None:
        result = taken(group, everyone, (lambda: None) if by_python else prepared)
        calls.append(result is not None)
        return result

    with patch.object(_population, "taken_together", counted):
        history = population.fit(frames(1, 3), frames(2, 2), **settings)
    return [history, history.validation, history.scores, history.best_epoch, population.state_dicts()], sum(calls)


def alike(group: ProcessGroup) -> dict[str, Any]:
    reports = []
    for case in CASES:
        fits = [fitted(DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5), case, **how)
                for how in ({}, {"by_python": True})]
        reports.append({"native": fits[0][0], "python": fits[1][0], "calls": [fits[0][1], fits[1][1]]})
    return {"cases": reports}


def trained_apart() -> list[Any]:
    """Checkpoints of networks that have taken more Adam steps the later they stand."""
    states = GLEPopulation.from_widths(COUNT, BATCH, WIDTHS, seed=5).state_dicts()
    for place in range(1, COUNT):
        population = GLEPopulation.from_state_dicts([states[place]])
        population.fit(frames(1, 3)[place:place + 1], frames(2, 2)[place:place + 1], epochs=place, **TIMING, eta=0.01,
                       optimizer="adam")
        states[place], = population.state_dicts()
    return states


def aged(group: ProcessGroup) -> dict[str, Any]:
    """Networks of different ages, shared out among the processes."""
    report, calls = fitted(DistributedPopulation.from_state_dicts(trained_apart(), group=group), {"optimizer": "adam", "eta": 0.01})
    return {"report": report, "calls": calls}


def one_with_moments() -> list[Any]:
    """Checkpoints of networks of which only the first has trained, and keeps the averages of Adam."""
    return trained_apart()[-1:] + GLEPopulation.from_widths(COUNT - 1, BATCH, WIDTHS, seed=9).state_dicts()


def keeping(group: ProcessGroup) -> dict[str, Any]:
    """Only rank 0 has a network that keeps moments, and the fit needs none."""
    population = DistributedPopulation.from_state_dicts(one_with_moments(), group=group)
    report, calls = fitted(population, {})
    return {"losses": report[0], "calls": calls, "weights": [state["layers"][0]["weights"][0] for state in report[-1]]}


def mixed(group: ProcessGroup) -> dict[str, Any]:
    """Only rank 0's share holds networks of two kinds, which no population takes, and afterwards the group goes on."""
    networks = [MultilayerGLE([DenseGLE.initialized(BATCH, 3, 2, seed=place, activation="logistic" if place == 1 else "tanh")])
                for place in range(COUNT)]
    try:
        DistributedPopulation.from_state_dicts([network.state_dict() for network in networks], group=group)
    except (GroupError, ValueError) as error:
        return {"error": type(error).__name__, "message": str(error), "together": group.all_gather_objects(group.rank)}
    return {"error": None}


def interrupted_once_it_learns(function: Callable[..., int]) -> Callable[..., int]:
    """`function`, the library's fit, during which this process is interrupted once a first pass has left its loss."""
    def interrupting(*arguments: ctypes.Array[ctypes.c_double]) -> int:
        losses = ctypes.cast(arguments[LOSSES], ctypes.POINTER(ctypes.c_double))

        def interrupt() -> None:
            while losses[0] == 0:
                time.sleep(.001)
            os.kill(os.getpid(), signal.SIGINT)

        threading.Thread(target=interrupt, daemon=True).start()
        return function(*arguments)

    return interrupting


def watched(group: ProcessGroup) -> dict[str, Any]:
    """Fits with something of the caller's between the passes, natively and in Python, each keeping its best networks."""
    folder, reports = Path(sys.argv[2]), {}
    for name, how in WATCHED.items():
        fits = []
        for by_python in (False, True):
            path = folder / f"{name}-{by_python}.json"
            population = DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5,
                                                           device=device_from_environment())
            report, calls = fitted(population, CASES[1], by_python=by_python, checkpoint=path, verbose=True, **how())
            fits.append({"report": report, "calls": calls, "file": path.read_text()})
        reports[name] = fits
    return reports


def ended(group: ProcessGroup) -> dict[str, Any]:
    """A callback that uses the group and ends the fit on one process, and one that raises there."""
    population = DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5,
                                                   device=device_from_environment())
    seen: list[int] = []

    def ends(epoch: int, losses: tuple[float, ...]) -> bool:
        seen.append(len(population.evaluate(frames(1, 3), frames(2, 2), **TIMING)))
        return not (group.rank == 1 and epoch == 3)

    def raises(epoch: int, losses: tuple[float, ...]) -> None:
        if group.rank == 1 and epoch == 2:
            raise LookupError("enough")

    history = fitted(population, {}, callback=ends)[0][0]
    try:
        fitted(population, {}, callback=raises)
    except (GroupError, LookupError) as error:
        return {"passes": len(history), "seen": seen, "error": type(error).__name__, "message": str(error),
                "after": len(population.evaluate(frames(1, 3), frames(2, 2), **TIMING))}
    return {"error": None}


def withdrawn(group: ProcessGroup) -> dict[str, Any]:
    """One process is interrupted in a long fit, and the others learn of it."""
    population = DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5)
    library = population_library()
    learning = interrupted_once_it_learns(library.elisa_population_fit) if group.rank == 1 else library.elisa_population_fit
    try:
        with patch.object(_shared_fit, "population_library", lambda: SimpleNamespace(elisa_population_fit=learning)):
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
    ways: tuple[dict[str, Any], ...] = {}, {"by_python": True}, {"callback": carry_on}
    for how in ways:
        try:
            fitted(DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5), {}, epochs=400, eta=60.0, **how)
        except FloatingPointError as error:
            messages.append(str(error))
    return {"messages": messages}


def refused(group: ProcessGroup) -> dict[str, Any]:
    """What a fit says on this process where one process cannot take part, and whether the group can go on afterwards."""
    said = {}

    def fit(name: str, population: DistributedPopulation) -> None:
        try:
            population.fit(frames(1, 3), frames(2, 2), **TIMING, eta=0.05, epochs=2)
        except (GroupError, ImportError, TypeError) as error:
            said[name] = [type(error).__name__, str(error)]

    def made(kind: type[DistributedPopulation] = DistributedPopulation) -> DistributedPopulation:
        return kind.from_widths(COUNT, BATCH, WIDTHS, group=group, seed=5)

    class Watching(DistributedPopulation):
        def evaluate(self, *arguments: object, **settings: object) -> tuple[float, ...]:
            return super().evaluate(*arguments, **settings)

    class Named(DistributedPopulation):
        """Has nothing of its own that a fit would call."""

    for name in ("train", "evaluate", "reset_state", "save", "state_dicts", "load_state_dicts"):
        population = made()
        if group.rank == 1:
            setattr(population, name, getattr(population, name))
        fit(name, population)
    fit("a class of the caller's", made(Watching))
    fit("a class without methods", made(Named))

    class Counting(ProcessGroup):
        def all_gather_bytes(self, payload: bytes) -> list[bytes]:
            return super().all_gather_bytes(payload)

    with Counting(0, 1, port=free_port()) as alone:
        fit("a group of the caller's", DistributedPopulation.from_widths(COUNT, BATCH, WIDTHS, group=alone, seed=5))
    return {"said": said, "together": group.all_gather_objects(group.rank)}


if __name__ == "__main__":
    with ProcessGroup.from_environment(timeout=30) as members:
        case, folder = {"alike": alike, "aged": aged, "keeping": keeping, "mixed": mixed, "withdrawn": withdrawn, "watched": watched,
                        "ended": ended, "different": different, "diverging": diverging, "refused": refused}[sys.argv[1]], Path(sys.argv[2])
        (folder / f"{members.rank}.json").write_text(json.dumps(case(members)))
